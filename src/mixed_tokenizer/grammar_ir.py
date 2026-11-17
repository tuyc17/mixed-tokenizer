"""Typed byte-IR transport for the reviewed scheme-3 R3 compiler contract.

This module never parses a schema and never creates a token classification
cache. It relabels byte edges while retaining the original state/rule identity,
token order, trie intervals and native lookahead query outcomes. The transport
is deliberately version-bound: unknown fields are not silently interpreted.
"""

from __future__ import annotations

import copy

from .codec import digest_json, require_keys
from .permutation import BytePermutation

XGRAMMAR_COMMIT = "97787376faee5ed8466cfad57c99855e4ce2f6aa"
SERIALIZER_VERSION = "v16"
PROFILE_FORMAT = "xgr-mixed-profile-v1"
GRAMMAR_FORMAT = "xgr-mixed-optimized-v1"
# These are the canonical preparation/reference options carried by existing
# artifacts. Runtime thread count is a separate resource setting: it changes
# task scheduling, not the byte graph, vocabulary layout, or compilation plan.
# Keep the serialized value stable so approved single-thread artifacts remain
# usable without regeneration. Online rule-cache policy is likewise independent
# of these canonical preparation options; its exact-key adapter preserves the
# uncached result without modifying an existing artifact or handle.
COMPILE_OPTIONS = {"max_threads": 1, "cache_enabled": False}
GRAMMAR_FIELDS = {
    "rules",
    "suffix_stop_infos",
    "grammar_expr_data",
    "grammar_expr_indptr",
    "root_rule_id",
    "complete_fsm",
    "per_rule_fsms",
    "allow_empty_rule_ids",
    "optimized",
    "__VERSION__",
}
TI_FIELDS = {
    "vocab_type",
    "vocab_size",
    "add_prefix_space",
    "stop_token_ids",
    "special_token_ids",
    "decoded_vocab",
    "sorted_decoded_vocab",
    "trie_subtree_nodes_range",
    "__VERSION__",
}
MAX_RULES = 512
MAX_STATES = 100000
MAX_EDGES = 500000


def layout_digest(tokenizer_info: dict) -> str:
    """Bind the reference layout without publishing a byte-indexed inverse map."""
    return digest_json(
        {
            "vocab_size": tokenizer_info["vocab_size"],
            "stop_token_ids": tokenizer_info["stop_token_ids"],
            "special_token_ids": tokenizer_info["special_token_ids"],
            "sorted_ids": [row[0] for row in tokenizer_info["sorted_decoded_vocab"]],
            "trie": tokenizer_info["trie_subtree_nodes_range"],
        }
    )


def translate_tokenizer_info(original: dict, permutation: BytePermutation) -> dict:
    """Relabel both byte arrays; never call RAW construction or sort the result.

    XGrammar serializes raw bytes using Latin-1 codepoints. UTF-8 encoding these
    strings would introduce extra bytes and break NUL/non-ASCII token identity.
    Its original special/stop classifications are independent of HF flags.
    """
    require_keys(original, TI_FIELDS, "TokenizerInfo")
    if original["__VERSION__"] != SERIALIZER_VERSION:
        raise ValueError("unsupported TokenizerInfo serializer")
    result = copy.deepcopy(original)

    def convert(value: str) -> str:
        return permutation.apply(value.encode("latin-1")).decode("latin-1")

    result["decoded_vocab"] = [convert(value) for value in original["decoded_vocab"]]
    result["sorted_decoded_vocab"] = [
        [token_id, convert(value)]
        for token_id, value in original["sorted_decoded_vocab"]
    ]
    assert layout_digest(result) == layout_digest(original)
    return result


def mapped_ranges(
    lower: int, upper: int, permutation: BytePermutation
) -> list[tuple[int, int]]:
    """Split a set image into ranges, not merely map its two endpoints."""
    if not 0 <= lower <= upper <= 255:
        raise ValueError("invalid byte edge range")
    values = sorted(permutation.table[value] for value in range(lower, upper + 1))
    ranges = []
    start = previous = values[0]
    for value in values[1:]:
        if value != previous + 1:
            ranges.append((start, previous))
            start = value
        previous = value
    ranges.append((start, previous))
    return ranges


def _validate_fsm(
    fsm: dict, num_rules: int, *, experimental_unproven: bool = False
) -> None:
    require_keys(fsm, {"edges", "edge_aux_data", "edge_num"}, "FSM")
    require_keys(fsm["edges"], {"data_", "indptr_"}, "FSM adjacency")
    data, pointers = fsm["edges"]["data_"], fsm["edges"]["indptr_"]
    if not isinstance(data, list) or len(data) > MAX_EDGES:
        raise ValueError("FSM edge limit")
    if not isinstance(pointers, list) or not 1 <= len(pointers) <= MAX_STATES + 1:
        raise ValueError("FSM state limit")
    if any(type(p) is not int or not 0 <= p <= len(data) for p in pointers):
        raise ValueError("invalid FSM offsets")
    if pointers[0] != 0 or pointers[-1] != len(data) or pointers != sorted(pointers):
        raise ValueError("invalid FSM adjacency layout")
    if fsm["edge_num"] != len(data):
        raise ValueError("FSM physical edge count mismatch")
    aux = fsm["edge_aux_data"]
    if not isinstance(aux, list) or any(type(v) is not int for v in aux):
        raise ValueError("invalid FSM auxiliary array")
    for row in data:
        if (
            not isinstance(row, list)
            or len(row) != 3
            or any(type(v) is not int for v in row)
        ):
            raise ValueError("invalid FSM edge")
        lower, upper, target = row
        if not 0 <= target < len(pointers) - 1:
            raise ValueError("FSM target out of bounds")
        if lower >= 0:
            if not lower <= upper <= 255:
                raise ValueError("not a byte FSM")
        elif lower == -1:
            # Native FSMEdge::kEpsilon leaves max unused; AddEpsilonEdge uses
            # zero, while some serialized graphs retain -1. Preserve the field
            # exactly rather than imposing a byte or sentinel interpretation.
            pass
        elif lower == -2:
            if not 0 <= upper < num_rules:
                raise ValueError("invalid rule reference")
        elif lower == -4:
            if not 0 <= upper <= len(aux) - 3:
                raise ValueError("invalid repeat reference")
            rule, minimum, maximum = aux[upper : upper + 3]
            if (
                not 0 <= rule < num_rules
                or minimum < 0
                or (maximum != -1 and maximum < minimum)
            ):
                raise ValueError("invalid repeat parameters")
        elif experimental_unproven and lower == -3:
            pass  # EOS is an ID-domain control edge, never a permuted byte.
        elif experimental_unproven and lower in {-5, -6}:
            if not 0 <= upper < len(aux):
                raise ValueError("invalid token-set auxiliary index")
            count = aux[upper]
            if (
                count < 0
                or upper + 1 + count > len(aux)
                or any(token_id < 0 for token_id in aux[upper + 1 : upper + 1 + count])
            ):
                raise ValueError("invalid token-set auxiliary layout")
        else:
            raise ValueError("token/EOS/tag edge is outside the byte-only mode")


def reachable_states(fsm: dict, start: int) -> set[int]:
    """Traverse local transitions; rule-reference targets are return states."""
    edges, pointers = fsm["edges"]["data_"], fsm["edges"]["indptr_"]
    seen, pending = set(), [start]
    while pending:
        state = pending.pop()
        if state in seen:
            continue
        seen.add(state)
        pending.extend(edge[2] for edge in edges[pointers[state] : pointers[state + 1]])
    return seen


def validate_optimized_grammar(
    grammar: dict, *, require_clean: bool = True, experimental_unproven: bool = False
) -> None:
    """Check the bounded regular grammar subset before passing JSON into FFI.

    Byte cycles and right-linear rule recursion are allowed. Native lowering
    can retain a tail call for Kleene-star, so rejecting every rule-call cycle
    would incorrectly exclude general FSMs. A recursive call must be followed
    only by epsilon transitions to a final state; non-tail CFG recursion fails.
    """
    require_keys(grammar, GRAMMAR_FIELDS, "optimized Grammar")
    rules = grammar["rules"]
    if grammar["__VERSION__"] != SERIALIZER_VERSION or grammar["optimized"] is not True:
        raise ValueError("require the fixed optimized Grammar format")
    if not isinstance(rules, list) or not 1 <= len(rules) <= MAX_RULES:
        raise ValueError("grammar rule limit")
    if grammar["suffix_stop_infos"] and not experimental_unproven:
        raise ValueError("suffix/capture metadata is not supported")
    if type(grammar["root_rule_id"]) is not int or not 0 <= grammar[
        "root_rule_id"
    ] < len(rules):
        raise ValueError("invalid root rule")
    data, pointers = grammar["grammar_expr_data"], grammar["grammar_expr_indptr"]
    if not isinstance(pointers, list) or len(pointers) > MAX_EDGES:
        raise ValueError("expression limit")
    if require_clean and (
        pointers != list(range(0, 2 * len(pointers), 2))
        or data != [5, 0] * len(pointers)
    ):
        raise ValueError("source AST has not been removed")
    for index, rule in enumerate(rules):
        if not isinstance(rule, list) or len(rule) != 9:
            raise ValueError("unsupported rule metadata")
        if require_clean and rule[0] != f"r{index}":
            raise ValueError("source rule name has not been removed")
        if type(rule[1]) is not int or not 0 <= rule[1] < len(pointers):
            raise ValueError("invalid body expression")
        if type(rule[2]) is not int or not -1 <= rule[2] < len(pointers):
            raise ValueError("invalid lookahead expression")
        if type(rule[3]) is not bool or (
            not experimental_unproven and rule[4:] != [-1, -1, "", False, None]
        ):
            raise ValueError("budget/capture/lazy/temperature is not supported")
    fsms = grammar["per_rule_fsms"]
    if not isinstance(fsms, list) or len(fsms) != len(rules):
        raise ValueError("per-rule FSMs required")
    if grammar["complete_fsm"] is not None:
        _validate_fsm(
            grammar["complete_fsm"],
            len(rules),
            experimental_unproven=experimental_unproven,
        )
    references, calls = [], []
    for entry in fsms:
        if (
            not isinstance(entry, list)
            or len(entry) != 3
            or not isinstance(entry[0], list)
            or len(entry[0]) != 5
        ):
            raise ValueError("unsupported per-rule FSM layout")
        fsm, start, ends, is_dfa, shared_edge_count = entry[0]
        _validate_fsm(fsm, len(rules), experimental_unproven=experimental_unproven)
        count = len(fsm["edges"]["indptr_"]) - 1
        if type(start) is not int or not 0 <= start < count or type(is_dfa) is not bool:
            raise ValueError("invalid FSM start or DFA flag")
        if not isinstance(ends, list) or any(
            type(end) is not int or not 0 <= end < count for end in ends
        ):
            raise ValueError("invalid FSM end state")
        if any(
            type(value) is not int or value < 0
            for value in [shared_edge_count, *entry[1:]]
        ):
            raise ValueError("invalid FSM size metadata")
        local_references, local_calls = set(), []
        adjacency, indptr = fsm["edges"]["data_"], fsm["edges"]["indptr_"]
        for state in reachable_states(fsm, start):
            for lower, upper, target in adjacency[indptr[state] : indptr[state + 1]]:
                if lower == -2:
                    local_references.add(upper)
                    local_calls.append((upper, lower, target))
                elif lower == -4:
                    ref = fsm["edge_aux_data"][upper]
                    local_references.add(ref)
                    local_calls.append((ref, lower, target))
        references.append(local_references)
        calls.append(local_calls)
    # Determine mutual recursion without expanding any byte cycle. Within an
    # SCC every recursive call must be tail-linear. Nonrecursive dependencies
    # are regular by induction; their concatenation/repetition remains regular.
    reachable_rules = []
    for rule_id in range(len(rules)):
        seen, stack = set(), list(references[rule_id])
        while stack:
            ref = stack.pop()
            if ref not in seen:
                seen.add(ref)
                stack.extend(references[ref] - seen)
        reachable_rules.append(seen)
    for rule_id, local_calls in enumerate(calls):
        if experimental_unproven:
            # A recursive graph is structurally valid. Its actual compiler
            # result, not membership in the existing proof, decides this test.
            continue
        fsm, _, ends, _, _ = fsms[rule_id][0]
        adjacency, indptr = fsm["edges"]["data_"], fsm["edges"]["indptr_"]
        for ref, kind, continuation in local_calls:
            if rule_id not in reachable_rules[ref] and ref != rule_id:
                continue
            if kind != -2:
                raise ValueError("recursive repeat call is outside the regular proof")
            suffix_states = reachable_states(fsm, continuation)
            if not suffix_states.intersection(ends):
                raise ValueError("recursive call has no epsilon completion")
            for state in suffix_states:
                if any(
                    edge[0] != -1
                    for edge in adjacency[indptr[state] : indptr[state + 1]]
                ):
                    raise ValueError("non-tail recursion requires a non-FSM proof")
    if any(
        type(value) is not int or not 0 <= value < len(rules)
        for value in grammar["allow_empty_rule_ids"]
    ):
        raise ValueError("invalid nullable rule")


def _translate_fsm(original: dict, permutation: BytePermutation) -> dict:
    result = copy.deepcopy(original)
    edges, pointers = original["edges"]["data_"], original["edges"]["indptr_"]
    new_edges, new_pointers = [], [0]
    for state in range(len(pointers) - 1):
        for lower, upper, target in edges[pointers[state] : pointers[state + 1]]:
            if lower < 0:
                new_edges.append([lower, upper, target])
            else:
                # Sort only fragments of ONE edge group. Sorting all outgoing
                # edges would change native NFA group/traversal ordering.
                new_edges.extend(
                    [lo, hi, target]
                    for lo, hi in mapped_ranges(lower, upper, permutation)
                )
        new_pointers.append(len(new_edges))
    result["edges"] = {"data_": new_edges, "indptr_": new_pointers}
    result["edge_num"] = len(new_edges)
    return result


def translate_optimized_grammar(
    original: dict, permutation: BytePermutation, *, experimental_unproven: bool = False
) -> dict:
    """Relabel executable graphs and remove all unneeded source AST spellings."""
    validate_optimized_grammar(
        original, require_clean=False, experimental_unproven=experimental_unproven
    )
    result = copy.deepcopy(original)
    if original["complete_fsm"] is not None:
        result["complete_fsm"] = _translate_fsm(original["complete_fsm"], permutation)
    for entry in result["per_rule_fsms"]:
        entry[0][0] = _translate_fsm(entry[0][0], permutation)
        fsm = entry[0][0]
        entry[0][4] = fsm["edge_num"]
        indptr = fsm["edges"]["indptr_"]
        # Native cross-rule cache is disabled. Keep its size metadata truthful
        # to the new physical graph; this is not a token classification count.
        entry[1] = sum(
            indptr[s + 1] - indptr[s] for s in reachable_states(fsm, entry[0][1])
        )
    count = len(result["grammar_expr_indptr"])
    result["grammar_expr_data"] = [5, 0] * count
    result["grammar_expr_indptr"] = list(range(0, 2 * count, 2))
    for index, rule in enumerate(result["rules"]):
        rule[0] = f"r{index}"
    validate_optimized_grammar(result, experimental_unproven=experimental_unproven)
    return result


def translate_compilation_plan(original: dict, permutation: BytePermutation) -> dict:
    """Translate byte predicates and queries; preserve their original meaning.

    Character budgets count original UTF-8 codepoint starts. Applying the
    native UTF-8 bit test to arbitrary permuted bytes changes that count, even
    for ASCII text. Transport the predicate's set image alongside the graph;
    the compiler and runtime can then count without restoring original bytes.
    """
    result = copy.deepcopy(original)
    result["ascii_bytes"] = [
        permutation.table[value] for value in original["ascii_bytes"]
    ]
    if "utf8_start_bytes" in original:
        starts = original["utf8_start_bytes"]
        expected = list(range(128)) + list(range(192, 256))
        if starts != expected:
            raise ValueError(
                "original character-start predicate differs from native UTF-8"
            )
        # Preserve the preparation order, just as for ascii_bytes. This also
        # lets import validation bind the first 128 entries to mapped ASCII.
        result["utf8_start_bytes"] = [permutation.table[byte] for byte in starts]
    for observer in result["observers"]:
        for node in observer["nodes"]:
            for edge in node["edges"]:
                edge[0] = permutation.table[edge[0]]
    return result
