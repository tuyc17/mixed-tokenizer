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


def _layout_projection(tokenizer_info: dict) -> dict:
    """Return exactly the TokenizerInfo fields that define native layout."""
    return {
        "vocab_size": tokenizer_info["vocab_size"],
        "stop_token_ids": tokenizer_info["stop_token_ids"],
        "special_token_ids": tokenizer_info["special_token_ids"],
        "sorted_ids": [row[0] for row in tokenizer_info["sorted_decoded_vocab"]],
        "trie": tokenizer_info["trie_subtree_nodes_range"],
    }


def layout_digest(tokenizer_info: dict) -> str:
    """Bind the reference layout without publishing a byte-indexed inverse map."""
    return digest_json(_layout_projection(tokenizer_info))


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
    # Translation only rewrites token bytes. Compare the layout projection
    # directly instead of canonicalizing and hashing the same invariant twice.
    assert _layout_projection(result) == _layout_projection(original)
    return result


def mapped_ranges(
    lower: int, upper: int, permutation: BytePermutation
) -> list[tuple[int, int]]:
    """Split a set image into ranges, not merely map its two endpoints."""
    if not 0 <= lower <= upper <= 255:
        raise ValueError("invalid byte edge range")
    if lower == upper:
        mapped = permutation.table[lower]
        return [(mapped, mapped)]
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


def _nondecreasing(values: list[int]) -> bool:
    for index in range(1, len(values)):
        if values[index - 1] > values[index]:
            return False
    return True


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
    if (
        pointers[0] != 0
        or pointers[-1] != len(data)
        or not _nondecreasing(pointers)
    ):
        raise ValueError("invalid FSM adjacency layout")
    if fsm["edge_num"] != len(data):
        raise ValueError("FSM physical edge count mismatch")
    aux = fsm["edge_aux_data"]
    if not isinstance(aux, list) or any(type(v) is not int for v in aux):
        raise ValueError("invalid FSM auxiliary array")
    component = getattr(data, "component", None)
    if component is None:
        # Keep the historical structured-list hot path inline. Compact support
        # must not add one Python function call per edge to small grammars.
        for row in data:
            if not isinstance(row, list) or len(row) != 3:
                raise ValueError("invalid FSM edge")
            lower, upper, target = row
            if (
                type(lower) is not int
                or type(upper) is not int
                or type(target) is not int
            ):
                raise ValueError("invalid FSM edge")
            if not 0 <= target < len(pointers) - 1:
                raise ValueError("FSM target out of bounds")
            if lower >= 0:
                if not lower <= upper <= 255:
                    raise ValueError("not a byte FSM")
            elif lower == -1:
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
                pass
            elif lower in {-5, -6}:
                if not 0 <= upper < len(aux):
                    raise ValueError("invalid token-set auxiliary index")
                count = aux[upper]
                if (
                    count < 0
                    or upper + 1 + count > len(aux)
                    or any(
                        token_id < 0
                        for token_id in aux[upper + 1 : upper + 1 + count]
                    )
                ):
                    raise ValueError("invalid token-set auxiliary layout")
            else:
                raise ValueError("token/EOS/tag edge is outside the byte-only mode")
        return

    def check_edge(lower: int, upper: int, target: int) -> None:
        if (
            type(lower) is not int
            or type(upper) is not int
            or type(target) is not int
        ):
            raise ValueError("invalid FSM edge")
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
            pass  # Diagnostic-only until a real public EOS(-3) source exists.
        elif lower in {-5, -6}:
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

    for index in range(len(data)):
        check_edge(component(index, 0), component(index, 1), component(index, 2))


def reachable_states(fsm: dict, start: int) -> set[int]:
    """Traverse local transitions; rule-reference targets are return states."""
    edges, pointers = fsm["edges"]["data_"], fsm["edges"]["indptr_"]
    component = getattr(edges, "component", None)
    seen, pending = set(), [start]
    while pending:
        state = pending.pop()
        if state in seen:
            continue
        seen.add(state)
        for index in range(pointers[state], pointers[state + 1]):
            target = component(index, 2) if component is not None else edges[index][2]
            pending.append(target)
    return seen


def _tail_continuation(fsm: dict, ends: list[int], continuation: int) -> bool:
    """Whether the return suffix reaches an end through epsilon edges only."""
    edges, pointers = fsm["edges"]["data_"], fsm["edges"]["indptr_"]
    component = getattr(edges, "component", None)
    seen, pending = set(), [continuation]
    reaches_end = False
    while pending:
        state = pending.pop()
        if state in seen:
            continue
        seen.add(state)
        reaches_end |= state in ends
        for index in range(pointers[state], pointers[state + 1]):
            if component is None:
                kind, _aux, target = edges[index]
            else:
                kind = component(index, 0)
                target = component(index, 2)
            if kind != -1:
                return False
            pending.append(target)
    return reaches_end


def expected_rule_calls(grammar: dict) -> list[dict]:
    """Independently derive the non-byte call/return contract from optimized IR."""
    result: list[dict] = []
    dependencies: list[list[int]] = [[] for _ in grammar["rules"]]
    nullable = set(grammar["allow_empty_rule_ids"])
    for caller, entry in enumerate(grammar["per_rule_fsms"]):
        fsm, start, ends = entry[0][:3]
        edges, pointers = fsm["edges"]["data_"], fsm["edges"]["indptr_"]
        component = getattr(edges, "component", None)
        for source in sorted(reachable_states(fsm, start)):
            for index in range(pointers[source], pointers[source + 1]):
                if component is None:
                    kind, aux, target = edges[index]
                else:
                    kind = component(index, 0)
                    aux = component(index, 1)
                    target = component(index, 2)
                if kind not in {-2, -4}:
                    continue
                if kind == -2:
                    callee, lower, upper = aux, -1, -1
                    return_state = target
                else:
                    auxiliary = fsm["edge_aux_data"]
                    if type(aux) is not int or not 0 <= aux <= len(auxiliary) - 3:
                        raise ValueError("invalid RepeatRef auxiliary index")
                    callee, lower, upper = auxiliary[aux : aux + 3]
                    return_state = source
                dependencies[caller].append(callee)
                result.append(
                    {
                        "caller_rule_id": caller,
                        "source_state_id": source,
                        "callee_rule_id": callee,
                        "edge_target_state_id": target,
                        "return_state_id": return_state,
                        "edge_kind": kind,
                        "repeat_lower": lower,
                        "repeat_upper": upper,
                        "nullable_callee": callee in nullable,
                        "recursive": False,
                        "continuation_is_tail": _tail_continuation(fsm, ends, target),
                    }
                )

    # Tarjan SCC, mirroring graph semantics rather than trusting transported flags.
    indices = [-1] * len(dependencies)
    low, components = indices.copy(), indices.copy()
    on_stack, stack = [False] * len(dependencies), []
    next_index = next_component = 0

    def connect(rule: int) -> None:
        nonlocal next_index, next_component
        indices[rule] = low[rule] = next_index
        next_index += 1
        stack.append(rule)
        on_stack[rule] = True
        for callee in dependencies[rule]:
            if indices[callee] == -1:
                connect(callee)
                low[rule] = min(low[rule], low[callee])
            elif on_stack[callee]:
                low[rule] = min(low[rule], indices[callee])
        if low[rule] != indices[rule]:
            return
        while True:
            member = stack.pop()
            on_stack[member] = False
            components[member] = next_component
            if member == rule:
                break
        next_component += 1

    for rule in range(len(dependencies)):
        if indices[rule] == -1:
            connect(rule)
    for call in result:
        call["recursive"] = (
            components[call["caller_rule_id"]] == components[call["callee_rule_id"]]
        )
    return result


def requires_stack_contract(calls: list[dict]) -> bool:
    return any(call["recursive"] and not call["continuation_is_tail"] for call in calls)


def expected_scanable_states(grammar: dict) -> list[tuple[int, int]]:
    result = []
    for rule, entry in enumerate(grammar["per_rule_fsms"]):
        fsm, start = entry[0][:2]
        edges, pointers = fsm["edges"]["data_"], fsm["edges"]["indptr_"]
        component = getattr(edges, "component", None)
        for state in sorted(reachable_states(fsm, start)):
            for index in range(pointers[state], pointers[state + 1]):
                kind = component(index, 0) if component is not None else edges[index][0]
                if kind >= 0 or kind in {-5, -6}:
                    result.append((rule, state))
                    break
    return result


def validate_optimized_grammar(
    grammar: dict, *, require_clean: bool = True, experimental_unproven: bool = False
) -> None:
    """Validate the bounded byte IR, including arbitrary native rule-call graphs.

    Byte cycles, tail recursion and direct/mutual non-tail RuleRef recursion
    retain their physical return states. Non-tail recursive artifacts also
    require the separately transported initial Earley stack contract. Dynamic
    recursive RepeatRef remains diagnostic-only; this function validates graph
    structure rather than flattening CFG calls into an FSM.
    """
    require_keys(grammar, GRAMMAR_FIELDS, "optimized Grammar")
    rules = grammar["rules"]
    if grammar["__VERSION__"] != SERIALIZER_VERSION or grammar["optimized"] is not True:
        raise ValueError("require the fixed optimized Grammar format")
    if not isinstance(rules, list) or not 1 <= len(rules) <= MAX_RULES:
        raise ValueError("grammar rule limit")
    suffix_infos = grammar["suffix_stop_infos"]
    if not isinstance(suffix_infos, list):
        raise ValueError("invalid suffix/stop metadata")
    for info in suffix_infos:
        if (
            not isinstance(info, list)
            or len(info) != 6
            or any(type(value) is not int for value in info[:5])
            or not isinstance(info[5], str)
            or info[0] < 0
            or info[0] >= len(rules)
            or info[1] < 0
            or info[2] < 0
            or not -1 <= info[3] < len(rules)
            or not -1 <= info[4] < len(rules)
            or (info[5] and not experimental_unproven)
        ):
            raise ValueError("capture metadata is not supported")
    if type(grammar["root_rule_id"]) is not int or not 0 <= grammar[
        "root_rule_id"
    ] < len(rules):
        raise ValueError("invalid root rule")
    data, pointers = grammar["grammar_expr_data"], grammar["grammar_expr_indptr"]
    if not isinstance(pointers, list) or len(pointers) > MAX_EDGES:
        raise ValueError("expression limit")
    if (
        not isinstance(data, list)
        or not pointers
        or pointers[0] != 0
        or any(type(value) is not int or value < 0 for value in pointers)
        or any(left >= right for left, right in zip(pointers, pointers[1:]))
        or pointers[-1] >= len(data)
        or any(type(value) is not int for value in data)
    ):
        raise ValueError("invalid source AST transport")
    expected_start = 0
    for start in pointers:
        if start != expected_start or start + 2 > len(data):
            raise ValueError("invalid grammar expression layout")
        end = start + 2 + data[start + 1]
        if end > len(data):
            raise ValueError("invalid grammar expression layout")
        expr_type = data[start]
        if not 0 <= expr_type <= 13:
            raise ValueError("unknown grammar expression type")
        payload = data[start + 2 : end]
        if expr_type == 0 and any(not 0 <= value <= 255 for value in payload):
            raise ValueError("invalid transported byte string")
        if expr_type == 12 and (
            not payload
            or payload[0] not in {0, 1}
            or any(not 0 <= value <= 255 for value in payload[1:])
        ):
            raise ValueError("invalid source regex expression")
        if expr_type == 13:
            offset = 0
            while offset < len(payload):
                chunk_len = payload[offset]
                offset += 1
                if chunk_len < 0 or offset + chunk_len > len(payload) or any(
                    not 0 <= value <= 255 for value in payload[offset : offset + chunk_len]
                ):
                    raise ValueError("invalid source substring expression")
                offset += chunk_len
        expected_start = end
    if expected_start != len(data):
        raise ValueError("invalid grammar expression layout")
    for index, rule in enumerate(rules):
        if not isinstance(rule, list) or len(rule) != 9:
            raise ValueError("unsupported rule metadata")
        if require_clean and rule[0] != f"r{index}":
            raise ValueError("source rule name has not been removed")
        if type(rule[1]) is not int or not 0 <= rule[1] < len(pointers):
            raise ValueError("invalid body expression")
        if type(rule[2]) is not int or not -1 <= rule[2] < len(pointers):
            raise ValueError("invalid lookahead expression")
        if (
            type(rule[3]) is not bool
            or any(type(value) is not int or value < -1 for value in rule[4:6])
            or not isinstance(rule[6], str)
            or type(rule[7]) is not bool
            or (not experimental_unproven and (rule[6] or rule[8] is not None))
        ):
            raise ValueError("capture/temperature is not supported")
    expressions, required_ast = _dispatch_ast_expressions(grammar)
    if require_clean:
        for expr_id, (expr_type, payload) in enumerate(expressions):
            if expr_id not in required_ast and (expr_type != 5 or payload):
                raise ValueError("unneeded source AST payload has not been removed")
    fsms = grammar["per_rule_fsms"]
    if not isinstance(fsms, list) or len(fsms) != len(rules):
        raise ValueError("per-rule FSMs required")
    if grammar["complete_fsm"] is not None:
        _validate_fsm(
            grammar["complete_fsm"],
            len(rules),
            experimental_unproven=experimental_unproven,
        )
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
    # Derive every reachable call and its actual RuleRef/RepeatRef return role.
    # Runtime import compares this independent result with the native plan.
    calls = expected_rule_calls(grammar)
    if not experimental_unproven and any(
        call["recursive"] and call["edge_kind"] == -4 for call in calls
    ):
        # Dynamic repeat_count is an additional stack dimension. Keep it out of
        # the RuleRef non-tail uplift until its own differential proof exists.
        raise ValueError("recursive RepeatRef remains outside the strict CFG proof")
    if any(
        type(value) is not int or not 0 <= value < len(rules)
        for value in grammar["allow_empty_rule_ids"]
    ):
        raise ValueError("invalid nullable rule")


def _dispatch_ast_expressions(grammar: dict) -> tuple[list[tuple[int, list[int]]], set[int]]:
    """Return expressions and exactly the AST slots native dispatch still reads.

    Every other optimized expression is executable only through its per-rule
    FSM. In particular Regex and Substring source payloads must not survive in
    the mixed artifact. Native string dispatch needs its body, trigger byte
    strings, exclude Choices node, and exclude byte strings; token dispatch
    needs only its ID-domain body.
    """
    data, pointers = grammar["grammar_expr_data"], grammar["grammar_expr_indptr"]
    expressions = [
        (data[start], data[start + 2 : start + 2 + data[start + 1]])
        for start in pointers
    ]
    required: set[int] = set()
    for rule in grammar["rules"]:
        body_id = rule[1]
        expr_type, payload = expressions[body_id]
        if expr_type == 11:
            required.add(body_id)
            continue
        if expr_type != 7:
            continue
        if len(payload) < 2 or (len(payload) - 2) % 2:
            raise ValueError("invalid TagDispatch AST payload")
        required.add(body_id)
        for offset in range(0, len(payload) - 2, 2):
            tag_id, rule_id = payload[offset : offset + 2]
            if not 0 <= tag_id < len(expressions) or expressions[tag_id][0] != 0:
                raise ValueError("TagDispatch trigger is not a byte string")
            if not 0 <= rule_id < len(grammar["rules"]):
                raise ValueError("TagDispatch rule reference is invalid")
            required.add(tag_id)
        exclude_id = payload[-1]
        if not 0 <= exclude_id < len(expressions) or expressions[exclude_id][0] != 6:
            raise ValueError("TagDispatch excludes are not Choices")
        required.add(exclude_id)
        for child_id in expressions[exclude_id][1]:
            if not 0 <= child_id < len(expressions) or expressions[child_id][0] != 0:
                raise ValueError("TagDispatch exclude is not a byte string")
            required.add(child_id)
    return expressions, required


def _translate_fsm(
    original: dict,
    permutation: BytePermutation,
    *,
    _consume: bool = False,
    _range_cache: dict[tuple[int, int], list[tuple[int, int]]] | None = None,
) -> dict:
    result = original if _consume else copy.deepcopy(original)
    edges, pointers = original["edges"]["data_"], original["edges"]["indptr_"]
    new_edges, new_pointers = [], [0]
    for state in range(len(pointers) - 1):
        for lower, upper, target in edges[pointers[state] : pointers[state + 1]]:
            if lower < 0:
                new_edges.append([lower, upper, target])
            elif lower == upper and 0 <= lower <= 255:
                # Avoid the helper call, temporary range list/tuple, and
                # generator for the overwhelmingly common singleton edge.
                mapped = permutation.table[lower]
                new_edges.append([mapped, mapped, target])
            else:
                if _range_cache is None:
                    ranges = mapped_ranges(lower, upper, permutation)
                else:
                    key = (lower, upper)
                    ranges = _range_cache.get(key)
                    if ranges is None:
                        ranges = mapped_ranges(lower, upper, permutation)
                        _range_cache[key] = ranges
                # Sort only fragments of ONE edge group. Sorting all outgoing
                # edges would change native NFA group/traversal ordering. Cached
                # ranges only emit fresh rows and never alias the output graph.
                new_edges.extend([lo, hi, target] for lo, hi in ranges)
        new_pointers.append(len(new_edges))
    result["edges"] = {"data_": new_edges, "indptr_": new_pointers}
    result["edge_num"] = len(new_edges)
    return result


def translate_optimized_grammar(
    original: dict,
    permutation: BytePermutation,
    *,
    experimental_unproven: bool = False,
    _consume: bool = False,
) -> dict:
    """Relabel executable graphs and native dynamic-dispatch AST byte strings.

    The public default remains non-mutating. Internal trusted-build callers may
    consume an ephemeral prepared value only after all original-value checks.
    """
    if type(_consume) is not bool:
        raise TypeError("_consume must be a bool")
    validate_optimized_grammar(
        original, require_clean=False, experimental_unproven=experimental_unproven
    )
    result = original if _consume else copy.deepcopy(original)
    range_cache = {}
    if original["complete_fsm"] is not None:
        result["complete_fsm"] = _translate_fsm(
            original["complete_fsm"],
            permutation,
            _consume=_consume,
            _range_cache=range_cache,
        )
    for entry in result["per_rule_fsms"]:
        # The non-consuming path already owns this deep-copied FSM; the
        # consuming path explicitly owns the ephemeral original.
        entry[0][0] = _translate_fsm(
            entry[0][0],
            permutation,
            _consume=True,
            _range_cache=range_cache,
        )
        fsm = entry[0][0]
        entry[0][4] = fsm["edge_num"]
        indptr = fsm["edges"]["indptr_"]
        # Native cross-rule cache is disabled. Keep its size metadata truthful
        # to the new physical graph; this is not a token classification count.
        entry[1] = sum(
            indptr[s + 1] - indptr[s] for s in reachable_states(fsm, entry[0][1])
        )
    # Keep exactly the native dispatch AST closure. Replace every other slot,
    # including Regex/Substring raw source payloads, with the historical empty
    # Sequence placeholder. Expression IDs and rule body/lookahead IDs remain
    # stable while all unneeded source bytes are physically absent.
    expressions, required_ast = _dispatch_ast_expressions(original)
    translated_data: list[int] = []
    translated_pointers: list[int] = []
    for expr_id, (expr_type, payload) in enumerate(expressions):
        translated_pointers.append(len(translated_data))
        if expr_id not in required_ast:
            expr_type, payload = 5, []
        elif expr_type == 0:
            payload = list(permutation.apply(bytes(payload)))
        # Dispatch rule/expression references and TokenTagDispatch IDs remain
        # in their native domains and are never byte-permuted.
        translated_data.extend([expr_type, len(payload), *payload])
    result["grammar_expr_data"] = translated_data
    result["grammar_expr_indptr"] = translated_pointers
    for index, rule in enumerate(result["rules"]):
        rule[0] = f"r{index}"
    validate_optimized_grammar(result, experimental_unproven=experimental_unproven)
    return result


_FLAT_PLAN_VECTOR_FIELDS = frozenset(
    {"sorted_token_ids", "trie_subtree_nodes_range"}
)


def _clone_plan_json_value(value, memo):
    """Clone JSON containers without dispatching deepcopy for every scalar."""
    if type(value) is list:
        existing = memo.get(id(value))
        if existing is not None:
            return existing
        result = []
        memo[id(value)] = result
        result.extend(_clone_plan_json_value(item, memo) for item in value)
        return result
    if type(value) is dict:
        existing = memo.get(id(value))
        if existing is not None:
            return existing
        result = {}
        memo[id(value)] = result
        for key, item in value.items():
            result[key] = _clone_plan_json_value(item, memo)
        return result
    if value is None or type(value) in (bool, int, float, str):
        return value
    # Native plan values are JSON. Preserve the historical behavior for any
    # unexpected Python extension values instead of sharing mutable objects.
    return copy.deepcopy(value, memo)


def _clone_compilation_plan(original: dict) -> dict:
    """Deep-independent plan copy with native vector fast paths.

    The native plan ABI guarantees these two fields are flat vector<int64_t>.
    Copy their list containers directly; recursively clone every other mutable
    subtree. No mutable container is shared between the input and the result.
    """
    result = {}
    memo = {id(original): result}
    for key, value in original.items():
        if key in _FLAT_PLAN_VECTOR_FIELDS and type(value) is list:
            cloned = memo.get(id(value))
            if cloned is None:
                cloned = value.copy()
                memo[id(value)] = cloned
            result[key] = cloned
        else:
            result[key] = _clone_plan_json_value(value, memo)
    return result


def translate_compilation_plan(
    original: dict, permutation: BytePermutation, *, _consume: bool = False
) -> dict:
    """Translate byte predicates and queries; preserve their original meaning.

    Character budgets count original UTF-8 codepoint starts. Applying the
    native UTF-8 bit test to arbitrary permuted bytes changes that count, even
    for ASCII text. Transport the predicate's set image alongside the graph;
    the compiler and runtime can then count without restoring original bytes.
    """
    if type(_consume) is not bool:
        raise TypeError("_consume must be a bool")
    result = original if _consume else _clone_compilation_plan(original)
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
