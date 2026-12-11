"""Conservative semantic admission for the fixed XGrammar v0.2.8 demo.

This is a trusted, pre-translation check of the native optimized Grammar, not
an alternative compiler or a promise to find every upstream defect. It rejects
known defect *families* structurally: Unicode character classes reachable from
an AST lookahead (F13), and any accepted root-language byte string containing
CR CR LF (F14). Rejection can include grammars for which a particular tokenizer
would not expose the defect. Literal Unicode and ordinary CR/LF remain allowed.
Diagnostic compilation deliberately does not call this module.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

# A relation maps each of four pattern states to a bitset of possible states.
# States 0/1/2 mean the longest suffix is empty/CR/CRCR. State 3 is absorbing:
# the known problematic CRCRLF byte substring has already occurred.
_Relation = tuple[int, int, int, int]
_IDENTITY: _Relation = (1, 2, 4, 8)
_EMPTY: _Relation = (0, 0, 0, 0)
_MAX_ANALYSIS_STEPS = 20_000_000


def _union(left: _Relation, right: _Relation) -> _Relation:
    return tuple(a | b for a, b in zip(left, right))


def _compose(left: _Relation, right: _Relation) -> _Relation:
    """Concatenate languages represented by two finite pattern relations."""
    return tuple(
        _or_masks(right[state] for state in range(4) if targets & (1 << state))
        for targets in left
    )


def _or_masks(values) -> int:
    result = 0
    for value in values:
        result |= value
    return result


def _power_and_prefix(relation: _Relation, count: int) -> tuple[_Relation, _Relation]:
    """Return R**count and union(R**i, i<count) in logarithmic work."""
    if count == 0:
        return _IDENTITY, _EMPTY
    half_power, half_prefix = _power_and_prefix(relation, count // 2)
    power = _compose(half_power, half_power)
    prefix = _union(half_prefix, _compose(half_power, half_prefix))
    if count % 2:
        return _compose(power, relation), _union(prefix, power)
    return power, prefix


def _repeat(relation: _Relation, minimum: int, maximum: int) -> _Relation:
    minimum_power, _ = _power_and_prefix(relation, minimum)
    if maximum >= 0:
        _, optional = _power_and_prefix(relation, maximum - minimum + 1)
    else:
        # Four-state relation closure reaches a fixed point after at most 16
        # new pairs; an unbounded repeat is never expanded by token length.
        optional = _IDENTITY
        while True:
            expanded = _union(optional, _compose(optional, relation))
            if expanded == optional:
                break
            optional = expanded
    return _compose(minimum_power, optional)


def _byte_range(lower: int, upper: int) -> _Relation:
    """Classify a whole byte range; only CR and LF affect the small DFA."""
    has_cr, has_lf = lower <= 13 <= upper, lower <= 10 <= upper
    has_other = upper - lower + 1 > int(has_cr) + int(has_lf)
    result = []
    for state in range(4):
        if state == 3:
            result.append(8)
            continue
        targets = 1 if has_other else 0
        if has_cr:
            targets |= 1 << (1 if state == 0 else 2)
        if has_lf:
            targets |= 1 << (3 if state == 2 else 0)
        result.append(targets)
    return tuple(result)


def _reject_unicode_lookahead(grammar: dict) -> None:
    """Inspect actual expression/rule references, independent of rule names."""
    rules = grammar["rules"]
    data, offsets = grammar["grammar_expr_data"], grammar["grammar_expr_indptr"]
    pending = [rule[2] for rule in rules if rule[2] != -1]
    visited = set()
    while pending:
        expression = pending.pop()
        if expression in visited:
            continue
        visited.add(expression)
        position = offsets[expression]
        kind, size = data[position : position + 2]
        fields = data[position + 2 : position + 2 + size]
        if kind in (1, 2):  # CharacterClass / CharacterClassStar: flag, lo, hi, ...
            if any(value > 127 for value in fields[1:]):
                raise ValueError(
                    "semantic gate F13: Unicode character class in lookahead closure "
                    "requires separate native-backend certification"
                )
        elif kind in (5, 6):  # Sequence / Choices.
            pending.extend(fields)
        elif kind == 4 or (kind == 8 and fields[2] != 0):
            # Inspect the whole referenced body for RuleRef, or for Repeat
            # when at least one repetition is permitted.
            pending.append(rules[fields[0]][1])


@dataclass(frozen=True)
class _RuleGraph:
    # Read-only views into the immutable native JSON object. Copying every edge
    # into new tuples triggers large automatic GC pauses immediately after parse.
    edges: list[list[int]]
    offsets: list[int]
    auxiliary: list[int]
    start: int
    ends: frozenset[int]


def _rule_graphs(grammar: dict) -> list[_RuleGraph]:
    result = []
    for entry in grammar["per_rule_fsms"]:
        fsm, start, ends, _, _ = entry[0]
        result.append(
            _RuleGraph(
                fsm["edges"]["data_"],
                fsm["edges"]["indptr_"],
                fsm["edge_aux_data"],
                start,
                frozenset(ends),
            )
        )
    return result


def _summarize_rule(
    graph: _RuleGraph,
    summaries: list[_Relation],
    budget: list[int],
) -> _Relation:
    result = []
    repeated = {}
    for initial in range(4):
        pending = deque([(graph.start, initial)])
        visited = {(graph.start, initial)}
        outputs = 0
        while pending:
            source, pattern = pending.popleft()
            if source in graph.ends:
                outputs |= 1 << pattern
            for edge_index in range(graph.offsets[source], graph.offsets[source + 1]):
                lower, upper, target = graph.edges[edge_index]
                budget[0] -= 1
                if budget[0] < 0:
                    raise ValueError("semantic gate analysis budget exceeded")
                if lower >= 0:
                    relation = _byte_range(lower, upper)
                elif lower == -1:  # Epsilon consumes no byte.
                    relation = _IDENTITY
                elif lower == -2:  # RuleRef composes the referenced rule's language.
                    relation = summaries[upper]
                elif lower == -4:  # RepeatRef: [rule, minimum, maximum].
                    rule, minimum, maximum = graph.auxiliary[upper : upper + 3]
                    key = (rule, minimum, maximum)
                    if key not in repeated:
                        repeated[key] = _repeat(summaries[rule], minimum, maximum)
                    relation = repeated[key]
                else:
                    raise ValueError("semantic gate requires byte-only FSM edges")
                for following in range(4):
                    node = (target, following)
                    if relation[pattern] & (1 << following) and node not in visited:
                        visited.add(node)
                        pending.append(node)
        result.append(outputs)
    return tuple(result)


def _reject_crcrlf_language(grammar: dict) -> None:
    graphs = _rule_graphs(grammar)
    summaries = [_EMPTY] * len(graphs)
    budget = [_MAX_ANALYSIS_STEPS]
    # Least fixed point of finite relations also handles nullable rules and
    # recursive references: no source-string concatenation heuristic is used.
    # At most 16 * number_of_rules new relation pairs can be introduced.
    while True:
        changed = False
        for index, graph in enumerate(graphs):
            summary = _union(
                summaries[index], _summarize_rule(graph, summaries, budget)
            )
            changed |= summary != summaries[index]
            summaries[index] = summary
        if summaries[grammar["root_rule_id"]][0] & 8:
            raise ValueError(
                "semantic gate F14: root language can contain CR CR LF; "
                "the fixed native tokenizer-trie defect requires separate certification"
            )
        if not changed:
            return


def semantic_gate(original_optimized: dict) -> None:
    """Reject known native semantic conflicts before producing a normal artifact.

    Input must be the validated, *unsanitized* native optimized Grammar v16.
    Call this before byte relabeling and AST removal; a sanitized consumer IR
    lacks the Unicode lookahead evidence. This function does not mutate input.

    F13 conservatively rejects a non-ASCII character-class endpoint anywhere
    in a lookahead's transitive AST/rule closure. UTF-8 byte literals (including
    F12) do not trigger it. F14 rejects a root-language word containing the
    contiguous bytes 0D 0D 0A, including across epsilon, nullable rules, finite
    or unbounded repeats. Nonnullable intervening bytes break the substring.
    This may reject more than the exact known vocabulary-dependent witnesses.
    Analysis resource exhaustion also rejects; it never silently admits.

    These two checks are a bounded known-defect gate, not complete upstream
    semantic certification. Diagnostics must bypass this function explicitly
    within the trusted offline test process, never through a service request.
    """
    if (
        not isinstance(original_optimized, dict)
        or original_optimized.get("optimized") is not True
    ):
        raise ValueError("semantic gate requires a native optimized Grammar")
    if original_optimized.get("__VERSION__") != "v16":
        raise ValueError("semantic gate requires the fixed v16 serializer")
    _reject_unicode_lookahead(original_optimized)
    if not _uses_advanced_transport(original_optimized):
        _reject_crcrlf_language(original_optimized)


def _uses_advanced_transport(grammar: dict) -> bool:
    """Whether native-relative advanced control/ID semantics are required.

    F14 is an upstream native defect, not a mixed divergence. Dynamic dispatch
    and ID-domain grammars must reproduce that defect where observable; the old
    byte-only blanket rejection would otherwise block their public frontends.
    F13 remains fail-closed in semantic_gate above.
    """
    if grammar["suffix_stop_infos"] or any(
        rule[4] >= 0 or rule[5] >= 0 or rule[7] for rule in grammar["rules"]
    ):
        return True
    if any(
        grammar["grammar_expr_data"][start] in {7, 11}
        for start in grammar["grammar_expr_indptr"]
    ):
        return True
    fsms = [entry[0][0] for entry in grammar["per_rule_fsms"]]
    if grammar["complete_fsm"] is not None:
        fsms.append(grammar["complete_fsm"])
    return any(edge[0] in {-3, -5, -6} for fsm in fsms for edge in fsm["edges"]["data_"])


def semantic_risks(original_optimized: dict) -> list[str]:
    """Record conservative families during an actual-compilation experiment.

    F13/F14 do not prove every grammar in the family inconsistent. For example,
    a JSON whitespace loop containing CRCRLF can compile and match correctly.
    The experiment must retain concrete native/mixed failures as evidence,
    rather than turn a family warning into a failed comparison before compile.
    Malformed inputs and exhausted analysis budgets are not silently ignored.
    """
    risks = []
    for check in (_reject_unicode_lookahead, _reject_crcrlf_language):
        try:
            check(original_optimized)
        except ValueError as exc:
            message = str(exc)
            if (
                message.startswith(("semantic gate F13:", "semantic gate F14:"))
                or message == "semantic gate requires byte-only FSM edges"
            ):
                risks.append(message)
            else:
                raise
    return risks
