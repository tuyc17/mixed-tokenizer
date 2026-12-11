"""Strict Scheme-3 direct/mutual non-tail RuleRec differential coverage.

Every positive case uses the real native prepare/translate/compile pipeline with
``experimental_unproven=False``. The only hand-built IR is the recursive
RepeatRef rejection test; it is deliberately not presented as a native-source
witness or as newly supported syntax.
"""

from __future__ import annotations

import collections
import copy
import json
import unittest
from dataclasses import dataclass
from typing import Iterable

import torch
import xgrammar as xgr
from task03_fixtures import test_permutation

from mixed_tokenizer.grammar_ir import (
    expected_rule_calls,
    translate_compilation_plan,
    translate_optimized_grammar,
    translate_tokenizer_info,
    validate_optimized_grammar,
)
from mixed_tokenizer.grammar_runtime import _validate_plan_fields

VOCAB = [
    b"call(",
    b"ok",
    b")",
    b"call(ok)",
    b"call(call(",
    b"))",
    b"c",
    b"a",
    b"call",
    b"(",
    b"ok)",
    b"wrap(",
    b"!",
    b"p",
    b"q",
    b"b",
    b"d",
    b"e",
    b"cb",
    b"cbb",
    b"cdb",
    b"cdx",
    b"cb!",
    b"A:",
    b"B:",
    b"?",
    b"<eos>",
]
CALL, OK, CLOSE, CALL_OK, CALL_CALL, CLOSE_CLOSE = range(6)
C, A, P, Q, B, D, E = 6, 7, 13, 14, 15, 16, 17
CB, CBB, CDB, CDX, CB_BANG = 18, 19, 20, 21, 22
A_PREFIX, B_PREFIX, QUESTION, BANG, STOP = 23, 24, 25, 12, 26
DIRECT = 'root ::= expr\nexpr ::= "call(" expr ")" | "ok"'
CLASS_DIRECT = 'root ::= expr\nexpr ::= [a-c] "call(" expr ")" | "ok"'
MUTUAL = 'root ::= a\na ::= "call(" b ")" | "ok"\nb ::= "wrap(" a ")" | "ok"'
NULLABLE = 'root ::= expr "!"\nexpr ::= "call(" expr ")" | ""'
ROOT_DIRECT = 'root ::= "a" root "b" | "c"'
WRAPPED_ROOT = 'root ::= old_root "!"\nold_root ::= "a" old_root "b" | "c"'
ROOT_MUTUAL = 'root ::= "p" a "b" | "c"\na ::= "q" root "d" | "e"'


def normalized_cache(compiled) -> list:
    cache = json.loads(compiled.serialize_json())["adaptive_token_mask_cache"]
    if isinstance(cache, dict):
        return sorted(cache.items(), key=lambda row: row[0])
    return sorted(cache, key=lambda row: json.dumps(row[0], sort_keys=True))


@dataclass
class PreparedCase:
    source: str
    original_info: object
    original_grammar: object
    original_plan: dict
    mixed_grammar_json: dict
    mixed_grammar: object
    mixed_plan: dict
    mixed_info: object
    native: object
    mixed: object
    native_trace: list | None = None
    mixed_trace: list | None = None

    def compile_mixed(self, compiler, *, plan=None, grammar=None):
        return compiler.compile_optimized_byte_grammar(
            self.mixed_grammar if grammar is None else grammar,
            json.dumps(self.mixed_plan if plan is None else plan),
        )


class NonTailRecursionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.permutation = test_permutation("P4")
        cls.info = xgr.TokenizerInfo(
            VOCAB, vocab_type=xgr.VocabType.RAW, stop_token_ids=[STOP]
        )

    def compiler(self, info=None, *, cache=False, threads=1):
        return xgr.GrammarCompiler(
            info or self.info,
            max_threads=threads,
            cache_enabled=cache,
        )

    def prepare(
        self,
        source: str,
        *,
        inspect: bool = False,
        mixed_compiler=None,
        native_compiler=None,
    ) -> PreparedCase:
        original_compiler = native_compiler or self.compiler()
        grammar = xgr.Grammar.from_ebnf(source)
        prepared = json.loads(original_compiler.prepare_byte_grammar(grammar))
        original_grammar_json = json.loads(prepared["grammar_json"])
        original_plan = json.loads(prepared["plan_json"])
        mixed_grammar_json = translate_optimized_grammar(
            original_grammar_json, self.permutation
        )
        mixed_plan = translate_compilation_plan(original_plan, self.permutation)
        for field in ("rule_calls", "stack_observers"):
            self.assertEqual(mixed_plan.get(field), original_plan.get(field))
        mixed_info_json = translate_tokenizer_info(
            json.loads(self.info.serialize_json()), self.permutation
        )
        self.assertEqual(
            [row[0] for row in mixed_info_json["sorted_decoded_vocab"]],
            [row[0] for row in json.loads(self.info.serialize_json())["sorted_decoded_vocab"]],
        )
        mixed_info = xgr.TokenizerInfo.deserialize_json(json.dumps(mixed_info_json))
        mixed_grammar = xgr.Grammar.deserialize_json(json.dumps(mixed_grammar_json))
        mixed_backend = mixed_compiler or self.compiler(mixed_info)
        native = original_compiler.compile_grammar(grammar)
        mixed = mixed_backend.compile_optimized_byte_grammar(
            mixed_grammar, json.dumps(mixed_plan)
        )
        case = PreparedCase(
            source,
            self.info,
            original_grammar_json,
            original_plan,
            mixed_grammar_json,
            mixed_grammar,
            mixed_plan,
            mixed_info,
            native,
            mixed,
        )
        self.assert_byte_conjugacy(case)
        if inspect:
            case.native_trace = json.loads(
                original_compiler.inspect_compilation(
                    xgr.Grammar.deserialize_json(json.dumps(original_grammar_json)),
                    prepared["plan_json"],
                )
            )["trace"]
            case.mixed_trace = json.loads(
                self.compiler(mixed_info).inspect_compilation(
                    mixed_grammar, json.dumps(mixed_plan)
                )
            )["trace"]
        return case

    def assert_byte_conjugacy(self, case: PreparedCase):
        for original, translated in zip(
            case.original_grammar["per_rule_fsms"],
            case.mixed_grammar_json["per_rule_fsms"],
            strict=True,
        ):
            before_edges = original[0][0]["edges"]
            after_edges = translated[0][0]["edges"]
            self.assertEqual(original[0][0]["edge_aux_data"], translated[0][0]["edge_aux_data"])
            self.assertEqual(original[0][1:4], translated[0][1:4])
            # shared_edge_count and physical graph sizes legitimately change
            # when a permuted byte range is split.
            # A byte range can split under permutation, so physical byte-edge
            # indices are not invariant. Rule/Repeat references and returns are.
            self.assertEqual(
                [edge for edge in before_edges["data_"] if edge[0] < 0],
                [edge for edge in after_edges["data_"] if edge[0] < 0],
            )
            if before_edges["indptr_"] == after_edges["indptr_"]:
                for before, after in zip(
                    before_edges["data_"], after_edges["data_"], strict=True
                ):
                    kind, aux, target = before
                    if kind >= 0:
                        self.assertEqual(
                            after,
                            [
                                self.permutation.table[kind],
                                self.permutation.table[aux],
                                target,
                            ],
                        )
                    else:
                        self.assertEqual(before, after)

    def matcher(
        self, compiled, history: Iterable[int] = (), *, terminate_without_stop_token=False
    ):
        matcher = xgr.GrammarMatcher(
            compiled,
            max_rollback_tokens=-1,
            terminate_without_stop_token=terminate_without_stop_token,
        )
        for token_id in history:
            self.assertTrue(matcher.accept_token(token_id), (history, token_id))
        return matcher

    def mask(self, matcher):
        result = xgr.allocate_token_bitmask(1, len(VOCAB))
        needed = matcher.fill_next_token_bitmask(result)
        return result, needed

    @staticmethod
    def allows(mask, token_id: int) -> bool:
        return bool(int(mask[0, token_id // 32]) & (1 << (token_id % 32)))

    def assert_same_mask(self, native_matcher, mixed_matcher):
        native_mask, native_needed = self.mask(native_matcher)
        mixed_mask, mixed_needed = self.mask(mixed_matcher)
        self.assertEqual(native_needed, mixed_needed)
        self.assertTrue(torch.equal(native_mask, mixed_mask))
        self.assertEqual(
            (native_matcher.is_completed(), native_matcher.is_terminated()),
            (mixed_matcher.is_completed(), mixed_matcher.is_terminated()),
        )
        return native_mask

    def exhaustive(self, case: PreparedCase, *, max_depth: int) -> int:
        """All reachable token histories x every token ID, not a byte oracle shortcut."""
        queue = collections.deque([()])
        seen = {()}
        comparisons = 0
        while queue:
            history = queue.popleft()
            native = self.matcher(case.native, history)
            mixed = self.matcher(case.mixed, history)
            mask = self.assert_same_mask(native, mixed)
            for token_id in range(len(VOCAB)):
                left = self.matcher(case.native, history)
                right = self.matcher(case.mixed, history)
                accepted = (left.accept_token(token_id), right.accept_token(token_id))
                comparisons += 1
                self.assertEqual(accepted[0], accepted[1], (case.source, history, token_id))
                self.assertEqual(
                    (left.is_completed(), left.is_terminated()),
                    (right.is_completed(), right.is_terminated()),
                    (case.source, history, token_id),
                )
                if accepted[0]:
                    self.assertTrue(
                        self.allows(mask, token_id),
                        (case.source, history, token_id, "accepted but mask rejected"),
                    )
            if len(history) >= max_depth:
                continue
            for token_id in range(len(VOCAB)):
                if token_id == STOP or not self.allows(mask, token_id):
                    continue
                trial = self.matcher(case.native, history)
                if not trial.accept_token(token_id) or trial.is_terminated():
                    continue
                child = history + (token_id,)
                if child not in seen:
                    seen.add(child)
                    queue.append(child)
        self.assertGreater(comparisons, len(VOCAB))
        return comparisons

    def assert_language_witness(self, case, prefix, token_id, *, completed, expected=None):
        left = self.matcher(case.native, prefix)
        right = self.matcher(case.mixed, prefix)
        mask = self.assert_same_mask(left, right)
        expected = (token_id != CDX) if expected is None else expected
        self.assertEqual(self.allows(mask, token_id), expected, (prefix, token_id))
        self.assertEqual(left.accept_token(token_id), expected)
        self.assertEqual(right.accept_token(token_id), expected)
        if expected:
            self.assertEqual(left.is_completed(), completed)
            self.assertEqual(right.is_completed(), completed)

    def test_strict_direct_mutual_nullable_and_cross_token_exhaustion(self):
        totals = {}
        for name, source, depth in (
            ("direct", DIRECT, 4),
            ("mutual", MUTUAL, 3),
            ("nullable", NULLABLE, 3),
        ):
            with self.subTest(name=name):
                case = self.prepare(source)
                self.assertEqual(normalized_cache(case.native), normalized_cache(case.mixed))
                self.assertTrue(any(call["recursive"] for call in case.original_plan["rule_calls"]))
                self.assertTrue(case.original_plan["stack_observers"])
                totals[name] = self.exhaustive(case, max_depth=depth)
        self.assertGreater(totals["direct"], 1000)
        print(f"strict exhaustive token comparisons: {totals}")

        direct = self.prepare(DIRECT)
        for history in ([CALL, CALL, OK], [CALL, CALL_OK], [CALL, CALL, OK, CLOSE]):
            left = self.matcher(direct.native, history)
            right = self.matcher(direct.mixed, history)
            mask = self.assert_same_mask(left, right)
            self.assertFalse(left.is_completed() or right.is_completed())
            self.assertFalse(self.allows(mask, STOP))
            self.assertFalse(self.matcher(direct.native, history).accept_token(STOP))
            self.assertFalse(self.matcher(direct.mixed, history).accept_token(STOP))
        self.assert_language_witness(direct, [CALL_OK], CLOSE, completed=False, expected=False)
        self.assert_language_witness(direct, [CALL, CALL, OK, CLOSE], CLOSE, completed=True)
        # Byte-range splitting changes byte-edge indices but not call/return identity.
        class_case = self.prepare(CLASS_DIRECT)
        self.assertEqual(normalized_cache(class_case.native), normalized_cache(class_case.mixed))
        self.assert_language_witness(
            class_case, [A, CALL, B, CALL, OK, CLOSE], CLOSE, completed=True
        )

    def test_referenced_root_full_mask_and_invalid_suffixes(self):
        direct = self.prepare(ROOT_DIRECT)
        mutual = self.prepare(ROOT_MUTUAL)
        for case in (direct, mutual):
            self.assertEqual(normalized_cache(case.native), normalized_cache(case.mixed))
            self.exhaustive(case, max_depth=3)
        self.assert_language_witness(direct, [A], CB, completed=True)
        self.assert_language_witness(direct, [A, A], CBB, completed=True)
        self.assert_language_witness(direct, [], C, completed=True)
        self.assert_language_witness(direct, [], CBB, completed=False, expected=False)
        self.assert_language_witness(direct, [A], CDX, completed=False)
        self.assert_language_witness(mutual, [P, Q], CDB, completed=True)
        self.assert_language_witness(mutual, [P, Q, P, Q], CDB, completed=False)
        self.assert_language_witness(mutual, [P, Q], CDX, completed=False)
        for case, prefix in ((direct, [A, C]), (mutual, [P, Q, C])):
            left = self.matcher(case.native, prefix)
            right = self.matcher(case.mixed, prefix)
            mask = self.assert_same_mask(left, right)
            self.assertFalse(left.is_completed() or right.is_completed())
            self.assertFalse(self.allows(mask, STOP))
            self.assertFalse(left.accept_token(STOP))
            self.assertFalse(right.accept_token(STOP))

    def test_rollback_replay_failed_accept_and_retry(self):
        cases = (
            (self.prepare(DIRECT), [CALL, CALL_CALL, OK, CLOSE_CLOSE]),
            (self.prepare(ROOT_DIRECT), [A, A, CB]),
            (self.prepare(ROOT_MUTUAL), [P, Q, P, Q, CDB]),
            (self.prepare(NULLABLE), [CALL, CALL, CLOSE]),
        )
        for case, history in cases:
            for rollback in sorted({1, 2, len(history) - 1}):
                with self.subTest(source=case.source, rollback=rollback):
                    for compiled in (case.native, case.mixed):
                        matcher = self.matcher(compiled, history)
                        matcher.rollback(rollback)
                        replay = self.matcher(compiled, history[:-rollback])
                        mask, needed = self.mask(matcher)
                        replay_mask, replay_needed = self.mask(replay)
                        self.assertEqual(needed, replay_needed)
                        self.assertTrue(torch.equal(mask, replay_mask))
                        self.assertEqual(
                            (matcher.is_completed(), matcher.is_terminated()),
                            (replay.is_completed(), replay.is_terminated()),
                        )
                    left = self.matcher(case.native, history[:-rollback])
                    right = self.matcher(case.mixed, history[:-rollback])
                    self.assert_same_mask(left, right)
                    rejected = CDX if case.source == ROOT_DIRECT else B_PREFIX
                    self.assertFalse(left.accept_token(rejected))
                    self.assertFalse(right.accept_token(rejected))
                    for token_id in history[-rollback:]:
                        self.assertTrue(left.accept_token(token_id))
                        self.assertTrue(right.accept_token(token_id))
                    self.assert_same_mask(left, right)

    def test_top_level_completion_stop_and_terminate_without_stop(self):
        direct = self.prepare(ROOT_DIRECT)
        mutual = self.prepare(ROOT_MUTUAL)
        for case, history in (
            (direct, [C]),
            (direct, [A, CB]),
            (mutual, [P, Q, CDB]),
        ):
            for compiled in (case.native, case.mixed):
                with self.subTest(history=history, mixed=compiled is case.mixed):
                    matcher = self.matcher(compiled, history)
                    self.assertTrue(matcher.is_completed())
                    self.assertFalse(matcher.is_terminated())
                    mask, _ = self.mask(matcher)
                    self.assertTrue(self.allows(mask, STOP))
                    self.assertTrue(matcher.accept_token(STOP))
                    self.assertTrue(matcher.is_terminated())
                    automatic = self.matcher(
                        compiled, history, terminate_without_stop_token=True
                    )
                    self.assertTrue(automatic.is_completed())
                    self.assertTrue(automatic.is_terminated())

    def test_fast_compiled_mask_and_parentless_uncertain_boundary(self):
        case = self.prepare(ROOT_DIRECT, inspect=True)
        self.assertEqual(case.native_trace, case.mixed_trace)
        self.assertTrue(any(row["fast_accepted_indices"] for row in case.mixed_trace))
        sorted_ids = [
            row[0]
            for row in json.loads(self.info.serialize_json())["sorted_decoded_vocab"]
        ]
        cb_index = sorted_ids.index(CB)
        found = False
        for compiled in (case.native, case.mixed):
            cache = json.loads(compiled.serialize_json())["adaptive_token_mask_cache"]
            rows = cache.values() if isinstance(cache, dict) else (row[1] for row in cache)
            for mask in rows:
                if cb_index in mask["uncertain_indices"]:
                    found = True
                    self.assertNotIn(cb_index, mask["accepted_indices"])
                    self.assertNotIn(cb_index, mask["rejected_indices"])
        self.assertTrue(found, "referenced root must retain cb as parent-dependent/uncertain")

    def test_rule_cache_cross_grammar_warm_hit_and_replay(self):
        sources = (
            'root ::= "A:" expr "!"\nexpr ::= "call(" expr ")" | "ok"',
            'root ::= "B:" expr "?"\nexpr ::= "call(" expr ")" | "ok"',
        )
        for threads in (1, 8):
            with self.subTest(threads=threads):
                cold_a = self.prepare(sources[0])
                cold_b = self.prepare(sources[1])
                shared = self.compiler(cold_a.mixed_info, cache=True, threads=threads)
                warm_a = cold_a.compile_mixed(shared)
                warm_b = cold_b.compile_mixed(shared)
                stats = json.loads(shared.get_byte_cache_stats())
                self.assertGreater(stats["hits"], 0, stats)
                self.assertEqual(normalized_cache(warm_a), normalized_cache(cold_a.mixed))
                self.assertEqual(normalized_cache(warm_b), normalized_cache(cold_b.mixed))
                for case, compiled, prefix, suffix in (
                    (cold_a, warm_a, [A_PREFIX, CALL_OK], BANG),
                    (cold_b, warm_b, [B_PREFIX, CALL_OK], QUESTION),
                ):
                    native = self.matcher(case.native, prefix)
                    mixed = self.matcher(compiled, prefix)
                    self.assert_same_mask(native, mixed)
                    self.assertFalse(native.is_completed() or mixed.is_completed())
                    self.assertTrue(native.accept_token(suffix))
                    self.assertTrue(mixed.accept_token(suffix))
                    self.assertTrue(native.is_completed() and mixed.is_completed())
                    mixed.rollback(1)
                    replay = self.matcher(compiled, prefix)
                    mask, _ = self.mask(mixed)
                    replay_mask, _ = self.mask(replay)
                    self.assertTrue(torch.equal(mask, replay_mask))

    def test_referenced_root_bidirectional_cache_warm_reuse(self):
        cases = (self.prepare(ROOT_DIRECT), self.prepare(WRAPPED_ROOT))
        for threads in (1, 8):
            for first_index, second_index in ((0, 1), (1, 0)):
                first, second = cases[first_index], cases[second_index]
                with self.subTest(threads=threads, direction=f"{first_index}->{second_index}"):
                    shared = self.compiler(first.mixed_info, cache=True, threads=threads)
                    warm_first = first.compile_mixed(shared)
                    warm_second = second.compile_mixed(shared)
                    stats = json.loads(shared.get_byte_cache_stats())
                    self.assertGreater(stats["hits"], 0, stats)
                    self.assertEqual(normalized_cache(warm_first), normalized_cache(first.mixed))
                    self.assertEqual(normalized_cache(warm_second), normalized_cache(second.mixed))

                    # A: after "a", "cb" finishes the whole root and "cb!" is
                    # invalid. B: the same nested bytes still need the wrapper !.
                    for token_id, expected, completed in (
                        (CB, True, second_index == 0),
                        (CB_BANG, second_index == 1, True),
                    ):
                        native = self.matcher(second.native, [A])
                        warm = self.matcher(warm_second, [A])
                        mask = self.assert_same_mask(native, warm)
                        self.assertEqual(self.allows(mask, token_id), expected)
                        self.assertEqual(native.accept_token(token_id), expected)
                        self.assertEqual(warm.accept_token(token_id), expected)
                        if expected:
                            self.assertEqual(native.is_completed(), completed)
                            self.assertEqual(warm.is_completed(), completed)
                    retry = self.matcher(warm_second, [A])
                    if second_index == 0:
                        self.assertFalse(retry.accept_token(CB_BANG))
                        self.assertTrue(retry.accept_token(CB))
                        self.assertTrue(retry.is_completed())
                    else:
                        self.assertTrue(retry.accept_token(CB_BANG))
                        self.assertTrue(retry.is_completed())

    def test_contract_negative_mutations_and_legacy_regular_transport(self):
        case = self.prepare(ROOT_DIRECT)
        regular = self.prepare('root ::= "A:" [a-z]+')
        self.assertNotIn("rule_calls", regular.original_plan)
        self.assertNotIn("stack_observers", regular.original_plan)
        _validate_plan_fields(regular.mixed_plan, regular.mixed_grammar_json)

        mutations = []
        missing = copy.deepcopy(case.mixed_plan)
        missing.pop("rule_calls")
        missing.pop("stack_observers")
        mutations.append(("missing", missing))
        partial = copy.deepcopy(case.mixed_plan)
        partial.pop("stack_observers")
        mutations.append(("partial", partial))
        dropped = copy.deepcopy(case.mixed_plan)
        dropped["rule_calls"].pop()
        mutations.append(("dropped", dropped))
        continuation = copy.deepcopy(case.mixed_plan)
        continuation["rule_calls"][-1]["return_state_id"] += 1
        mutations.append(("continuation", continuation))
        return_link = copy.deepcopy(case.mixed_plan)
        observer = return_link["stack_observers"][0]
        observer["parent_links"].append(
            {
                "callee_rule_id": observer["rule_id"],
                "parent_state": observer["scanable_states"][0],
            }
        )
        mutations.append(("return-link", return_link))
        completed = copy.deepcopy(case.mixed_plan)
        completed_observer = completed["stack_observers"][0]
        completed_observer["initial_completed"] = not completed_observer["initial_completed"]
        for name, plan in mutations:
            with self.subTest(mutation=name):
                with self.assertRaises(ValueError):
                    _validate_plan_fields(plan, case.mixed_grammar_json)
                with self.assertRaises((RuntimeError, ValueError)):
                    case.compile_mixed(self.compiler(case.mixed_info), plan=plan)
        # Completion is a native Earley observation rather than something the
        # Python structural checker invents; mixed-native reconstruction rejects it.
        with self.assertRaises((RuntimeError, ValueError)):
            case.compile_mixed(self.compiler(case.mixed_info), plan=completed)

    def test_recursive_repeat_ref_remains_rejected_manual_optimized_ir(self):
        case = self.prepare(DIRECT)
        grammar = copy.deepcopy(case.mixed_grammar_json)
        recursive = next(call for call in case.original_plan["rule_calls"] if call["recursive"])
        fsms = [grammar["complete_fsm"]]
        fsms.extend(entry[0][0] for entry in grammar["per_rule_fsms"])
        source = recursive["source_state_id"]
        for fsm in fsms:
            pointers = fsm["edges"]["indptr_"]
            edge = next(
                edge
                for edge in fsm["edges"]["data_"][pointers[source] : pointers[source + 1]]
                if edge[0] == -2
                and edge[1] == recursive["callee_rule_id"]
                and edge[2] == recursive["edge_target_state_id"]
            )
            edge[0] = -4
            edge[1] = len(fsm["edge_aux_data"])
            fsm["edge_aux_data"].extend([recursive["callee_rule_id"], 1, 1])
        calls = expected_rule_calls(grammar)
        repeated = next(call for call in calls if call["edge_kind"] == -4)
        self.assertTrue(repeated["recursive"])
        self.assertEqual(repeated["return_state_id"], repeated["source_state_id"])
        with self.assertRaisesRegex(ValueError, "recursive RepeatRef"):
            validate_optimized_grammar(grammar)
        with self.assertRaisesRegex((RuntimeError, ValueError), "recursive RepeatRef"):
            case.compile_mixed(
                self.compiler(case.mixed_info),
                grammar=xgr.Grammar.deserialize_json(json.dumps(grammar)),
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
