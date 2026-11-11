"""Actual compiler fault injection for T03; controls use the real backend.

Detection may happen at plan import, an exact compilation-branch comparison,
or the compiled cache. We do not require every defect to change the final
mask: C_ASCII and empty-interval examples intentionally expose earlier events.
M09 includes a concrete successful byte Advance with an empty active set at
completion; it does not claim the stronger non-completed/empty-state case.
"""

from __future__ import annotations

import copy
import json
import unittest

from task03_fixtures import compiler_fixture
from test_task03_grammar import (
    backend,
    compile_pair,
    full_mask,
    graph_conjugacy,
    make_toy_tokenizer,
    native_compiler,
    normalized_cache,
)


def assert_candidate_binding(candidate, pair):
    """Check the actual artifact's allowed binding, not just its output mask.

    This detects returning the native artifact or rebinding its payload. It
    cannot establish provenance of bit-identical copied classification caches;
    that stronger property needs a build/input-domain execution audit.
    """
    actual_info = json.loads(candidate.tokenizer_info.serialize_json())
    if actual_info != pair.mixed_ti:
        raise AssertionError("candidate TokenizerInfo binding is not the mixed domain")
    grammar = json.loads(candidate.grammar.serialize_json())
    for key in (
        "root_rule_id",
        "complete_fsm",
        "per_rule_fsms",
        "allow_empty_rule_ids",
    ):
        if grammar[key] != pair.mixed_grammar[key]:
            raise AssertionError(f"candidate numeric Grammar binding differs: {key}")


def control(name, **kwargs):
    fixture = compiler_fixture(name, **kwargs)
    pair = compile_pair(
        backend().Grammar.from_ebnf(fixture.ebnf),
        make_toy_tokenizer(fixture),
        fixture.permutation,
    )
    return fixture, pair


def inspect_mutated_plan(pair, plan):
    info = backend().TokenizerInfo.deserialize_json(json.dumps(pair.mixed_ti))
    compiler = native_compiler(info)
    grammar = backend().Grammar.deserialize_json(json.dumps(pair.mixed_grammar))
    return json.loads(compiler.inspect_compilation(grammar, json.dumps(plan)))


class T03FaultInjectionTests(unittest.TestCase):
    def test_M12_actual_native_artifact_substitution_is_detected(self):
        _, pair = control("C_MAIN")
        assert_candidate_binding(pair.mixed, pair)
        self.assertEqual(normalized_cache(pair.native), normalized_cache(pair.mixed))
        # This is the real A object, not a mocked return/error. Its initial ID
        # mask still agrees with the expected native reference, illustrating why
        # mask-only comparison cannot certify the mixed-domain artifact.
        xgr = backend()
        full_mask(
            pair, (xgr.GrammarMatcher(pair.native), xgr.GrammarMatcher(pair.native))
        )
        with self.assertRaisesRegex(AssertionError, "TokenizerInfo binding"):
            assert_candidate_binding(pair.native, pair)

        rebound = xgr.CompiledGrammar.deserialize_json(
            pair.native.serialize_json(),
            xgr.TokenizerInfo.deserialize_json(json.dumps(pair.mixed_ti)),
        )
        with self.assertRaisesRegex(AssertionError, "numeric Grammar binding"):
            assert_candidate_binding(rebound, pair)

    def test_M12_identical_cache_copy_is_a_provenance_limit(self):
        _, pair = control("C_MAIN")
        payload = json.loads(pair.mixed.serialize_json())
        original_payload = copy.deepcopy(payload)
        payload["adaptive_token_mask_cache"] = json.loads(pair.native.serialize_json())[
            "adaptive_token_mask_cache"
        ]
        copied = backend().CompiledGrammar.deserialize_json(
            json.dumps(payload),
            backend().TokenizerInfo.deserialize_json(json.dumps(pair.mixed_ti)),
        )
        assert_candidate_binding(copied, pair)
        self.assertEqual(normalized_cache(copied), normalized_cache(pair.mixed))
        # Unordered map entry order may differ; values are deliberately equal
        # under the R3 contract. No byte-level detector may claim to infer where
        # those identical cache entries were computed.
        self.assertEqual(original_payload["grammar"], payload["grammar"])

    def test_M03_outgoing_group_reordering_is_detected(self):
        _, pair = control("C_MAIN")
        changed = copy.deepcopy(pair.mixed_grammar)
        mutated = False
        for entry in changed["per_rule_fsms"]:
            fsm = entry[0][0]
            pointers = fsm["edges"]["indptr_"]
            for state in range(len(pointers) - 1):
                begin, end = pointers[state : state + 2]
                rows = fsm["edges"]["data_"][begin:end]
                if len(rows) >= 2 and len({tuple(row) for row in rows}) >= 2:
                    fsm["edges"]["data_"][begin:end] = list(reversed(rows))
                    mutated = True
                    break
            if mutated:
                break
        self.assertTrue(mutated, "a real optimized multi-edge state is required")
        with self.assertRaisesRegex(AssertionError, "FSM.*(changed|mismatch)"):
            graph_conjugacy(pair.original_grammar, changed, pair.permutation)

    def test_M05_removing_empty_interval_changes_actual_trace(self):
        _, pair = control("C_PLAN")
        plan = copy.deepcopy(pair.mixed_plan)
        row = next(
            row
            for row in plan["intervals"]
            if row["ranges"] == [[0, 2], [3, 3], [4, 4]]
        )
        row["ranges"].pop()
        observed = inspect_mutated_plan(pair, plan)
        self.assertNotEqual(pair.native_trace, observed["trace"])
        self.assertTrue(
            any(row["ranges"] == [[0, 2], [3, 3]] for row in observed["trace"])
        )

    def test_M05_wrong_possible_count_fails_import(self):
        _, pair = control("C_THRESHOLD", threshold_n=1000, profile_id="P4")
        plan = copy.deepcopy(pair.mixed_plan)
        plan["intervals"][0]["possible_token_num"] += 1
        with self.assertRaisesRegex(
            (ValueError, RuntimeError), "possible token count mismatch"
        ):
            inspect_mutated_plan(pair, plan)

    def test_M06_raw_ascii_predicate_changes_actual_fast_path(self):
        _, pair = control("C_ASCII")
        plan = copy.deepcopy(pair.mixed_plan)
        plan["ascii_bytes"] = list(range(128))
        observed = inspect_mutated_plan(pair, plan)
        original = [row["fast_accepted_indices"] for row in pair.native_trace]
        mutated = [row["fast_accepted_indices"] for row in observed["trace"]]
        self.assertNotEqual(original, mutated)

    def test_M07_bypassing_byte_compile_entry_breaks_cache(self):
        _, pair = control("C_MAIN")
        info = backend().TokenizerInfo.deserialize_json(json.dumps(pair.mixed_ti))
        # This is the actual ordinary native compiler entry. Passing the
        # already mixed optimized graph here loses the profile/plan contract.
        changed = native_compiler(info).compile_grammar(
            backend().Grammar.deserialize_json(json.dumps(pair.mixed_grammar))
        )
        self.assertNotEqual(normalized_cache(pair.native), normalized_cache(changed))

    def test_M08_dropped_initial_completion_fails_observer_contract(self):
        _, pair = control("C_OBSERVER", observer_case=0, profile_id="P4")
        plan = copy.deepcopy(pair.mixed_plan)
        observer = next(row for row in plan["observers"] if row["initial_completed"])
        observer["initial_completed"] = False
        with self.assertRaisesRegex(
            (ValueError, RuntimeError), "invalid observer initial state"
        ):
            inspect_mutated_plan(pair, plan)

    def test_M10_missing_failed_query_is_detected_during_build(self):
        _, pair = control("C_OBSERVER", observer_case=3, profile_id="P4")
        plan = copy.deepcopy(pair.mixed_plan)
        byte = pair.permutation.table[ord("x")]
        removed = False
        for observer in plan["observers"]:
            for node in observer["nodes"]:
                if [byte, -1] in node["edges"]:
                    node["edges"].remove([byte, -1])
                    removed = True
        self.assertTrue(removed, "the real failed-x observer query is required")
        with self.assertRaisesRegex(
            (ValueError, RuntimeError), "outside the exported suffix domain"
        ):
            inspect_mutated_plan(pair, plan)

    def test_M09_advance_can_succeed_with_empty_active_set_at_completion(self):
        xgr = backend()
        info = xgr.TokenizerInfo(
            [b"b", b"<eos>"], vocab_type=xgr.VocabType.RAW, stop_token_ids=[1]
        )
        matcher = xgr.GrammarMatcher(
            native_compiler(info).compile_grammar(xgr.Grammar.from_ebnf('root ::= "b"'))
        )
        # AcceptString executes EarleyParser::Advance once for this single
        # byte (no atomic-token route). The actual native debug state proves
        # that success is not equivalent to a nonempty scannable-state set.
        self.assertIn("ParserState(", matcher._debug_print_internal_state())
        self.assertTrue(matcher.accept_string(b"b"))
        self.assertTrue(matcher.is_completed())
        self.assertTrue(
            matcher._debug_print_internal_state().endswith("Last step: [\n]")
        )

        fixture, pair = control("C_OBSERVER", observer_case=1, profile_id="P4")
        plan = copy.deepcopy(pair.mixed_plan)
        self.assertEqual(len(plan["observers"]), 1)
        observer = plan["observers"][0]
        self.assertEqual(len(observer["nodes"]), 2)
        self.assertEqual(observer["nodes"][1], {"completed": True, "edges": []})
        # A faulty exporter that treats the empty completed state as failed
        # Advance would emit -1 and omit that child. This remains a well-formed
        # plan, so the first detector is the real compilation probe comparison.
        mapped_b = pair.permutation.table[ord("b")]
        edge = next(
            edge for edge in observer["nodes"][0]["edges"] if edge[0] == mapped_b
        )
        self.assertEqual(edge[1], 1)
        edge[1] = -1
        observer["nodes"].pop()
        observed = inspect_mutated_plan(pair, plan)
        target_index = pair.original_plan["sorted_token_ids"].index(
            fixture.expected["target_id"]
        )
        native_probes = [
            probe for row in pair.native_trace for probe in row["lookahead_probes"]
        ]
        changed_probes = [
            probe for row in observed["trace"] for probe in row["lookahead_probes"]
        ]
        self.assertIn([target_index, 1, 1], native_probes)
        # An earlier rejected prefix may make the compiler skip target_index
        # through the trie. Compare the first shared probe that really ran;
        # do not invent a probe for a token the mutated build never visited.
        self.assertTrue(
            any(
                [index, 1, 1] in native_probes
                for index, accepted, completed in changed_probes
                if (accepted, completed) == (0, 0)
            )
        )

    def test_observer_resource_limit_rejects_without_corrupting_next_build(self):
        fixture = compiler_fixture("C_OBSERVER", observer_case=3, profile_id="P4")
        source = backend().Grammar.from_ebnf(fixture.ebnf)
        compiler = native_compiler(make_toy_tokenizer(fixture))
        with self.assertRaisesRegex((ValueError, RuntimeError), "node limit exceeded"):
            compiler.prepare_byte_grammar(source, max_observer_nodes=1)
        # Recovery is a new, unrestricted prepare on the same real compiler.
        prepared = json.loads(compiler.prepare_byte_grammar(source))
        self.assertTrue(json.loads(prepared["plan_json"])["observers"])


if __name__ == "__main__":
    unittest.main()
