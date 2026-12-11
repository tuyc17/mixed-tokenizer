"""Actual native/mixed compiler equivalence under a runtime thread resource budget.

The canonical artifact remains max_threads=1/cache_enabled=False.  Each runtime
rebuild is independent: tests compare complete classification caches and masks,
not only accepted example strings, and never replace native work with a mock.
"""

from __future__ import annotations

import hashlib
import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import test_task03_validation_equivalence as validation_equivalence
from task03_fixtures import compiler_fixture, semantic_oracle, test_permutation
from test_task03_grammar import (
    backend,
    compile_pair,
    generated_sources,
    make_toy_tokenizer,
    normalized_cache,
    source_grammar,
)
from unittest_reporting import report_completion_status, runner_result_entries

from mixed_tokenizer.codec import canonical_json, load_json
from mixed_tokenizer.grammar_ir import COMPILE_OPTIONS
from mixed_tokenizer.grammar_runtime import MixedGrammarCompiler
from mixed_tokenizer.runtime import MixedTokenizer

ROOT = Path(__file__).resolve().parents[1]
THREADS = (1, 2, 4, 8)


class ThreadingEquivalenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tokenizers import Tokenizer

        cls.xgr = backend()
        cls.manifest = load_json(
            Path(
                os.environ.get(
                    "MIXED_GRAMMAR_TEST_INPUTS", ROOT / "artifacts/t03/e2e-inputs"
                )
            )
            / "e2e-manifest.json"
        )
        source = Path(os.environ["MIXED_TOKENIZER_SOURCE_DIR"])
        cls.tokenizer = Tokenizer.from_file(str(source / "tokenizer.json"))
        cls.native_ti = cls.xgr.TokenizerInfo.deserialize_json(
            (ROOT / "artifacts/t03/reference_tokenizer_info.json").read_text()
        )
        cls.mixed = {
            profile: MixedTokenizer.from_file(
                Path(cls.manifest["profiles"][profile]["deployment"])
                / "tokenizer/mixed_tokenizer.json"
            )
            for profile in ("P4", "P6")
        }
        cls.report = {
            "status": "RUNNING",
            "thread_counts": list(THREADS),
            "cache_enabled": False,
            "native_compiler_mocked": False,
            "matcher_mocked": False,
            "canonical_artifact_compile_options": COMPILE_OPTIONS,
            "hook_cases": [],
            "generated_cases": [],
            "full_vocabulary_pairs": [],
            "runtime_guards": [],
            "native_defects": [],
            "repeated_diagnostics": [],
            "completed_tests": [],
            "unittest_failures": [],
            "unittest_errors": [],
        }

    @classmethod
    def tearDownClass(cls):
        complete = (
            len(cls.report["completed_tests"]) == 5
            and not cls.report["unittest_failures"]
            and not cls.report["unittest_errors"]
            and len(cls.report["hook_cases"]) == 22
            and len(cls.report["generated_cases"]) == 128
            and len(cls.report["full_vocabulary_pairs"]) == 32
            and len(cls.report["native_defects"]) == 12
            and len(cls.report["runtime_guards"]) == 8
            and len(cls.report["repeated_diagnostics"]) == 40
        )
        cls.report["status"] = report_completion_status(
            cls.report, complete, failed="INCOMPLETE"
        )
        cls.report["full_mask_comparisons"] = sum(
            row["full_mask_comparisons"] for row in cls.report["full_vocabulary_pairs"]
        )
        cls.report["accept_result_comparisons"] = sum(
            row["accept_result_comparisons"]
            for row in cls.report["full_vocabulary_pairs"]
        )
        path = Path(
            os.environ.get(
                "MIXED_GRAMMAR_THREADS_REPORT",
                ROOT / "artifacts/t03/multithreading/unit-report.json",
            )
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cls.report, ensure_ascii=False, indent=2) + "\n")

    def tearDown(self):
        # Pytest/JUnit owns failures when no unittest.TestResult is available.
        entries = runner_result_entries(self)
        if entries is None:
            self.report["runner_failure_accounting"] = "pytest-junit"
            return
        self.report["runner_failure_accounting"] = "unittest-result"
        for name, values in entries.items():
            self.report["unittest_" + name] = values

    def compare_small_matchers(self, left, right, width, stop_ids):
        """Visit an initial state and every allowed first token (including EOS).

        The full-vocabulary witnesses below provide multi-token traversal.  Here
        every toy-vocabulary bit is checked, including impossible/padding IDs.
        """
        import torch

        matchers = [
            self.xgr.GrammarMatcher(value, max_rollback_tokens=4)
            for value in (left, right)
        ]
        masks = [self.xgr.allocate_token_bitmask(1, width) for _ in matchers]
        comparisons = 0

        def compare():
            nonlocal comparisons
            flags = [
                matcher.fill_next_token_bitmask(mask)
                for matcher, mask in zip(matchers, masks, strict=True)
            ]
            self.assertEqual(flags[0], flags[1])
            self.assertTrue(torch.equal(*masks))
            self.assertEqual(matchers[0].is_completed(), matchers[1].is_completed())
            self.assertEqual(matchers[0].is_terminated(), matchers[1].is_terminated())
            comparisons += 1
            return masks[0].clone()

        initial = compare()
        allowed = [
            i for i in range(width) if int(initial[0, i // 32]) & (1 << (i % 32))
        ]
        for token_id in allowed:
            self.assertEqual(
                [matcher.accept_token(token_id) for matcher in matchers], [True, True]
            )
            if token_id not in stop_ids:
                compare()
            else:
                self.assertTrue(all(matcher.is_terminated() for matcher in matchers))
            for matcher in matchers:
                matcher.rollback(1)
            self.assertTrue(torch.equal(compare(), initial))
        for matcher in matchers:
            matcher.reset()
        self.assertTrue(torch.equal(compare(), initial))
        return comparisons

    def compare_builds(self, grammar, tokenizer_info, permutation):
        reference = compile_pair(grammar, tokenizer_info, permutation)
        mixed_grammar = self.xgr.Grammar.deserialize_json(
            json.dumps(reference.mixed_grammar)
        )
        mixed_ti = self.xgr.TokenizerInfo.deserialize_json(
            json.dumps(reference.mixed_ti)
        )
        plan = json.dumps(reference.mixed_plan)
        expected = normalized_cache(reference.native)
        rows = []
        for threads in THREADS:
            caches = []
            for domain, ti, source, options in (
                ("native", tokenizer_info, grammar, None),
                ("mixed", mixed_ti, mixed_grammar, plan),
            ):
                compiler = self.xgr.GrammarCompiler(
                    ti, max_threads=threads, cache_enabled=False
                )
                compiled = (
                    compiler.compile_grammar(source)
                    if options is None
                    else compiler.compile_optimized_byte_grammar(source, options)
                )
                actual = normalized_cache(compiled)
                self.assertEqual(expected, actual, (threads, domain))
                inspected = json.loads(compiler.inspect_compilation(source, options))
                self.assertEqual(
                    reference.native_trace, inspected["trace"], (threads, domain)
                )
                diagnostic = self.xgr.CompiledGrammar.deserialize_json(
                    inspected["compiled_grammar_json"], ti
                )
                self.assertEqual(actual, normalized_cache(diagnostic))
                caches.append(compiled)
            mask_count = self.compare_small_matchers(
                caches[0],
                caches[1],
                reference.vocab_size,
                reference.original_ti["stop_token_ids"],
            )
            rows.append(
                {
                    "threads": threads,
                    "cache_entries": len(expected),
                    "trace_entries": len(reference.native_trace),
                    "full_mask_comparisons": mask_count,
                }
            )
        return rows

    def test_four_compilation_hooks_and_thresholds(self):
        recipes = [("C_MAIN", {}), ("C_PLAN", {}), ("C_ASCII", {})]
        recipes += [
            ("C_THRESHOLD", {"threshold_n": value}) for value in (998, 999, 1000)
        ]
        recipes += [("C_OBSERVER", {"observer_case": value}) for value in range(5)]
        for profile in ("P4", "P6"):
            for name, options in recipes:
                with self.subTest(profile=profile, fixture=name, **options):
                    fixture = compiler_fixture(name, profile_id=profile, **options)
                    rows = self.compare_builds(
                        self.xgr.Grammar.from_ebnf(fixture.ebnf),
                        make_toy_tokenizer(fixture),
                        test_permutation(profile),
                    )
                    self.report["hook_cases"].append(
                        {
                            "profile": profile,
                            "fixture": name,
                            "options": options,
                            "builds": rows,
                        }
                    )
        # The diagnostic vector is shared by worker tasks.  Repeat the same
        # graph to exercise its mutex-protected publication and stable ordering,
        # separately from the many distinct graphs in the main matrix.
        fixture = compiler_fixture("C_MAIN", profile_id="P4")
        grammar = self.xgr.Grammar.from_ebnf(fixture.ebnf)
        ti = make_toy_tokenizer(fixture)
        pair = compile_pair(grammar, ti, test_permutation("P4"))
        mixed_ti = self.xgr.TokenizerInfo.deserialize_json(json.dumps(pair.mixed_ti))
        for domain, current_ti, current_grammar, plan in (
            ("native", ti, grammar, None),
            (
                "mixed",
                mixed_ti,
                self.xgr.Grammar.deserialize_json(json.dumps(pair.mixed_grammar)),
                json.dumps(pair.mixed_plan),
            ),
        ):
            compiler = self.xgr.GrammarCompiler(
                current_ti, max_threads=8, cache_enabled=False
            )
            for repetition in range(20):
                inspected = json.loads(
                    compiler.inspect_compilation(current_grammar, plan)
                )
                self.assertEqual(inspected["trace"], pair.native_trace)
                compiled = self.xgr.CompiledGrammar.deserialize_json(
                    inspected["compiled_grammar_json"], current_ti
                )
                self.assertEqual(
                    normalized_cache(compiled), normalized_cache(pair.native)
                )
                self.report["repeated_diagnostics"].append(
                    {
                        "domain": domain,
                        "threads": 8,
                        "repetition": repetition,
                        "trace_and_cache_equal": True,
                    }
                )
        self.report["completed_tests"].append("four_hooks_thresholds_observers")

    def test_generated_general_fsm_languages(self):
        # A byte-complete toy vocabulary also contains multi-byte UTF-8 pieces;
        # all 64 frozen grammars include loops or bounded general expressions.
        vocab = [bytes([value]) for value in range(256)] + [
            b"ab",
            b"ac",
            "é".encode(),
            "中".encode(),
            "😀".encode(),
            b"<eos>",
        ]
        ti = self.xgr.TokenizerInfo(
            vocab,
            vocab_type=self.xgr.VocabType.RAW,
            vocab_size=len(vocab) + 2,
            stop_token_ids=[len(vocab) - 1],
        )
        for index, generated in enumerate(generated_sources()):
            for profile in ("P4", "P6"):
                with self.subTest(index=index, profile=profile):
                    rows = self.compare_builds(
                        self.xgr.Grammar.from_ebnf(generated["source"]),
                        ti,
                        test_permutation(profile),
                    )
                    self.report["generated_cases"].append(
                        {
                            "index": index,
                            "family": generated["family"],
                            "profile": profile,
                            "builds": rows,
                        }
                    )
        self.report["completed_tests"].append("64_generated_general_fsm_both_profiles")

    def test_known_native_defects_remain_diagnostic_at_every_thread_count(self):
        import torch

        from mixed_tokenizer.grammar_build import validate_source_schema
        from mixed_tokenizer.grammar_gate import semantic_gate

        for fixture, profile in (("F13", "P4"), ("F14", "P9"), ("F15", "P4")):
            grammar = source_grammar(fixture)
            pair = compile_pair(grammar, self.native_ti, test_permutation(profile))
            mixed_grammar = self.xgr.Grammar.deserialize_json(
                json.dumps(pair.mixed_grammar)
            )
            mixed_ti = self.xgr.TokenizerInfo.deserialize_json(
                json.dumps(pair.mixed_ti)
            )
            plan = json.dumps(pair.mixed_plan)
            if fixture in ("F13", "F14"):
                with self.assertRaisesRegex(ValueError, fixture) as rejected:
                    semantic_gate(pair.original_grammar)
            else:
                with self.assertRaises(ValueError) as rejected:
                    validate_source_schema(
                        "json_schema",
                        {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 3,
                            "pattern": "^[a-c]+$",
                        },
                    )
            for threads in THREADS:
                native = self.xgr.GrammarCompiler(
                    self.native_ti, max_threads=threads, cache_enabled=False
                )
                mixed = self.xgr.GrammarCompiler(
                    mixed_ti, max_threads=threads, cache_enabled=False
                )
                contexts = [
                    native.compile_grammar(grammar),
                    mixed.compile_optimized_byte_grammar(mixed_grammar, plan),
                ]
                for context in contexts:
                    self.assertEqual(
                        normalized_cache(pair.native), normalized_cache(context)
                    )
                for compiler, source, options in (
                    (native, grammar, None),
                    (mixed, mixed_grammar, plan),
                ):
                    self.assertEqual(
                        json.loads(compiler.inspect_compilation(source, options))[
                            "trace"
                        ],
                        pair.native_trace,
                    )
                matchers = [self.xgr.GrammarMatcher(context) for context in contexts]
                masks = [self.xgr.allocate_token_bitmask(1, 248320) for _ in contexts]
                raw = {"F13": b"ba", "F14": b"\r\r\n", "F15": b'"aaaa"'}[fixture]
                ids = {"F13": [4494], "F14": [5744]}.get(
                    fixture,
                    self.tokenizer.encode(raw.decode(), add_special_tokens=False).ids,
                )
                results = []
                for token_id in ids:
                    flags = [
                        matcher.fill_next_token_bitmask(mask)
                        for matcher, mask in zip(matchers, masks, strict=True)
                    ]
                    self.assertEqual(flags[0], flags[1])
                    self.assertTrue(torch.equal(*masks))
                    allowed = bool(
                        int(masks[0][0, token_id // 32]) & (1 << (token_id % 32))
                    )
                    accepted = [matcher.accept_token(token_id) for matcher in matchers]
                    self.assertEqual(accepted[0], accepted[1])
                    expected = {
                        "F13": (True, False),
                        "F14": (False, True),
                        "F15": (True, True),
                    }[fixture]
                    self.assertEqual((allowed, accepted[0]), expected)
                    results.append(
                        {
                            "token_id": token_id,
                            "mask_allows": allowed,
                            "accepted": accepted[0],
                        }
                    )
                observation = semantic_oracle(fixture, raw)
                if fixture == "F13":
                    self.assertFalse(observation.prefix_possible)
                elif fixture == "F14":
                    self.assertTrue(observation.complete_member)
                else:
                    self.assertFalse(observation.complete_member)
                    self.assertTrue(all(matcher.is_completed() for matcher in matchers))
                self.report["native_defects"].append(
                    {
                        "fixture": fixture,
                        "profile": profile,
                        "threads": threads,
                        "token_checks": results,
                        "normal_service_admission": "REJECT",
                        "admission_reason": str(rejected.exception),
                        "compatibility": "PASS",
                        "semantic_result": "KNOWN_NATIVE_DEFECT_REPRODUCED_NOT_A_SEMANTIC_PASS",
                    }
                )
        self.report["completed_tests"].append(
            "F13_F14_F15_native_defects_and_admission_all_threads"
        )

    def adapter(self, profile):
        return SimpleNamespace(
            mixed=self.mixed[profile],
            deployment_directory=Path(self.manifest["profiles"][profile]["deployment"])
            / "tokenizer",
        )

    def test_full_target_vocabulary_cache_and_matcher_lifecycle(self):
        helper = validation_equivalence.ValidationEquivalenceTests("runTest")
        helper.xgr = self.xgr
        for profile in ("P4", "P6"):
            config = self.manifest["profiles"][profile]
            for threads in THREADS:
                with patch.dict(
                    os.environ,
                    {
                        "MIXED_GRAMMAR_DIRECTORY": config["grammar_directory"],
                        "MIXED_GRAMMAR_DEBUG_VALIDATION": "0",
                        "MIXED_GRAMMAR_MAX_THREADS": str(threads),
                    },
                ):
                    compiler = MixedGrammarCompiler(self.adapter(profile), 248320)
                    self.assertEqual(compiler.max_threads, threads)
                    for fixture, witness in validation_equivalence.WITNESSES.items():
                        case = next(
                            case
                            for case in self.manifest["cases"]
                            if case["fixture"] == fixture
                        )
                        compiled = compiler.compile_handle(case["handles"][profile])
                        native = self.xgr.GrammarCompiler(
                            self.native_ti, max_threads=threads, cache_enabled=False
                        ).compile_grammar(source_grammar(fixture))
                        cache = normalized_cache(native)
                        self.assertEqual(cache, normalized_cache(compiled))
                        ids = self.tokenizer.encode(
                            witness, add_special_tokens=False
                        ).ids
                        row = helper.compare_matchers(native, compiled, ids, 248320)
                        row.update(
                            profile=profile,
                            threads=threads,
                            fixture=fixture,
                            token_ids=ids,
                            normalized_cache_entries=len(cache),
                            normalized_cache_sha256=hashlib.sha256(
                                canonical_json(cache)
                            ).hexdigest(),
                        )
                        self.report["full_vocabulary_pairs"].append(row)
        for fixture in validation_equivalence.WITNESSES:
            self.assertEqual(
                len(
                    {
                        row["normalized_cache_sha256"]
                        for row in self.report["full_vocabulary_pairs"]
                        if row["fixture"] == fixture
                    }
                ),
                1,
            )
        self.report["completed_tests"].append(
            "32_complete_vocabulary_native_mixed_pairs"
        )

    def test_runtime_resource_configuration_preserves_canonical_artifacts(self):
        config = self.manifest["profiles"]["P4"]
        handle = next(
            case for case in self.manifest["cases"] if case["fixture"] == "F05"
        )["handles"]["P4"]
        path = Path(config["grammar_directory"]) / (handle + ".json")
        original = path.read_bytes()
        self.assertEqual(COMPILE_OPTIONS, {"max_threads": 1, "cache_enabled": False})
        base = {
            "MIXED_GRAMMAR_DIRECTORY": config["grammar_directory"],
            "MIXED_GRAMMAR_DEBUG_VALIDATION": "0",
        }
        with patch.dict(os.environ, base):
            with patch.dict(os.environ):
                os.environ.pop("MIXED_GRAMMAR_MAX_THREADS", None)
                self.assertEqual(
                    MixedGrammarCompiler(self.adapter("P4"), 248320).max_threads, 8
                )
            for threads in range(1, 9):
                with patch.dict(
                    os.environ, {"MIXED_GRAMMAR_MAX_THREADS": str(threads)}
                ):
                    adapter = self.adapter("P4")
                    compiler = MixedGrammarCompiler(adapter, 248320)
                    compiled = compiler.compile_handle(handle)
                    self.assertIs(compiler.compile_handle(handle), compiled)
                    self.assertEqual(compiler.max_threads, threads)
                    with self.assertRaises(AttributeError):
                        compiler.max_threads = 1
                    with (
                        patch.dict(
                            os.environ,
                            {"MIXED_GRAMMAR_MAX_THREADS": str(threads % 8 + 1)},
                        ),
                        self.assertRaises(ValueError),
                    ):
                        compiler.compile_handle(handle)
                    self.assertIs(compiler.compile_handle(handle), compiled)
                self.report["runtime_guards"].append(
                    {
                        "threads": threads,
                        "old_handle_loaded": True,
                        "frozen_change_rejected": True,
                    }
                )
            for invalid in ("0", "9", "-1", "", "01", "1.0", " 2", "2 ", "auto"):
                with (
                    patch.dict(os.environ, {"MIXED_GRAMMAR_MAX_THREADS": invalid}),
                    self.assertRaises(ValueError),
                ):
                    MixedGrammarCompiler(self.adapter("P4"), 248320)
        self.assertEqual(path.read_bytes(), original)
        self.report["completed_tests"].append(
            "default8_all_1to8_old_artifact_invalid_and_freeze_guards"
        )


if __name__ == "__main__":
    unittest.main()
