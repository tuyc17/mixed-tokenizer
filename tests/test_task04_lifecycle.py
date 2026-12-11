"""T04-D real compiler/Matcher and native output lifecycle isolation tests.

These tests never run an asynchronous CPU platform or a model. They exercise
real compiled contexts, complete target-vocabulary masks and OutputProcessor;
the separate HTTP runner supplies actual model/service lifecycle evidence.
Threshold substitutions only test admission branches, not maximum capacity.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from unittest_reporting import report_completion_status, runner_result_entries

import mixed_tokenizer.grammar_runtime as runtime
from mixed_tokenizer import codec, grammar_ir
from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.codec import canonical_json, digest_json, load_json
from mixed_tokenizer.grammar_build import (
    XGrammarCapabilityError,
    source_grammar,
    validate_source_schema,
)
from mixed_tokenizer.grammar_gate import semantic_gate
from mixed_tokenizer.grammar_ir import (
    translate_compilation_plan,
    translate_optimized_grammar,
)
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer

ROOT = Path(__file__).resolve().parents[1]


class LifecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import xgrammar as xgr
        from tokenizers import Tokenizer

        cls.xgr = xgr
        cls.manifest = load_json(ROOT / "artifacts/t03/e2e-inputs/e2e-manifest.json")
        cls.config = cls.manifest["profiles"]["P4"]
        cls.tokenizer_dir = Path(cls.config["deployment"]) / "tokenizer"
        cls.adapter = MixedVllmTokenizer(cls.tokenizer_dir)
        cls.native_tokenizer = Tokenizer.from_file(
            str(Path(cls.manifest["source_dir"]) / "tokenizer.json")
        )
        cls.ti = xgr.TokenizerInfo.deserialize_json(
            (ROOT / "artifacts/t03/reference_tokenizer_info.json").read_text()
        )
        cls.permutation = load_trusted_mapping(
            Path(cls.config["trusted_map"]),
            profile_id=cls.adapter.mixed.profile_id,
            artifact_digest=cls.adapter.mixed.artifact_digest,
            permutation_commitment=cls.adapter.mixed.permutation_commitment,
        )
        cls.original = {}
        for case in cls.manifest["cases"]:
            cls.original[case["fixture"]] = load_json(
                Path(cls.config["grammar_directory"])
                / (case["handles"]["P4"] + ".json")
            )
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.directory = Path(cls.temporary.name)
        cls.documents, cls.references, cls.sources = [], [], []
        native_compiler = xgr.GrammarCompiler(
            cls.ti, max_threads=1, cache_enabled=False
        )
        # Prepare twelve genuinely different native schema grammars. Renaming
        # files or hashes would not prove eviction across different languages.
        for index in range(12):
            source = f'root ::= "D{index:02d}:" [a-z]+ "!"'
            grammar = source_grammar("ebnf", source)
            package = json.loads(native_compiler.prepare_byte_grammar(grammar))
            original = json.loads(package["grammar_json"])
            semantic_gate(original)
            document = copy.deepcopy(cls.original["F05"])
            document["payload"]["grammar_json"] = translate_optimized_grammar(
                original, cls.permutation
            )
            document["payload"]["plan_json"] = translate_compilation_plan(
                json.loads(package["plan_json"]), cls.permutation
            )
            document["sha256"] = digest_json(document["payload"])
            cls.documents.append(document)
            cls.sources.append(source)
            cls.references.append(native_compiler.compile_grammar(grammar))
        cls.report = {
            "status": "RUNNING",
            "compiler_mocked": False,
            "matcher_mocked": False,
            "model_executed": False,
            "async_cpu_platform_enabled": False,
            "cache_matrix": [],
            "concurrent_first_compile": [],
            "output_lifecycle": [],
            "resource_checks": [],
            "failures": [],
            "full_mask_comparisons": 0,
        }

    @classmethod
    def tearDownClass(cls):
        cls.report["status"] = report_completion_status(
            cls.report, not cls.report["failures"], failed="FAIL"
        )
        cls.report["source_sha256"] = hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest()
        output = Path(
            os.environ.get(
                "MIXED_LIFECYCLE_REPORT", ROOT / "artifacts/t04d/unit-summary.json"
            )
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(cls.report, ensure_ascii=False, indent=2) + "\n")

    def tearDown(self):
        entries = runner_result_entries(self)
        if entries is None:
            self.report["runner_failure_accounting"] = "pytest-junit"
            return
        self.report["runner_failure_accounting"] = "unittest-result"
        for values in entries.values():
            self.report["failures"] = values + self.report["failures"]

    def publish(self, document):
        handle = "mgram_" + document["sha256"]
        (self.directory / (handle + ".json")).write_bytes(canonical_json(document))
        return handle

    def compiler(self, *, threads=8, cache=False):
        os.environ.update(
            MIXED_GRAMMAR_DIRECTORY=str(self.directory),
            MIXED_GRAMMAR_DEBUG_VALIDATION="0",
            MIXED_GRAMMAR_MAX_THREADS=str(threads),
            MIXED_GRAMMAR_RULE_CACHE=str(int(cache)),
            MIXED_GRAMMAR_CACHE_DIAGNOSTICS="0",
        )
        adapter = SimpleNamespace(
            mixed=self.adapter.mixed, deployment_directory=self.tokenizer_dir
        )
        return runtime.MixedGrammarCompiler(adapter, 248320)

    def setUp(self):
        environment = patch.dict(os.environ, {})
        environment.start()
        self.addCleanup(environment.stop)
        self.handles = [self.publish(doc) for doc in self.documents]

    def compare_masks(self, pair):
        import torch

        masks = [self.xgr.allocate_token_bitmask(1, 248320) for _ in pair]
        apply = [
            matcher.fill_next_token_bitmask(mask) for matcher, mask in zip(pair, masks)
        ]
        self.assertEqual(apply[0], apply[1])
        self.assertTrue(torch.equal(*masks))
        self.assertEqual(pair[0].is_completed(), pair[1].is_completed())
        self.assertEqual(pair[0].is_terminated(), pair[1].is_terminated())
        self.report["full_mask_comparisons"] += 1

    def advance(self, pair, text):
        for tid in self.native_tokenizer.encode(text, add_special_tokens=False).ids:
            self.compare_masks(pair)
            self.assertEqual([m.accept_token(tid) for m in pair], [True, True])
        self.compare_masks(pair)

    def test_D01_twelve_real_grammars_evict_without_invalidating_active_matcher(self):
        for threads in (1, 8):
            for cached in (False, True):
                compiler = self.compiler(threads=threads, cache=cached)
                first = compiler.compile_handle(self.handles[0])
                active = [
                    self.xgr.GrammarMatcher(c) for c in (self.references[0], first)
                ]
                self.advance(active, "D00:ab")
                for index, handle in enumerate(self.handles[1:], 1):
                    candidate = compiler.compile_handle(handle)
                    pair = [
                        self.xgr.GrammarMatcher(c)
                        for c in (self.references[index], candidate)
                    ]
                    self.advance(pair, f"D{index:02d}:hello!")
                    self.assertTrue(all(m.is_completed() for m in pair))
                    self.assertLessEqual(len(compiler._contexts), 8)
                    self.assertLessEqual(len(compiler._registry._snapshots), 8)
                self.assertNotIn(self.handles[0], compiler._contexts)
                # An old request owns its context independently of the LRU.
                self.advance(active, "cd!")
                self.assertTrue(all(m.is_completed() for m in active))
                rebuilt = compiler.compile_handle(self.handles[0])
                self.assertIsNot(rebuilt, first)
                self.advance(
                    [self.xgr.GrammarMatcher(c) for c in (self.references[0], rebuilt)],
                    "D00:again!",
                )
                self.report["cache_matrix"].append(
                    {
                        "threads": threads,
                        "rule_cache": cached,
                        "distinct_schemas": 12,
                        "contexts_after_reimport": len(compiler._contexts),
                        "snapshots_after_reimport": len(compiler._registry._snapshots),
                        "active_matcher_survived_eviction": True,
                        "native_stats": compiler.get_rule_cache_stats(),
                    }
                )

    def test_D02_same_handle_concurrent_first_compile_publishes_one_context(self):
        for threads, cache in ((1, False), (8, True)):
            compiler = self.compiler(threads=threads, cache=cache)
            barrier = threading.Barrier(8)
            native = compiler._compiler.compile_optimized_byte_grammar
            count = []

            def observed(*args, _calls=count, _native=native):
                _calls.append(1)
                return _native(*args)

            def call(_, _barrier=barrier, _compiler=compiler):
                _barrier.wait(timeout=20)
                return _compiler.compile_handle(self.handles[0])

            # Count entry calls while delegating every call to the real library.
            with (
                patch.object(
                    compiler._compiler,
                    "compile_optimized_byte_grammar",
                    side_effect=observed,
                ),
                ThreadPoolExecutor(8) as pool,
            ):
                compiled = list(pool.map(call, range(8)))
            self.assertEqual(len(count), 1)
            self.assertTrue(all(item is compiled[0] for item in compiled))
            matchers = [self.xgr.GrammarMatcher(item) for item in compiled]
            self.assertEqual(len({id(m) for m in matchers}), 8)
            self.advance(
                [self.xgr.GrammarMatcher(self.references[0]), matchers[0]], "D00:first!"
            )
            self.assertFalse(any(m.is_completed() for m in matchers[1:]))
            self.report["concurrent_first_compile"].append(
                {
                    "threads": threads,
                    "rule_cache": cache,
                    "callers": 8,
                    "native_builds": 1,
                    "independent_matchers": 8,
                }
            )

    def test_D03_running_compile_future_cannot_be_hard_cancelled_and_recovers(self):
        compiler = self.compiler()
        entered, release = threading.Event(), threading.Event()

        def delayed_call():
            entered.set()
            if not release.wait(20):
                raise TimeoutError("test release was not supplied")
            return compiler.compile_handle(self.handles[0])

        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(delayed_call)
            self.assertTrue(entered.wait(20))
            self.assertFalse(future.cancel())
            release.set()
            old = future.result(timeout=60)
        self.assertIs(compiler.compile_handle(self.handles[0]), old)
        self.assertIsNotNone(compiler.compile_handle(self.handles[1]))
        self.report["running_future"] = {
            "cancel_return": False,
            "late_completion_warms_cache": True,
            "old_handle_recovers": True,
            "new_handle_compiles": True,
            "boundary": "controlled Python handoff before real native compile; no C++ interruption claim",
        }

    def test_D04_native_failure_does_not_poison_old_or_new_handle(self):
        compiler = self.compiler()
        old = compiler.compile_handle(self.handles[0])
        bad = copy.deepcopy(self.documents[2])
        bad["payload"]["plan_json"]["intervals"].pop()
        bad["sha256"] = digest_json(bad["payload"])
        handle = self.publish(bad)
        with self.assertRaises(RuntimeError):
            compiler.compile_handle(handle)
        self.assertNotIn(handle, compiler._contexts)
        self.assertNotIn(handle, compiler._registry._snapshots)
        self.assertIs(compiler.compile_handle(self.handles[0]), old)
        self.advance(
            [
                self.xgr.GrammarMatcher(c)
                for c in (self.references[3], compiler.compile_handle(self.handles[3]))
            ],
            "D03:recovered!",
        )
        self.report["native_failure_recovery"] = {
            "failure_stage": "actual native plan coverage validation",
            "old_handle_reused": True,
            "new_handle_built": True,
        }

    def test_D05_resource_boundaries_use_actual_validators(self):
        document = self.original["F05"]
        raw = canonical_json(document)
        path = self.directory / "file-limit.json"
        path.write_bytes(raw)
        for limit in (len(raw) + 1, len(raw)):
            with patch.object(runtime, "MAX_JSON_BYTES", limit):
                runtime._read_envelope(path, no_follow=True)
            with patch.object(codec, "MAX_JSON_BYTES", limit):
                codec.load_json(path)
        with (
            patch.object(runtime, "MAX_JSON_BYTES", len(raw) - 1),
            self.assertRaisesRegex(ValueError, "size limit"),
        ):
            runtime._read_envelope(path, no_follow=True)
        with (
            patch.object(codec, "MAX_JSON_BYTES", len(raw) - 1),
            self.assertRaisesRegex(ValueError, "size limit"),
        ):
            codec.load_json(path)
        for malformed in (b'{"a":1,"a":2}', b'{"x":NaN}', b"[] trailing"):
            with self.assertRaises(ValueError):
                codec.parse_json(malformed)
        grammar = document["payload"]["grammar_json"]
        fsm = grammar["per_rule_fsms"][0][0][0]
        for constant, count in (
            ("MAX_STATES", len(fsm["edges"]["indptr_"]) - 1),
            ("MAX_EDGES", len(fsm["edges"]["data_"])),
        ):
            for bound in (count + 1, count):
                with patch.object(grammar_ir, constant, bound):
                    grammar_ir._validate_fsm(fsm, len(grammar["rules"]))
            with (
                patch.object(grammar_ir, constant, count - 1),
                self.assertRaisesRegex(ValueError, "limit"),
            ):
                grammar_ir._validate_fsm(fsm, len(grammar["rules"]))
            self.report["resource_checks"].append(
                {
                    "resource": constant,
                    "measured_fixture_count": count,
                    "lowered_threshold_test": True,
                    "inside_boundary_outside": "PASS",
                }
            )
        compiler = self.compiler()
        plan = document["payload"]["plan_json"]
        count = sum(len(o["nodes"]) for o in plan["observers"])
        for bound in (count + 1, count):
            with patch.object(runtime, "_MAX_OBSERVER_NODES", bound):
                runtime._validate_plan(plan, grammar, compiler._profile)
        with (
            patch.object(runtime, "_MAX_OBSERVER_NODES", count - 1),
            self.assertRaisesRegex(ValueError, "node count"),
        ):
            runtime._validate_plan(plan, grammar, compiler._profile)
        for key in ("negative", "outside", "overlap", "empty", "count_mismatch"):
            bad = copy.deepcopy(plan)
            row = bad["intervals"][0]
            if key == "negative":
                row["ranges"][0][0] = -1
            elif key == "outside":
                row["ranges"][-1][1] = len(bad["sorted_token_ids"]) + 1
            elif key == "overlap":
                row["ranges"] = [[0, 2], [1, 3]]
            elif key == "empty":
                row["ranges"] = []
            else:
                row["possible_token_num"] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                runtime._validate_plan(bad, grammar, compiler._profile)
        self.report["resource_checks"].extend(
            [
                {
                    "resource": "JSON file/parser",
                    "fixture_bytes": len(raw),
                    "lowered_threshold_test": True,
                    "inside_boundary_outside": "PASS",
                    "default_bytes": codec.MAX_JSON_BYTES,
                },
                {
                    "resource": "observer nodes",
                    "fixture_count": count,
                    "lowered_threshold_test": True,
                    "inside_boundary_outside": "PASS",
                },
                {
                    "resource": "candidate ranges",
                    "structural_negative_cases": 5,
                    "note": "no separate range-count quota; ranges are bounded by frozen vocabulary and exact scanable state coverage",
                },
            ]
        )

    def test_D06_known_native_defects_and_source_nesting_stay_rejected(self):
        from task03_fixtures import grammar_fixture

        compiler = self.xgr.GrammarCompiler(self.ti, max_threads=1, cache_enabled=False)
        for fixture in ("F13", "F14"):
            case = grammar_fixture(fixture)
            package = json.loads(
                compiler.prepare_byte_grammar(
                    source_grammar(case["format"], case["source"])
                )
            )
            with self.assertRaisesRegex(ValueError, fixture):
                semantic_gate(json.loads(package["grammar_json"]))
        with self.assertRaisesRegex(
            XGrammarCapabilityError,
            r"^XGrammar capability incompatibility: pattern-with-length-f15$",
        ):
            validate_source_schema("json_schema", {"pattern": "a+", "maxLength": 1})
        from vllm.exceptions import VLLMValidationError
        from vllm.sampling_params import (
            MAX_STRUCTURED_OUTPUT_JSON_NESTING,
            check_json_nesting,
        )

        for depth in (
            MAX_STRUCTURED_OUTPUT_JSON_NESTING - 1,
            MAX_STRUCTURED_OUTPUT_JSON_NESTING,
            MAX_STRUCTURED_OUTPUT_JSON_NESTING + 1,
        ):
            value = 0
            for _ in range(depth):
                value = {"x": value}
            if depth > MAX_STRUCTURED_OUTPUT_JSON_NESTING:
                with self.assertRaises(VLLMValidationError):
                    check_json_nesting(value)
            else:
                check_json_nesting(value)
        self.report["semantic_guards"] = [
            "F13",
            "F14",
            "F15",
            "native JSON nesting inside/boundary/outside",
        ]

    def test_D07_native_output_processor_32_round_cleanup_and_late_events(self):
        from transformers import AutoTokenizer
        from vllm.sampling_params import RequestOutputKind, SamplingParams
        from vllm.v1.engine import EngineCoreOutput, EngineCoreRequest, FinishReason
        from vllm.v1.engine.output_processor import OutputProcessor

        native = AutoTokenizer.from_pretrained(
            self.manifest["source_dir"], local_files_only=True
        )
        processors = [
            OutputProcessor(t, log_stats=False, stream_interval=1)
            for t in (native, self.adapter)
        ]
        byte_ids = {
            data[0]: tid
            for tid, data in self.adapter.mixed.vocab_bytes.items()
            if len(data) == 1
        }
        original_byte_id = lambda b: byte_ids[self.permutation.table[b]]
        first = original_byte_id(
            0xE4
        )  # incomplete UTF-8: must not leak into next request
        for number in range(32):
            name = f"lifecycle-{number}"
            mode = ("before_output", "partial_utf8", "normal_length", "after_finish")[
                number % 4
            ]
            request = EngineCoreRequest(
                request_id=name,
                external_req_id=name,
                prompt_token_ids=[64],
                mm_features=None,
                sampling_params=SamplingParams(
                    max_tokens=32,
                    temperature=0,
                    skip_special_tokens=False,
                    output_kind=RequestOutputKind.DELTA,
                ),
                pooling_params=None,
                arrival_time=0,
                lora_request=None,
                cache_salt=None,
                data_parallel_rank=None,
            )
            for processor in processors:
                processor.add_request(request, prompt=None)
                if mode == "partial_utf8":
                    processor.process_outputs(
                        [
                            EngineCoreOutput(
                                request_id=name,
                                new_token_ids=[first],
                                finish_reason=None,
                            )
                        ]
                    )
                if mode in ("normal_length", "after_finish"):
                    out = processor.process_outputs(
                        [
                            EngineCoreOutput(
                                request_id=name,
                                new_token_ids=[64],
                                finish_reason=FinishReason.LENGTH,
                            )
                        ]
                    )
                    self.assertEqual(len(out.request_outputs), 1)
                else:
                    self.assertEqual(
                        processor.abort_requests([name], internal=True), [name]
                    )
                self.assertEqual(processor.abort_requests([name], internal=True), [])
                late = processor.process_outputs(
                    [
                        EngineCoreOutput(
                            request_id=name,
                            new_token_ids=[64],
                            finish_reason=FinishReason.LENGTH,
                        )
                    ]
                )
                self.assertEqual(late.request_outputs, [])
                self.assertEqual(processor.request_states, {})
                self.assertEqual(processor.external_req_ids, {})
            self.report["output_lifecycle"].append(
                {
                    "round": number,
                    "mode": mode,
                    "processors": 2,
                    "remaining_requests": 0,
                    "late_output_ignored": True,
                }
            )

    def test_D08_input_envelope_real_limit_and_observer_byte_bounds(self):
        from mixed_tokenizer.frontend import TrustedFrontend, serialize_envelope
        from mixed_tokenizer.transport import MAX_INPUT_BYTES

        mixed = self.adapter.mixed
        frontend = TrustedFrontend(
            Path(self.manifest["source_dir"]),
            self.permutation,
            profile_id=mixed.profile_id,
            artifact_digest=mixed.artifact_digest,
            permutation_commitment=mixed.permutation_commitment,
        )
        envelope = serialize_envelope(frontend.prepare_text("a"))
        expected = self.native_tokenizer.encode("a", add_special_tokens=False).ids
        for size in (MAX_INPUT_BYTES - 1, MAX_INPUT_BYTES):
            text = envelope + " " * (size - len(envelope))
            self.assertEqual(self.adapter.encode(text), expected)
        with self.assertRaisesRegex(ValueError, "size limit"):
            self.adapter.encode(
                envelope + " " * (MAX_INPUT_BYTES + 1 - len(envelope)),
                truncation=True,
                max_length=0,
            )
        document = self.original["F05"]["payload"]
        compiler = self.compiler()
        plan, grammar = document["plan_json"], document["grammar_json"]
        runtime._validate_plan(plan, grammar, compiler._profile)
        # Existing observer covers every byte, including 0 and 255. Validate
        # malformed labels/duplicates rather than allocate a 10M-node graph.
        labels = {
            edge[0] for node in plan["observers"][0]["nodes"] for edge in node["edges"]
        }
        self.assertEqual(labels, set(range(256)))
        for value in (-1, 256, True):
            bad = copy.deepcopy(plan)
            bad["observers"][0]["nodes"][0]["edges"][0][0] = value
            with self.assertRaises(ValueError):
                runtime._validate_plan(bad, grammar, compiler._profile)
        bad = copy.deepcopy(plan)
        edges = bad["observers"][0]["nodes"][0]["edges"]
        edges.append(copy.deepcopy(edges[0]))
        with self.assertRaisesRegex(ValueError, "duplicate observer byte"):
            runtime._validate_plan(bad, grammar, compiler._profile)
        self.report["resource_checks"].extend(
            [
                {
                    "resource": "input envelope",
                    "default_bytes": MAX_INPUT_BYTES,
                    "inside_boundary_outside": "PASS",
                    "lowered_threshold_test": False,
                    "payload": "one token with legal trailing JSON whitespace; not 4MiB BPE throughput",
                },
                {
                    "resource": "observer edges",
                    "byte_domain": [0, 255],
                    "invalid_labels_and_duplicates": 4,
                    "inside_boundary_outside": "PASS",
                },
            ]
        )

    def test_D09_native_observer_preparation_budget_boundary(self):
        compiler = self.xgr.GrammarCompiler(self.ti, max_threads=1, cache_enabled=False)
        grammar = source_grammar("regex", "(ab|ac)*d")

        def succeeds(budget):
            try:
                compiler.prepare_byte_grammar(grammar, max_observer_nodes=budget)
                return True
            except RuntimeError as error:
                self.assertIn("node limit", str(error))
                return False

        # The native producer also bounds temporary suffix-domain nodes. Its
        # minimum budget need not equal the serialized observer node count.
        low, high = 0, 1
        while not succeeds(high):
            self.assertLess(high, 2_000_000)
            low, high = high, min(high * 2, 2_000_000)
        while high - low > 1:
            middle = (high + low) // 2
            if succeeds(middle):
                high = middle
            else:
                low = middle
        self.assertTrue(succeeds(high + 1))
        self.assertTrue(succeeds(high))
        self.assertFalse(succeeds(high - 1))
        for value in (0, 10_000_001, True):
            with self.assertRaises(ValueError):
                compiler.prepare_byte_grammar(grammar, max_observer_nodes=value)
        self.report["resource_checks"].append(
            {
                "resource": "native producer observer and temporary suffix domain budget",
                "minimum_success_budget_for_fixture": high,
                "inside_boundary_outside": "PASS",
                "lowered_threshold_test": True,
                "default_capacity_not_measured": True,
            }
        )

    def test_D10_ready_but_unscheduled_native_waiting_request_cancel(self):
        from test_task04_async_timing import AsyncTimingP6Tests, AsyncTimingTests
        from vllm.v1.request import RequestStatus

        rows = []
        for helper_class in (AsyncTimingTests, AsyncTimingP6Tests):
            helper_class.setUpClass()
            try:
                helper = helper_class("runTest")
                helper.setUp()
                request = helper.ready("ready-before-schedule")
                self.assertTrue(
                    helper.scheduler._handle_blocked_waiting_request(request)
                )
                self.assertEqual(request.status, RequestStatus.WAITING)
                self.assertIn(request, list(helper.scheduler.waiting))
                self.assertEqual(request.num_computed_tokens, 0)
                self.assertEqual(
                    request.structured_output_request.grammar.num_processed_tokens, 0
                )
                removed = helper.scheduler.finish_requests(
                    request.request_id, RequestStatus.FINISHED_ABORTED
                )
                self.assertEqual(removed, [request])
                self.assertNotIn(request.request_id, helper.scheduler.requests)
                self.assertNotIn(request, list(helper.scheduler.waiting))
                self.assertEqual(request.status, RequestStatus.FINISHED_ABORTED)
                self.assertEqual(helper.scheduler.schedule().num_scheduled_tokens, {})
                rows.append(
                    {
                        "profile": helper.PROFILE,
                        "before": "WAITING with real compiled Grammar",
                        "after": "FINISHED_ABORTED",
                        "scheduled_model_tokens": 0,
                        "matcher_processed_tokens": 0,
                    }
                )
            finally:
                helper_class.doClassCleanups()
        self.report["ready_waiting_queue_cancellation"] = rows


if __name__ == "__main__":
    unittest.main(verbosity=2)
