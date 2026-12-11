"""Real scheduler/control-flow simulations; no CPU async platform adaptation.

Model execution is replaced by explicitly controlled Futures/IDs. The real
AsyncScheduler, EngineCore queue method, manager, byte compiler and Matchers run.
This verifies causal ordering, not accelerator events or async throughput.
"""

from __future__ import annotations

import contextlib
import json
import os
import pickle
import queue
import tempfile
import time
import unittest
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import xgrammar as xgr
from transformers import AutoTokenizer
from vllm.config import (
    CacheConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.distributed.device_communicators.shm_broadcast import MessageQueue
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.engine import FinishReason
from vllm.v1.engine.core import EngineCore
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.structured_output.backend_xgrammar import XgrammarBackend, XgrammarGrammar
from vllm.v1.structured_output.request import (
    StructuredOutputGrammarWaitTimeout,
    StructuredOutputRequestCancelled,
)

from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer

ROOT = Path(__file__).resolve().parents[1]
TRACE: list[dict] = []
MASK_COMPARISONS = 0


class ControlledCompileExecutor:
    """Delay actual compile invocation until the chosen simulation event."""

    def __init__(self):
        self.jobs = []

    def submit(self, function, *args):
        future = Future()
        self.jobs.append((future, function, args))
        return future

    def complete(self, index, error=None):
        future, function, args = self.jobs[index]
        if not future.set_running_or_notify_cancel():
            return future
        try:
            if error:
                raise error
            value = function(*args)
        except Exception as exc:  # noqa: BLE001 -- Future must transport compile failures
            future.set_exception(exc)
        else:
            future.set_result(value)
        return future


def model_output(scheduled, tokens):
    names = list(scheduled.num_scheduled_tokens)
    return ModelRunnerOutput(
        req_ids=names,
        req_id_to_index={name: i for i, name in enumerate(names)},
        sampled_token_ids=[tokens.get(name, []) for name in names],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


class AsyncTimingTests(unittest.TestCase):
    PROFILE = "P4"

    @classmethod
    def setUpClass(cls):
        manifest = json.loads(
            (ROOT / "artifacts/t03/e2e-inputs/e2e-manifest.json").read_text()
        )
        cls.manifest = manifest
        cls.fixtures = {c["fixture"]: c for c in manifest["cases"]}
        cls.profile = manifest["profiles"][cls.PROFILE]
        cls.env = patch.dict(
            os.environ,
            {
                "MIXED_GRAMMAR_DIRECTORY": cls.profile["grammar_directory"],
                "MIXED_GRAMMAR_MAX_THREADS": "1",
                "MIXED_GRAMMAR_RULE_CACHE": "0",
                "MIXED_GRAMMAR_DEBUG_VALIDATION": "0",
                "MIXED_GRAMMAR_CACHE_DIAGNOSTICS": "0",
            },
        )
        cls.env.start()
        cls.addClassCleanup(cls.env.stop)
        cls.tokenizer = MixedVllmTokenizer(
            Path(cls.profile["deployment"]) / "tokenizer"
        )
        cls.stops = cls.tokenizer.mixed.control_ids["generation_eos"]
        cls.native_tokenizer = AutoTokenizer.from_pretrained(
            manifest["source_dir"], local_files_only=True
        )
        ti = xgr.TokenizerInfo.from_huggingface(cls.native_tokenizer, vocab_size=248320)
        compiler = xgr.GrammarCompiler(ti, max_threads=1, cache_enabled=False)
        cls.native = {
            "F01": compiler.compile_grammar(cls.fixtures["F01"]["source"]),
            "F05": compiler.compile_regex(cls.fixtures["F05"]["source"]),
            "F07": compiler.compile_json_schema(
                cls.fixtures["F07"]["source"],
                any_whitespace=False,
                separators=(",", ":"),
            ),
        }
        cls.config = VllmConfig(
            model_config=ModelConfig(
                model=manifest["native_model"],
                skip_tokenizer_init=True,
                dtype="float32",
                max_model_len=512,
            ),
            scheduler_config=SchedulerConfig(
                max_num_seqs=4,
                max_num_batched_tokens=64,
                max_model_len=512,
                enable_chunked_prefill=True,
                is_encoder_decoder=False,
                async_scheduling=False,
                watermark=0.0,
            ),
            cache_config=CacheConfig(block_size=16, enable_prefix_caching=False),
            parallel_config=ParallelConfig(),
        )
        cls.config.cache_config.num_gpu_blocks = 128
        register_all_kvcache_specs(cls.config)
        init_none_hash(sha256)

    def setUp(self):
        self.manager = StructuredOutputManager(self.config)
        self.manager.tokenizer = self.tokenizer
        self.manager.executor = ControlledCompileExecutor()
        self.manager.backend = XgrammarBackend(self.config, self.tokenizer, 248320)
        cache = KVCacheConfig(
            num_blocks=128,
            kv_cache_tensors=[],
            kv_cache_groups=[
                KVCacheGroupSpec(
                    ["layer"],
                    FullAttentionSpec(
                        block_size=16, num_kv_heads=1, head_size=32, dtype=torch.float32
                    ),
                )
            ],
        )
        # Instantiate the host-side algorithm directly, as upstream unit tests
        # do. Do not enable CPU platform async inference or create a model worker.
        self.scheduler = AsyncScheduler(
            vllm_config=self.config,
            kv_cache_config=cache,
            block_size=16,
            log_stats=False,
            structured_output_manager=self.manager,
        )
        self.scheduler.use_v2_model_runner = False
        self.assertFalse(self.config.scheduler_config.async_scheduling)
        self.references = {}
        self.histories = {}

    def request(self, name, fixture="F05", max_tokens=16):
        params = SamplingParams(
            max_tokens=max_tokens,
            stop_token_ids=self.stops,
            structured_outputs=StructuredOutputsParams(
                serialized_grammar_handle=self.fixtures[fixture]["handles"][
                    self.PROFILE
                ]
            ),
        )
        params.structured_outputs._backend = "xgrammar"
        request = Request(name, [1, 2, 3, 4], params, None)
        # EngineCore normally performs grammar_init then marks grammar waiting.
        self.manager.grammar_init(request)
        request.status = RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
        self.scheduler.add_request(request)
        self.references[name] = XgrammarGrammar(
            248320,
            xgr.GrammarMatcher(self.native[fixture], override_stop_tokens=self.stops),
            self.native[fixture],
        )
        self.histories[name] = []
        return request

    def ready(self, name="a", fixture="F05", max_tokens=16):
        request = self.request(name, fixture, max_tokens)
        self.manager.executor.complete(len(self.manager.executor.jobs) - 1)
        return request

    def masks(self, scheduled, event):
        global MASK_COMPARISONS
        result = (
            getattr(self, "_unwrapped_masks", None)
            or self.scheduler.get_grammar_bitmask
        )(scheduled)
        if result is None:
            TRACE.append({"test": self.id(), "event": event, "rows": []})
            return None
        names = result.structured_output_request_ids
        for index, name in enumerate(names):
            expected = xgr.allocate_token_bitmask(1, 248320)
            self.references[name].fill_bitmask(expected, 0)
            self.assertTrue(
                np.array_equal(result.grammar_bitmask[index], expected[0].numpy()),
                (event, name, index),
            )
            MASK_COMPARISONS += 1
        TRACE.append(
            {
                "test": self.id(),
                "event": event,
                "rows": names,
                "histories": {n: list(self.histories[n]) for n in names},
                "grammar_handles": {
                    n: self.scheduler.requests[
                        n
                    ].structured_output_request.params.serialized_grammar_handle
                    for n in names
                },
                "prefix_lengths": {n: len(self.histories[n]) for n in names},
            }
        )
        return result

    def accept(self, scheduled, tokens):
        result = self.scheduler.update_from_output(
            scheduled, model_output(scheduled, tokens)
        )
        for name, ids in tokens.items():
            if name not in self.scheduler.requests and not ids:
                continue
            self.assertTrue(self.references[name].accept_tokens(name, ids))
            self.histories[name] += ids
        TRACE.append(
            {"test": self.id(), "event": "accept_previous_output", "tokens": tokens}
        )
        return result

    def token(self, text):
        ids = self.native_tokenizer.encode(text, add_special_tokens=False)
        self.assertEqual(len(ids), 1)
        return ids[0]

    def test_AS00_real_process_proxy_scheduler_readiness_and_apply_path(self):
        from mixed_tokenizer.process_runtime import (
            NativeProcessGrammar,
            close_all_process_grammars,
        )

        self.addCleanup(close_all_process_grammars)
        with patch.dict(os.environ, {"MIXED_GRAMMAR_PROCESS_ISOLATION": "1"}):
            self.manager = StructuredOutputManager(self.config)
            self.manager.tokenizer = self.tokenizer
            self.manager.executor = ControlledCompileExecutor()
            self.manager.backend = XgrammarBackend(self.config, self.tokenizer, 248320)
            self.scheduler.structured_output_manager = self.manager
            isolated = self.request("isolated")
            self.manager.executor.complete(0)
            deadline = time.monotonic() + 30
            while True:
                scheduled = self.scheduler.schedule()
                if scheduled.num_scheduled_tokens:
                    break
                self.assertLess(time.monotonic(), deadline)
                time.sleep(0.005)

            grammar = isolated.structured_output_request.grammar
            self.assertIsInstance(grammar, NativeProcessGrammar)
            self.assertNotEqual(grammar.process_id, os.getpid())
            grammar_output = self.masks(scheduled, "real-process-ready")
            self.assertFalse(grammar_output.use_xgrammar_apply)
            self.accept(scheduled, {"isolated": [self.token("a")]})
            self.assertIn("isolated", self.scheduler.requests)
            self.assertFalse(grammar._failed)
            grammar.close()
            self.assertTrue(grammar.cleanup_complete)

    def test_AS00_abandoned_grammar_wait_has_a_scheduler_deadline(self):
        cold = self.request("abandoned")
        structured_req = cold.structured_output_request
        structured_req.arm_grammar_wait_deadline(0.001, now=time.monotonic() - 1)
        future = self.manager.executor.jobs[0][0]

        error_batch = self.scheduler.schedule()

        self.assertFalse(error_batch.num_scheduled_tokens)
        self.assertTrue(future.cancelled())
        self.assertIn("abandoned", self.scheduler.grammar_compile_error_reqs)
        self.assertIsInstance(
            structured_req.grammar, StructuredOutputGrammarWaitTimeout
        )
        self.scheduler.update_from_output(error_batch, model_output(error_batch, {}))
        self.assertEqual(cold.status, RequestStatus.FINISHED_ERROR)
        self.assertNotIn("abandoned", self.scheduler.requests)
        self.manager.executor.complete(0)

    def test_AS00_saturated_running_batch_still_expires_grammar_wait(self):
        self.scheduler.max_num_active_reqs = 1
        filler = self.ready("filler")
        first = self.scheduler.schedule()
        self.accept(first, {"filler": [self.token("a")]})

        abandoned = self.request("abandoned")
        abandoned.structured_output_request.arm_grammar_wait_deadline(
            0.001, now=time.monotonic() - 1
        )
        future = self.manager.executor.jobs[1][0]
        error_batch = self.scheduler.schedule()

        self.assertIn("filler", error_batch.num_scheduled_tokens)
        self.assertNotIn("abandoned", error_batch.num_scheduled_tokens)
        self.assertTrue(future.cancelled())
        self.assertIn("abandoned", self.scheduler.grammar_compile_error_reqs)
        self.scheduler.update_from_output(
            error_batch, model_output(error_batch, {"filler": []})
        )
        self.assertEqual(abandoned.status, RequestStatus.FINISHED_ERROR)
        self.assertNotIn("abandoned", self.scheduler.requests)
        self.assertIn("filler", self.scheduler.requests)
        self.assertIn(filler, self.scheduler.running)
        self.manager.executor.complete(1)

    def test_AS01_pending_success_failure_never_falls_back(self):
        request = self.request("cold")
        self.assertFalse(request.structured_output_request.is_grammar_ready)
        self.assertFalse(self.scheduler.schedule().num_scheduled_tokens)
        self.manager.executor.complete(0)
        self.assertTrue(request.structured_output_request.is_grammar_ready)
        self.masks(self.scheduler.schedule(), "ready_first_mask")
        bad = self.request("bad")
        self.manager.executor.complete(1, ValueError("injected compile failure"))
        error_batch = self.scheduler.schedule()
        self.assertIsInstance(bad.structured_output_request.grammar, Exception)
        self.assertNotIn("bad", [r.request_id for r in self.scheduler.running])
        self.assertIn("bad", self.scheduler.grammar_compile_error_reqs)
        self.scheduler.update_from_output(error_batch, model_output(error_batch, {}))
        self.assertEqual(bad.status, RequestStatus.FINISHED_ERROR)
        self.assertNotIn("bad", self.scheduler.requests)
        TRACE.append(
            {
                "test": self.id(),
                "event": "compile_error_no_output",
                "status": str(bad.status),
                "output_tokens": bad.num_output_tokens,
            }
        )

    def test_AS02_out_of_order_compilation_and_shared_context_independent_matchers(
        self,
    ):
        a = self.request("a")
        b = self.request("b", "F01")
        self.manager.executor.complete(1)
        first = self.scheduler.schedule()
        self.assertIn("b", first.num_scheduled_tokens)
        self.assertNotIn("a", first.num_scheduled_tokens)
        self.masks(first, "second_compile_finishes_first")
        self.manager.executor.complete(0)
        self.masks(self.scheduler.schedule(), "both_ready")
        hot = self.request("hot")
        self.manager.executor.complete(2)
        self.assertIs(
            a.structured_output_request.grammar.ctx,
            hot.structured_output_request.grammar.ctx,
        )
        self.assertIsNot(
            a.structured_output_request.grammar.matcher,
            hot.structured_output_request.grammar.matcher,
        )
        self.assertIsNot(
            a.structured_output_request.grammar.ctx,
            b.structured_output_request.grammar.ctx,
        )

    def _core_sequence(self, cancel=False):
        request = self.ready()
        events = []
        pending = deque()
        scheduler = self.scheduler
        original_mask = scheduler.get_grammar_bitmask
        original_update = scheduler.update_from_output

        def mask(output):
            events.append("mask:" + str(request.num_output_tokens))
            return self.masks(output, "core_mask")

        # masks() calls the class implementation, avoiding interception recursion.
        def wrapped_update(output, result):
            events.append("accept")
            answer = original_update(output, result)
            ids = result.sampled_token_ids[0]
            if not cancel:
                self.references["a"].accept_tokens("a", ids)
                self.histories["a"] += ids
            return answer

        class Executor:
            def execute_model(inner, output, non_block):
                events.append("forward")
                pending.append(output)
                f = Future()
                f.set_result(None)
                return f

            def sample_tokens(inner, grammar, non_block):
                events.append("sample:" + str(request.num_output_tokens))
                token = self.token("b" if request.num_output_tokens else "a")
                if grammar is not None:
                    # Inject an actually legal ID, even for the next Future
                    # that this two-step control-flow test does not consume.
                    word = int(grammar.grammar_bitmask[0, token // 32])
                    self.assertTrue((word >> (token % 32)) & 1)
                f = Future()
                f.set_result(model_output(pending.popleft(), {"a": [token]}))
                return f

        core = EngineCore.__new__(EngineCore)
        core.batch_queue = deque()
        core.batch_queue_size = 2
        core.scheduler = scheduler
        core.model_executor = Executor()
        core.is_mm_encoder_only = False
        core.is_pooling_model = False
        core.check_for_draft_tokens = False
        core._should_throttle_prefills = lambda: False
        core.log_error_detail = lambda _: contextlib.nullcontext()
        core.capture_iteration_details = lambda _: contextlib.nullcontext(None)
        core.aborts_queue = queue.SimpleQueue()

        def process_aborts():
            events.append("aborts_before_update")
            EngineCore._process_aborts_queue(core)

        core._process_aborts_queue = process_aborts
        core._attach_iteration_details = lambda *_: None
        core._attach_weight_version = lambda *_: None
        # Only observation wrappers; native manager/scheduler implementations run.
        with (
            patch.object(scheduler, "get_grammar_bitmask", side_effect=mask),
            patch.object(scheduler, "update_from_output", side_effect=wrapped_update),
        ):
            self._unwrapped_masks = original_mask
            core.step_with_batch_queue()
            if cancel:
                core.aborts_queue.put(["a"])
            core.step_with_batch_queue()
        self._unwrapped_masks = None
        after = "0" if cancel else "1"
        self.assertEqual(
            events,
            [
                "forward",
                "mask:0",
                "sample:0",
                "forward",
                "aborts_before_update",
                "accept",
                "mask:" + after,
                "sample:" + after,
            ],
        )
        self.assertEqual(request.num_output_tokens, 0 if cancel else 1)
        if cancel:
            self.assertNotIn("a", scheduler.requests)
            self.assertTrue(request.structured_output_request.cancelled)
            self.assertIsInstance(
                request.structured_output_request.grammar,
                StructuredOutputRequestCancelled,
            )
        TRACE.append(
            {"test": self.id(), "event": "native_EngineCore_order", "order": events}
        )

    def test_AS03_engine_core_defers_sampling_until_previous_accept(self):
        self._core_sequence()

    def test_AS05_engine_core_abort_queue_discards_late_output(self):
        self._core_sequence(cancel=True)

    def test_AS04_reordered_rows_and_two_grammars_keep_identity(self):
        self.ready("a")
        self.ready("b", "F01")
        first = self.scheduler.schedule()
        self.masks(first, "initial_rows")
        self.accept(first, {"a": [self.token("a")], "b": [self.token("a")]})
        second = self.scheduler.schedule()
        second.num_scheduled_tokens = dict(
            reversed(list(second.num_scheduled_tokens.items()))
        )
        bitmap = self.masks(second, "reordered_rows")
        self.assertEqual(bitmap.structured_output_request_ids, ["b", "a"])
        self.assertFalse(
            np.array_equal(bitmap.grammar_bitmask[0], bitmap.grammar_bitmask[1])
        )

    def test_AS05_cancellation_late_future_output_eos_and_length(self):
        cold = self.request("cold")
        cold_future = self.manager.executor.jobs[0][0]
        self.scheduler.finish_requests("cold", RequestStatus.FINISHED_ABORTED)
        self.assertTrue(cold_future.cancelled())
        self.manager.executor.complete(0)
        self.assertTrue(cold.structured_output_request.cancelled)
        self.assertIsInstance(
            cold.structured_output_request.grammar, StructuredOutputRequestCancelled
        )
        self.assertNotIn("cold", self.scheduler.requests)
        self.assertEqual(cold.status, RequestStatus.FINISHED_ABORTED)
        active = self.ready("a")
        first = self.scheduler.schedule()
        self.scheduler.schedule()
        self.scheduler.finish_requests("a", RequestStatus.FINISHED_ABORTED)
        self.scheduler.update_from_output(
            first, model_output(first, {"a": [self.token("a")]})
        )
        self.assertEqual(active.num_output_tokens, 0)
        self.assertTrue(active.structured_output_request.cancelled)
        self.assertIsInstance(
            active.structured_output_request.grammar, StructuredOutputRequestCancelled
        )
        self.assertNotIn("a", self.scheduler.requests)
        length = self.ready("length", max_tokens=1)
        first = self.scheduler.schedule()
        self.accept(first, {"length": [self.token("a")]})
        self.assertEqual(length.status, RequestStatus.FINISHED_LENGTH_CAPPED)
        eos = self.ready("eos", "F01")
        eos_grammar = eos.structured_output_request.grammar
        first = self.scheduler.schedule()
        self.accept(first, {"eos": [self.token("a")]})
        second = self.scheduler.schedule()
        self.masks(second, "before_EOS")
        self.accept(second, {"eos": [self.stops[0]]})
        self.assertEqual(eos.status, RequestStatus.FINISHED_STOPPED)
        self.assertTrue(eos.structured_output_request.cancelled)
        self.assertTrue(eos_grammar.is_terminated())

    def test_AS06_active_matcher_survives_context_eviction(self):
        active = self.ready("a")
        first = self.scheduler.schedule()
        self.accept(first, {"a": [self.token("a")]})
        compiler = self.manager.backend.compiler
        handle = self.fixtures["F05"]["handles"][self.PROFILE]
        old = active.structured_output_request.grammar.ctx
        with patch("mixed_tokenizer.grammar_runtime._MAX_CONTEXTS", 1):
            compiler.compile_handle(self.fixtures["F01"]["handles"][self.PROFILE])
            self.assertNotIn(handle, compiler._contexts)
            rebuilt = compiler.compile_handle(handle)
        self.assertIsNot(rebuilt, old)
        self.masks(self.scheduler.schedule(), "active_after_eviction_rebuild")

    def test_AS07_actual_compile_thread_failure_then_cold_success(self):
        global MASK_COMPARISONS
        with ThreadPoolExecutor(max_workers=1) as executor:
            compiler = self.manager.backend.compiler
            old = compiler.compile_handle(self.fixtures["F01"]["handles"][self.PROFILE])
            bad = executor.submit(compiler.compile_handle, "mgram_" + "0" * 64)
            with self.assertRaises((ValueError, FileNotFoundError)):
                bad.result()
            self.assertIs(
                executor.submit(
                    compiler.compile_handle,
                    self.fixtures["F01"]["handles"][self.PROFILE],
                ).result(),
                old,
            )
            handle = self.fixtures["F07"]["handles"][self.PROFILE]
            self.assertNotIn(handle, compiler._contexts)
            ctx = executor.submit(compiler.compile_handle, handle).result()
            self.assertIn(handle, compiler._contexts)
            fresh = xgr.allocate_token_bitmask(1, 248320)
            expected = xgr.allocate_token_bitmask(1, 248320)
            xgr.GrammarMatcher(ctx).fill_next_token_bitmask(fresh)
            xgr.GrammarMatcher(self.native["F07"]).fill_next_token_bitmask(expected)
            self.assertTrue(torch.equal(fresh, expected))
            MASK_COMPARISONS += 1
            self.assertTrue(xgr.GrammarMatcher(ctx).accept_token(self.token("{")))
            TRACE.append(
                {
                    "test": self.id(),
                    "event": "actual_thread_recovery",
                    "old_handle_reused": True,
                    "new_handle_was_cold": True,
                    "new_handle": handle,
                }
            )

    def test_AS08_fault_calibration_old_mask_wrong_row_early_ready_missing_accept(self):
        self.ready("a")
        self.ready("b", "F01")
        first = self.scheduler.schedule()
        before = self.masks(first, "fault_healthy_initial").grammar_bitmask.copy()
        self.accept(first, {"a": [self.token("a")], "b": [self.token("a")]})
        second = self.scheduler.schedule()
        after = self.masks(second, "fault_healthy_next").grammar_bitmask.copy()
        faults = {
            "old_mask": before,
            "wrong_rows": after[::-1],
            "missing_accept": before,
        }
        for fault, mutant in faults.items():
            self.assertFalse(np.array_equal(mutant, after), fault)
            TRACE.append(
                {
                    "test": self.id(),
                    "event": "fault_detected_by_test_oracle",
                    "fault": fault,
                }
            )
        cold = self.request("cold")
        cold.status = RequestStatus.WAITING
        scheduled = self.scheduler.schedule()
        self.assertIn("cold", scheduled.num_scheduled_tokens)
        with self.assertRaises(AttributeError):
            self.scheduler.get_grammar_bitmask(scheduled)
        TRACE.append(
            {
                "test": self.id(),
                "event": "fault_detected_by_native_manager",
                "fault": "early_READY_without_grammar",
            }
        )

    def test_STAGE4A_xgrammar_rejection_is_request_local_and_peer_continues(self):
        faulty = self.ready("faulty")
        healthy = self.ready("healthy")
        scheduled = self.scheduler.schedule()
        self.assertEqual(set(scheduled.num_scheduled_tokens), {"faulty", "healthy"})
        token = self.token("a")
        with patch.object(
            faulty.structured_output_request.grammar,
            "accept_tokens",
            return_value=False,
        ):
            outputs = self.scheduler.update_from_output(
                scheduled,
                model_output(
                    scheduled,
                    {"faulty": [token], "healthy": [token]},
                ),
            )
        self.assertEqual(faulty.status, RequestStatus.FINISHED_ERROR)
        self.assertFalse(faulty.resumable)
        self.assertNotIn("faulty", self.scheduler.requests)
        self.assertEqual(healthy.status, RequestStatus.RUNNING)
        self.assertIn("healthy", self.scheduler.requests)
        by_id = {output.request_id: output for output in outputs[0].outputs}
        self.assertEqual(by_id["faulty"].finish_reason, FinishReason.ERROR)
        self.assertIsNone(by_id["healthy"].finish_reason)

        continued = self.scheduler.schedule()
        self.assertEqual(set(continued.num_scheduled_tokens), {"healthy"})
        self.scheduler.update_from_output(
            continued, model_output(continued, {"healthy": [self.token("b")]})
        )
        self.assertEqual(healthy.num_output_tokens, 2)
        self.assertEqual(healthy.status, RequestStatus.RUNNING)
        self.scheduler.finish_requests("healthy", RequestStatus.FINISHED_ABORTED)
        TRACE.append(
            {
                "test": self.id(),
                "event": "stage4_xgrammar_runtime_rejection",
                "faulty_status": str(faulty.status),
                "healthy_output_tokens": healthy.num_output_tokens,
            }
        )

    def test_STAGE4A_mixed_accept_exception_is_contained_without_sensitive_log(self):
        faulty = self.ready("faulty")
        healthy = self.ready("healthy")
        self.manager._mixed_backend = "xgrammar"
        scheduled = self.scheduler.schedule()
        token = self.token("a")
        with (
            patch.object(
                faulty.structured_output_request.grammar,
                "accept_tokens",
                side_effect=RuntimeError("private matcher internals"),
            ),
            patch("vllm.v1.structured_output.logger.error") as sanitized,
        ):
            outputs = self.scheduler.update_from_output(
                scheduled,
                model_output(
                    scheduled,
                    {"faulty": [token], "healthy": [token]},
                ),
            )
        self.assertEqual(faulty.status, RequestStatus.FINISHED_ERROR)
        self.assertNotIn("faulty", self.scheduler.requests)
        self.assertEqual(healthy.status, RequestStatus.RUNNING)
        by_id = {output.request_id: output for output in outputs[0].outputs}
        self.assertEqual(by_id["faulty"].finish_reason, FinishReason.ERROR)
        sanitized.assert_called_once()
        self.assertNotIn("private matcher internals", repr(sanitized.call_args))

        continued = self.scheduler.schedule()
        self.assertEqual(set(continued.num_scheduled_tokens), {"healthy"})
        self.scheduler.update_from_output(
            continued, model_output(continued, {"healthy": [self.token("b")]})
        )
        self.assertEqual(healthy.num_output_tokens, 2)
        self.assertEqual(healthy.status, RequestStatus.RUNNING)
        self.scheduler.finish_requests("healthy", RequestStatus.FINISHED_ABORTED)
        TRACE.append(
            {
                "test": self.id(),
                "event": "stage4_mixed_accept_exception_contained",
                "faulty_status": str(faulty.status),
                "healthy_output_tokens": healthy.num_output_tokens,
            }
        )

    def test_STAGE4A_llguidance_error_is_request_local_and_peer_continues(self):
        from vllm.v1.structured_output.backend_guidance import Scheme3GuidanceGrammar

        from mixed_tokenizer.grammar_build import build_grammar
        from mixed_tokenizer.lgram_runtime import MixedLLGuidanceCompiler

        deployment = Path(self.profile["deployment"])
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, {"MIXED_GRAMMAR_DIRECTORY": directory}),
        ):
            built = build_grammar(
                Path(self.manifest["source_dir"]),
                deployment / "tokenizer/mixed_tokenizer.json",
                Path(self.profile["trusted_map"]),
                deployment / "tokenizer/grammar_profile.json",
                "regex",
                "a+",
                Path(directory),
                backend="guidance",
            )
            self.assertEqual(built["backend"], "guidance")
            compiler = MixedLLGuidanceCompiler(self.tokenizer, 248320)

            def new_grammar():
                return Scheme3GuidanceGrammar(
                    compiler.create_matcher(built["handle"]),
                    248320,
                    frozenset(self.stops),
                )

            faulty = self.ready("faulty")
            healthy = self.ready("healthy")
            faulty_grammar = new_grammar()
            healthy_grammar = new_grammar()
            for request, grammar in (
                (faulty, faulty_grammar),
                (healthy, healthy_grammar),
            ):
                future = Future()
                future.set_result(grammar)
                request.structured_output_request._grammar = future
                request.structured_output_request.params.serialized_grammar_handle = (
                    built["handle"]
                )

            scheduled = self.scheduler.schedule()
            self.assertEqual(set(scheduled.num_scheduled_tokens), {"faulty", "healthy"})
            token = self.token("a")
            initial_bitmask = self.scheduler.get_grammar_bitmask(scheduled)
            self.assertEqual(initial_bitmask.grammar_bitmask.shape[0], 2)
            self.assertTrue(np.any(initial_bitmask.grammar_bitmask))

            class ErrorAfterConsume:
                def __init__(self, inner):
                    self.inner = inner
                    self.failed = False

                def __getattr__(self, name):
                    return getattr(self.inner, name)

                def consume_tokens(self, tokens):
                    accepted = self.inner.consume_tokens(tokens)
                    self.failed = True
                    return accepted

                def is_error(self):
                    return self.failed or self.inner.is_error()

                def is_stopped(self):
                    return self.failed or self.inner.is_stopped()

            # The initial real bitmask has already been produced. Inject the
            # native error immediately before the real adapter consumes tokens.
            faulty_grammar.ll_matcher = ErrorAfterConsume(faulty_grammar.ll_matcher)
            outputs = self.scheduler.update_from_output(
                scheduled,
                model_output(
                    scheduled,
                    {"faulty": [token], "healthy": [token]},
                ),
            )
            self.assertTrue(faulty_grammar.ll_matcher.failed)
            self.assertTrue(faulty_grammar.printed_error)
            self.assertEqual(faulty.status, RequestStatus.FINISHED_ERROR)
            self.assertNotIn("faulty", self.scheduler.requests)
            self.assertEqual(healthy.status, RequestStatus.RUNNING)
            self.assertEqual(healthy.num_output_tokens, 1)
            by_id = {output.request_id: output for output in outputs[0].outputs}
            self.assertEqual(by_id["faulty"].finish_reason, FinishReason.ERROR)
            self.assertIsNone(by_id["healthy"].finish_reason)

            continued = self.scheduler.schedule()
            self.assertEqual(set(continued.num_scheduled_tokens), {"healthy"})
            continued_bitmask = self.scheduler.get_grammar_bitmask(continued)
            self.assertEqual(continued_bitmask.grammar_bitmask.shape[0], 1)
            self.assertTrue(np.any(continued_bitmask.grammar_bitmask))
            self.scheduler.update_from_output(
                continued, model_output(continued, {"healthy": [token]})
            )
            self.assertEqual(healthy.num_output_tokens, 2)
            self.assertEqual(healthy.status, RequestStatus.RUNNING)
            self.scheduler.finish_requests("healthy", RequestStatus.FINISHED_ABORTED)
            TRACE.append(
                {
                    "test": self.id(),
                    "event": "stage4_llguidance_native_error",
                    "handle_prefix": "lgram_",
                    "faulty_status": str(faulty.status),
                    "healthy_output_tokens": healthy.num_output_tokens,
                }
            )

    def _queue_roundtrip(self, names):
        for name in names:
            self.ready(name)
        first = self.scheduler.schedule()
        payload = self.masks(first, "before_send")
        # Native enqueue serializes the original view directly. Only the final
        # shared-memory transport allocator/notification is a host test fixture.
        backing = bytearray(2 * 1024 * 1024)
        mq = MessageQueue.__new__(MessageQueue)
        mq._is_writer = True
        mq.tensor_arena = None
        mq.n_local_reader = 1
        mq.n_remote_reader = 0
        mq.buffer = SimpleNamespace(max_chunk_bytes=len(backing))
        mq._spin_condition = SimpleNamespace(notify=lambda: None)

        @contextlib.contextmanager
        def acquire(_):
            yield memoryview(backing)

        mq.acquire_write = acquire
        mq.enqueue(("sample_tokens", (payload,), {}, 0))
        self.assertEqual(backing[0], 0)
        count = int.from_bytes(backing[1:3], "big")
        self.assertEqual(count, 1)
        size = int.from_bytes(backing[3:7], "big")
        self.accept(first, {name: [self.token("a")] for name in names})
        next_payload = self.masks(self.scheduler.schedule(), "after_mask_storage_reuse")
        self.assertTrue(
            np.shares_memory(payload.grammar_bitmask, next_payload.grammar_bitmask)
        )
        delivered = pickle.loads(bytes(backing[7 : 7 + size]))[1][0]
        self.assertEqual(delivered.structured_output_request_ids, names)
        fresh = xgr.allocate_token_bitmask(len(names), 248320)
        initial = xgr.GrammarMatcher(
            self.native["F05"], override_stop_tokens=self.stops
        )
        for row in range(len(names)):
            initial.fill_next_token_bitmask(fresh, row)
        self.assertTrue(np.array_equal(delivered.grammar_bitmask, fresh.numpy()))
        self.assertFalse(
            np.array_equal(delivered.grammar_bitmask, next_payload.grammar_bitmask)
        )
        TRACE.append(
            {
                "test": self.id(),
                "event": "native_enqueue_snapshot",
                "payload_bytes": size,
                "rows": len(names),
                "words_per_row": 7760,
                "transport": "native inline pickle and native local buffer copy; injected allocator",
            }
        )

    def test_AS09_native_queue_serializes_reused_mask_before_next_fill(self):
        self._queue_roundtrip(["a"])

    def test_AS09_native_queue_preserves_four_request_rows(self):
        self._queue_roundtrip(["a", "b", "c", "d"])


class AsyncTimingP6Tests(AsyncTimingTests):
    PROFILE = "P6"


if __name__ == "__main__":
    unittest.main(verbosity=2)
