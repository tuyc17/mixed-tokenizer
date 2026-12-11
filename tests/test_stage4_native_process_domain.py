"""Real spawned Scheme-3 native failure-domain and differential tests."""

from __future__ import annotations

import json
import multiprocessing
import os
import signal
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from mixed_tokenizer.grammar_build import build_grammar
from mixed_tokenizer.process_runtime import (
    NativeProcessError,
    NativeProcessGrammar,
    close_all_process_grammars,
    process_worker_counts,
)
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer

ROOT = Path(__file__).resolve().parents[1]
VOCAB_SIZE = 248320


def _abandoning_parent(payload, output):
    try:
        tokenizer = MixedVllmTokenizer(Path(payload["tokenizer_directory"]))
        grammar = NativeProcessGrammar(
            tokenizer=tokenizer,
            backend=payload["backend"],
            handle=payload["handle"],
            vocab_size=VOCAB_SIZE,
            stop_token_ids=set(payload["stops"]),
            scheduler_capacity=1,
        )
        while not grammar.poll_ready():
            time.sleep(0.005)
        output.put({"pid": grammar.process_id})
        output.close()
        output.join_thread()
        os._exit(23)
    except BaseException as exc:  # noqa: BLE001 - report SystemExit through test IPC
        try:
            output.put({"error_type": type(exc).__name__})
            output.close()
            output.join_thread()
        finally:
            os._exit(24)


class NativeProcessDomainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="scheme3-native-domain-")
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.addClassCleanup(close_all_process_grammars)
        cls.output = Path(cls.temporary.name)
        bundle = ROOT / "artifacts/t03/e2e/P6"
        cls.deployment = bundle / "service"
        source = ROOT / "artifacts/t03/source-qwen38-27b"
        artifact = cls.deployment / "tokenizer/mixed_tokenizer.json"
        mapping = bundle / "trusted-bundle/trusted/byte_permutation.json"
        profile = cls.deployment / "tokenizer/grammar_profile.json"
        cls.tokenizer = MixedVllmTokenizer(cls.deployment / "tokenizer")
        cls.stops = set(cls.tokenizer.mixed.control_ids["generation_eos"])
        cls.handles = {}
        for backend in ("xgrammar", "guidance"):
            built = build_grammar(
                source,
                artifact,
                mapping,
                profile,
                "regex",
                "a{2}",
                cls.output,
                backend=backend,
            )
            cls.handles[backend] = built["handle"]
        import tokenizers

        ids = (
            tokenizers.Tokenizer.from_file(str(source / "tokenizer.json"))
            .encode("a", add_special_tokens=False)
            .ids
        )
        assert len(ids) == 1
        cls.token = ids[0]
        cls.environment = patch.dict(
            os.environ,
            {
                "MIXED_GRAMMAR_DIRECTORY": str(cls.output),
                "MIXED_GRAMMAR_DEBUG_VALIDATION": "0",
                "MIXED_GRAMMAR_MAX_THREADS": "1",
                "MIXED_GRAMMAR_RULE_CACHE": "0",
            },
        )
        cls.environment.start()

    @classmethod
    def tearDownClass(cls):
        cls.environment.stop()

    def tearDown(self):
        close_all_process_grammars()
        self.assertEqual(process_worker_counts(), (0, 0))

    def proxy(
        self, backend: str, capacity: int = 4, max_rollback_tokens: int = -1
    ) -> NativeProcessGrammar:
        grammar = NativeProcessGrammar(
            tokenizer=self.tokenizer,
            backend=backend,
            handle=self.handles[backend],
            vocab_size=VOCAB_SIZE,
            stop_token_ids=self.stops,
            scheduler_capacity=capacity,
            max_rollback_tokens=max_rollback_tokens,
        )
        deadline = time.monotonic() + 30
        while not grammar.poll_ready():
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.005)
        return grammar

    def direct(self, backend: str, max_rollback_tokens: int = -1):
        if backend == "xgrammar":
            import xgrammar as xgr
            from vllm.v1.structured_output.backend_xgrammar import XgrammarGrammar

            from mixed_tokenizer.grammar_runtime import MixedGrammarCompiler

            context = MixedGrammarCompiler(self.tokenizer, VOCAB_SIZE).compile_handle(
                self.handles[backend]
            )
            return XgrammarGrammar(
                VOCAB_SIZE,
                xgr.GrammarMatcher(
                    context,
                    override_stop_tokens=list(self.stops),
                    max_rollback_tokens=max_rollback_tokens,
                ),
                context,
            )
        from vllm.v1.structured_output.backend_guidance import Scheme3GuidanceGrammar

        from mixed_tokenizer.lgram_runtime import MixedLLGuidanceCompiler

        matcher = MixedLLGuidanceCompiler(self.tokenizer, VOCAB_SIZE).create_matcher(
            self.handles[backend]
        )
        return Scheme3GuidanceGrammar(matcher, VOCAB_SIZE, frozenset(self.stops))

    def mask(self):
        return torch.full((1, (VOCAB_SIZE + 31) // 32), -1, dtype=torch.int32)

    def assert_same_mask(self, native, proxy):
        expected = self.mask()
        actual = self.mask()
        native.fill_bitmask(expected, 0)
        proxy.fill_bitmask(actual, 0)
        self.assertTrue(torch.equal(expected, actual))

    def test_xgrammar_and_llguidance_match_direct_native_traces(self):
        for backend in ("xgrammar", "guidance"):
            with self.subTest(backend=backend):
                native = self.direct(backend)
                proxy = self.proxy(backend)
                self.addCleanup(proxy.close)
                self.assertNotEqual(proxy.process_id, os.getpid())
                print(
                    json.dumps(
                        {
                            "event": "native_worker_resources",
                            "backend": backend,
                            **proxy.worker_resources,
                        },
                        sort_keys=True,
                    )
                )
                self.assertGreater(proxy.worker_resources["vm_peak_bytes"], 0)
                self.assertEqual(
                    proxy.worker_resources["address_space_limit_bytes"],
                    proxy._settings.address_space_bytes,
                )
                self.assertEqual(proxy.worker_resources["core_limit_bytes"], 0)
                self.assertEqual(
                    proxy.worker_resources["cpu_soft_seconds"],
                    proxy._settings.cpu_seconds,
                )
                self.assert_same_mask(native, proxy)
                self.assertEqual(native.validate_tokens([self.token]), [self.token])
                self.assertEqual(proxy.validate_tokens([self.token]), [self.token])
                self.assertTrue(native.accept_tokens("native", [self.token]))
                self.assertTrue(proxy.accept_tokens("proxy", [self.token]))
                self.assert_same_mask(native, proxy)
                self.assertTrue(native.accept_tokens("native", [self.token]))
                self.assertTrue(proxy.accept_tokens("proxy", [self.token]))
                self.assertEqual(native.is_terminated(), proxy.is_terminated())
                native.rollback(1)
                proxy.rollback(1)
                self.assert_same_mask(native, proxy)
                native.reset()
                proxy.reset()
                self.assert_same_mask(native, proxy)
                self.assertTrue(
                    native.accept_tokens("native", [self.token, self.token])
                )
                self.assertTrue(proxy.accept_tokens("proxy", [self.token, self.token]))
                self.assertEqual(native.is_terminated(), proxy.is_terminated())
                proxy.close()
                self.assertTrue(proxy.cleanup_complete)

    def test_speculative_accept_reject_validate_and_rollback(self):
        other = self.token + 1
        for backend in ("xgrammar", "guidance"):
            with self.subTest(backend=backend):
                native = self.direct(backend, max_rollback_tokens=2)
                proxy = self.proxy(backend, max_rollback_tokens=2)
                self.addCleanup(proxy.close)
                # Full acceptance in validate_tokens must not advance either FSM.
                expected = [self.token, self.token]
                self.assertEqual(native.validate_tokens(expected + [other]), expected)
                self.assertEqual(proxy.validate_tokens(expected + [other]), expected)
                self.assert_same_mask(native, proxy)
                # Partial and full rejection return only the valid draft prefix.
                native.reset()
                proxy.reset()
                self.assertEqual(
                    native.validate_tokens([self.token, other, self.token]),
                    [self.token],
                )
                self.assertEqual(
                    proxy.validate_tokens([self.token, other, self.token]),
                    [self.token],
                )
                self.assertEqual(native.validate_tokens([other, self.token]), [])
                self.assertEqual(proxy.validate_tokens([other, self.token]), [])
                # Accepted draft state can be rolled back and replayed exactly.
                native.reset()
                proxy.reset()
                initial_native = self.mask()
                initial_proxy = self.mask()
                native.fill_bitmask(initial_native, 0)
                proxy.fill_bitmask(initial_proxy, 0)
                self.assertTrue(native.accept_tokens("native", expected))
                self.assertTrue(proxy.accept_tokens("proxy", expected))
                native.rollback(2)
                proxy.rollback(2)
                replay_native = self.mask()
                replay_proxy = self.mask()
                native.fill_bitmask(replay_native, 0)
                proxy.fill_bitmask(replay_proxy, 0)
                self.assertTrue(torch.equal(initial_native, replay_native))
                self.assertTrue(torch.equal(initial_proxy, replay_proxy))
                self.assertTrue(native.accept_tokens("native-replay", expected))
                self.assertTrue(proxy.accept_tokens("proxy-replay", expected))
                self.assertEqual(native.is_terminated(), proxy.is_terminated())
                proxy.close()
                self.assertTrue(proxy.cleanup_complete)

    def test_fatal_signals_kill_only_failed_generation_and_peer_survives(self):
        for backend in ("xgrammar", "guidance"):
            with self.subTest(backend=backend):
                peer = self.proxy(backend)
                for fatal_signal in (signal.SIGILL, signal.SIGSEGV, signal.SIGKILL):
                    with self.subTest(backend=backend, signal=fatal_signal):
                        victim = self.proxy(backend)
                        parent_pid = os.getpid()
                        os.kill(victim.process_id, fatal_signal)
                        with self.assertRaises(NativeProcessError):
                            victim.accept_tokens("victim", [self.token])
                        self.assertEqual(os.getpid(), parent_pid)
                        self.assertEqual(victim.worker_exitcode, -fatal_signal)
                        self.assertTrue(victim.cleanup_complete)
                        self.assertEqual(
                            peer.validate_tokens([self.token]), [self.token]
                        )
                        self.assertFalse(peer._failed)
                peer.close()

    def test_stopped_startup_is_killed_at_the_outer_deadline(self):
        with patch.dict(os.environ, {"MIXED_GRAMMAR_WORKER_STARTUP_DEADLINE_S": "0.3"}):
            victim = NativeProcessGrammar(
                tokenizer=self.tokenizer,
                backend="xgrammar",
                handle=self.handles["xgrammar"],
                vocab_size=VOCAB_SIZE,
                stop_token_ids=self.stops,
                scheduler_capacity=1,
            )
        os.kill(victim.process_id, signal.SIGSTOP)
        started = time.monotonic()
        with self.assertRaises(TimeoutError):
            while not victim.poll_ready():
                time.sleep(0.005)
        self.assertLess(time.monotonic() - started, 5)
        self.assertEqual(victim.worker_exitcode, -signal.SIGKILL)
        self.assertTrue(victim.cleanup_complete)

    def test_stopped_worker_times_out_reaps_and_fill_is_stop_only(self):
        with patch.dict(os.environ, {"MIXED_GRAMMAR_WORKER_CALL_DEADLINE_S": "0.2"}):
            victim = self.proxy("xgrammar")
        os.kill(victim.process_id, signal.SIGSTOP)
        started = time.monotonic()
        with self.assertRaises(TimeoutError):
            victim.accept_tokens("victim", [self.token])
        elapsed = time.monotonic() - started
        self.assertGreaterEqual(elapsed, 0.15)
        self.assertLess(elapsed, 5)
        self.assertEqual(victim.worker_exitcode, -signal.SIGKILL)
        self.assertTrue(victim.cleanup_complete)

        bitmask = self.mask()
        victim.fill_bitmask(bitmask, 0)
        expected = torch.zeros_like(bitmask)
        for token in self.stops:
            expected[0, token // 32] |= 1 << (token % 32)
        self.assertTrue(torch.equal(bitmask, expected))
        with self.assertRaises(TimeoutError):
            victim.accept_tokens("late", [self.token])

    def test_wrong_epoch_sequence_operation_status_and_eof_are_fatal(self):
        base = {
            "protocol": 1,
            "epoch": "e" * 32,
            "sequence": 1,
            "operation": "accept",
            "status": "ok",
            "payload": {},
        }
        cases = (
            base | {"epoch": "f" * 32},
            base | {"sequence": 2},
            base | {"operation": "fill"},
            base | {"status": "invalid"},
            None,
        )
        for response in cases:
            with self.subTest(response=response):
                context = multiprocessing.get_context("spawn")
                command, writer = context.Pipe(duplex=True)
                sentinel, death_sender = context.Pipe(duplex=False)
                proxy = object.__new__(NativeProcessGrammar)
                proxy._epoch = "e" * 32
                proxy._process = SimpleNamespace(
                    pid=None,
                    sentinel=sentinel.fileno(),
                    is_alive=lambda: False,
                    exitcode=None,
                )
                proxy._command = command
                proxy._death_sender = death_sender
                proxy._terminate_lock = threading.Lock()
                proxy._released = False
                proxy._closed = False
                proxy._failed = False
                proxy._failure = None
                proxy.cleanup_complete = False
                try:
                    if response is None:
                        writer.close()
                    else:
                        writer.send_bytes(json.dumps(response).encode())
                    with self.assertRaises(NativeProcessError):
                        proxy._response(1, "accept", time.monotonic() + 1)
                    self.assertTrue(proxy._failed)
                    self.assertTrue(proxy.cleanup_complete)
                finally:
                    writer.close()
                    sentinel.close()

    def test_parent_death_kills_worker_without_python_finalizers(self):
        context = multiprocessing.get_context("spawn")
        output = context.Queue()
        parent = context.Process(
            target=_abandoning_parent,
            args=(
                {
                    "tokenizer_directory": str(self.deployment / "tokenizer"),
                    "backend": "xgrammar",
                    "handle": self.handles["xgrammar"],
                    "stops": list(self.stops),
                },
                output,
            ),
        )
        parent.start()
        worker_pid = None
        try:
            result = output.get(timeout=60)
            self.assertNotIn("error_type", result)
            worker_pid = result["pid"]
            parent.join(timeout=30)
            self.assertEqual(parent.exitcode, 23)
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                try:
                    state = Path(f"/proc/{worker_pid}/stat").read_text().split()[2]
                    if state == "Z":
                        break
                except FileNotFoundError:
                    break
                time.sleep(0.02)
            else:
                self.fail("orphaned native worker survived its frontend parent")
        finally:
            if parent.is_alive():
                parent.kill()
                parent.join(timeout=5)
            output.close()
            output.join_thread()
            if worker_pid is not None:
                try:
                    os.kill(worker_pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

    def test_pending_plus_live_cap_admission_has_a_deadline(self):
        first = self.proxy("xgrammar", capacity=1)
        self.assertEqual(process_worker_counts(), (1, 1))
        with patch.dict(
            os.environ,
            {
                "MIXED_GRAMMAR_WORKER_MAX_PROCESSES": "1",
                "MIXED_GRAMMAR_WORKER_STARTUP_DEADLINE_S": "0.2",
            },
        ):
            started = time.monotonic()
            with self.assertRaises(TimeoutError):
                NativeProcessGrammar(
                    tokenizer=self.tokenizer,
                    backend="xgrammar",
                    handle=self.handles["xgrammar"],
                    vocab_size=VOCAB_SIZE,
                    stop_token_ids=self.stops,
                    scheduler_capacity=1,
                )
            self.assertLess(time.monotonic() - started, 2)
            self.assertEqual(process_worker_counts(), (1, 1))
            first.close()
            self.assertEqual(process_worker_counts(), (0, 0))


if __name__ == "__main__":
    unittest.main()
