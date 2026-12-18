"""Stage-3 trusted selection and deployed dual-backend integration tests."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import types
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock, patch

from vllm.config.structured_outputs import StructuredOutputsConfig
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.structured_output import StructuredOutputManager, backend_guidance
from vllm.v1.structured_output.backend_types import StructuredOutputOptions
from vllm.v1.structured_output.request import StructuredOutputRequest

from mixed_tokenizer.codec import canonical_json
from mixed_tokenizer.grammar_build import (
    XGrammarCapabilityError,
    build_grammar,
    validate_source_schema,
)
from mixed_tokenizer.grammar_options import normalize_frontend_options
from mixed_tokenizer.grammar_runtime import validate_mixed_handle
from mixed_tokenizer.llguidance_build import (
    serialize_llguidance_grammar,
    validate_source_nesting,
)

MGRAM = "mgram_" + "a" * 64
LGRAM = "lgram_" + "b" * 64
PATHS = (Path("source"), Path("artifact"), Path("map"), Path("profile"))


def _params(handle: str) -> SamplingParams:
    return SamplingParams(
        structured_outputs=StructuredOutputsParams(serialized_grammar_handle=handle)
    )


def _config(backend: str = "auto", reasoner: str = "") -> StructuredOutputsConfig:
    return StructuredOutputsConfig(backend=backend, reasoning_parser=reasoner)


def _tokenizer():
    return types.SimpleNamespace(
        mixed=types.SimpleNamespace(
            control_ids={"tokenizer_eos": [5], "generation_eos": [5, 6]}
        )
    )


class TrustedSelectionTests(unittest.TestCase):
    def test_auto_success_never_calls_guidance(self):
        expected = {"backend": "xgrammar", "handle": MGRAM}
        with (
            patch(
                "mixed_tokenizer.grammar_build._build_xgrammar_grammar",
                return_value=expected,
            ) as xg,
            patch("mixed_tokenizer.llguidance_build.build_llguidance_grammar") as llg,
        ):
            result = build_grammar(*PATHS, "regex", "a+", Path("out"), backend="auto")
        self.assertIs(result, expected)
        xg.assert_called_once()
        self.assertTrue(xg.call_args.kwargs["auto_select"])
        llg.assert_not_called()

    def test_auto_falls_back_only_for_typed_capability(self):
        expected = {"backend": "guidance", "handle": LGRAM}
        with (
            patch(
                "mixed_tokenizer.grammar_build._build_xgrammar_grammar",
                side_effect=XGrammarCapabilityError("capture-metadata"),
            ),
            patch(
                "mixed_tokenizer.llguidance_build.build_llguidance_grammar",
                return_value=expected,
            ) as llg,
        ):
            result = build_grammar(*PATHS, "regex", "a+", Path("out"), backend="auto")
        self.assertIs(result, expected)
        self.assertEqual(llg.call_count, 1)
        self.assertEqual(llg.call_args.kwargs["selection"], "auto_fallback")
        self.assertEqual(llg.call_args.kwargs["fallback_reason"], "capture-metadata")

    def test_generic_failures_and_explicit_xgrammar_never_fall_back(self):
        for error in (ValueError("bad input"), RuntimeError("internal")):
            with (
                self.subTest(error=type(error).__name__),
                patch(
                    "mixed_tokenizer.grammar_build._build_xgrammar_grammar",
                    side_effect=error,
                ),
                patch(
                    "mixed_tokenizer.llguidance_build.build_llguidance_grammar"
                ) as llg,
                self.assertRaises(type(error)),
            ):
                build_grammar(*PATHS, "regex", "a+", Path("out"), backend="auto")
            llg.assert_not_called()
        with (
            patch(
                "mixed_tokenizer.grammar_build._build_xgrammar_grammar",
                side_effect=XGrammarCapabilityError("known"),
            ),
            patch("mixed_tokenizer.llguidance_build.build_llguidance_grammar") as llg,
            self.assertRaises(XGrammarCapabilityError),
        ):
            build_grammar(*PATHS, "regex", "a+", Path("out"))
        llg.assert_not_called()

    def test_explicit_guidance_never_tries_xgrammar(self):
        expected = {"backend": "guidance", "handle": LGRAM}
        with (
            patch("mixed_tokenizer.grammar_build._build_xgrammar_grammar") as xg,
            patch(
                "mixed_tokenizer.llguidance_build.build_llguidance_grammar",
                return_value=expected,
            ) as llg,
        ):
            result = build_grammar(
                *PATHS, "json_schema", {}, Path("out"), backend="guidance"
            )
        self.assertIs(result, expected)
        xg.assert_not_called()
        self.assertEqual(llg.call_args.kwargs.get("selection", "explicit"), "explicit")
        for backend in ("auto", "guidance"):
            with self.subTest(backend=backend), self.assertRaises(ValueError):
                build_grammar(
                    *PATHS,
                    "regex",
                    "a+",
                    Path("out"),
                    backend=backend,
                    diagnostic_only=True,
                )


class SourceNestingTests(unittest.TestCase):
    @staticmethod
    def nested(depth: int):
        value = 0
        for _ in range(depth):
            value = {"x": value}
        return value

    def test_both_trusted_builders_share_json_and_structural_boundaries(self):
        for kind, limit in (("json_schema", 64), ("structural_tag", 80)):
            for validator in (validate_source_schema, validate_source_nesting):
                for depth in (limit - 1, limit):
                    with self.subTest(
                        validator=validator.__name__, kind=kind, depth=depth
                    ):
                        validator(kind, self.nested(depth))
                with (
                    self.subTest(
                        validator=validator.__name__, kind=kind, depth=limit + 1
                    ),
                    self.assertRaises(VLLMValidationError),
                ):
                    validator(kind, self.nested(limit + 1))

    def test_deep_and_malformed_strings_fail_before_native_conversion(self):
        deep = "[" * 2000 + "0" + "]" * 2000
        for validator in (validate_source_schema, validate_source_nesting):
            with (
                self.subTest(validator=validator.__name__),
                self.assertRaises(VLLMValidationError),
            ):
                validator("json_schema", deep)
        with (
            patch("llguidance.LLMatcher.grammar_from_json_schema") as native,
            self.assertRaises(VLLMValidationError),
        ):
            serialize_llguidance_grammar(
                "json_schema",
                self.nested(65),
                normalize_frontend_options("json_schema"),
            )
        native.assert_not_called()


class ConcurrentPublicationTests(unittest.TestCase):
    def test_identical_concurrent_publication_is_idempotent_for_both_formats(self):
        from mixed_tokenizer import grammar_build, llguidance_build

        envelope = {"payload": {"value": 1}, "sha256": "a" * 64}
        prepared = b'{"format":"llguidance-mixed-prepared-grammar-v1"}'
        cases = (
            (
                "mgram",
                grammar_build._publish_mgram,
                grammar_build._write_new,
                "mixed_tokenizer.grammar_build._write_new",
                envelope,
                canonical_json(envelope),
                {"different": True},
            ),
            (
                "lgram",
                llguidance_build._publish_lgram,
                llguidance_build._write_new_bytes,
                "mixed_tokenizer.llguidance_build._write_new_bytes",
                prepared,
                prepared,
                prepared + b" ",
            ),
        )
        for name, publish, original, target, value, expected, different in cases:
            with self.subTest(backend=name), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "artifact.json"
                barrier = threading.Barrier(2)

                def synchronized(*args, barrier=barrier, original=original):
                    barrier.wait(timeout=10)
                    return original(*args)

                with (
                    patch(target, new=synchronized),
                    ThreadPoolExecutor(max_workers=2) as executor,
                ):
                    futures = [executor.submit(publish, path, value) for _ in range(2)]
                    for future in futures:
                        future.result(timeout=15)
                self.assertEqual(path.read_bytes(), expected)
                with self.assertRaises(ValueError):
                    publish(path, different)


class TrustedFrontendOptionTests(unittest.TestCase):
    def test_guidance_rejects_semantic_options_it_cannot_reproduce(self):
        for options in (
            {"indent": 2},
            {"any_order": True},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                serialize_llguidance_grammar(
                    "json_schema",
                    {"type": "object"},
                    normalize_frontend_options("json_schema", options),
                )

    def test_json_strings_use_the_same_native_frontends(self):
        schema = json.dumps({"type": "number", "multipleOf": 0.25})
        serialized = serialize_llguidance_grammar(
            "json_schema",
            schema,
            normalize_frontend_options("json_schema"),
        )
        self.assertIn("multipleOf", serialized)
        structural = json.dumps(
            {
                "triggers": ["<tool>"],
                "structures": [
                    {
                        "begin": "<tool>",
                        "schema": {"type": "object"},
                        "end": "</tool>",
                    }
                ],
            }
        )
        serialized = serialize_llguidance_grammar("structural_tag", structural, {})
        self.assertIn("<tool>", serialized)
        self.assertIn("%json", serialized)


class HandleRoutingTests(unittest.TestCase):
    def test_prefix_dispatch_returns_canonical_backend(self):
        registry = MagicMock()
        with patch(
            "mixed_tokenizer.grammar_runtime._artifact_registry",
            return_value=registry,
        ) as xg:
            self.assertEqual(validate_mixed_handle(object(), MGRAM), "xgrammar")
        xg.assert_called_once()
        registry.snapshot.assert_called_once()
        with patch("mixed_tokenizer.lgram_runtime.validate_lgram_handle") as validate:
            self.assertEqual(validate_mixed_handle(object(), LGRAM), "guidance")
        validate.assert_called_once()
        for handle in ("", "other_" + "a" * 64, None):
            with self.subTest(handle=handle), self.assertRaises(ValueError):
                validate_mixed_handle(object(), handle)


class SamplingRoutingTests(unittest.TestCase):
    def _validate(self, handle: str, selected: str, configured: str):
        calls = []
        module = types.ModuleType("mixed_tokenizer.grammar_runtime")

        def validate(tokenizer, value):
            calls.append(value)
            return selected

        module.validate_mixed_handle = validate
        params = _params(handle)
        with patch.dict(sys.modules, {module.__name__: module}):
            params._validate_structured_outputs(
                types.SimpleNamespace(is_diffusion=False),
                _config(configured),
                _tokenizer(),
            )
        self.assertEqual(calls, [handle])
        self.assertEqual(params.structured_outputs._backend, selected)
        self.assertEqual(
            params.structured_outputs._backend_was_auto, configured == "auto"
        )
        return params

    def test_auto_and_matching_explicit_matrix(self):
        for handle, backend in ((MGRAM, "xgrammar"), (LGRAM, "guidance")):
            for configured in ("auto", backend):
                with self.subTest(handle=handle, configured=configured):
                    self._validate(handle, backend, configured)

    def test_mismatch_disallowed_backends_and_reuse_fail_closed(self):
        for handle, selected, configured in (
            (MGRAM, "xgrammar", "guidance"),
            (LGRAM, "guidance", "xgrammar"),
        ):
            with (
                self.subTest(configured=configured),
                self.assertRaisesRegex(VLLMValidationError, "disagree"),
            ):
                self._validate(handle, selected, configured)
        for configured in ("outlines", "lm-format-enforcer"):
            module = types.ModuleType("mixed_tokenizer.grammar_runtime")
            module.validate_mixed_handle = MagicMock(
                side_effect=AssertionError("fallback validator must be unreachable")
            )
            with (
                self.subTest(configured=configured),
                patch.dict(sys.modules, {module.__name__: module}),
                self.assertRaises(VLLMValidationError),
            ):
                _params(MGRAM)._validate_structured_outputs(
                    types.SimpleNamespace(is_diffusion=False),
                    _config(configured),
                    _tokenizer(),
                )
            module.validate_mixed_handle.assert_not_called()
        params = self._validate(MGRAM, "xgrammar", "auto")
        params.structured_outputs.serialized_grammar_handle = LGRAM
        module = types.ModuleType("mixed_tokenizer.grammar_runtime")
        module.validate_mixed_handle = lambda tokenizer, handle: "guidance"
        with (
            patch.dict(sys.modules, {module.__name__: module}),
            self.assertRaisesRegex(VLLMValidationError, "cannot change"),
        ):
            params._validate_structured_outputs(
                types.SimpleNamespace(is_diffusion=False),
                _config("auto"),
                _tokenizer(),
            )


class _FakeMatcher:
    def __init__(self):
        self.calls = []
        self.stopped = False

    def is_error(self):
        return False

    def is_stopped(self):
        return self.stopped

    def consume_tokens(self, tokens):
        self.calls.append(("consume", list(tokens)))
        return True

    def validate_tokens(self, tokens):
        self.calls.append(("validate", list(tokens)))
        return len(tokens)

    def rollback(self, count):
        self.calls.append(("rollback", count))

    def reset(self):
        self.calls.append(("reset",))


class GuidanceAdapterTests(unittest.TestCase):
    def test_mixed_guidance_uses_prepared_dispatch_and_exact_stops(self):
        compiler = types.SimpleNamespace(matchers=[], eos_token_ids=frozenset({5}))

        def create(handle):
            matcher = _FakeMatcher()
            compiler.matchers.append((handle, matcher))
            return matcher

        compiler.create_deployed_matcher = create
        compiler.create_matcher = lambda handle: (_ for _ in ()).throw(
            AssertionError("strict exact matcher must not be used for deployed dispatch")
        )
        engine = types.SimpleNamespace(
            structured_outputs_config=_config("auto"),
            speculative_config=None,
            model_config=types.SimpleNamespace(
                try_get_generation_config=lambda: {"eos_token_id": [5, 6]}
            ),
        )
        bitmask_calls = []

        def allocate(rows, width):
            bitmask_calls.append((rows, width))
            return (rows, width)

        torch_stub = types.SimpleNamespace(
            allocate_token_bitmask=allocate,
            fill_next_token_bitmask=lambda matcher, mask, index: matcher.calls.append(
                ("mask", mask, index)
            ),
        )
        with (
            patch(
                "mixed_tokenizer.lgram_runtime.MixedLLGuidanceCompiler",
                return_value=compiler,
            ),
            patch.object(
                backend_guidance,
                "serialize_guidance_grammar",
                side_effect=AssertionError("native serializer must not run"),
            ),
            patch.object(backend_guidance, "llguidance_torch", torch_stub),
        ):
            backend = backend_guidance.GuidanceBackend(engine, _tokenizer(), 64)
            self.assertIsNone(backend.ll_tokenizer)
            stops = {5, 6}
            first = backend.compile_grammar(
                StructuredOutputOptions.SERIALIZED_GRAMMAR, LGRAM, stops
            )
            second = backend.compile_grammar(
                StructuredOutputOptions.SERIALIZED_GRAMMAR, LGRAM, stops
            )
            self.assertIsNot(first.ll_matcher, second.ll_matcher)
            self.assertEqual(backend.allocate_token_bitmask(2), (2, 64))
            first.fill_bitmask("bitmask", 0)
            self.assertEqual(first.validate_tokens([7]), [7])
            self.assertTrue(first.accept_tokens("request", [7]))
            first.rollback(1)
            first.reset()
            self.assertIn(("mask", "bitmask", 0), first.ll_matcher.calls)
            with self.assertRaises(VLLMValidationError):
                backend.compile_grammar(
                    StructuredOutputOptions.SERIALIZED_GRAMMAR, LGRAM, {5}
                )
            with self.assertRaises(VLLMValidationError):
                backend.compile_grammar(
                    StructuredOutputOptions.SERIALIZED_GRAMMAR, MGRAM, stops
                )
        self.assertEqual(bitmask_calls, [(2, 64)])
        self.assertEqual([handle for handle, _ in compiler.matchers], [LGRAM, LGRAM])

    def test_matcher_errors_are_request_failures_not_success_or_engine_errors(self):
        matcher = _FakeMatcher()
        matcher.stopped = True
        matcher.is_error = lambda: True
        grammar = backend_guidance.Scheme3GuidanceGrammar(
            matcher, 64, frozenset({5, 6})
        )
        self.assertFalse(grammar.accept_tokens("request", [6]))
        self.assertEqual(grammar.validate_tokens([7]), [])
        self.assertFalse(grammar.terminated)
        self.assertEqual(matcher.calls, [])
        grammar.rollback(1)
        grammar.reset()
        torch_calls = []
        torch_stub = types.SimpleNamespace(
            fill_next_token_bitmask=lambda *args: torch_calls.append(args)
        )
        grammar.printed_error = False
        with (
            patch.object(backend_guidance, "llguidance_torch", torch_stub),
            patch.object(backend_guidance.logger, "warning") as warning,
        ):
            grammar.fill_bitmask("bitmask", 0)
            grammar.fill_bitmask("bitmask", 0)
        self.assertEqual(len(torch_calls), 2)
        warning.assert_called_once()

    def test_consume_and_validate_rejections_return_failure(self):
        for operation in ("consume", "validate"):
            matcher = _FakeMatcher()
            matcher.error = False
            matcher.is_error = lambda matcher=matcher: matcher.error

            def reject(tokens, matcher=matcher, operation=operation):
                matcher.calls.append((operation, list(tokens)))
                matcher.error = True
                matcher.stopped = True
                return False if operation == "consume" else 0

            if operation == "consume":
                matcher.consume_tokens = reject
            else:
                matcher.validate_tokens = reject
            grammar = backend_guidance.Scheme3GuidanceGrammar(
                matcher, 64, frozenset({5, 6})
            )
            with self.subTest(operation=operation):
                if operation == "consume":
                    self.assertFalse(grammar.accept_tokens("request", [7]))
                else:
                    self.assertEqual(grammar.validate_tokens([7]), [])
                self.assertTrue(matcher.error)

    def test_normal_stopped_eos_tracks_rollback_lag_and_reset(self):
        matcher = _FakeMatcher()
        matcher.stopped = True
        grammar = backend_guidance.Scheme3GuidanceGrammar(
            matcher, 64, frozenset({5, 6})
        )
        self.assertTrue(grammar.accept_tokens("request", [6]))
        self.assertTrue(grammar.is_terminated())
        self.assertEqual(grammar.rollback_lag, 1)
        grammar.rollback(1)
        self.assertIn(("rollback", 0), matcher.calls)
        self.assertFalse(grammar.is_terminated())
        grammar.accept_tokens("request", [6])
        grammar.reset()
        self.assertFalse(grammar.is_terminated())
        self.assertEqual(grammar.rollback_lag, 0)


class _FakeBackend:
    def __init__(self, fail_compile: bool = False):
        self.calls = []
        self.fail_compile = fail_compile
        self.destroyed = False

    def compile_grammar(self, request_type, grammar_spec, stop_token_ids=None):
        self.calls.append(grammar_spec)
        if self.fail_compile:
            raise RuntimeError("compile failed")
        return object()

    def destroy(self):
        self.destroyed = True


class _ImmediateExecutor:
    def submit(self, function, *args):
        future = Future()
        try:
            future.set_result(function(*args))
        except Exception as error:  # noqa: BLE001 - mirror Future exception behavior
            future.set_exception(error)
        return future


class _QueuedExecutor:
    def __init__(self):
        self.pending = []

    def submit(self, function, *args):
        future = Future()
        self.pending.append((future, function, args))
        return future

    def run_all(self):
        while self.pending:
            future, function, args = self.pending.pop(0)
            if not future.set_running_or_notify_cancel():
                continue
            try:
                future.set_result(function(*args))
            except Exception as error:  # noqa: BLE001 - mirror executor behavior
                future.set_exception(error)


def _request(handle: str, backend: str):
    params = _params(handle)
    params.structured_outputs._backend = backend
    params._all_stop_token_ids.update({5, 6})
    struct_request = StructuredOutputRequest.from_sampling_params(params)
    assert struct_request is not None
    return types.SimpleNamespace(
        request_id=handle[:12],
        sampling_params=params,
        structured_output_request=struct_request,
    )


def _manager(asynchronous: bool = False):
    manager = StructuredOutputManager.__new__(StructuredOutputManager)
    manager.backend = None
    manager._mixed_backend = None
    manager.tokenizer = _tokenizer()
    manager.vllm_config = types.SimpleNamespace(
        model_config=types.SimpleNamespace(
            get_vocab_size=lambda: 64, skip_tokenizer_init=True
        )
    )
    manager._use_async_grammar_compilation = asynchronous
    manager.executor = _ImmediateExecutor()
    manager.fill_bitmask_parallel_threshold = 128
    manager.vllm_config.scheduler_config = types.SimpleNamespace(max_num_seqs=1)
    return manager


class ManagerLockTests(unittest.TestCase):
    def test_first_valid_backend_locks_both_directions(self):
        for first, second, first_handle, second_handle in (
            ("xgrammar", "guidance", MGRAM, LGRAM),
            ("guidance", "xgrammar", LGRAM, MGRAM),
        ):
            manager = _manager()
            backend = _FakeBackend()
            other = _FakeBackend()
            with (
                self.subTest(first=first),
                patch(
                    "vllm.v1.structured_output.XgrammarBackend",
                    return_value=backend if first == "xgrammar" else other,
                ) as xg,
                patch(
                    "vllm.v1.structured_output.GuidanceBackend",
                    return_value=backend if first == "guidance" else other,
                ) as guidance,
            ):
                first_request = _request(first_handle, first)
                manager.grammar_init(first_request)
                self.assertEqual(manager._mixed_backend, first)
                self.assertIsNotNone(
                    first_request.structured_output_request._grammar_wait_deadline
                )
                manager.grammar_init(_request(first_handle, first))
                self.assertEqual(backend.calls, [first_handle, first_handle])
                manager.grammar_init(_request(second_handle, second))
                self.assertEqual(other.calls, [])
                self.assertEqual(xg.call_count + guidance.call_count, 1)
                mismatch = _request(second_handle, second)
                manager.grammar_init(mismatch)
                self.assertIsInstance(
                    mismatch.structured_output_request.grammar, ValueError
                )

    def test_constructor_failure_does_not_lock_and_compile_failure_does_not_unlock(
        self,
    ):
        manager = _manager()
        with (
            patch(
                "vllm.v1.structured_output.XgrammarBackend",
                side_effect=RuntimeError("constructor failed"),
            ),
            self.assertRaises(RuntimeError),
        ):
            manager.grammar_init(_request(MGRAM, "xgrammar"))
        self.assertIsNone(manager.backend)
        self.assertIsNone(manager._mixed_backend)
        backend = _FakeBackend(fail_compile=True)
        with patch("vllm.v1.structured_output.GuidanceBackend", return_value=backend):
            request = _request(LGRAM, "guidance")
            manager.grammar_init(request)
            self.assertEqual(manager._mixed_backend, "guidance")
            self.assertIsInstance(
                request.structured_output_request.grammar, RuntimeError
            )
            other = _request(MGRAM, "xgrammar")
            manager.grammar_init(other)
            self.assertIsInstance(other.structured_output_request.grammar, ValueError)
        self.assertEqual(manager._mixed_backend, "guidance")
        manager.clear_backend()
        self.assertIsNone(manager.backend)
        self.assertIsNone(manager._mixed_backend)
        self.assertTrue(backend.destroyed)

    def test_queued_async_requests_cannot_switch_before_first_compile_finishes(self):
        manager = _manager(asynchronous=True)
        manager.executor = _QueuedExecutor()
        backend = _FakeBackend()
        with patch("vllm.v1.structured_output.XgrammarBackend", return_value=backend):
            first = _request(MGRAM, "xgrammar")
            second = _request(LGRAM, "guidance")
            manager.grammar_init(first)
            manager.grammar_init(second)
            self.assertEqual(len(manager.executor.pending), 2)
            self.assertIsNone(first.structured_output_request.grammar)
            manager.executor.run_all()
        self.assertIsNotNone(first.structured_output_request.grammar)
        self.assertIsInstance(second.structured_output_request.grammar, ValueError)
        self.assertEqual(backend.calls, [MGRAM])

    def test_clear_backend_waits_for_real_inflight_async_compile(self):
        manager = _manager(asynchronous=True)
        manager.executor = ThreadPoolExecutor(max_workers=1)
        manager.vllm_config.model_config.skip_tokenizer_init = False
        started = threading.Event()
        release = threading.Event()
        self.addCleanup(release.set)

        class BlockingBackend(_FakeBackend):
            def compile_grammar(self, *args, **kwargs):
                started.set()
                if not release.wait(timeout=10):
                    raise RuntimeError("test compile timed out")
                return super().compile_grammar(*args, **kwargs)

        backend = BlockingBackend()
        with patch("vllm.v1.structured_output.XgrammarBackend", return_value=backend):
            request = _request(MGRAM, "xgrammar")
            manager.grammar_init(request)
            self.assertTrue(started.wait(timeout=2))
            clearer = threading.Thread(target=manager.clear_backend)
            clearer.start()
            clearer.join(timeout=0.05)
            self.assertTrue(clearer.is_alive())
            release.set()
            clearer.join(timeout=5)
            self.assertFalse(clearer.is_alive())
            self.assertIsNotNone(request.structured_output_request.grammar)
        self.assertTrue(backend.destroyed)
        self.assertIsNone(manager._mixed_backend)

    def test_async_mismatch_is_request_future_error(self):
        manager = _manager(asynchronous=True)
        with patch(
            "vllm.v1.structured_output.XgrammarBackend", return_value=_FakeBackend()
        ):
            manager.grammar_init(_request(MGRAM, "xgrammar"))
        request = _request(LGRAM, "guidance")
        manager.grammar_init(request)
        self.assertIsInstance(request.structured_output_request.grammar, ValueError)


if __name__ == "__main__":
    unittest.main(verbosity=2)
