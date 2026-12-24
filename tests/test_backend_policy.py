"""Per-request edge routing and concrete cloud-backend policy tests."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from mixed_tokenizer.grammar_build import XGrammarCapabilityError
from mixed_tokenizer.grammar_options import (
    EXACT_GUIDANCE_SEMANTICS,
    RELAXED_GUIDANCE_SEMANTICS,
)
from mixed_tokenizer.grammar_runtime import validate_mixed_handle
from mixed_tokenizer.lgram_runtime import (
    LGRAM_FORMAT,
    LGRAM_RELAXED_FORMAT,
    MixedLLGuidanceCompiler,
)
from mixed_tokenizer.process_runtime import NativeProcessGrammar
from mixed_tokenizer.trusted_constraints import (
    CompilationRoute,
    GrammarSpec,
    TrustedGrammarFactory,
)
from mixed_tokenizer.trusted_thinking import (
    _with_token_markers,
    native_thinking_response_spec,
)


def _round_trip(value):
    return value


def _remote_capability_error():
    raise XGrammarCapabilityError("remote-capability")


def _blocked_compile():
    while True:
        time.sleep(60)


def _process_id():
    return os.getpid()


class PersistentCompilationTests(unittest.TestCase):
    def test_worker_reuses_its_process_for_independent_builds(self):
        from mixed_tokenizer.trusted_constraints import _IsolatedCompiler

        worker = _IsolatedCompiler()
        self.addCleanup(worker.close)

        first = worker.run(_process_id, (), 10)
        second = worker.run(_process_id, (), 10)

        self.assertEqual(first, second)

    def test_timed_out_worker_is_killed_and_replaced(self):
        from mixed_tokenizer.trusted_constraints import (
            GrammarCompilationTimeoutError,
            _IsolatedCompiler,
        )

        worker = _IsolatedCompiler()
        self.addCleanup(worker.close)
        first = worker.run(_process_id, (), 10)
        with self.assertRaises(GrammarCompilationTimeoutError):
            worker.run(_blocked_compile, (), 0.2)

        self.assertNotEqual(worker.run(_process_id, (), 10), first)


class IsolatedCompilationTests(unittest.TestCase):
    def test_result_and_auto_capability_error_cross_process_boundary(self):
        from mixed_tokenizer.trusted_constraints import _run_isolated

        self.assertEqual(_run_isolated(_round_trip, ("result",), 10), "result")
        with self.assertRaises(XGrammarCapabilityError) as error:
            _run_isolated(_remote_capability_error, (), 10)
        self.assertEqual(error.exception.reason, "remote-capability")

    def test_blocked_compile_is_killed_and_next_compile_can_run(self):
        from mixed_tokenizer.trusted_constraints import (
            GrammarCompilationTimeoutError,
            _run_isolated,
        )

        started = time.monotonic()
        with self.assertRaises(GrammarCompilationTimeoutError):
            _run_isolated(_blocked_compile, (), 0.2)
        self.assertLess(time.monotonic() - started, 10)
        self.assertEqual(_run_isolated(_round_trip, ("recovered",), 10), "recovered")


class BackendPolicyTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="backend-policy-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.calls = []

        def fake_build(*args, backend, guidance_semantics, **kwargs):
            source = args[5]
            marker = source["id"]
            self.calls.append((marker, backend, guidance_semantics))
            if backend == "xgrammar" and marker.startswith("fallback"):
                raise XGrammarCapabilityError("test-capability")
            if backend == "guidance" and marker == "fallback-lg-error":
                raise RuntimeError("guidance failure")
            if marker == "internal-error":
                raise RuntimeError("internal failure")
            if marker == "value-error":
                raise ValueError("invalid source")
            identity = json.dumps(
                [marker, backend, guidance_semantics], separators=(",", ":")
            ).encode()
            prefix = "mgram_" if backend == "xgrammar" else "lgram_"
            return {
                "backend": backend,
                "handle": prefix + hashlib.sha256(identity).hexdigest(),
                "selection": "explicit",
                "prepare_and_export_seconds": 0.0,
            }

        self.fake_build = fake_build

    def factory(self, backend="auto"):
        factory = TrustedGrammarFactory(
            source_dir=self.root / "source",
            artifact=self.root / "artifact",
            trusted_map=self.root / "map",
            profile=self.root / "profile",
            output_dir=self.root / "output",
            backend=backend,
        )
        context = SimpleNamespace(
            identity="test-context",
            source_dir=self.root / "source",
            artifact=self.root / "artifact",
            trusted_map=self.root / "map",
        )
        patcher = patch.object(factory, "_current_context", return_value=context)
        patcher.start()
        self.addCleanup(patcher.stop)
        return factory

    def compile(self, factory, marker="plain", semantics=None, route=None):
        return factory.compile(
            GrammarSpec("json_schema", {"id": marker}, semantics=semantics),
            route=route,
        )

    def test_isolated_deadline_applies_only_to_cold_builds(self):
        factory = self.factory("xgrammar")
        factory.compile_timeout_s = 12.5
        spec = GrammarSpec("json_schema", {"id": "isolated"})
        built = {
            "backend": "xgrammar",
            "handle": "mgram_" + "0" * 64,
            "prepare_and_export_seconds": 0.0,
        }
        with (
            patch("mixed_tokenizer.trusted_constraints._IsolatedCompiler") as compiler,
            patch(
                "mixed_tokenizer.trusted_constraints.build_grammar",
                return_value=built,
            ) as local,
        ):
            compiler.return_value.run.return_value = built
            factory.compile(spec)
            factory.compile(spec)

        compiler.assert_called_once_with()
        compiler.return_value.run.assert_called_once()
        self.assertLessEqual(compiler.return_value.run.call_args.args[2], 12.5)
        local.assert_not_called()

    def test_factory_reuses_one_worker_for_different_cold_builds(self):
        factory = self.factory("xgrammar")
        factory.compile_timeout_s = 30
        built = {
            "backend": "xgrammar",
            "handle": "mgram_" + "0" * 64,
            "prepare_and_export_seconds": 0.0,
        }
        with patch("mixed_tokenizer.trusted_constraints._IsolatedCompiler") as compiler:
            compiler.return_value.run.return_value = built
            self.compile(factory, "cold-1")
            self.compile(factory, "cold-2")

        compiler.assert_called_once_with()
        self.assertEqual(compiler.return_value.run.call_count, 2)

    def test_factory_close_stops_its_persistent_worker(self):
        factory = self.factory("xgrammar")
        factory.compile_timeout_s = 30
        built = {
            "backend": "xgrammar",
            "handle": "mgram_" + "0" * 64,
            "prepare_and_export_seconds": 0.0,
        }
        with patch("mixed_tokenizer.trusted_constraints._IsolatedCompiler") as compiler:
            compiler.return_value.run.return_value = built
            self.compile(factory, "cold-close")
            factory.close()
            factory.close()

        compiler.return_value.close.assert_called_once_with()

    def test_cold_builder_reuses_its_trusted_context(self):
        from mixed_tokenizer.trusted_constraints import _build_candidate_process

        context = SimpleNamespace(
            source_dir=self.root / "source",
            artifact=self.root / "artifact",
            trusted_map=self.root / "map",
        )
        with (
            patch(
                "mixed_tokenizer.trusted_constraints.TrustedBuildContext",
                return_value=context,
            ) as create_context,
            patch(
                "mixed_tokenizer.trusted_constraints.build_grammar",
                return_value={"backend": "xgrammar"},
            ),
        ):
            context_cache = {}
            for marker in ("one", "two"):
                _build_candidate_process(
                    GrammarSpec("json_schema", {"id": marker}),
                    self.root / "source",
                    self.root / "artifact",
                    self.root / "map",
                    self.root / "profile",
                    self.root / "output",
                    "xgrammar",
                    EXACT_GUIDANCE_SEMANTICS,
                    None,
                    None,
                    auto_select=False,
                    context_cache=context_cache,
                )

        self.assertEqual(create_context.call_count, 1)

    def test_backend_defaults_and_semantics_override_are_request_scoped(self):
        with patch("mixed_tokenizer.trusted_constraints.build_grammar", self.fake_build):
            guidance = self.factory("guidance")
            self.assertEqual(
                self.compile(guidance)["semantics"], EXACT_GUIDANCE_SEMANTICS
            )
            self.assertEqual(
                self.compile(
                    guidance, semantics=EXACT_GUIDANCE_SEMANTICS
                )["semantics"],
                EXACT_GUIDANCE_SEMANTICS,
            )
            self.assertEqual(
                self.compile(guidance, semantics="relaxed")["semantics"],
                RELAXED_GUIDANCE_SEMANTICS,
            )
            self.assertEqual(
                self.compile(guidance)["semantics"], EXACT_GUIDANCE_SEMANTICS
            )
            xgrammar = self.factory("xgrammar")
            self.assertEqual(
                self.compile(xgrammar)["semantics"], EXACT_GUIDANCE_SEMANTICS
            )
            self.assertEqual(
                self.compile(xgrammar, semantics="exact")["semantics"],
                EXACT_GUIDANCE_SEMANTICS,
            )
            with self.assertRaisesRegex(ValueError, "exact semantics only"):
                self.compile(xgrammar, semantics="relaxed")

    def test_auto_route_converts_xgrammar_capability_errors_for_fallback(self):
        def build(*args, backend, guidance_semantics, **kwargs):
            if backend == "xgrammar":
                if not kwargs.get("auto_select"):
                    raise ValueError("semantic gate F14: whitespace")
                raise XGrammarCapabilityError("reviewed-semantic-gate")
            return {
                "backend": "guidance",
                "handle": "lgram_" + "0" * 64,
                "prepare_and_export_seconds": 0.0,
            }

        with patch("mixed_tokenizer.trusted_constraints.build_grammar", build):
            result = self.compile(self.factory("auto"), "fallback-auto-select")

        self.assertEqual(result["backend"], "guidance")
        self.assertEqual(result["selection"], "auto_fallback")

    def test_isolated_auto_build_forwards_capability_selection(self):
        from mixed_tokenizer.trusted_constraints import _build_candidate_process

        context = SimpleNamespace(
            source_dir=self.root / "source",
            artifact=self.root / "artifact",
            trusted_map=self.root / "map",
        )
        with (
            patch(
                "mixed_tokenizer.trusted_constraints.TrustedBuildContext",
                return_value=context,
            ),
            patch(
                "mixed_tokenizer.trusted_constraints.build_grammar",
                return_value={"backend": "xgrammar"},
            ) as build,
        ):
            _build_candidate_process(
                GrammarSpec("json_schema", {}),
                self.root / "source",
                self.root / "artifact",
                self.root / "map",
                self.root / "profile",
                self.root / "output",
                "xgrammar",
                EXACT_GUIDANCE_SEMANTICS,
                None,
                None,
                auto_select=True,
            )

        self.assertTrue(build.call_args.kwargs["auto_select"])

    def test_renderer_imports_current_chat_template_error(self):
        from vllm.exceptions import ChatTemplateResolutionError
        from mixed_tokenizer.vllm_renderer import MixedRenderer

        with self.assertRaises(ChatTemplateResolutionError):
            MixedRenderer.render_messages(None, [], None)

    def test_auto_does_not_lock_the_edge_to_either_backend(self):
        with patch("mixed_tokenizer.trusted_constraints.build_grammar", self.fake_build):
            factory = self.factory("auto")
            first = self.compile(factory, "plain-1")
            fallback = self.compile(factory, "fallback-1")
            third = self.compile(factory, "plain-2")
            self.assertEqual((first["backend"], first["semantics"]),
                             ("xgrammar", EXACT_GUIDANCE_SEMANTICS))
            self.assertEqual((fallback["backend"], fallback["semantics"]),
                             ("guidance", EXACT_GUIDANCE_SEMANTICS))
            self.assertEqual(fallback["selection"], "auto_fallback")
            self.assertEqual(fallback["fallback_reason"], "test-capability")
            self.assertEqual((third["backend"], third["semantics"]),
                             ("xgrammar", EXACT_GUIDANCE_SEMANTICS))

    def test_auto_exact_fallback_does_not_change_the_next_default(self):
        with patch("mixed_tokenizer.trusted_constraints.build_grammar", self.fake_build):
            factory = self.factory("auto")
            exact = self.compile(
                factory, "fallback-exact", EXACT_GUIDANCE_SEMANTICS
            )
            default = self.compile(factory, "fallback-default")
            self.assertEqual(exact["semantics"], EXACT_GUIDANCE_SEMANTICS)
            self.assertEqual(exact["selection"], "auto_fallback")
            self.assertEqual(default["semantics"], EXACT_GUIDANCE_SEMANTICS)

    def test_auto_relaxed_skips_xgrammar_and_compile_relaxed_is_compatible(self):
        with patch("mixed_tokenizer.trusted_constraints.build_grammar", self.fake_build):
            factory = self.factory("auto")
            spec = GrammarSpec("json_schema", {"id": "relaxed"})
            factory.compile(spec)
            self.assertEqual(self.calls[-1][1], "xgrammar")
            self.calls.clear()
            result = self.compile(factory, "relaxed-alias", semantics="relaxed")
            self.assertEqual(result["backend"], "guidance")
            self.assertEqual(result["semantics"], RELAXED_GUIDANCE_SEMANTICS)
            self.assertNotIn("xgrammar", [call[1] for call in self.calls])
            exact_input = GrammarSpec(
                "json_schema", {"id": "relaxed-exact-input"},
                semantics=EXACT_GUIDANCE_SEMANTICS,
            )
            self.assertEqual(
                factory.compile_relaxed(exact_input)["semantics"],
                RELAXED_GUIDANCE_SEMANTICS,
            )
            with self.assertRaisesRegex(ValueError, "exact semantics only"):
                factory.compile_relaxed(
                    spec, route=CompilationRoute(backend="xgrammar")
                )

    def test_cache_separates_semantics_backend_and_target(self):
        with patch("mixed_tokenizer.trusted_constraints.build_grammar", self.fake_build):
            factory = self.factory("guidance")
            spec = GrammarSpec("json_schema", {"id": "cache"})
            factory.compile(spec)
            factory.compile(spec)
            self.assertEqual(len(self.calls), 1)
            factory.compile(replace_semantics(spec, RELAXED_GUIDANCE_SEMANTICS))
            self.assertEqual(len(self.calls), 2)
            route_a = CompilationRoute(backend="guidance", target="cloud-a")
            route_b = CompilationRoute(backend="guidance", target="cloud-b")
            first = factory.compile(spec, route=route_a)
            factory.compile(spec, route=route_a)
            second = factory.compile(spec, route=route_b)
            self.assertEqual(len(self.calls), 4)
            self.assertEqual((first["target"], second["target"]),
                             ("cloud-a", "cloud-b"))
            factory.compile(spec, route=CompilationRoute(backend="xgrammar"))
            self.assertEqual(len(self.calls), 5)

    def test_concurrent_requests_do_not_share_route_or_semantics_state(self):
        with patch("mixed_tokenizer.trusted_constraints.build_grammar", self.fake_build):
            factory = self.factory("auto")
            requests = []
            for index in range(8):
                requests.extend([
                    (f"plain-{index}", None, CompilationRoute(backend="auto")),
                    (f"fallback-{index}", None, CompilationRoute(backend="auto")),
                    (f"shared-{index}", EXACT_GUIDANCE_SEMANTICS,
                     CompilationRoute(backend="guidance", target="cloud-exact")),
                    (f"shared-{index}", RELAXED_GUIDANCE_SEMANTICS,
                     CompilationRoute(backend="guidance", target="cloud-relaxed")),
                ])

            def run(item):
                marker, semantics, route = item
                result = self.compile(factory, marker, semantics, route)
                return marker, semantics, route, result

            with ThreadPoolExecutor(max_workers=8) as executor:
                results = list(executor.map(run, requests))
            for marker, semantics, route, result in results:
                expected_backend = (
                    "guidance" if marker.startswith(("fallback", "shared"))
                    else "xgrammar"
                )
                expected_semantics = semantics
                if expected_semantics is None:
                    expected_semantics = EXACT_GUIDANCE_SEMANTICS
                self.assertEqual(result["backend"], expected_backend)
                self.assertEqual(result["semantics"], expected_semantics)
                self.assertEqual(result.get("target"), route.target)

    def test_warm_fallback_cache_never_skips_the_next_xgrammar_attempt(self):
        with patch("mixed_tokenizer.trusted_constraints.build_grammar", self.fake_build):
            factory = self.factory("auto")
            first = self.compile(factory, "fallback-warm")
            second = self.compile(factory, "fallback-warm")
            self.assertEqual(first["handle"], second["handle"])
            self.assertEqual(
                self.calls,
                [
                    ("fallback-warm", "xgrammar", EXACT_GUIDANCE_SEMANTICS),
                    ("fallback-warm", "guidance", EXACT_GUIDANCE_SEMANTICS),
                    ("fallback-warm", "xgrammar", EXACT_GUIDANCE_SEMANTICS),
                ],
            )

    def test_route_provenance_is_not_leaked_by_shared_cache_entries(self):
        with patch("mixed_tokenizer.trusted_constraints.build_grammar", self.fake_build):
            factory = self.factory("guidance")
            spec = GrammarSpec("json_schema", {"id": "fallback-provenance"})
            explicit = factory.compile(spec)
            automatic = factory.compile(spec, route=CompilationRoute(backend="auto"))
            explicit_again = factory.compile(spec)
            self.assertEqual(explicit["selection"], "explicit")
            self.assertNotIn("fallback_reason", explicit)
            self.assertEqual(automatic["selection"], "auto_fallback")
            self.assertEqual(automatic["fallback_reason"], "test-capability")
            self.assertEqual(explicit_again["selection"], "explicit")
            self.assertNotIn("fallback_reason", explicit_again)
            self.assertEqual(
                len([call for call in self.calls if call[1] == "guidance"]), 1
            )

    def test_non_capability_and_guidance_errors_never_fall_back(self):
        with patch("mixed_tokenizer.trusted_constraints.build_grammar", self.fake_build):
            factory = self.factory("auto")
            for marker, error_type, message in (
                ("internal-error", RuntimeError, "internal failure"),
                ("value-error", ValueError, "invalid source"),
                ("fallback-lg-error", RuntimeError, "guidance failure"),
            ):
                with self.subTest(marker=marker), self.assertRaisesRegex(error_type, message):
                    self.compile(factory, marker)
            self.assertEqual(
                self.calls,
                [
                    ("internal-error", "xgrammar", EXACT_GUIDANCE_SEMANTICS),
                    ("value-error", "xgrammar", EXACT_GUIDANCE_SEMANTICS),
                    ("fallback-lg-error", "xgrammar", EXACT_GUIDANCE_SEMANTICS),
                    ("fallback-lg-error", "guidance", EXACT_GUIDANCE_SEMANTICS),
                ],
            )

    def test_response_format_and_tools_forward_the_same_route(self):
        factory = self.factory()
        route = CompilationRoute(backend="guidance", target="cloud-g")
        spec = GrammarSpec("json_object", {})
        with (
            patch("mixed_tokenizer.trusted_constraints.response_format_spec", return_value=spec),
            patch("mixed_tokenizer.trusted_constraints.tools_spec", return_value=spec),
            patch.object(factory, "compile", return_value={"ok": True}) as compile,
        ):
            factory.response_format(
                {"type": "json_object"},
                semantics=EXACT_GUIDANCE_SEMANTICS,
                route=route,
            )
            compile.assert_called_with(
                replace_semantics(spec, EXACT_GUIDANCE_SEMANTICS), route=route
            )
            factory.tools(
                [], "none", semantics=EXACT_GUIDANCE_SEMANTICS, route=route
            )
            self.assertEqual(
                compile.call_args.args[0],
                replace_semantics(spec, EXACT_GUIDANCE_SEMANTICS),
            )
            self.assertEqual(compile.call_args.kwargs["route"], route)

    def test_invalid_routes_fail_before_building(self):
        factory = self.factory()
        for route, semantics in (
            (CompilationRoute(backend="invalid"), None),
            (CompilationRoute(backend="auto", target=""), None),
            (None, "invalid"),
        ):
            with self.subTest(route=route, semantics=semantics), self.assertRaises(ValueError):
                self.compile(factory, semantics=semantics, route=route)


class CloudAndRuntimePolicyTests(unittest.TestCase):
    def test_validate_mixed_handle_enforces_expected_backend_before_import(self):
        tokenizer = SimpleNamespace()
        mgram = "mgram_" + "0" * 64
        lgram = "lgram_" + "1" * 64
        with patch("mixed_tokenizer.grammar_runtime._artifact_registry") as registry:
            self.assertEqual(
                validate_mixed_handle(
                    tokenizer, mgram, expected_backend="xgrammar"
                ),
                "xgrammar",
            )
            registry.return_value.snapshot.assert_called_once()
        with patch("mixed_tokenizer.lgram_runtime.validate_lgram_handle") as validate:
            self.assertEqual(
                validate_mixed_handle(tokenizer, lgram, expected_backend="guidance"),
                "guidance",
            )
            validate.assert_called_once()
        with patch("mixed_tokenizer.grammar_runtime._artifact_registry") as registry:
            for handle, backend in ((mgram, "guidance"), (lgram, "xgrammar")):
                with self.subTest(handle=handle, backend=backend), self.assertRaises(ValueError):
                    validate_mixed_handle(
                        tokenizer, handle, expected_backend=backend
                    )
            registry.assert_not_called()
        with self.assertRaises(ValueError):
            validate_mixed_handle(tokenizer, mgram, expected_backend="auto")

    def test_deployed_matcher_dispatches_only_by_artifact_format(self):
        for artifact_format, method_name in (
            (LGRAM_FORMAT, "create_matcher"),
            (LGRAM_RELAXED_FORMAT, "create_relaxed_matcher"),
        ):
            with self.subTest(artifact_format=artifact_format):
                compiler = MixedLLGuidanceCompiler.__new__(MixedLLGuidanceCompiler)
                compiler._tokenizer = object()
                compiler._registry = SimpleNamespace(
                    snapshot=lambda *args: SimpleNamespace(format=artifact_format)
                )
                exact = MagicMock(return_value="exact")
                relaxed = MagicMock(return_value="relaxed")
                compiler.create_matcher = exact
                compiler.create_relaxed_matcher = relaxed
                result = compiler.create_deployed_matcher("lgram_" + "0" * 64)
                expected = exact if method_name == "create_matcher" else relaxed
                other = relaxed if method_name == "create_matcher" else exact
                expected.assert_called_once()
                other.assert_not_called()
                self.assertEqual(result, expected.return_value)

    def test_native_worker_uses_deployed_semantics_after_backend_guard(self):
        from mixed_tokenizer.native_worker import _build_grammar

        handle = "lgram_" + "2" * 64
        tokenizer = SimpleNamespace(name="cloud-tokenizer")
        compiler = SimpleNamespace(
            eos_token_ids=frozenset({0}),
            request_stop_token_ids=frozenset({0}),
            create_deployed_matcher=MagicMock(return_value="matcher"),
            create_matcher=MagicMock(side_effect=AssertionError("exact-only API used")),
            create_relaxed_matcher=MagicMock(
                side_effect=AssertionError("hard-coded relaxed API used")
            ),
        )
        grammar = object()
        config = {
            "backend": "guidance",
            "handle": handle,
            "tokenizer_directory": "/unused",
            "vocab_size": 4,
            "stop_token_ids": [0],
            "max_rollback_tokens": -1,
        }
        with (
            patch(
                "mixed_tokenizer.vllm_tokenizer.MixedVllmTokenizer",
                return_value=tokenizer,
            ),
            patch("mixed_tokenizer.grammar_runtime.validate_mixed_handle") as validate,
            patch(
                "mixed_tokenizer.lgram_runtime.MixedLLGuidanceCompiler",
                return_value=compiler,
            ) as compiler_type,
            patch(
                "vllm.v1.structured_output.backend_guidance.Scheme3GuidanceGrammar",
                return_value=grammar,
            ),
        ):
            self.assertIs(_build_grammar(config), grammar)
        validate.assert_called_once_with(
            tokenizer, handle, expected_backend="guidance"
        )
        compiler_type.assert_called_once_with(tokenizer, 4)
        compiler.create_deployed_matcher.assert_called_once_with(handle)
        compiler.create_matcher.assert_not_called()
        compiler.create_relaxed_matcher.assert_not_called()

    def test_cloud_process_rejects_auto_and_mismatches_before_spawn(self):
        for backend, handle in (
            ("auto", "lgram_" + "0" * 64),
            ("guidance", "mgram_" + "0" * 64),
            ("xgrammar", "lgram_" + "0" * 64),
        ):
            with (
                self.subTest(backend=backend),
                patch("mixed_tokenizer.process_runtime.multiprocessing.get_context") as context,
                self.assertRaises(ValueError),
            ):
                NativeProcessGrammar(
                    tokenizer=SimpleNamespace(),
                    backend=backend,
                    handle=handle,
                    vocab_size=1,
                    stop_token_ids={0},
                    scheduler_capacity=1,
                )
            context.assert_not_called()

    def test_thinking_rewrite_preserves_explicit_semantics_and_options(self):
        spec = GrammarSpec(
            "structural_tag",
            {
                "type": "structural_tag",
                "format": {
                    "type": "tag",
                    "begin": "<r>",
                    "content": {"type": "any_text"},
                    "end": "</r>",
                },
            },
            frontend_options={"trigger_mode": "literal"},
            semantics=EXACT_GUIDANCE_SEMANTICS,
        )
        rewritten = _with_token_markers(
            spec, {"<r>": (1,), "</r>": (2,)}
        )
        self.assertEqual(rewritten.semantics, EXACT_GUIDANCE_SEMANTICS)
        self.assertEqual(rewritten.frontend_options, spec.frontend_options)

    def test_native_thinking_wrappers_preserve_request_semantics(self):
        json_options = {"separators": [",", ":"]}
        structural_options = {"trigger_mode": "literal"}
        json_body = GrammarSpec(
            "json_schema", {"type": "object"},
            frontend_options=json_options,
            semantics=EXACT_GUIDANCE_SEMANTICS,
        )
        structural_body = GrammarSpec(
            "structural_tag",
            {
                "type": "structural_tag",
                "format": {"type": "any_text"},
            },
            frontend_options=structural_options,
            semantics=EXACT_GUIDANCE_SEMANTICS,
        )
        cases = (
            (json_body, False, "open", "<r>", "</r>", "structural_tag", None),
            (json_body, True, "open", "<r>", "</r>", "structural_tag", None),
            (json_body, True, "closed", "", "", "json_schema", json_options),
            (structural_body, False, "closed", "<r>", "</r>", "structural_tag", structural_options),
            (structural_body, True, "open", "<r>", "</r>", "structural_tag", structural_options),
            (structural_body, True, "closed", "", "", "structural_tag", structural_options),
        )
        for body, enabled, state, opening, closing, kind, options in cases:
            with (
                self.subTest(body=body.kind, enabled=enabled, state=state, closing=closing),
                patch(
                    "mixed_tokenizer.trusted_thinking.response_format_spec",
                    return_value=body,
                ),
            ):
                result = native_thinking_response_spec(
                    {},
                    prompt_state=state,
                    enable_in_reasoning=enabled,
                    response_open=opening,
                    response_close=closing,
                )
            self.assertEqual(result.kind, kind)
            self.assertEqual(result.semantics, EXACT_GUIDANCE_SEMANTICS)
            self.assertEqual(result.frontend_options, options)


def replace_semantics(spec, semantics):
    from dataclasses import replace

    return replace(spec, semantics=semantics)


if __name__ == "__main__":
    unittest.main(verbosity=2)
