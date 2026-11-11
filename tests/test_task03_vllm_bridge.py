"""Reproducible T03 bridge unit tests against the patched real vLLM classes.

Compiler/Matcher seams use explicit test doubles to isolate dispatch and option
validation. These tests do not claim C++ grammar correctness or model execution;
run_task03_e2e.py exercises those paths with real C++ and real model sampling.
"""

import os
import sys
import types
import unittest
from unittest.mock import patch

from vllm.config.structured_outputs import StructuredOutputsConfig
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.structured_output import backend_xgrammar
from vllm.v1.structured_output.backend_types import StructuredOutputOptions
from vllm.v1.structured_output.request import StructuredOutputRequest

HANDLE = "mgram_" + "a" * 64


def _mixed_tokenizer_stub():
    return types.SimpleNamespace(
        mixed=types.SimpleNamespace(control_ids={"generation_eos": [248046, 248044]})
    )


def _structured_config(backend="xgrammar", reasoner=""):
    return StructuredOutputsConfig(
        backend=backend, reasoning_parser=reasoner, disable_any_whitespace=False
    )


def _request_params(**overrides):
    return SamplingParams(
        structured_outputs=StructuredOutputsParams(serialized_grammar_handle=HANDLE),
        **overrides,
    )


class BridgeTests(unittest.TestCase):
    def test_http_and_request_key_keep_handle(self):
        request = CompletionRequest(
            model="mixed-tiny",
            prompt="transport-envelope",
            structured_outputs={"serialized_grammar_handle": HANDLE},
        )
        so = request.structured_outputs
        self.assertFalse(so.all_constraints_none())
        self.assertFalse(so.all_non_structural_tag_constraints_none())
        item = StructuredOutputRequest.from_sampling_params(
            SamplingParams(structured_outputs=so)
        )
        self.assertEqual(
            item.structured_output_key,
            (StructuredOutputOptions.SERIALIZED_GRAMMAR, HANDLE),
        )

    def test_handle_is_exclusive_and_typed(self):
        for field, value in (
            ("json", {}),
            ("regex", "a*"),
            ("choice", ["a"]),
            ("grammar", 'root ::= "a"'),
            ("json_object", True),
            ("structural_tag", "{}"),
        ):
            with self.subTest(field=field), self.assertRaises(VLLMValidationError):
                StructuredOutputsParams(
                    serialized_grammar_handle=HANDLE, **{field: value}
                )
        for bad in ("", 123, [], {}):
            with (
                self.subTest(bad=bad),
                self.assertRaises((VLLMValidationError, ValueError)),
            ):
                StructuredOutputsParams(serialized_grammar_handle=bad)

    def test_valid_handle_validates_before_native_source_parsers(self):
        calls = []
        module = types.ModuleType("mixed_tokenizer.grammar_runtime")
        module.validate_mixed_handle = lambda tok, handle: calls.append(handle)
        p = _request_params()
        with patch.dict(sys.modules, {module.__name__: module}):
            p._validate_structured_outputs(
                types.SimpleNamespace(is_diffusion=False),
                _structured_config(),
                _mixed_tokenizer_stub(),
            )
        self.assertEqual(calls, [HANDLE])
        self.assertEqual(p.structured_outputs._backend, "xgrammar")
        self.assertFalse(p.structured_outputs._backend_was_auto)

    def test_unavailable_handle_is_clean_error_not_fallback(self):
        module = types.ModuleType("mixed_tokenizer.grammar_runtime")

        def reject(tok, handle):
            raise ValueError("source/private sentinel must not be echoed")

        module.validate_mixed_handle = reject
        with (
            patch.dict(sys.modules, {module.__name__: module}),
            self.assertRaisesRegex(VLLMValidationError, "Invalid or unavailable") as cm,
        ):
            _request_params()._validate_structured_outputs(
                types.SimpleNamespace(is_diffusion=False),
                _structured_config(),
                _mixed_tokenizer_stub(),
            )
        self.assertNotIn("sentinel", str(cm.exception))

    def test_capability_rejections_do_not_touch_unconstrained_requests(self):
        for options in (
            {"ignore_eos": True},
            {"min_tokens": 1},
            {"stop": ["x"]},
            {"stop_token_ids": [248046]},
            {"allowed_token_ids": [1]},
            {"bad_words": ["x"]},
            {"logprobs": 0},
            {"prompt_logprobs": 0},
            {"logit_bias": {"1": 0.0}},
            {"extra_args": {"test": True}},
            {"thinking_token_budget": 1},
        ):
            with self.subTest(options=options), self.assertRaises(VLLMValidationError):
                _request_params(**options)._validate_structured_outputs(
                    types.SimpleNamespace(is_diffusion=False),
                    _structured_config(),
                    _mixed_tokenizer_stub(),
                )
            SamplingParams(**options)._validate_structured_outputs(
                types.SimpleNamespace(is_diffusion=False),
                _structured_config(),
                _mixed_tokenizer_stub(),
            )
        for bad_config, tok in (
            (_structured_config("auto"), _mixed_tokenizer_stub()),
            (_structured_config("guidance"), _mixed_tokenizer_stub()),
            (_structured_config(reasoner="qwen3"), _mixed_tokenizer_stub()),
            (_structured_config(), object()),
        ):
            with self.assertRaises(VLLMValidationError):
                _request_params()._validate_structured_outputs(
                    types.SimpleNamespace(is_diffusion=False), bad_config, tok
                )
        with self.assertRaises(VLLMValidationError):
            SamplingParams(
                structured_outputs=StructuredOutputsParams(regex="a*")
            )._validate_structured_outputs(
                types.SimpleNamespace(is_diffusion=False),
                _structured_config(),
                _mixed_tokenizer_stub(),
            )

    def test_speculation_rejected_before_other_validation(self):
        with self.assertRaisesRegex(VLLMValidationError, "speculative"):
            _request_params().verify(
                None, object(), _structured_config(), _mixed_tokenizer_stub()
            )

    def test_compile_handle_keeps_native_matcher_and_exact_engine_stops(self):
        calls = []
        context = object()

        class Compiler:
            def __init__(self, tok, size):
                self.size = size

            def compile_handle(self, handle):
                calls.append(handle)
                return context

        module = types.ModuleType("mixed_tokenizer.grammar_runtime")
        module.MixedGrammarCompiler = Compiler
        native_matcher = object()

        def matcher(ctx, **options):
            self.assertIs(ctx, context)
            self.assertEqual(set(options["override_stop_tokens"]), {248044, 248046})
            self.assertEqual(options["max_rollback_tokens"], 0)
            return native_matcher

        engine = types.SimpleNamespace(
            structured_outputs_config=_structured_config(),
            model_config=None,
            speculative_config=None,
        )
        with (
            patch.dict(sys.modules, {module.__name__: module}),
            patch.object(
                backend_xgrammar, "xgr", types.SimpleNamespace(GrammarMatcher=matcher)
            ),
        ):
            backend = backend_xgrammar.XgrammarBackend(
                engine, _mixed_tokenizer_stub(), 248320
            )
            grammar = backend.compile_grammar(
                StructuredOutputOptions.SERIALIZED_GRAMMAR, HANDLE, {248044, 248046}
            )
            self.assertIs(grammar.matcher, native_matcher)
            self.assertEqual(calls, [HANDLE])
            for stops in (None, set(), {248046}, {248044, 248046, 1}):
                with self.assertRaises(ValueError):
                    backend.compile_grammar(
                        StructuredOutputOptions.SERIALIZED_GRAMMAR, HANDLE, stops
                    )
            with self.assertRaises(ValueError):
                backend.compile_grammar(
                    StructuredOutputOptions.REGEX, "a*", {248044, 248046}
                )

    def test_native_defaults_only_change_with_reference_switch(self):
        observed = []

        def compiler(tokenizer_info, **options):
            observed.append(options)
            return object()

        fake_xgr = types.SimpleNamespace(
            GrammarCompiler=compiler,
            TokenizerInfo=types.SimpleNamespace(
                from_huggingface=lambda *a, **k: object()
            ),
        )
        engine = types.SimpleNamespace(
            structured_outputs_config=_structured_config(),
            model_config=None,
            speculative_config=None,
        )
        with patch.object(backend_xgrammar, "xgr", fake_xgr):
            for reference in ("", "1"):
                with patch.dict(os.environ, {"MIXED_GRAMMAR_REFERENCE": reference}):
                    backend_xgrammar.XgrammarBackend(engine, object(), 248320)
        self.assertEqual([o["max_threads"] for o in observed], [8, 1])
        self.assertEqual([o["cache_enabled"] for o in observed], [True, False])


if __name__ == "__main__":
    unittest.main(verbosity=2)
