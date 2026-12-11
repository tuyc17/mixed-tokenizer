from __future__ import annotations

import json
import tempfile
import unittest
from unittest import mock
from pathlib import Path
from types import SimpleNamespace

from mixed_tokenizer.client import TrustedOutputDecoder
from mixed_tokenizer.deployment import (
    build_tokenizer_deployment,
    validate_qwen3_reasoning_ids,
)
from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.service_guard import validate_completion_request
from mixed_tokenizer.transport import bytes_to_carrier, carrier_to_bytes
from mixed_tokenizer.vllm_reasoning import MixedQwen3ReasoningAdapter
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer
from vllm.reasoning.qwen3_engine_reasoning_parser import Qwen3ParserReasoningAdapter
from vllm.v1.structured_output import StructuredOutputManager

ROOT = Path(__file__).resolve().parents[1]
P4 = ROOT / "artifacts/t03/e2e/P4"
SOURCE = ROOT / "artifacts/t03/source-qwen38-27b"


class GrammarProbe:
    def __init__(self):
        self.accepted = []

    def accept_tokens(self, request_id, token_ids):
        self.accepted.append((request_id, list(token_ids)))
        return True


class S3bNativeReasonerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer

        cls.native_tokenizer = AutoTokenizer.from_pretrained(
            SOURCE, local_files_only=True
        )
        cls.ids = {
            role: cls.native_tokenizer.convert_tokens_to_ids(text)
            for role, text in {
                "think_start": "<think>",
                "think_end": "</think>",
                "im_start": "<|im_start|>",
                "im_end": "<|im_end|>",
            }.items()
        }
        cls.temp = tempfile.TemporaryDirectory(prefix="s3b-reasoner-")
        build_tokenizer_deployment(
            P4 / "service/tokenizer/mixed_tokenizer.json",
            Path(cls.temp.name) / "tokenizer",
            qwen3_reasoning_ids=cls.ids,
        )
        cls.mixed_tokenizer = MixedVllmTokenizer(Path(cls.temp.name) / "tokenizer")
        cls.runtime = cls.mixed_tokenizer.mixed
        cls.mapping = load_trusted_mapping(
            P4 / "trusted-bundle/trusted/byte_permutation.json",
            profile_id=cls.runtime.profile_id,
            artifact_digest=cls.runtime.artifact_digest,
            permutation_commitment=cls.runtime.permutation_commitment,
        )

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def ids_for(self, text):
        return self.native_tokenizer.encode(text, add_special_tokens=False)

    def manager(self, request, enable=False):
        manager = StructuredOutputManager.__new__(StructuredOutputManager)
        manager.tokenizer = self.mixed_tokenizer
        manager.reasoner_cls = MixedQwen3ReasoningAdapter
        manager.enable_in_reasoning = enable
        manager._mixed_backend = "xgrammar"
        return manager

    def request(self, prompt, enable_grammar=True):
        prompt_ids = self.ids_for(prompt)
        grammar = GrammarProbe()
        structured = SimpleNamespace(
            reasoner=None,
            reasoning_parser_kwargs={},
            reasoning_ended=None,
            grammar=grammar,
        )
        return SimpleNamespace(
            request_id="s3b-unit",
            prompt_token_ids=prompt_ids,
            all_token_ids=list(prompt_ids),
            structured_output_request=structured,
            use_structured_output=enable_grammar,
        ), grammar

    def test_native_and_carrier_reasoning_boundaries_match(self):
        native = Qwen3ParserReasoningAdapter(self.native_tokenizer)
        mixed = MixedQwen3ReasoningAdapter(self.mixed_tokenizer)
        for text in (
            "abc<think>",
            "abc<think>done</think>",
            "abc<think></think>more",
            "abc",
        ):
            ids = self.ids_for(text)
            self.assertEqual(native.is_reasoning_end(ids), mixed.is_reasoning_end(ids))
        self.assertEqual(mixed.reasoning_start_token_ids, frozenset((self.ids["think_start"],)))
        self.assertEqual(mixed.reasoning_end_token_ids, frozenset((self.ids["think_end"],)))
        generated = self.ids_for('abc</think>{"city":"Paris"}')
        self.assertEqual(
            native.extract_content_ids(generated), mixed.extract_content_ids(generated)
        )

    def test_streaming_events_restore_to_native_text(self):
        plain = 'abc</think>{"city":"Paris"}'
        ids = self.ids_for(plain)
        carrier = "".join(
            bytes_to_carrier(self.runtime.token_bytes(token)) for token in ids
        )
        native = Qwen3ParserReasoningAdapter(self.native_tokenizer)
        mixed = MixedQwen3ReasoningAdapter(self.mixed_tokenizer)
        native_delta = native.extract_reasoning_streaming(
            "", plain, plain, [], ids, ids
        )
        mixed_delta = mixed.extract_reasoning_streaming(
            "", carrier, carrier, [], ids, ids
        )
        self.assertEqual(native_delta.reasoning, "abc")
        self.assertEqual(native_delta.content, '{"city":"Paris"}')
        restored = {}
        for field in ("reasoning", "content"):
            value = getattr(mixed_delta, field)
            restored[field] = TrustedOutputDecoder(self.mapping).feed_bytes(
                carrier_to_bytes(value), final=True
            )
        self.assertEqual(
            restored,
            {"reasoning": "abc", "content": '{"city":"Paris"}'},
        )

    def test_legacy_bundle_tool_adapter_fails_closed(self):
        from mixed_tokenizer.vllm_reasoning import MixedQwen3ToolAdapter

        with self.assertRaisesRegex(ValueError, "do not include tool bindings"):
            MixedQwen3ToolAdapter(self.mixed_tokenizer)

    def test_missing_or_invalid_semantic_ids_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "semantic token IDs"):
            MixedQwen3ReasoningAdapter(
                MixedVllmTokenizer(P4 / "service/tokenizer")
            )
        invalid = dict(self.ids, think_end=self.ids["think_start"])
        with self.assertRaisesRegex(ValueError, "distinct"):
            validate_qwen3_reasoning_ids(self.runtime, invalid)
        with self.assertRaisesRegex(ValueError, "added tokens"):
            validate_qwen3_reasoning_ids(self.runtime, dict(self.ids, think_end=0))

    def test_draft_end_is_not_committed_before_target_acceptance(self):
        request, grammar = self.request("question<think>")
        manager = self.manager(request)
        end = self.ids["think_end"]
        body = self.ids_for('{"city":"Paris"}')
        bounds = manager._get_constraint_bounds(request, [end, *body])
        self.assertEqual(bounds.grammar_start, 1)
        self.assertIs(request.structured_output_request.reasoning_ended, False)

        # Target rejects the proposed end and accepts another unconstrained token.
        other = self.ids_for("other")
        request.all_token_ids.extend(other)
        self.assertTrue(manager.accept_tokens(request, other))
        self.assertIs(request.structured_output_request.reasoning_ended, False)
        self.assertEqual(grammar.accepted, [])

        # A later accepted end commits exactly once; only the body reaches grammar.
        request.all_token_ids.extend([end, *body])
        self.assertTrue(manager.accept_tokens(request, [end, *body]))
        self.assertIs(request.structured_output_request.reasoning_ended, True)
        self.assertEqual(grammar.accepted, [("s3b-unit", body)])

    def test_closed_prompt_and_enable_in_reasoning_start_at_zero(self):
        closed, _ = self.request("question<think>done</think>")
        self.assertEqual(
            self.manager(closed)._get_constraint_bounds(closed, ()).constraint_start,
            0,
        )
        opened, _ = self.request("question<think>")
        self.assertEqual(
            self.manager(opened, enable=True)
            ._get_constraint_bounds(opened, ())
            .constraint_start,
            0,
        )

    def test_native_response_specs_cover_json_and_structural_tag(self):
        from mixed_tokenizer.trusted_thinking import (
            native_thinking_response_spec,
            thinking_json_spec,
        )

        formats = [
            {
                "type": "json_schema",
                "json_schema": {
                    "name": "weather",
                    "schema": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            },
            {
                "type": "structural_tag",
                "format": {
                    "type": "tag",
                    "begin": "<result>",
                    "content": {"type": "any_text"},
                    "end": "</result>",
                },
            },
        ]
        for response_format in formats:
            for state in ("open", "closed"):
                for enabled in (False, True):
                    spec = native_thinking_response_spec(
                        response_format,
                        prompt_state=state,
                        enable_in_reasoning=enabled,
                        thinking_max_chars=16,
                    )
                    if state == "open" and enabled:
                        self.assertEqual(spec.kind, "structural_tag")
                        source = json.loads(spec.source) if isinstance(spec.source, str) else spec.source
                        self.assertEqual(len(source["format"]["elements"]), 2)
                    else:
                        self.assertIsNotNone(spec)

        # K3 closed prompts already contain response_open. Enabled reasoning
        # therefore generates only response_close around the constrained body.
        response_open = "<|open|>response<|sep|>"
        response_close = "<|close|>response<|sep|>"
        for response_format in formats:
            for state in ("open", "closed"):
                for enabled in (False, True):
                    with self.subTest(
                        profile="kimi3",
                        kind=response_format["type"],
                        state=state,
                        enabled=enabled,
                    ):
                        spec = native_thinking_response_spec(
                            response_format,
                            prompt_state=state,
                            enable_in_reasoning=enabled,
                            thinking_max_chars=16,
                            response_open=response_open,
                            response_close=response_close,
                        )
                        self.assertIsNotNone(spec)
                        source = (
                            json.loads(spec.source)
                            if isinstance(spec.source, str)
                            else spec.source
                        )
                        self.assertIn("format", source)
        with self.assertRaisesRegex(ValueError, "supplied together"):
            thinking_json_spec(
                formats[0]["json_schema"]["schema"],
                prompt_state="open",
                response_open="",
                response_close=response_close,
            )

    def test_reasoning_config_preserves_default_and_uses_bound_ids(self):
        from vllm.config.reasoning import ReasoningConfig
        from mixed_tokenizer.vllm_plugin import register

        register()
        with mock.patch(
            "vllm.config.reasoning.cached_tokenizer_from_config",
            return_value=self.mixed_tokenizer,
        ):
            default = ReasoningConfig()
            default.initialize_token_ids(SimpleNamespace())
            self.assertFalse(default.enabled)
            self.assertIsNone(default.reasoning_start_token_ids)

            configured = ReasoningConfig(reasoning_parser="mixed_qwen3")
            configured.initialize_token_ids(SimpleNamespace())
            self.assertTrue(configured.enabled)
            self.assertEqual(
                configured.reasoning_start_token_ids, [self.ids["think_start"]]
            )
            self.assertEqual(
                configured.reasoning_end_token_ids, [self.ids["think_end"]]
            )
            self.assertEqual(
                configured.natural_reasoning_end_token_ids, [self.ids["think_end"]]
            )

            class CapabilityDouble:
                __module__ = "mixed_tokenizer.test_double"
                reasoning_start_str = "<think>"
                reasoning_end_str = "</think>"

                def __init__(self, tokenizer):
                    self.model_tokenizer = tokenizer

                @property
                def reasoning_start_token_ids(self):
                    return (self.model_tokenizer.qwen3_reasoning_token_ids["think_start"],)

                @property
                def reasoning_end_token_ids(self):
                    return (self.model_tokenizer.qwen3_reasoning_token_ids["think_end"],)

            # Registration plus mixed-tokenizer identity and real token-ID
            # capabilities are sufficient; no profile-name allowlist is used.
            with mock.patch(
                "vllm.config.reasoning.ReasoningParserManager.get_reasoning_parser",
                return_value=CapabilityDouble,
            ):
                candidate = ReasoningConfig(
                    reasoning_parser="mixed_unlisted_capability_double"
                )
                candidate.initialize_token_ids(SimpleNamespace())
                self.assertTrue(candidate.enabled)
                self.assertEqual(
                    candidate.reasoning_start_token_ids, [self.ids["think_start"]]
                )
                self.assertEqual(
                    candidate.reasoning_end_token_ids, [self.ids["think_end"]]
                )

            class NativeImpostor(CapabilityDouble):
                __module__ = "vllm.test_double"

            class EmptyEnd(CapabilityDouble):
                __module__ = CapabilityDouble.__module__

                @property
                def reasoning_end_token_ids(self):
                    return ()

            class BooleanEnd(CapabilityDouble):
                __module__ = CapabilityDouble.__module__

                @property
                def reasoning_end_token_ids(self):
                    return (True,)

            class WrongFactory(CapabilityDouble):
                def __new__(cls, tokenizer):
                    return CapabilityDouble(tokenizer)

            for parser_cls, error in (
                (NativeImpostor, "registered mixed-tokenizer parser"),
                (EmptyEnd, "end IDs"),
                (BooleanEnd, "end IDs"),
                (WrongFactory, "factory identity mismatch"),
            ):
                with self.subTest(parser_cls=parser_cls.__name__), mock.patch(
                    "vllm.config.reasoning.ReasoningParserManager.get_reasoning_parser",
                    return_value=parser_cls,
                ), self.assertRaisesRegex(ValueError, error):
                    ReasoningConfig(
                        reasoning_parser="registered_but_invalid"
                    ).initialize_token_ids(SimpleNamespace())

    def test_logit_bias_remains_outside_the_mixed_capability_set(self):
        from mixed_tokenizer.transport import INPUT_PREFIX

        for bias in ({str(self.ids["think_end"]): 100}, {"x": 1}, {}):
            with self.assertRaises(ValueError):
                validate_completion_request(
                    {"prompt": INPUT_PREFIX + "e30=", "logit_bias": bias}
                )


if __name__ == "__main__":
    unittest.main()
