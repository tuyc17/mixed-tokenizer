"""Guidance-only semantic frontend options with real native/mixed evidence."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import llguidance
import llguidance.hf as llguidance_hf
from transformers import AutoTokenizer
from vllm.v1.structured_output.backend_guidance import serialize_guidance_grammar
from vllm.v1.structured_output.backend_types import StructuredOutputOptions

from mixed_tokenizer.grammar_build import build_grammar
from mixed_tokenizer.grammar_options import normalize_frontend_options
from mixed_tokenizer.lgram_runtime import MixedLLGuidanceCompiler
from mixed_tokenizer.llguidance_build import serialize_llguidance_grammar
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer

ROOT = Path("/home/administrator/Constrained-Decoding2/mixed-tokenizer")
SOURCE = ROOT / "artifacts/t03/source-qwen38-27b"
P4 = ROOT / "artifacts/t03/e2e/P4"
ARTIFACT = P4 / "trusted-bundle/runtime/mixed_tokenizer.json"
MAPPING = P4 / "trusted-bundle/trusted/byte_permutation.json"
PROFILE = P4 / "service/tokenizer/grammar_profile.json"
DEPLOYMENT = P4 / "service/tokenizer"
VOCAB_SIZE = 248320
IM_START = 248045
LEGACY_LITERAL_SERIALIZED_SHA256 = (
    "c5ecf6af82773373cb902f0bf4b00386e1466ad1e592568808fe90b0782069d9"
)


def structural_source(trigger: str = "<|im_start|>") -> dict:
    return {
        "triggers": [trigger],
        "structures": [
            {
                "begin": trigger,
                "schema": {
                    "type": "object",
                    "properties": {"value": {"type": "integer"}},
                    "required": ["value"],
                    "additionalProperties": False,
                },
                "end": "",
            }
        ],
    }


def open_structural_source() -> dict:
    return {
        "triggers": ["<|im_start|>"],
        "structures": [
            {
                "begin": "<|im_start|>",
                "schema": {
                    "type": "object",
                    "properties": {
                        "value": {"type": "integer"},
                        "nested": {
                            "type": "object",
                            "properties": {"x": {"type": "integer"}},
                            "required": ["x"],
                            "additionalProperties": False,
                        },
                    },
                    "required": ["value", "nested"],
                },
                "end": "",
            }
        ],
    }


def nested_schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "nested": {
                "type": "object",
                "properties": {
                    "open": {
                        "type": "object",
                        "properties": {"x": {"type": "integer"}},
                        "required": ["x"],
                    },
                    "closed": {
                        "type": "object",
                        "properties": {"x": {"type": "integer"}},
                        "required": ["x"],
                        "additionalProperties": False,
                    },
                },
                "required": ["open", "closed"],
            }
        },
        "required": ["nested"],
    }


OPEN_DOCUMENT = (
    '{"nested":{"open":{"x":1,"extra":2},"closed":{"x":3},'
    '"extra":4},"root_extra":5}'
)
CLOSED_EXTRA_DOCUMENT = (
    '{"nested":{"open":{"x":1,"extra":2},"closed":{"x":3,"extra":9},'
    '"extra":4},"root_extra":5}'
)
STRICT_DOCUMENT = '{"nested":{"open":{"x":1},"closed":{"x":3}}}'


class GuidanceFrontendUnitTests(unittest.TestCase):
    def test_direct_tail_prepare_limits_default_override_and_bounds(self):
        from mixed_tokenizer.llguidance_build import (
            DIRECT_TAIL_DEPTH_ENV,
            DIRECT_TAIL_STATES_ENV,
            direct_tail_prepare_limits,
        )

        with patch.dict(os.environ, {}, clear=True):
            limits, values = direct_tail_prepare_limits()
            self.assertEqual(
                values, {"max_direct_tail_states": 4096, "max_direct_tail_depth": 16}
            )
            self.assertEqual(limits.max_direct_tail_states, 4096)
            self.assertEqual(limits.max_direct_tail_depth, 16)
        with patch.dict(
            os.environ,
            {DIRECT_TAIL_STATES_ENV: "32768", DIRECT_TAIL_DEPTH_ENV: "24"},
            clear=True,
        ):
            limits, values = direct_tail_prepare_limits()
            self.assertEqual(limits.max_direct_tail_states, 32768)
            self.assertEqual(limits.max_direct_tail_depth, 24)
        for name, invalid in (
            (DIRECT_TAIL_STATES_ENV, "0"),
            (DIRECT_TAIL_STATES_ENV, "010"),
            (DIRECT_TAIL_STATES_ENV, "1000001"),
            (DIRECT_TAIL_DEPTH_ENV, "-1"),
            (DIRECT_TAIL_DEPTH_ENV, "65"),
            (DIRECT_TAIL_DEPTH_ENV, "x"),
        ):
            with self.subTest(name=name, invalid=invalid):
                with patch.dict(os.environ, {name: invalid}, clear=True):
                    with self.assertRaisesRegex(ValueError, name):
                        direct_tail_prepare_limits()

    def test_trigger_option_validation_and_legacy_default(self):
        self.assertEqual(normalize_frontend_options("structural_tag"), {})
        self.assertEqual(normalize_frontend_options("structural_tag", {}), {})
        for mode in ("literal", "native-special"):
            self.assertEqual(
                normalize_frontend_options("structural_tag", {"trigger_mode": mode}),
                {"trigger_mode": mode},
            )
        for invalid in ("native_special", "", True, 1, None):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                normalize_frontend_options(
                    "structural_tag", {"trigger_mode": invalid}
                )
        with self.assertRaises(ValueError):
            normalize_frontend_options("structural_tag", {"strict_mode": True})
        with self.assertRaises(ValueError):
            normalize_frontend_options("structural_tag", {"unknown": True})
        with self.assertRaises(ValueError):
            normalize_frontend_options("regex", {"trigger_mode": "native-special"})
        with self.assertRaisesRegex(ValueError, "Guidance-only"):
            build_grammar(
                Path("unused-source"), Path("unused-artifact"),
                Path("unused-mapping"), Path("unused-profile"),
                "structural_tag", structural_source(), Path("unused-output"),
                backend="xgrammar", frontend_options={"trigger_mode": "native-special"},
            )

    def test_stock_default_is_native_special_and_literal_is_explicit(self):
        source = structural_source()
        schema = source["structures"][0]["schema"]
        tag = llguidance.StructTag(
            trigger="<|im_start|>", begin="<|im_start|>", grammar=schema, end=""
        )
        stock_default = llguidance.StructTag.to_grammar([tag])
        stock_explicit = llguidance.StructTag.to_grammar(
            [tag], assume_special=True
        )
        self.assertEqual(stock_default, stock_explicit)
        self.assertIn("TAG_TEXT <|im_start|>", stock_default)
        mixed_native = serialize_llguidance_grammar(
            "structural_tag", source, {"trigger_mode": "native-special"}
        )
        self.assertEqual(
            mixed_native,
            serialize_guidance_grammar(
                StructuredOutputOptions.STRUCTURAL_TAG, source
            ),
        )
        literal = serialize_llguidance_grammar("structural_tag", source, {})
        explicit_literal = serialize_llguidance_grammar(
            "structural_tag", source, {"trigger_mode": "literal"}
        )
        self.assertEqual(literal, explicit_literal)
        self.assertNotEqual(literal, mixed_native)
        self.assertIn("tag_0_trig[lazy]", literal)
        self.assertEqual(
            hashlib.sha256(literal.encode()).hexdigest(),
            LEGACY_LITERAL_SERIALIZED_SHA256,
        )

    def test_native_special_structural_schema_is_stock_byte_identical(self):
        source = open_structural_source()
        opened = serialize_llguidance_grammar(
            "structural_tag", source, {"trigger_mode": "native-special"}
        )
        stock_open = serialize_guidance_grammar(
            StructuredOutputOptions.STRUCTURAL_TAG,
            source,
            disable_any_whitespace=False,
            disable_additional_properties=False,
        )
        self.assertEqual(opened, stock_open)

    def test_non_strict_serialization_is_stock_native_identical(self):
        options = normalize_frontend_options(
            "json_schema", {"strict_mode": False}
        )
        mixed = serialize_llguidance_grammar("json_schema", nested_schema(), options)
        native = serialize_guidance_grammar(
            StructuredOutputOptions.JSON,
            json.dumps(nested_schema()),
            disable_any_whitespace=False,
            disable_additional_properties=False,
        )
        self.assertEqual(mixed, native)
        lowered = json.loads(mixed)["grammars"][0]["json_schema"]
        self.assertNotIn("additionalProperties", lowered)
        nested = lowered["properties"]["nested"]
        self.assertNotIn("additionalProperties", nested)
        self.assertNotIn(
            "additionalProperties", nested["properties"]["open"]
        )
        self.assertIs(
            nested["properties"]["closed"]["additionalProperties"], False
        )
        strict = serialize_llguidance_grammar(
            "json_schema", nested_schema(), normalize_frontend_options("json_schema", {})
        )
        strict_lowered = json.loads(strict)["grammars"][0]["json_schema"]
        self.assertIs(strict_lowered["additionalProperties"], False)
        self.assertIs(
            strict_lowered["properties"]["nested"]["additionalProperties"], False
        )
        self.assertIs(
            strict_lowered["properties"]["nested"]["properties"]["open"][
                "additionalProperties"
            ],
            False,
        )

    def test_required_structure_removes_the_trigger_free_language(self):
        source = structural_source("<result>")
        source["required_structure"] = True

        serialized = serialize_llguidance_grammar("structural_tag", source, {})

        self.assertIn("start: tag_0 tag_end", serialized)
        self.assertNotIn("start: (tag_0)* tag_end", serialized)
        self.assertFalse(llguidance.LLMatcher.validate_grammar(serialized))

    def test_any_order_and_required_multiple_boundaries_remain_explicit(self):
        with self.assertRaisesRegex(ValueError, "any_order"):
            serialize_llguidance_grammar(
                "json_schema",
                {"type": "object"},
                normalize_frontend_options("json_schema", {"any_order": True}),
            )
        source = {
            "triggers": ["<a", "<b"],
            "structures": [
                {"begin": "<a>", "schema": {"type": "integer"}, "end": "</a>"},
                {"begin": "<b>", "schema": {"type": "integer"}, "end": "</b>"},
            ],
            "required_structure": True,
        }
        without = dict(source)
        without["required_structure"] = False
        # Stock native ignores this field; equality must not be described as
        # native enforcement. Mixed is permitted to keep its explicit rejection.
        self.assertEqual(
            serialize_guidance_grammar(
                StructuredOutputOptions.STRUCTURAL_TAG, json.dumps(source)
            ),
            serialize_guidance_grammar(
                StructuredOutputOptions.STRUCTURAL_TAG, json.dumps(without)
            ),
        )
        with self.assertRaisesRegex(ValueError, "requires one tag"):
            serialize_llguidance_grammar("structural_tag", source, {})


@unittest.skipUnless(ARTIFACT.is_file(), "real Qwen P4 fixture unavailable")
class RealGuidanceFrontendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hf = AutoTokenizer.from_pretrained(SOURCE, local_files_only=True)
        cls.ll = llguidance_hf.from_tokenizer(cls.hf, VOCAB_SIZE)
        cls.runtime = MixedTokenizer.from_file(ARTIFACT)
        mapping = json.loads(MAPPING.read_text())
        cls.permutation = base64.b64decode(mapping["table_base64"], validate=True)
        inverse = bytearray(256)
        for index, value in enumerate(cls.permutation):
            inverse[value] = index
        cls.inverse = bytes(inverse)
        cls.adapter = MixedVllmTokenizer(DEPLOYMENT)
        cls.temporary = tempfile.TemporaryDirectory(prefix="guidance-frontend-")
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.work = Path(cls.temporary.name)
        cls.environment = patch.dict(
            os.environ,
            {"MIXED_GRAMMAR_DIRECTORY": str(cls.work)},
            clear=False,
        )
        cls.environment.start()
        cls.addClassCleanup(cls.environment.stop)
        cls.compiler = MixedLLGuidanceCompiler(cls.adapter, VOCAB_SIZE)

    def build(self, kind, source, options=None, label="grammar"):
        # All immutable handles live directly under the process-wide registry
        # root; label documents intent without changing artifact paths.
        output = self.work
        result = build_grammar(
            SOURCE,
            ARTIFACT,
            MAPPING,
            PROFILE,
            kind,
            source,
            output,
            backend="guidance",
            frontend_options=options,
        )
        matcher = self.compiler.create_matcher(result["handle"])
        self.assertFalse(matcher.is_error(), matcher.get_error())
        return result, matcher

    def native_matcher(self, grammar):
        matcher = llguidance.LLMatcher(self.ll, grammar)
        self.assertFalse(matcher.is_error(), matcher.get_error())
        return matcher

    def mixed_tokens(self, text):
        return self.runtime.encode_segment(text.encode().translate(self.permutation))

    def restored_text(self, tokens):
        return b"".join(self.runtime.token_bytes(token) for token in tokens).translate(
            self.inverse
        )

    def assert_selected_path(self, native, mixed, tokens, expected_text):
        for index, token in enumerate(tokens):
            native_mask = native.compute_bitmask()
            mixed_mask = mixed.compute_bitmask()
            self.assertIsNotNone(native_mask)
            self.assertIsNotNone(mixed_mask)
            for mask, label in ((native_mask, "native"), (mixed_mask, "mixed")):
                offset = (token // 32) * 4
                word = int.from_bytes(mask[offset : offset + 4], "little")
                self.assertTrue(
                    word & (1 << (token % 32)), (index, token, label)
                )
            self.assertEqual(native.consume_token(token), mixed.consume_token(token))
            self.assertEqual(native.is_error(), mixed.is_error())
        self.assertEqual(native.is_accepting(), mixed.is_accepting())
        self.assertEqual(self.restored_text(tokens), expected_text.encode())

    def assert_full_mask(self, native, mixed, context):
        native_mask = native.compute_bitmask()
        mixed_mask = mixed.compute_bitmask()
        difference = int.from_bytes(native_mask, "little") ^ int.from_bytes(
            mixed_mask, "little"
        )
        different_ids = []
        while difference:
            bit = difference & -difference
            different_ids.append(bit.bit_length() - 1)
            difference ^= bit
        self.assertFalse(different_ids, (context, different_ids))

    def assert_full_path(self, native, mixed, tokens):
        for index, token in enumerate(tokens):
            self.assert_full_mask(native, mixed, (index, token))
            self.assertEqual(native.consume_token(token), mixed.consume_token(token))
        self.assert_full_mask(native, mixed, ("final", len(tokens)))
        self.assertTrue(native.is_accepting())
        self.assertTrue(mixed.is_accepting())

    def test_direct_id_trigger_mask_consume_text_and_digest(self):
        source = structural_source()
        grammar = serialize_llguidance_grammar(
            "structural_tag", source, {"trigger_mode": "native-special"}
        )
        result, mixed = self.build(
            "structural_tag", source, {"trigger_mode": "native-special"}, "special"
        )
        self.assertEqual(
            result["prepare_limits"],
            {"max_direct_tail_states": 4096, "max_direct_tail_depth": 16},
        )
        native = self.native_matcher(grammar)
        body = '{"value":1}'
        native_body = self.ll.tokenize_str(body)
        mixed_body = self.mixed_tokens(body)
        self.assertEqual(native_body, mixed_body)
        for matcher in (native, mixed):
            mask = matcher.compute_bitmask()
            offset = (IM_START // 32) * 4
            word = int.from_bytes(mask[offset : offset + 4], "little")
            self.assertTrue(word & (1 << (IM_START % 32)))
            self.assertTrue(matcher.consume_token(IM_START))
        self.assert_selected_path(native, mixed, native_body, body)
        self.assertEqual(
            self.restored_text([IM_START] + mixed_body),
            ("<|im_start|>" + body).encode(),
        )
        default, _ = self.build("structural_tag", source, None, "default")
        literal, _ = self.build(
            "structural_tag", source, {"trigger_mode": "literal"}, "literal"
        )
        self.assertEqual(Path(default["path"]).read_bytes(), Path(literal["path"]).read_bytes())
        self.assertNotEqual(Path(default["path"]).read_bytes(), Path(result["path"]).read_bytes())
        self.assertNotEqual(default["handle"], result["handle"])
        self.assertEqual(
            hashlib.sha256(Path(result["path"]).read_bytes()).hexdigest(),
            result["handle"][6:],
        )
        auto = build_grammar(
            SOURCE, ARTIFACT, MAPPING, PROFILE, "structural_tag", source,
            self.work, backend="auto",
            frontend_options={"trigger_mode": "native-special"},
        )
        self.assertEqual(auto["backend"], "guidance")
        self.assertEqual(auto["selection"], "auto_fallback")
        self.assertEqual(auto["fallback_reason"], "guidance-only-trigger-mode")

    def test_direct_trigger_initial_full_mask_parity(self):
        source = structural_source()
        grammar = serialize_llguidance_grammar(
            "structural_tag", source, {"trigger_mode": "native-special"}
        )
        _, mixed = self.build(
            "structural_tag", source, {"trigger_mode": "native-special"},
            "special-initial-full-mask",
        )
        native = self.native_matcher(grammar)
        self.assert_full_mask(native, mixed, "initial StructTag TAG_TEXT")

    def test_native_special_structural_stock_open_whitespace_and_digest(self):
        source = open_structural_source()
        open_options = {"trigger_mode": "native-special"}
        grammar = serialize_llguidance_grammar(
            "structural_tag", source, open_options
        )
        stock_open = serialize_guidance_grammar(
            StructuredOutputOptions.STRUCTURAL_TAG, source
        )
        self.assertEqual(grammar, stock_open)
        opened, mixed = self.build(
            "structural_tag", source, open_options, "structural-open-flexible"
        )
        native = self.native_matcher(stock_open)
        body = '{"value": 1, "nested": {"x": 2}, "extra": 3}'
        native_body = self.ll.tokenize_str(body)
        self.assertEqual(native_body, self.mixed_tokens(body))
        for matcher in (native, mixed):
            self.assertTrue(matcher.consume_token(IM_START))
        self.assert_selected_path(native, mixed, native_body, body)
        self.assertTrue(native.is_accepting())
        self.assertTrue(mixed.is_accepting())
        self.assertEqual(
            self.restored_text([IM_START] + native_body),
            ("<|im_start|>" + body).encode(),
        )

        # Stock wraps its serialized {"grammars": ...} JSON frontend in %json,
        # so nested explicit additionalProperties:false is ignored. Reproduce,
        # rather than improve, that native acceptance-language behavior.
        nested_extra = '{"value":1,"nested":{"x":2,"extra":9}}'
        native_nested = self.native_matcher(stock_open)
        _, mixed_nested = self.build(
            "structural_tag", source, open_options, "structural-nested-extra"
        )
        self.assertTrue(native_nested.consume_token(IM_START))
        self.assertTrue(mixed_nested.consume_token(IM_START))
        nested_tokens = self.ll.tokenize_str(nested_extra)
        self.assertEqual(nested_tokens, self.mixed_tokens(nested_extra))
        self.assert_selected_path(native_nested, mixed_nested, nested_tokens, nested_extra)
        self.assertTrue(native_nested.is_accepting())
        self.assertTrue(mixed_nested.is_accepting())

        malformed = '{"value":1,"nested":{"x":2],"extra":3}'
        native_invalid = self.native_matcher(stock_open)
        _, mixed_invalid = self.build(
            "structural_tag", source, open_options, "structural-malformed"
        )
        self.assertTrue(native_invalid.consume_token(IM_START))
        self.assertTrue(mixed_invalid.consume_token(IM_START))
        invalid_tokens = self.ll.tokenize_str(malformed)
        self.assertEqual(invalid_tokens, self.mixed_tokens(malformed))
        native_prefix = native_invalid.validate_tokens(invalid_tokens)
        mixed_prefix = mixed_invalid.validate_tokens(invalid_tokens)
        self.assertEqual(native_prefix, mixed_prefix)
        self.assertLess(native_prefix, len(invalid_tokens))
        native_invalid = self.native_matcher(stock_open)
        _, mixed_invalid = self.build(
            "structural_tag", source, open_options, "structural-malformed-2"
        )
        self.assertTrue(native_invalid.consume_token(IM_START))
        self.assertTrue(mixed_invalid.consume_token(IM_START))
        native_consume = native_invalid.consume_tokens(invalid_tokens)
        mixed_consume = mixed_invalid.consume_tokens(invalid_tokens)
        self.assertEqual(native_consume, mixed_consume)
        self.assertFalse(native_consume)

        literal, _ = self.build(
            "structural_tag", source, None, "structural-literal-digest"
        )
        self.assertNotEqual(opened["handle"], literal["handle"])
        self.assertNotEqual(
            Path(opened["path"]).read_bytes(), Path(literal["path"]).read_bytes()
        )

    def test_literal_trigger_remains_data_and_rejects_direct_special(self):
        source = structural_source()
        grammar = serialize_llguidance_grammar("structural_tag", source, {})
        _, mixed = self.build("structural_tag", source, None, "literal-runtime")
        native = self.native_matcher(grammar)
        prefix = "<|im_start|>"
        native_prefix = self.hf.encode(
            prefix, add_special_tokens=False, split_special_tokens=True
        )
        mixed_prefix = self.mixed_tokens(prefix)
        self.assertEqual(native_prefix, mixed_prefix)
        self.assertNotIn(IM_START, native_prefix)
        for matcher in (native, mixed):
            self.assertFalse(matcher.consume_token(IM_START))
            self.assertTrue(matcher.is_error())
        native = self.native_matcher(grammar)
        _, mixed = self.build("structural_tag", source, None, "literal-runtime-2")
        body = '{"value":1}'
        native_tokens = native_prefix + self.ll.tokenize_str(body)
        mixed_tokens = mixed_prefix + self.mixed_tokens(body)
        self.assertEqual(native_tokens, mixed_tokens)
        self.assert_selected_path(native, mixed, native_tokens, prefix + body)

    def test_unknown_special_trigger_fails_native_and_mixed_closed(self):
        source = structural_source("<|definitely_not_a_real_special_token|>")
        grammar = serialize_llguidance_grammar(
            "structural_tag", source, {"trigger_mode": "native-special"}
        )
        native = llguidance.LLMatcher(self.ll, grammar)
        self.assertTrue(native.is_error())
        with self.assertRaises(Exception):
            self.build(
                "structural_tag",
                source,
                {"trigger_mode": "native-special"},
                "unknown-special",
            )

    def test_non_strict_open_closed_nested_and_digest(self):
        options = normalize_frontend_options(
            "json_schema", {"strict_mode": False}
        )
        grammar = serialize_llguidance_grammar("json_schema", nested_schema(), options)
        opened, mixed = self.build("json_schema", nested_schema(), options, "open")
        native = self.native_matcher(grammar)
        native_tokens = self.ll.tokenize_str(OPEN_DOCUMENT)
        self.assertEqual(native_tokens, self.mixed_tokens(OPEN_DOCUMENT))
        self.assert_selected_path(native, mixed, native_tokens, OPEN_DOCUMENT)
        self.assertTrue(native.is_accepting())
        self.assertTrue(mixed.is_accepting())
        self.assertEqual(self.ll.decode_bytes(native_tokens), OPEN_DOCUMENT.encode())

        native_invalid = self.native_matcher(grammar)
        _, mixed_invalid = self.build(
            "json_schema", nested_schema(), options, "closed-extra"
        )
        tokens = self.ll.tokenize_str(CLOSED_EXTRA_DOCUMENT)
        self.assertEqual(tokens, self.mixed_tokens(CLOSED_EXTRA_DOCUMENT))
        self.assertEqual(
            native_invalid.validate_tokens(tokens),
            mixed_invalid.validate_tokens(tokens),
        )
        self.assertLess(native_invalid.validate_tokens(tokens), len(tokens))
        native_invalid = self.native_matcher(grammar)
        _, mixed_invalid = self.build(
            "json_schema", nested_schema(), options, "closed-extra-2"
        )
        native_consume = native_invalid.consume_tokens(tokens)
        mixed_consume = mixed_invalid.consume_tokens(tokens)
        self.assertEqual(native_consume, mixed_consume)
        self.assertFalse(native_consume)

        strict_options = normalize_frontend_options("json_schema", {})
        strict_grammar = serialize_llguidance_grammar(
            "json_schema", nested_schema(), strict_options
        )
        strict, mixed_strict = self.build(
            "json_schema", nested_schema(), strict_options, "strict"
        )
        self.assertNotEqual(strict["handle"], opened["handle"])
        self.assertNotEqual(
            Path(strict["path"]).read_bytes(), Path(opened["path"]).read_bytes()
        )
        native_strict = self.native_matcher(strict_grammar)
        open_tokens = self.ll.tokenize_str(OPEN_DOCUMENT)
        self.assertEqual(
            native_strict.validate_tokens(open_tokens),
            mixed_strict.validate_tokens(open_tokens),
        )
        self.assertLess(native_strict.validate_tokens(open_tokens), len(open_tokens))
        native_strict = self.native_matcher(strict_grammar)
        _, mixed_strict = self.build(
            "json_schema", nested_schema(), strict_options, "strict-valid"
        )
        strict_tokens = self.ll.tokenize_str(STRICT_DOCUMENT)
        self.assertEqual(strict_tokens, self.mixed_tokens(STRICT_DOCUMENT))
        self.assert_selected_path(
            native_strict, mixed_strict, strict_tokens, STRICT_DOCUMENT
        )
        self.assertTrue(native_strict.is_accepting())
        self.assertTrue(mixed_strict.is_accepting())

    def test_non_strict_open_full_mask_parity(self):
        options = normalize_frontend_options(
            "json_schema", {"strict_mode": False}
        )
        grammar = serialize_llguidance_grammar("json_schema", nested_schema(), options)
        _, mixed = self.build(
            "json_schema", nested_schema(), options, "open-full-mask"
        )
        native = self.native_matcher(grammar)
        self.assert_full_path(native, mixed, self.ll.tokenize_str(OPEN_DOCUMENT))

    def test_strict_nested_full_mask_parity(self):
        options = normalize_frontend_options("json_schema", {})
        grammar = serialize_llguidance_grammar("json_schema", nested_schema(), options)
        _, mixed = self.build(
            "json_schema", nested_schema(), options, "strict-full-mask"
        )
        native = self.native_matcher(grammar)
        self.assert_full_path(native, mixed, self.ll.tokenize_str(STRICT_DOCUMENT))


    def assert_independent_selected_path(
        self, native, mixed, native_tokens, mixed_tokens, expected_text
    ):
        for label, matcher, tokens in (
            ("native", native, native_tokens), ("mixed", mixed, mixed_tokens)
        ):
            for index, token in enumerate(tokens):
                mask = matcher.compute_bitmask()
                self.assertIsNotNone(mask)
                offset = (token // 32) * 4
                word = int.from_bytes(mask[offset : offset + 4], "little")
                self.assertTrue(
                    word & (1 << (token % 32)), (label, index, token)
                )
                self.assertTrue(matcher.consume_token(token), (label, index, token))
            self.assertTrue(matcher.is_accepting(), matcher.get_error())
        self.assertEqual(self.ll.decode_bytes(native_tokens), expected_text.encode())
        self.assertEqual(self.restored_text(mixed_tokens), expected_text.encode())

    def test_modern_structural_tag_native_mixed_language_and_limits(self):
        source = {
            "type": "structural_tag",
            "format": {
                "type": "tag",
                "begin": "<result>",
                "content": {
                    "type": "json_schema",
                    "max_whitespace_cnt": 2,
                    "json_schema": {
                        "type": "object",
                        "properties": {"value": {"type": "integer", "enum": [7]}},
                        "required": ["value"],
                        "additionalProperties": False,
                    },
                },
                "end": "</result>",
            },
        }
        grammar = serialize_llguidance_grammar("structural_tag", source, {})
        _, mixed = self.build("structural_tag", source, None, "modern-tag")
        native = self.native_matcher(grammar)
        text = '<result>{"value":7}</result>'
        native_tokens = self.ll.tokenize_str(text)
        mixed_tokens = self.mixed_tokens(text)
        self.assert_independent_selected_path(
            native, mixed, native_tokens, mixed_tokens, text
        )
        for invalid in (
            '<result>{"value":8}</result>',
            '<result>{"value":   7}</result>',
        ):
            with self.subTest(invalid=invalid):
                native_invalid = self.native_matcher(grammar)
                _, mixed_invalid = self.build(
                    "structural_tag", source, None, "modern-tag-invalid"
                )
                native_tokens = self.ll.tokenize_str(invalid)
                mixed_tokens = self.mixed_tokens(invalid)
                self.assertLess(
                    native_invalid.validate_tokens(native_tokens), len(native_tokens)
                )
                self.assertLess(
                    mixed_invalid.validate_tokens(mixed_tokens), len(mixed_tokens)
                )

    def test_modern_thinking_sequence_native_mixed_unicode_budget(self):
        from mixed_tokenizer.deployment import build_tokenizer_deployment
        from mixed_tokenizer.trusted_thinking import native_thinking_response_spec
        from tests.test_p3_modern_structural import TAG_RESPONSE

        spec = native_thinking_response_spec(
            TAG_RESPONSE,
            prompt_state="open",
            enable_in_reasoning=True,
            thinking_max_chars=16,
            thinking_end_token_id=248069,
        )
        grammar = serialize_llguidance_grammar("structural_tag", spec.source, {})
        ids = {
            role: self.hf.convert_tokens_to_ids(token)
            for role, token in {
                "think_start": "<think>",
                "think_end": "</think>",
                "im_start": "<|im_start|>",
                "im_end": "<|im_end|>",
            }.items()
        }
        with tempfile.TemporaryDirectory(prefix="modern-thinking-deployment-") as tmp:
            deployment = Path(tmp) / "tokenizer"
            build_tokenizer_deployment(
                P4 / "service/tokenizer/mixed_tokenizer.json",
                deployment,
                qwen3_reasoning_ids=ids,
            )
            compiler = MixedLLGuidanceCompiler(
                MixedVllmTokenizer(deployment), VOCAB_SIZE
            )
            def build_bound(label):
                result = build_grammar(
                    SOURCE, ARTIFACT, MAPPING, PROFILE, "structural_tag",
                    spec.source, self.work, backend="guidance"
                )
                matcher = compiler.create_matcher(result["handle"])
                self.assertFalse(matcher.is_error(), matcher.get_error())
                return result, matcher

            _, mixed = build_bound("modern-thinking")
            native = self.native_matcher(grammar)
            text = 'αβ🙂</think><result>{"value":7}</result>'
            native_tokens = self.ll.tokenize_str(text)
            mixed_tokens = self.mixed_tokens(text)
            if self.restored_text(native_tokens) == text.encode():
                mixed_tokens = native_tokens
            self.assert_independent_selected_path(
                native, mixed, native_tokens, mixed_tokens, text
            )
            invalid = "α" * 17 + '</think><result>{"value":7}</result>'
            native_invalid = self.native_matcher(grammar)
            _, mixed_invalid = build_bound("modern-thinking-invalid")
            native_invalid_tokens = self.ll.tokenize_str(invalid)
            mixed_invalid_tokens = self.mixed_tokens(invalid)
            if self.restored_text(native_invalid_tokens) == invalid.encode():
                mixed_invalid_tokens = native_invalid_tokens
            self.assertLess(
                native_invalid.validate_tokens(native_invalid_tokens),
                len(native_invalid_tokens),
            )
            self.assertLess(
                mixed_invalid.validate_tokens(mixed_invalid_tokens),
                len(mixed_invalid_tokens),
            )


if __name__ == "__main__":
    unittest.main()
