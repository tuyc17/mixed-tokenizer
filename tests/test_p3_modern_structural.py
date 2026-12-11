"""Modern structural-tag serialization on the real LLGuidance frontend."""

import copy
import json
import unittest

import llguidance
from mixed_tokenizer.llguidance_build import serialize_llguidance_grammar
from mixed_tokenizer.trusted_thinking import native_thinking_response_spec
from vllm.v1.structured_output.backend_guidance import serialize_guidance_grammar
from vllm.v1.structured_output.backend_types import StructuredOutputOptions
from vllm.v1.structured_output.structural_tag import serialize_modern_structural_tag


TAG_RESPONSE = {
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


class ModernStructuralTagTests(unittest.TestCase):
    def assert_valid_dual_path(self, source):
        before = copy.deepcopy(source)
        trusted = serialize_llguidance_grammar("structural_tag", source, {})
        native = serialize_guidance_grammar(
            StructuredOutputOptions.STRUCTURAL_TAG, source, True, False
        )
        self.assertEqual(trusted, native)
        self.assertFalse(llguidance.LLMatcher.validate_grammar(trusted))
        self.assertEqual(source, before)
        return trusted

    def test_native_tag_and_open_thinking_sequence_validate(self):
        serialized = self.assert_valid_dual_path(TAG_RESPONSE)
        self.assertIn("%json", serialized)
        json_start = serialized.index("%json ") + len("%json ")
        schema, _ = json.JSONDecoder().raw_decode(serialized[json_start:])
        self.assertEqual(
            schema["x-guidance"]["whitespace_pattern"], r"[\x20\x0A\x0D\x09]{0,2}"
        )
        open_spec = native_thinking_response_spec(
            TAG_RESPONSE,
            prompt_state="open",
            enable_in_reasoning=True,
            thinking_max_chars=16,
            thinking_end_token_id=248069,
        )
        thinking = self.assert_valid_dual_path(open_spec.source)
        self.assertIn("{0,16}", thinking)
        self.assertIn(r"<\/think>", thinking)
        self.assertIn("<[248069]>", thinking)
        self.assertIn("<result>", thinking)

    def test_basic_combinators_and_unicode_text_validate(self):
        source = {
            "type": "structural_tag",
            "format": {
                "type": "sequence",
                "elements": [
                    {"type": "const_string", "value": "前缀"},
                    {"type": "or", "elements": [
                        {"type": "const_string", "value": "a"},
                        {"type": "optional", "content": {"type": "const_string", "value": "b"}},
                    ]},
                    {"type": "repeat", "min": 1, "max": 2,
                     "content": {"type": "const_string", "value": "x"}},
                ],
            },
        }
        self.assert_valid_dual_path(source)

    def test_unsupported_or_malformed_options_fail_closed(self):
        legacy = {"triggers": ["<x>"], "structures": []}
        self.assertIsNone(serialize_modern_structural_tag(legacy))
        invalid = []
        any_order = copy.deepcopy(TAG_RESPONSE)
        any_order["format"]["content"]["any_order"] = True
        invalid.append(any_order)
        unknown = copy.deepcopy(TAG_RESPONSE)
        unknown["format"]["content"]["indent"] = 2
        invalid.append(unknown)
        invalid.append({"type": "structural_tag", "format": {
            "type": "any_text", "max_tokens": 2,
        }})
        invalid.append({"type": "structural_tag", "format": {
            "type": "any_text", "excludes": [""],
        }})
        invalid.append({"type": "structural_tag", "format": {
            "type": "token", "token": -1,
        }})
        for source in invalid:
            with self.subTest(source=source):
                with self.assertRaises(ValueError):
                    serialize_modern_structural_tag(source)


if __name__ == "__main__":
    unittest.main()
