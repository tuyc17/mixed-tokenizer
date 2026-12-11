"""S1 trusted request mapping and native/mixed prefix parity."""

from __future__ import annotations

import json
import unittest

import torch
import xgrammar as xgr
from fixtures import profile_tables
from test_task03_grammar import compile_pair

from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.trusted_constraints import response_format_spec, tools_spec

VOCAB = [bytes([index]) for index in range(256)] + [b"<eos>"]
EOS = 256
INFO = xgr.TokenizerInfo(VOCAB, vocab_type=xgr.VocabType.RAW, stop_token_ids=[EOS])
SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string", "enum": ["Paris"]}},
    "required": ["city"],
    "additionalProperties": False,
}
TOOLS = [
    {
        "type": "function",
        "function": {"name": "get_weather", "parameters": SCHEMA, "strict": True},
    }
]
TOOL_CALL = b'<tool_call>\n{"name": "get_weather", "arguments": {"city":"Paris"}}\n</tool_call>'
STRUCTURAL = {
    "type": "structural_tag",
    "structures": [
        {
            "begin": "<result>",
            "schema": {
                "type": "object",
                "properties": {"value": {"type": "integer", "minimum": 0, "maximum": 9}},
                "required": ["value"],
                "additionalProperties": False,
            },
            "end": "</result>",
        }
    ],
    "triggers": ["<result>"],
}


class S1TrustedConstraintTests(unittest.TestCase):
    def assert_prefix_parity(self, spec, outputs):
        from mixed_tokenizer.grammar_build import source_grammar

        grammar = source_grammar(spec.kind, spec.source, tokenizer_info=INFO)
        pair = compile_pair(grammar, INFO, BytePermutation(profile_tables()["P4"]))
        for raw in outputs:
            with self.subTest(output=raw):
                native = xgr.GrammarMatcher(pair.native)
                mixed = xgr.GrammarMatcher(pair.mixed)
                for byte in list(raw) + [EOS]:
                    left = xgr.allocate_token_bitmask(1, len(VOCAB))
                    right = xgr.allocate_token_bitmask(1, len(VOCAB))
                    self.assertEqual(
                        native.fill_next_token_bitmask(left),
                        mixed.fill_next_token_bitmask(right),
                    )
                    self.assertTrue(torch.equal(left, right))
                    self.assertEqual(native.accept_token(byte), mixed.accept_token(byte))
                    self.assertTrue(native.is_terminated() == mixed.is_terminated())
                self.assertTrue(native.is_terminated() and mixed.is_terminated())

    def test_response_format_mapping_and_prefix_parity(self):
        self.assertIsNone(response_format_spec(None))
        self.assertIsNone(response_format_spec({"type": "text"}))
        cases = [
            (response_format_spec({"type": "json_object"}), [b'{"x":1}']),
            (
                response_format_spec(
                    {
                        "type": "json_schema",
                        "json_schema": {"name": "weather", "schema": SCHEMA},
                    }
                ),
                [b'{"city":"Paris"}'],
            ),
            (response_format_spec(STRUCTURAL), [b'<result>{"value":1}</result>']),
        ]
        for spec, outputs in cases:
            self.assertIsNotNone(spec)
            self.assert_prefix_parity(spec, outputs)

    def test_tool_choice_mapping_and_prefix_parity(self):
        self.assertIsNone(tools_spec(TOOLS, "none"))
        for choice, outputs in (
            ("auto", [b"hello", TOOL_CALL]),
            ("required", [TOOL_CALL]),
            ({"type": "function", "function": {"name": "get_weather"}}, [TOOL_CALL]),
        ):
            with self.subTest(choice=choice):
                spec = tools_spec(TOOLS, choice, parallel_tool_calls=False)
                self.assertIsNotNone(spec)
                self.assertEqual(spec.kind, "structural_tag")
                if choice == "required":
                    self.assertEqual(spec.source["format"]["type"], "tag")
                    from mixed_tokenizer.grammar_build import source_grammar

                    grammar = source_grammar(
                        spec.kind, spec.source, tokenizer_info=INFO
                    )
                    compiled = xgr.GrammarCompiler(
                        INFO, max_threads=1, cache_enabled=False
                    ).compile_grammar(grammar)
                    matcher = xgr.GrammarMatcher(compiled)
                    for byte in TOOL_CALL:
                        self.assertTrue(matcher.accept_token(byte))
                    self.assertFalse(matcher.accept_token(ord("<")))
                self.assert_prefix_parity(spec, outputs)

    def test_invalid_requests_are_rejected_before_compilation(self):
        with self.assertRaises(ValueError):
            response_format_spec({"type": "json_schema"})
        with self.assertRaises(ValueError):
            tools_spec(TOOLS, "invalid")
        with self.assertRaises(ValueError):
            tools_spec(
                TOOLS,
                {"type": "function", "function": {"name": "missing"}},
            )


if __name__ == "__main__":
    unittest.main()