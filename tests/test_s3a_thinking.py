"""S3a thinking functional grammar and native/mixed prefix parity."""

from __future__ import annotations

import unittest

import torch
import xgrammar as xgr
from fixtures import profile_tables
from test_task03_grammar import compile_pair
from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.trusted_thinking import thinking_json_spec
from test_s1_trusted_constraints import SCHEMA

VOCAB = [bytes([index]) for index in range(256)] + [b"<eos>"]
EOS = 256
LOCAL_THINKING_MAX_CHARS = 16
INFO = xgr.TokenizerInfo(VOCAB, vocab_type=xgr.VocabType.RAW, stop_token_ids=[EOS])


class ThinkingFunctionalTests(unittest.TestCase):
    def assert_prefix_parity(self, spec, raw):
        from mixed_tokenizer.grammar_build import source_grammar

        grammar = source_grammar(spec.kind, spec.source, tokenizer_info=INFO)
        pair = compile_pair(grammar, INFO, BytePermutation(profile_tables()["P4"]))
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
            self.assertEqual(native.is_terminated(), mixed.is_terminated())
        self.assertTrue(native.is_terminated() and mixed.is_terminated())

    def test_prompt_closed_uses_body_schema_directly(self):
        spec = thinking_json_spec(SCHEMA, prompt_state="closed", thinking_max_chars=LOCAL_THINKING_MAX_CHARS)
        self.assertEqual(spec.kind, "json_schema")
        self.assert_prefix_parity(spec, b'{"city":"Paris"}')

    def test_prompt_open_thinking_then_json_and_character_bound(self):
        spec = thinking_json_spec(SCHEMA, prompt_state="open", thinking_max_chars=LOCAL_THINKING_MAX_CHARS)
        self.assertEqual(spec.kind, "structural_tag")
        self.assert_prefix_parity(spec, b'reason</think>{"city":"Paris"}')
        self.assert_prefix_parity(
            spec, b'a' * LOCAL_THINKING_MAX_CHARS + b'</think>{"city":"Paris"}'
        )
        from mixed_tokenizer.grammar_build import source_grammar

        grammar = source_grammar(spec.kind, spec.source, tokenizer_info=INFO)
        compiled = xgr.GrammarCompiler(
            INFO, max_threads=1, cache_enabled=False
        ).compile_grammar(grammar)
        matcher = xgr.GrammarMatcher(compiled)
        for byte in b"a" * LOCAL_THINKING_MAX_CHARS:
            self.assertTrue(matcher.accept_token(byte))
        self.assertFalse(matcher.accept_token(ord("b")))

    def test_none_character_limit_accepts_more_than_local_sixteen(self):
        spec = thinking_json_spec(
            SCHEMA, prompt_state="open", thinking_max_chars=None
        )
        self.assert_prefix_parity(
            spec, b'a' * 64 + b'</think>{"city":"Paris"}'
        )

    def test_invalid_prompt_state_is_rejected(self):
        with self.assertRaises(ValueError):
            thinking_json_spec(SCHEMA, prompt_state="unknown", thinking_max_chars=16)


if __name__ == "__main__":
    unittest.main()
