"""Consuming translation is identical to the public non-mutating API."""
from __future__ import annotations

import copy
import unittest

import xgrammar as xgr
from fixtures import profile_tables

from mixed_tokenizer.grammar_ir import translate_compilation_plan, translate_optimized_grammar
from mixed_tokenizer.permutation import BytePermutation


class ConsumingTranslationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.info = xgr.TokenizerInfo(
            [bytes([index]) for index in range(256)] + [b"<eos>"],
            stop_token_ids=[256],
        )
        cls.compiler = xgr.GrammarCompiler(cls.info, max_threads=1, cache_enabled=False)
        cls.permutation = BytePermutation(profile_tables()["P4"])

    def assert_consuming_equivalent(self, grammar):
        prepared = self.compiler.prepare_byte_grammar_value(grammar)
        grammar_value = prepared["grammar"]
        plan_value = prepared["plan"]
        grammar_before = copy.deepcopy(grammar_value)
        plan_before = copy.deepcopy(plan_value)

        expected_grammar = translate_optimized_grammar(grammar_value, self.permutation)
        expected_plan = translate_compilation_plan(plan_value, self.permutation)
        self.assertEqual(grammar_value, grammar_before)
        self.assertEqual(plan_value, plan_before)

        actual_grammar = translate_optimized_grammar(
            grammar_value, self.permutation, _consume=True
        )
        actual_plan = translate_compilation_plan(
            plan_value, self.permutation, _consume=True
        )
        self.assertIs(actual_grammar, grammar_value)
        self.assertIs(actual_plan, plan_value)
        self.assertEqual(actual_grammar, expected_grammar)
        self.assertEqual(actual_plan, expected_plan)

    def test_ebnf_json_schema_and_recursive_values(self):
        self.assert_consuming_equivalent(xgr.Grammar.from_ebnf('root ::= "a" [b-z]*'))
        self.assert_consuming_equivalent(xgr.Grammar.from_json_schema(
            '{"type":"object","properties":{"path":{"type":"string",'
            '"pattern":"^[a-z]+$"}},"required":["path"],'
            '"additionalProperties":false}'
        ))
        self.assert_consuming_equivalent(xgr.Grammar.from_ebnf(
            'root ::= expr\nexpr ::= "call(" expr ")" | "ok"'
        ))

    def test_consume_flag_must_be_boolean(self):
        grammar = xgr.Grammar.from_ebnf('root ::= "a"')
        prepared = self.compiler.prepare_byte_grammar_value(grammar)
        for function, value in (
            (translate_optimized_grammar, prepared["grammar"]),
            (translate_compilation_plan, prepared["plan"]),
        ):
            with self.subTest(function=function.__name__), self.assertRaises(TypeError):
                function(value, self.permutation, _consume=1)


if __name__ == "__main__":
    unittest.main()
