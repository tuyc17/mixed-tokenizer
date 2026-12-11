"""Structured native preparation must equal every legacy JSON value."""
from __future__ import annotations

import gc
import json
import unittest

import xgrammar as xgr


class StructuredBytePreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.info = xgr.TokenizerInfo(
            [bytes([i]) for i in range(256)] + [b'<eos>'], stop_token_ids=[256]
        )
        cls.compiler = xgr.GrammarCompiler(cls.info, max_threads=1, cache_enabled=False)

    def assert_legacy_equivalent(self, source, *, experimental=False):
        grammar = xgr.Grammar.from_ebnf(source)
        legacy = json.loads(self.compiler.prepare_byte_grammar(
            grammar, experimental_unproven=experimental
        ))
        structured = self.compiler.prepare_byte_grammar_value(
            grammar, experimental_unproven=experimental
        )
        expected = {
            'grammar': json.loads(legacy['grammar_json']),
            'plan': json.loads(legacy['plan_json']),
        }
        self.assertEqual(structured, expected)
        self.assertEqual(set(structured), {'grammar', 'plan'})
        self.assertIsInstance(structured['grammar'], dict)
        self.assertIsInstance(structured['plan'], dict)
        # Both values must remain valid inputs to the unchanged native compile API.
        compiled = self.compiler.compile_optimized_byte_grammar(
            xgr.Grammar.deserialize_json(json.dumps(structured['grammar'])),
            json.dumps(structured['plan']),
            experimental_unproven=experimental,
        )
        self.assertGreater(compiled.memory_size_bytes, 0)
        return structured

    def test_simple_and_non_tail_sidecars_match(self):
        simple = self.assert_legacy_equivalent('root ::= "a" [b-z]*')
        self.assertNotIn('rule_calls', simple['plan'])
        self.assertNotIn('stack_observers', simple['plan'])
        recursive = self.assert_legacy_equivalent(
            'root ::= expr\nexpr ::= "call(" expr ")" | "ok"'
        )
        self.assertIn('rule_calls', recursive['plan'])
        self.assertIn('stack_observers', recursive['plan'])

    def test_json_schema_and_experimental_flag_match(self):
        grammar = xgr.Grammar.from_json_schema(
            '{"type":"object","properties":{"answer":{"const":"a"}},'
            '"required":["answer"],"additionalProperties":false}'
        )
        legacy = json.loads(self.compiler.prepare_byte_grammar(grammar))
        structured = self.compiler.prepare_byte_grammar_value(grammar)
        self.assertEqual(structured, {
            'grammar': json.loads(legacy['grammar_json']),
            'plan': json.loads(legacy['plan_json']),
        })
        experimental_grammar = xgr.Grammar.from_regex('[\\u4e61-\\u4e62]+')
        legacy = json.loads(self.compiler.prepare_byte_grammar(
            experimental_grammar, experimental_unproven=True
        ))
        structured = self.compiler.prepare_byte_grammar_value(
            experimental_grammar, experimental_unproven=True
        )
        self.assertEqual(structured, {
            'grammar': json.loads(legacy['grammar_json']),
            'plan': json.loads(legacy['plan_json']),
        })

    def test_validation_and_cache_contract_are_preserved(self):
        grammar = xgr.Grammar.from_ebnf('root ::= "a"')
        with self.assertRaises(TypeError):
            self.compiler.prepare_byte_grammar_value(None)
        for value in (0, -1, 10000001, True, 1.5):
            with self.subTest(value=value), self.assertRaises((TypeError, ValueError)):
                self.compiler.prepare_byte_grammar_value(grammar, max_observer_nodes=value)
        with self.assertRaises(TypeError):
            self.compiler.prepare_byte_grammar_value(grammar, experimental_unproven=1)
        cached = xgr.GrammarCompiler(self.info, max_threads=1, cache_enabled=True)
        with self.assertRaisesRegex(RuntimeError, 'cache_enabled=False'):
            cached.prepare_byte_grammar_value(grammar)
    def test_repeated_results_are_reclaimed(self):
        grammar = xgr.Grammar.from_ebnf('root ::= "a" [b-z]*')

        def prepare():
            value = self.compiler.prepare_byte_grammar_value(grammar)
            self.assertIsInstance(value, dict)

        prepare()
        gc.collect()
        before = len(gc.get_objects())
        for _ in range(20):
            prepare()
        gc.collect()
        # A leaked opaque PyObject would retain hundreds of tracked containers per call.
        self.assertLessEqual(len(gc.get_objects()) - before, 64)


if __name__ == '__main__':
    unittest.main()
