"""Schema-aware plan copies preserve ownership and translated bytes."""
from __future__ import annotations

import copy
import unittest

import xgrammar as xgr
from fixtures import profile_tables

from mixed_tokenizer.grammar_ir import translate_compilation_plan
from mixed_tokenizer.permutation import BytePermutation


class TypedPlanCopyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.info = xgr.TokenizerInfo(
            [bytes([index]) for index in range(256)] + [b"<eos>"],
            stop_token_ids=[256],
        )
        cls.compiler = xgr.GrammarCompiler(cls.info, max_threads=1, cache_enabled=False)
        cls.permutation = BytePermutation(profile_tables()["P4"])

    def assert_no_shared_containers(self, original, translated):
        if type(original) is list:
            self.assertIs(type(translated), list)
            self.assertIsNot(original, translated)
            self.assertEqual(len(original), len(translated))
            for left, right in zip(original, translated):
                self.assert_no_shared_containers(left, right)
        elif type(original) is dict:
            self.assertIs(type(translated), dict)
            self.assertIsNot(original, translated)
            self.assertEqual(original.keys(), translated.keys())
            for key in original:
                self.assert_no_shared_containers(original[key], translated[key])

    def observer_plan(self):
        grammar = xgr.Grammar.from_json_schema(
            '{"type":"object","properties":{"path":{"type":"string",'
            '"pattern":"^[a-z]+$"}},"required":["path"],'
            '"additionalProperties":false}'
        )
        return self.compiler.prepare_byte_grammar_value(grammar)["plan"]

    def test_no_aliases_input_preservation_and_byte_equality(self):
        original = self.observer_plan()
        self.assertTrue(original["observers"])
        before = copy.deepcopy(original)
        expected = translate_compilation_plan(
            copy.deepcopy(original), self.permutation, _consume=True
        )
        translated = translate_compilation_plan(original, self.permutation)
        self.assertEqual(original, before)
        self.assertEqual(translated, expected)
        self.assert_no_shared_containers(original, translated)

        original["sorted_token_ids"][0] = -1
        original["trie_subtree_nodes_range"][0] = -1
        original["observers"][0]["nodes"][0]["edges"][0][1] = -999
        self.assertNotEqual(translated["sorted_token_ids"][0], -1)
        self.assertNotEqual(translated["trie_subtree_nodes_range"][0], -1)
        self.assertNotEqual(translated["observers"][0]["nodes"][0]["edges"][0][1], -999)

    def test_internal_aliases_and_extension_values_remain_independent(self):
        original = self.observer_plan()
        shared = {"values": [1, 2]}
        original["diagnostic_alias_a"] = shared
        original["diagnostic_alias_b"] = shared
        original["diagnostic_tuple"] = ([3, 4],)
        translated = translate_compilation_plan(original, self.permutation)
        self.assertIs(translated["diagnostic_alias_a"], translated["diagnostic_alias_b"])
        self.assertIsNot(shared, translated["diagnostic_alias_a"])
        self.assertIsNot(shared["values"], translated["diagnostic_alias_a"]["values"])
        self.assertIsNot(
            original["diagnostic_tuple"][0], translated["diagnostic_tuple"][0]
        )
        self.assert_no_shared_containers(original, translated)


if __name__ == "__main__":
    unittest.main()
