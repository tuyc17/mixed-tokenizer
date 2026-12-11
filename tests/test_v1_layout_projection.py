"""V1: cheap TokenizerInfo layout invariants preserve translation semantics."""
from __future__ import annotations

import copy
import unittest
from unittest import mock

from mixed_tokenizer import grammar_ir as gi
from mixed_tokenizer.codec import digest_json
from mixed_tokenizer.permutation import BytePermutation


def tokenizer_info() -> dict:
    decoded = [bytes([value]).decode("latin-1") for value in range(256)]
    decoded += ["<eos>", "<pad-1>", "<pad-2>", "<pad-3>"]
    return {
        "vocab_size": 260,
        "vocab_type": 0,
        "add_prefix_space": False,
        "stop_token_ids": [256],
        "special_token_ids": [257, 258, 259],
        "decoded_vocab": decoded,
        "sorted_decoded_vocab": [[index, text] for index, text in enumerate(decoded)],
        "trie_subtree_nodes_range": list(range(1, 261)),
        "__VERSION__": gi.SERIALIZER_VERSION,
    }


class LayoutProjectionTests(unittest.TestCase):
    def setUp(self):
        self.permutation = BytePermutation(bytes(reversed(range(256))))

    def test_digest_schema_is_byte_identical(self):
        value = tokenizer_info()
        expected = digest_json({
            "vocab_size": value["vocab_size"],
            "stop_token_ids": value["stop_token_ids"],
            "special_token_ids": value["special_token_ids"],
            "sorted_ids": [row[0] for row in value["sorted_decoded_vocab"]],
            "trie": value["trie_subtree_nodes_range"],
        })
        self.assertEqual(gi.layout_digest(value), expected)

    def test_all_byte_values_translate_without_layout_or_input_changes(self):
        original = tokenizer_info()
        before = copy.deepcopy(original)
        translated = gi.translate_tokenizer_info(original, self.permutation)
        self.assertEqual(original, before)
        self.assertEqual(gi.layout_digest(translated), gi.layout_digest(original))
        self.assertEqual(
            translated["decoded_vocab"],
            [self.permutation.apply(value.encode("latin-1")).decode("latin-1")
             for value in original["decoded_vocab"]],
        )
        self.assertEqual(
            translated["sorted_decoded_vocab"],
            [[token_id, self.permutation.apply(value.encode("latin-1")).decode("latin-1")]
             for token_id, value in original["sorted_decoded_vocab"]],
        )
        self.assertIsNot(original, translated)
        self.assertIsNot(original["decoded_vocab"], translated["decoded_vocab"])
        self.assertIsNot(original["sorted_decoded_vocab"], translated["sorted_decoded_vocab"])

    def test_invariant_still_rejects_a_changed_layout(self):
        original = tokenizer_info()
        real_deepcopy = copy.deepcopy

        def corrupt_copy(value):
            result = real_deepcopy(value)
            result["trie_subtree_nodes_range"][0] += 1
            return result

        with mock.patch.object(gi.copy, "deepcopy", side_effect=corrupt_copy):
            with self.assertRaises(AssertionError):
                gi.translate_tokenizer_info(original, self.permutation)


if __name__ == "__main__":
    unittest.main()
