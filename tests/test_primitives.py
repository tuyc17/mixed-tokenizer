"""Independent component checks for S4 subtask 1.

These tests cover byte substitution, prepared-segment BPE and artifact codecs.
They do not claim canonical frontend, native TokenizerInfo or model coverage.
The BPE oracle repeatedly scans a plain list; it shares no candidate heap,
linked nodes, versions or lookup tables with the implementation.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from mixed_tokenizer import bytelevel, codec
from mixed_tokenizer.bpe import ByteBPE, MergeRule
from mixed_tokenizer.permutation import BytePermutation

try:
    from .fixtures import SHA256Stream, permutations, profile_tables, seeded_table, swap_table
except ImportError:  # unittest discover -s tests imports modules at top level.
    from fixtures import SHA256Stream, permutations, profile_tables, seeded_table, swap_table


def scanning_bpe(
    data: bytes,
    vocab: dict[bytes, int],
    rules: list[MergeRule],
    *,
    rightmost: bool = False,
    result_id_priority: bool = False,
) -> list[int]:
    """Slow reference plus explicit priority mutants for fixture sensitivity."""
    pieces = [bytes([value]) for value in data]
    while True:
        candidates = []
        for position in range(len(pieces) - 1):
            for rule in rules:
                if (pieces[position], pieces[position + 1]) == (rule.left, rule.right):
                    priority = rule.result_id if result_id_priority else rule.rank
                    tie = -position if rightmost else position
                    candidates.append((priority, tie, position))
        if not candidates:
            return [vocab[piece] for piece in pieces]
        _, _, position = min(candidates)
        pieces[position:position + 2] = [pieces[position] + pieces[position + 1]]


def transformed_bpe(
    vocab: dict[bytes, int], rules: list[MergeRule], permutation: BytePermutation
) -> ByteBPE:
    # Derive expected transformed bytes by direct array indexing, not apply().
    table = permutation.table
    transform = lambda raw: bytes(table[value] for value in raw)
    return ByteBPE(
        {transform(raw): token_id for raw, token_id in vocab.items()},
        [MergeRule(transform(rule.left), transform(rule.right), rule.rank, rule.result_id)
         for rule in rules],
    )


class PermutationTests(unittest.TestCase):
    def test_TK02_all_256_values_and_65536_ordered_pairs_all_profiles(self) -> None:
        all_bytes = bytes(range(256))
        all_pairs = bytes(value for left in range(256) for right in range(256)
                          for value in (left, right))
        for name, permutation in permutations().items():
            with self.subTest(profile=name):
                table = permutation.table
                self.assertEqual(permutation.apply(all_bytes), bytes(table[value] for value in all_bytes))
                expected = bytes(table[value] for value in all_pairs)
                actual = permutation.apply(all_pairs)
                self.assertEqual(actual, expected)
                self.assertEqual(len(actual), 2 * 65536)
                self.assertEqual(permutation.restore(actual), all_pairs)
                # Round-trip the complete table and payload through the wire codec.
                restored = BytePermutation(codec.decode_bytes(codec.encode_bytes(table)))
                self.assertEqual(restored.apply(all_pairs), expected)
                self.assertEqual(codec.decode_bytes(codec.encode_bytes(actual)), expected)
                for data in (b"", b"\x00" * 257, b"\xff" * 257, b"\x00\xff" * 129):
                    self.assertEqual(permutation.apply(data), bytes(table[value] for value in data))
                    self.assertEqual(permutation.restore(permutation.apply(data)), data)

    def test_TK02_invalid_tables_and_nonbytes_input(self) -> None:
        for table in (b"", bytes(range(255)), bytes(range(256)) + b"\x00",
                      b"\x00" * 256, bytes(range(255)) + b"\x00"):
            with self.subTest(table_length=len(table)), self.assertRaises(ValueError):
                BytePermutation(table)
        # Lists/str, including an out-of-range element, must not be coerced.
        for table in (list(range(256)), list(range(255)) + [256],
                      bytearray(range(256)), "x" * 256, None):
            with self.subTest(kind=type(table).__name__), self.assertRaises(TypeError):
                BytePermutation(table)
        permutation = BytePermutation(bytes(range(256)))
        for data in ("é", "\x00", bytearray(b"abc"), memoryview(b"abc"), None):
            for operation in (permutation.apply, permutation.restore):
                with self.subTest(operation=operation.__name__, kind=type(data).__name__):
                    with self.assertRaises(TypeError):
                        operation(data)

    def test_random_uses_os_draws_and_allows_fixed_points(self) -> None:
        # This controls the random provider, not a production seed API. Choosing
        # each upper endpoint produces the identity, a perfectly valid bijection.
        with patch("mixed_tokenizer.permutation.secrets.randbelow", side_effect=lambda bound: bound - 1) as draw:
            permutation = BytePermutation.random()
        self.assertEqual(permutation.table, bytes(range(256)))
        self.assertEqual([call.args[0] for call in draw.call_args_list], list(range(256, 1, -1)))
        # A real draw need only be a valid bijection, not a derangement or unequal
        # to another draw; those assertions would be probabilistic and incorrect.
        actual = BytePermutation.random()
        self.assertEqual(sorted(actual.table), list(range(256)))

    def test_S3_profile_recipe_and_sha_stream(self) -> None:
        tables = profile_tables()
        self.assertEqual(list(tables), [f"P{index}" for index in range(11)])
        for table in tables.values():
            self.assertEqual(sorted(table), list(range(256)))
        self.assertEqual(tables["P4"][0x22], 0x00)
        self.assertEqual([tables["P4"][value] for value in (0x61, 0x62, 0x63)], [1, 200, 2])
        self.assertEqual([tables["P5"][value] for value in (0xC3, 0xA9)], [0, 255])
        self.assertEqual(tables["P9"], swap_table(0x0A, 0x0D))
        for letter, name in zip("ABC", ("P6", "P7", "P8")):
            seed = f"S3-20261108-{letter}"
            self.assertEqual(tables[name], seeded_table(seed))
            # Independent bulk stream construction checks counters, NUL, word
            # order and crossing the boundary between two SHA-256 blocks.
            raw = b"".join(hashlib.sha256(seed.encode() + b"\0" + counter.to_bytes(8, "big")).digest()
                           for counter in range(2))
            expected = [int.from_bytes(raw[offset:offset + 4], "big") for offset in range(0, 64, 4)]
            stream = SHA256Stream(seed)
            self.assertEqual([stream.word() for _ in range(16)], expected)
        stream = SHA256Stream("reject-boundary")
        with patch.object(stream, "word", side_effect=[(1 << 32) - 1, 5]) as draw:
            self.assertEqual(stream.draw(3), 2)
            self.assertEqual(draw.call_count, 2)
        for bound in (0, -1, True, 1.5, (1 << 32) + 1):
            with self.subTest(bound=bound), self.assertRaises(ValueError):
                stream.draw(bound)


class BPETests(unittest.TestCase):
    def test_TK08_tie_and_stale_all_profiles_and_NUL_FF(self) -> None:
        vocab = {b"a": 0, b"aa": 1, b"aaa": 2}
        rules = [MergeRule(b"a", b"a", 0, 1), MergeRule(b"aa", b"a", 1, 2)]
        mappings = permutations()
        mappings["TK08-A0"] = BytePermutation(swap_table(0x61, 0x00))
        mappings["TK08-AF"] = BytePermutation(swap_table(0x61, 0xFF))
        for name, permutation in mappings.items():
            bpe = transformed_bpe(vocab, rules, permutation)
            for data, expected in ((b"aaa", [2]), (b"aaaa", [1, 1]), (b"aaaaa", [1, 2])):
                with self.subTest(profile=name, length=len(data)):
                    self.assertEqual(scanning_bpe(data, vocab, rules), expected)
                    self.assertEqual(bpe.encode_segment(permutation.apply(data)), expected)
        self.assertNotEqual(scanning_bpe(b"aaa", vocab, rules, rightmost=True), [2])

    def test_rank_priority_is_not_output_ID_priority(self) -> None:
        vocab = {b"a": 0, b"b": 1, b"c": 2, b"ab": 3, b"bc": 4}
        rules = [MergeRule(b"b", b"c", 0, 4), MergeRule(b"a", b"b", 1, 3)]
        self.assertEqual(scanning_bpe(b"abc", vocab, rules), [0, 4])
        self.assertEqual(scanning_bpe(b"abc", vocab, rules, result_id_priority=True), [3, 2])
        for name, permutation in permutations().items():
            with self.subTest(profile=name):
                bpe = transformed_bpe(vocab, rules, permutation)
                self.assertEqual(bpe.encode_segment(permutation.apply(b"abc")), [0, 4])

    def test_TK09_segment_boundaries_and_empty_segments(self) -> None:
        vocab = {b"a": 0, b"b": 1, b"ab": 2}
        rules = [MergeRule(b"a", b"b", 0, 2)]
        cases = (((b"a", b"b"), [0, 1]), ((b"ab",), [2]),
                 ((b"", b"a"), [0]), ((b"a", b""), [0]))
        for name, permutation in permutations().items():
            bpe = transformed_bpe(vocab, rules, permutation)
            for segments, expected in cases:
                with self.subTest(profile=name, segment_lengths=tuple(map(len, segments))):
                    actual = [token for segment in segments
                              for token in bpe.encode_segment(permutation.apply(segment))]
                    self.assertEqual(actual, expected)
        # No complete-string shortcut when ignore_merges is false.
        self.assertEqual(ByteBPE(vocab, []).encode_segment(b"ab"), [0, 1])

    def test_random_scanning_oracle_1500_cases(self) -> None:
        rng = random.Random(0x5343425045)  # Test generation only, no production seed.
        profiles = list(permutations().items())
        alphabet = (0x00, 0x61, 0x62, 0xFF)
        checked = 0
        for model_index in range(50):
            vocab = {bytes([value]): index for index, value in enumerate(alphabet)}
            pairs = []
            for _ in range(90):
                words = tuple(vocab)
                left, right = rng.choice(words), rng.choice(words)
                if len(left + right) > 8 or (left, right) in pairs:
                    continue
                if left + right not in vocab:
                    vocab[left + right] = len(vocab)
                pairs.append((left, right))
            # Shuffle rank independently of vocabulary/newID insertion order.
            rng.shuffle(pairs)
            rules = [MergeRule(left, right, rank, vocab[left + right])
                     for rank, (left, right) in enumerate(pairs)]
            bpes = [(name, permutation, transformed_bpe(vocab, rules, permutation))
                    for name, permutation in profiles]
            for sample in range(30):
                data = bytes(rng.choice(alphabet) for _ in range(rng.randrange(81)))
                expected = scanning_bpe(data, vocab, rules)
                name, permutation, bpe = bpes[sample % len(bpes)]
                with self.subTest(model=model_index, sample=sample, profile=name):
                    actual = bpe.encode_segment(permutation.apply(data))
                    self.assertEqual(actual, expected)
                    # Independent conservation check catches stale merges that
                    # silently drop or duplicate consumed bytes.
                    by_id = {token_id: raw for raw, token_id in vocab.items()}
                    self.assertEqual(b"".join(by_id[token] for token in actual), data)
                checked += 1
        self.assertEqual(checked, 1500)

    def test_configuration_is_a_snapshot_and_calls_are_independent(self) -> None:
        vocab = {b"a": 0, b"b": 1, b"ab": 2}
        rules = [MergeRule(b"a", b"b", 0, 2)]
        bpe = ByteBPE(vocab, rules)
        vocab[b"a"] = 100
        rules.clear()
        for data, expected in ((b"ab", [2]), (b"", []), (b"a", [0]), (b"abab", [2, 2])):
            self.assertEqual(bpe.encode_segment(data), expected)

    def test_missing_initial_byte_not_hidden_by_whole_word(self) -> None:
        bpe = ByteBPE({b"a": 0, b"ab": 1}, [])
        with self.assertRaises(ValueError):
            bpe.encode_segment(b"ab")
        self.assertEqual(bpe.encode_segment(b"a"), [0])

    def test_ignore_merges_whole_vocabulary_precedes_short_paths(self) -> None:
        direct = ByteBPE({b"ab": 7}, [], ignore_merges=True)
        self.assertEqual(direct.encode_segment(b"ab"), [7])
        self.assertEqual(direct.encode_segment(b""), [])
        with self.assertRaises(ValueError):
            direct.encode_segment(b"ba")
        with self.assertRaises(ValueError):
            ByteBPE({b"ab": 7}, []).encode_segment(b"ab")

        class BytesSubclass(bytes):
            pass

        normalized = ByteBPE(
            {BytesSubclass(b"a"): 0, BytesSubclass(b"ab"): 1},
            [],
            ignore_merges=True,
        )
        self.assertEqual(normalized.encode_segment(b"ab"), [1])
        self.assertEqual(normalized.encode_segment(b"aa"), [0, 0])

    def test_duplicate_and_inconsistent_merges_rejected(self) -> None:
        vocab = {b"a": 0, b"b": 1, b"ab": 2, b"ba": 3}
        bad_rules = [
            [MergeRule(b"a", b"b", 0, 2), MergeRule(b"a", b"b", 1, 2)],
            [MergeRule(b"a", b"b", 0, 2), MergeRule(b"b", b"a", 0, 3)],
            [MergeRule(b"a", b"b", 0, 3)],
            [MergeRule(b"a", b"c", 0, 2)],
            [MergeRule(b"a", b"a", 0, 2)],
        ]
        for index, rules in enumerate(bad_rules):
            with self.subTest(case=index), self.assertRaises(ValueError):
                ByteBPE(vocab, rules)
        with self.assertRaises(TypeError):
            ByteBPE(vocab, [(b"a", b"b", 0, 2)])

    def test_invalid_ID_rank_operand_vocabulary_and_options(self) -> None:
        for bad in (True, 1.5, "1", None):
            with self.subTest(field="rank", value=repr(bad)), self.assertRaises(TypeError):
                MergeRule(b"a", b"a", bad, 1)
            with self.subTest(field="result_id", value=repr(bad)), self.assertRaises(TypeError):
                MergeRule(b"a", b"a", 0, bad)
            with self.subTest(field="vocab_id", value=repr(bad)), self.assertRaises(TypeError):
                ByteBPE({b"a": bad}, [])
        for args in ((b"a", b"a", -1, 1), (b"a", b"a", 0, -1),
                     (b"", b"a", 0, 1), (b"a", b"", 0, 1)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                MergeRule(*args)
        for args in (("a", b"a", 0, 1), (b"a", "a", 0, 1)):
            with self.subTest(args=args), self.assertRaises(TypeError):
                MergeRule(*args)
        for vocab in ({b"a": 0, b"b": 0}, {b"": 0}, {b"a": -1}):
            with self.subTest(vocab=vocab), self.assertRaises(ValueError):
                ByteBPE(vocab, [])
        with self.assertRaises(TypeError):
            ByteBPE({"a": 0}, [])
        for option, value in {"dropout": 0.5, "byte_fallback": True,
                              "unk_token": "?", "fuse_unk": True,
                              "continuing_subword_prefix": "##", "end_of_word_suffix": "</w>"}.items():
            with self.subTest(option=option), self.assertRaises(TypeError):
                ByteBPE({b"a": 0}, [], **{option: value})
        for value in (0, 1, "true", None):
            with self.subTest(option="ignore_merges", value=value), self.assertRaises(TypeError):
                ByteBPE({b"a": 0}, [], ignore_merges=value)
        bpe = ByteBPE({b"a": 0}, [])
        for data in ("a", "中", bytearray(b"a"), memoryview(b"a"), None):
            with self.subTest(input_type=type(data).__name__), self.assertRaises(TypeError):
                bpe.encode_segment(data)


class ByteLevelTests(unittest.TestCase):
    def test_independent_byte_alphabet_and_all_bytes(self) -> None:
        visible = tuple(range(33, 127)) + tuple(range(161, 173)) + tuple(range(174, 256))
        missing = [value for value in range(256) if value not in visible]
        expected = {value: chr(value) for value in visible}
        expected.update({value: chr(256 + offset) for offset, value in enumerate(missing)})
        carriers = "".join(expected[value] for value in range(256))
        self.assertEqual(bytelevel.decode_vocab_spelling(carriers), bytes(range(256)))
        self.assertEqual(tuple(carriers), bytelevel.BYTE_TO_CARRIER)
        self.assertEqual(bytelevel.decode_vocab_spelling("Ġ"), b" ")
        self.assertNotEqual("Ġ".encode(), b" ")
        self.assertEqual(bytelevel.decode_vocab_spelling("é"), b"\xe9")

    def test_noncarrier_unicode_empty_and_nonstring_rejected(self) -> None:
        for value in ("", " ", "中", "😀", "e\u0301", "\ufffd", "\x00", "\ud800", b"a", None):
            with self.subTest(value=repr(value)), self.assertRaises(ValueError):
                bytelevel.decode_vocab_spelling(value)


class CodecTests(unittest.TestCase):
    def _load(self, raw: bytes) -> object:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.json"
            path.write_bytes(raw)
            return codec.load_json(path)

    def test_canonical_json_and_raw_bytes_are_lossless(self) -> None:
        value = {"z": [0, 255], "text": "中\x00é", "a": {"b": False}}
        expected = b'{"a":{"b":false},"text":"\\u4e2d\\u0000\\u00e9","z":[0,255]}'
        self.assertEqual(codec.canonical_json(value), expected)
        self.assertEqual(codec.digest_json(value), hashlib.sha256(expected).hexdigest())
        self.assertEqual(self._load(expected), value)
        self.assertEqual(codec.canonical_json({"b": 1, "a": 2}), codec.canonical_json({"a": 2, "b": 1}))
        for data in (b"", b"\x00\xff", bytes(range(256)), b"\xc3\x28\xff"):
            self.assertEqual(codec.decode_bytes(codec.encode_bytes(data)), data)

    def test_duplicate_JSON_fields_even_when_nested_rejected(self) -> None:
        for raw in (b'{"a":1,"a":2}', b'{"a":{"b":1,"b":1}}',
                    b'[{"a":0,"a":1}]', b'{"a":1,"\\u0061":2}'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                self._load(raw)

    def test_nonstandard_malformed_and_oversized_JSON_rejected(self) -> None:
        for raw in (b'{"a":NaN}', b'{"a":Infinity}', b'{"a":-Infinity}',
                    b'{"a":', b'\xff', b'{"a":1}\x00'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                self._load(raw)
        with patch.object(codec, "MAX_JSON_BYTES", 16):
            with self.assertRaises(ValueError):
                self._load(b'{"long":"01234567890123456789"}')
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                codec.canonical_json(value)

    def test_invalid_or_noncanonical_base64_rejected(self) -> None:
        for value in (None, 0, True, b"AA==", "é", "中", "AA", "AA===", "AA==\n",
                      " AA==", "AB==", "AAB=", "_w==", "@@==", "AA==AA=="):
            with self.subTest(value=repr(value)), self.assertRaises(ValueError):
                codec.decode_bytes(value)

    def test_integer_and_exact_key_validation(self) -> None:
        self.assertEqual(codec.require_int(0, "test", 1), 0)
        for value in (True, False, -1, 1.5, "0", None, 256):
            with self.subTest(value=repr(value)), self.assertRaises(ValueError):
                codec.require_int(value, "test", 256)
        self.assertEqual(codec.require_keys({"a": 1}, {"a"}, "test"), {"a": 1})
        for value in ({}, {"a": 1, "b": 2}, {"b": 2}, [], None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                codec.require_keys(value, {"a"}, "test")


if __name__ == "__main__":
    unittest.main()
