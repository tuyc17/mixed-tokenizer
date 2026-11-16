"""Input acceleration must preserve ranked BPE and bounded shared state.

These are algorithm/cache tests, not model or HTTP performance evidence.  The
full pinned-tokenizer and renderer suites exercise the production vocabulary,
input envelope checks, length admission, deepcopy and spawned workers.
"""

import random
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from fixtures import permutations
from test_primitives import scanning_bpe

from mixed_tokenizer.bpe import ByteBPE, MergeRule


def fixture(permutation, **cache_options):
    """An intentionally ambiguous vocabulary: lookup is not valid BPE."""
    vocab = {bytes([value]): value for value in range(256)}
    vocab.update({b"ab": 300, b"bc": 301, b"abc": 302, b"aa": 303, b"aaa": 304})
    rules = [
        MergeRule(b"b", b"c", 0, 301),
        MergeRule(b"a", b"b", 1, 300),
        MergeRule(b"ab", b"c", 2, 302),
        MergeRule(b"a", b"a", 3, 303),
        MergeRule(b"aa", b"a", 4, 304),
    ]
    return (
        ByteBPE(
            {permutation.apply(raw): tid for raw, tid in vocab.items()},
            [
                MergeRule(
                    permutation.apply(rule.left),
                    permutation.apply(rule.right),
                    rule.rank,
                    rule.result_id,
                )
                for rule in rules
            ],
            **cache_options,
        ),
        vocab,
        rules,
    )


class InputAccelerationTests(unittest.TestCase):
    def test_short_paths_keep_unique_merge_and_missing_byte_rules(self):
        """Short segments may skip allocation, never skip semantic checks."""
        for name in ("P4", "P6"):
            permutation = permutations()[name]
            bpe, vocab, rules = fixture(permutation)
            with patch.object(bpe, "_encode_uncached", side_effect=AssertionError):
                for value in range(256):
                    raw = bytes([value])
                    self.assertEqual(
                        bpe.encode_segment(permutation.apply(raw)), [value]
                    )
                for raw in (b"ab", b"bc", b"aa", b"ba", b"\x00\xff", b"\xff\x00"):
                    with self.subTest(profile=name, raw=raw):
                        self.assertEqual(
                            bpe.encode_segment(permutation.apply(raw)),
                            scanning_bpe(raw, vocab, rules),
                        )
            self.assertEqual(bpe.cache_info()["entries"], 0)
        self.assertEqual(
            ByteBPE({b"a": 0, b"b": 1, b"ab": 2}, []).encode_segment(b"ab"), [0, 1]
        )
        with self.assertRaisesRegex(ValueError, "offset 1"):
            ByteBPE({b"a": 0, b"ab": 2}, []).encode_segment(b"ab")
        with self.assertRaisesRegex(ValueError, "offset 0"):
            ByteBPE({b"b": 1, b"ab": 2}, []).encode_segment(b"ab")

    def test_warm_results_match_independent_ranked_oracle_and_are_owned_lists(self):
        """Cold/warm calls both preserve rank, stale-pair and boundary behavior."""
        for name in ("P4", "P6"):
            permutation = permutations()[name]
            bpe, vocab, rules = fixture(permutation)
            for raw in (b"abc", b"aaaaa", b"abcabc", b"\x00\xffabc", b"a" * 31):
                expected = scanning_bpe(raw, vocab, rules)
                mixed = permutation.apply(raw)
                self.assertEqual(bpe.encode_segment(mixed), expected)
                with patch.object(bpe, "_encode_uncached", side_effect=AssertionError):
                    returned = bpe.encode_segment(mixed)
                    self.assertEqual(returned, expected)
                    returned[:] = [-999]
                    self.assertEqual(bpe.encode_segment(mixed), expected)
            # The complete abc vocabulary entry cannot override bc's lower rank.
            self.assertEqual(bpe.encode_segment(permutation.apply(b"abc")), [97, 301])
            # Independent input segments stay separate even after memo priming.
            self.assertEqual(
                bpe.encode_segment(permutation.apply(b"a"))
                + bpe.encode_segment(permutation.apply(b"bc")),
                [97, 301],
            )

    def test_memo_is_instance_isolated_even_when_input_bytes_match(self):
        one = ByteBPE({b"a": 0, b"b": 1, b"ab": 2}, [MergeRule(b"a", b"b", 0, 2)])
        two = ByteBPE({b"a": 10, b"b": 11, b"ab": 12}, [])
        for _ in range(3):
            self.assertEqual(one.encode_segment(b"abab"), [2, 2])
            self.assertEqual(two.encode_segment(b"abab"), [10, 11, 10, 11])
        self.assertEqual(one.cache_info()["entries"], 1)
        self.assertEqual(two.cache_info()["entries"], 1)

    def test_entry_and_resident_byte_budgets_evict_and_release(self):
        permutation = permutations()["P4"]
        for options in (
            {"cache_max_entries": 3},
            {"cache_max_entries": 100, "cache_max_bytes": 700},
            {"cache_max_entries": 100, "cache_max_bytes": 1},
        ):
            bpe, _, _ = fixture(permutation, **options)
            for value in range(40):
                raw = bytes([value, value + 1, value + 2, value + 3])
                self.assertEqual(bpe.encode_segment(permutation.apply(raw)), list(raw))
                info = bpe.cache_info()
                self.assertLessEqual(info["entries"], info["max_entries"])
                self.assertLessEqual(info["resident_bytes"], info["max_bytes"])
            bpe.clear_cache()
            self.assertEqual(bpe.cache_info()["entries"], 0)
            self.assertEqual(bpe.cache_info()["resident_bytes"], 0)

    def test_zero_budget_and_large_segments_do_not_retain_input(self):
        permutation = permutations()["P4"]
        for options in (
            {"cache_max_entries": 0},
            {"cache_max_bytes": 0},
            {"cache_max_segment_bytes": 0},
        ):
            bpe, vocab, rules = fixture(permutation, **options)
            for _ in range(2):
                self.assertEqual(
                    bpe.encode_segment(permutation.apply(b"abcabc")),
                    scanning_bpe(b"abcabc", vocab, rules),
                )
            self.assertEqual(bpe.cache_info()["entries"], 0)
        bpe, vocab, rules = fixture(permutation, cache_max_segment_bytes=8)
        raw = b"a" * 1001
        self.assertEqual(
            bpe.encode_segment(permutation.apply(raw)), scanning_bpe(raw, vocab, rules)
        )
        self.assertEqual(bpe.cache_info()["entries"], 0)

    def test_failed_calls_and_unhashable_bytes_subclasses_are_not_cached(self):
        class UnhashableBytes(bytes):
            __hash__ = None

        bpe = ByteBPE({b"a": 0}, [])
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, "offset 2"):
                bpe.encode_segment(b"aab")
        self.assertEqual(bpe.cache_info()["entries"], 0)
        for raw in (
            UnhashableBytes(b"a"),
            UnhashableBytes(b"aa"),
            UnhashableBytes(b"aaa"),
        ):
            self.assertEqual(bpe.encode_segment(raw), [0] * len(raw))
        self.assertEqual(bpe.cache_info()["entries"], 0)

    def test_same_instance_threads_and_clear_do_not_share_mutable_results(self):
        permutation = permutations()["P6"]
        bpe, vocab, rules = fixture(
            permutation, cache_max_entries=8, cache_max_bytes=2048
        )
        rng = random.Random(117)
        inputs = [
            bytes(rng.choice(b"abc\x00\xff") for _ in range(3 + index % 40))
            for index in range(80)
        ]
        expected = [scanning_bpe(raw, vocab, rules) for raw in inputs]

        def work(index):
            if index % 7 == 0:
                bpe.clear_cache()
            pos = index % len(inputs)
            result = bpe.encode_segment(permutation.apply(inputs[pos]))
            self.assertEqual(result, expected[pos])
            result.append(-999)

        with ThreadPoolExecutor(max_workers=8) as executor:
            list(executor.map(work, range(640)))
        for raw, want in zip(inputs, expected, strict=True):
            self.assertEqual(bpe.encode_segment(permutation.apply(raw)), want)
        info = bpe.cache_info()
        self.assertLessEqual(info["entries"], info["max_entries"])
        self.assertLessEqual(info["resident_bytes"], info["max_bytes"])

    def test_invalid_cache_limits_reject_instead_of_becoming_unbounded(self):
        for field in (
            "cache_max_entries",
            "cache_max_bytes",
            "cache_max_segment_bytes",
        ):
            for value in (True, False, "1", 1.5, None):
                with (
                    self.subTest(field=field, value=value),
                    self.assertRaises(TypeError),
                ):
                    ByteBPE({b"a": 0}, [], **{field: value})
            with self.assertRaises(ValueError):
                ByteBPE({b"a": 0}, [], **{field: -1})


if __name__ == "__main__":
    unittest.main(verbosity=2)
