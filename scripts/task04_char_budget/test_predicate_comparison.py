"""Cheap oracle calibration: new byte predicates may not be ignored."""

import copy
import os
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("SCHEME3_PROTOTYPE", str(HERE.parents[2] / "prototype")))
sys.path[:0] = [str(HERE), str(ROOT / "src"), str(ROOT / "tests")]

from comparison import metadata_comparison, native_utf8_start_bytes, plan_comparison
from fixtures import profile_tables
from mixed_tokenizer.permutation import BytePermutation


class PredicateComparisonTests(unittest.TestCase):
    def test_native_default_and_exact_inverse_labels(self):
        for profile in ("P0", "P4", "P6", "P10"):
            permutation = BytePermutation(profile_tables()[profile])
            mixed = {"version": "stable", "utf8_start_bytes": [
                permutation.table[b] for b in native_utf8_start_bytes()]}
            result = metadata_comparison({"version": "stable"}, mixed, permutation)
            self.assertTrue(result["equal"])
            self.assertTrue(result["utf8_start_predicate"]["classification_equal"])
            self.assertEqual(result["utf8_start_predicate"]["byte_classifications_checked"], 256)

    def test_corrupt_truncated_duplicate_or_unmapped_predicate_is_not_hidden(self):
        permutation = BytePermutation(profile_tables()["P6"])
        expected = [permutation.table[b] for b in native_utf8_start_bytes()]
        mutations = (expected[:-1], [expected[0]] + expected[:-1], native_utf8_start_bytes())
        for values in mutations:
            self.assertFalse(metadata_comparison({}, {"utf8_start_bytes": values}, permutation)["equal"])

    def test_unknown_metadata_still_compared(self):
        permutation = BytePermutation(profile_tables()["P6"])
        self.assertFalse(metadata_comparison({"new_field": 1}, {"new_field": 2}, permutation)["equal"])

    def test_plan_default_is_expanded_without_removing_other_fields(self):
        permutation = BytePermutation(profile_tables()["P6"])
        native = {"ascii_bytes": list(range(128)), "observers": [], "intervals": [[3, 8]]}
        mixed = {"ascii_bytes": [permutation.table[b] for b in range(128)], "observers": [],
                 "intervals": [[3, 8]], "utf8_start_bytes": [permutation.table[b] for b in native_utf8_start_bytes()]}
        self.assertTrue(plan_comparison(native, mixed, permutation)["equal"])
        broken = copy.deepcopy(mixed)
        broken["intervals"][0][1] = 9
        self.assertFalse(plan_comparison(native, broken, permutation)["equal"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
