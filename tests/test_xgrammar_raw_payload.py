"""Raw-field canonical payload assembly must be byte-identical to canonical_json."""
from __future__ import annotations

import itertools
import unittest

from mixed_tokenizer.codec import canonical_json
from mixed_tokenizer.grammar_build import _canonical_object_with_raw_fields


class CanonicalRawFieldTests(unittest.TestCase):
    def test_every_raw_field_subset_matches_canonical_json(self):
        value = {
            "z": [1, True, None, {"unicode": "\u76ee\u5f55"}],
            "grammar_json": {"rules": [["r0", 0, -1]], "data": [0, 1, 255]},
            "plan_json": {"observers": [{"nodes": [{"edges": [[2, -1]]}]}]},
            "a": "text",
        }
        raw_names = ("grammar_json", "plan_json")
        for count in range(len(raw_names) + 1):
            for keys in itertools.combinations(raw_names, count):
                with self.subTest(keys=keys):
                    raw = {key: canonical_json(value[key]) for key in keys}
                    self.assertEqual(
                        _canonical_object_with_raw_fields(value, raw), canonical_json(value)
                    )

    def test_missing_raw_field_is_rejected(self):
        with self.assertRaises(ValueError):
            _canonical_object_with_raw_fields({"present": 1}, {"missing": b"1"})


if __name__ == "__main__":
    unittest.main()
