"""S2 carrier-stop mapping, admission, and native position parity."""

from __future__ import annotations

import unittest

from fixtures import profile_tables
from vllm.v1.engine.detokenizer import check_stop_strings

from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.service_guard import validate_completion_request
from mixed_tokenizer.transport import bytes_to_carrier, carrier_to_bytes
from mixed_tokenizer.trusted_stop import stop_to_carrier


class CarrierStopTests(unittest.TestCase):
    def setUp(self):
        self.permutation = BytePermutation(profile_tables()["P4"])

    def test_exact_utf8_mapping_and_shapes(self):
        self.assertIsNone(stop_to_carrier(None, self.permutation))
        self.assertEqual(stop_to_carrier([], self.permutation), [])
        text = "停止🙂\r\n"
        carrier = stop_to_carrier(text, self.permutation)
        self.assertEqual(
            carrier_to_bytes(carrier), self.permutation.apply(text.encode("utf-8"))
        )
        values = ["first", "第二"]
        self.assertEqual(
            stop_to_carrier(values, self.permutation),
            [
                bytes_to_carrier(self.permutation.apply(value.encode("utf-8")))
                for value in values
            ],
        )
        for invalid in ("", ["ok", ""], [1], 3):
            with self.subTest(invalid=invalid), self.assertRaises((TypeError, ValueError)):
                stop_to_carrier(invalid, self.permutation)

    def test_guard_accepts_only_bounded_nonempty_carrier(self):
        carrier = stop_to_carrier("plain STOP", self.permutation)
        base = {"prompt": "mixed-input-v1:{}", "stop": carrier}
        validate_completion_request(base)
        validate_completion_request({**base, "stop": [carrier], "include_stop_str_in_output": True})
        validate_completion_request({**base, "stop": []})
        for invalid in (
            "plain STOP",
            ["plain"],
            "",
            [carrier] * 5,
            stop_to_carrier("x" * 4097, self.permutation),
        ):
            with self.subTest(invalid=type(invalid).__name__), self.assertRaises(ValueError):
                validate_completion_request({**base, "stop": invalid})

    def test_native_and_carrier_stop_positions_match_in_original_bytes(self):
        original = "前🙂abSTOP中tail"
        stops = ["STOP中", "ab"]
        mixed = bytes_to_carrier(self.permutation.apply(original.encode("utf-8")))
        mixed_stops = stop_to_carrier(stops, self.permutation)
        for include in (False, True):
            with self.subTest(include=include):
                native = check_stop_strings(original, len(original), stops, include)
                candidate = check_stop_strings(mixed, len(mixed), mixed_stops, include)
                self.assertIsNotNone(native)
                self.assertIsNotNone(candidate)
                native_stop, native_offset = native
                mixed_stop, mixed_offset = candidate
                self.assertEqual(native_stop, "ab")
                self.assertEqual(mixed_stop, mixed_stops[1])
                native_prefix = original[:native_offset].encode("utf-8")
                mixed_prefix = carrier_to_bytes(mixed[:mixed_offset])
                self.assertEqual(self.permutation.restore(mixed_prefix), native_prefix)


if __name__ == "__main__":
    unittest.main()
