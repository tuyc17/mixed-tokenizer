"""Capability and carrier failures that could otherwise silently change IDs."""

import unittest

from mixed_tokenizer.service_guard import validate_completion_request
from mixed_tokenizer.transport import bytes_to_carrier, carrier_to_bytes


class ServiceBoundaryTests(unittest.TestCase):
    def test_completion_gate_rejects_unadapted_paths_and_raw_id_bypass(self):
        valid = {"model": "mixed-tiny", "prompt": "mixed-input-v1:{}"}
        validate_completion_request(valid)
        for changes in (
            {"prompt": [1, 2]},
            {"prompt": "plaintext"},
            {"prompt": []},
            {"stop": "text"},
            {"echo": True},
            {"logprobs": 1},
            {"structured_outputs": {"json": {}}},
            {"bad_words": ["word"]},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_completion_request(valid | changes)

    def test_carrier_is_lossless_for_every_byte_and_all_pair_boundaries(self):
        raw = bytes(range(256))
        for first in range(256):
            data = bytes([first]) + raw
            carrier = bytes_to_carrier(data)
            self.assertEqual(carrier_to_bytes(carrier), data)
            self.assertEqual(len(carrier), len(data))
            for split in (0, 1, 128, 257):
                self.assertEqual(
                    carrier_to_bytes(carrier[:split])
                    + carrier_to_bytes(carrier[split:]),
                    data,
                )

    def test_invalid_carrier_rejects_instead_of_silently_inserting_bytes(self):
        for invalid in (" ", "a", "\ue100", "\ufffd", "\ue000x"):
            with self.subTest(invalid=repr(invalid)), self.assertRaises(ValueError):
                carrier_to_bytes(invalid)


if __name__ == "__main__":
    unittest.main()
