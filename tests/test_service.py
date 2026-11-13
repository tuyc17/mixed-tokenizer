"""Capability and carrier failures that could otherwise silently change IDs."""

import json
import os
import tempfile
import unittest
from pathlib import Path

from mixed_tokenizer.service import (
    LEGACY_SERVICE_FORMAT,
    SERVICE_FORMAT,
    build_service_bundle,
    service_command,
)
from mixed_tokenizer.service_guard import validate_completion_request
from mixed_tokenizer.tiny_model import build_tiny_model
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


class ServiceLengthTests(unittest.TestCase):
    """Real deployment files; engine/API execution is reported separately."""

    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        source = Path(os.environ["MIXED_TOKENIZER_SOURCE_DIR"])
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.work = Path(cls.temporary.name)
        cls.model = cls.work / "native"
        build_tiny_model(source, cls.model, max_position_embeddings=8192)
        inputs = Path(
            os.environ.get(
                "MIXED_GRAMMAR_TEST_INPUTS", root / "artifacts/t03/e2e-inputs"
            )
        )
        manifest = json.loads((inputs / "e2e-manifest.json").read_bytes())
        cls.legacy_service = Path(manifest["profiles"]["P4"]["deployment"])
        cls.artifact = cls.legacy_service / "tokenizer/mixed_tokenizer.json"
        cls.service = build_service_bundle(
            cls.model,
            cls.artifact,
            cls.work / "service",
            max_model_len=2048,
            max_num_batched_tokens=1024,
            max_num_seqs=4,
        )

    @staticmethod
    def option(command, name):
        return command[command.index(name) + 1]

    def test_one_bundle_supports_independent_service_contexts_without_writes(self):
        original_files = {
            str(path.relative_to(self.service)): path.read_bytes()
            for path in self.service.rglob("*")
            if path.is_file()
        }
        launch = json.loads(original_files["launch.json"])
        self.assertEqual(launch["format"], SERVICE_FORMAT)
        self.assertEqual(launch["max_model_len"], 2048)
        for length in (512, 2048, 8192):
            with self.subTest(length=length):
                command = service_command(
                    self.service,
                    8127,
                    max_model_len=length,
                    max_num_batched_tokens=1024,
                    max_num_seqs=2,
                )
                self.assertEqual(self.option(command, "--max-model-len"), str(length))
                self.assertEqual(
                    self.option(command, "--max-num-batched-tokens"), "1024"
                )
                self.assertEqual(self.option(command, "--max-num-seqs"), "2")
                self.assertEqual(
                    self.option(command, "--tokenizer"),
                    str((self.service / "tokenizer").resolve()),
                )
                self.assertIn("--enforce-eager", command)
        self.assertEqual(
            original_files,
            {
                str(path.relative_to(self.service)): path.read_bytes()
                for path in self.service.rglob("*")
                if path.is_file()
            },
        )

    def test_override_limits_reject_invalid_types_and_model_overflow(self):
        cases = [
            {"max_model_len": 8193},
            {"max_model_len": 0},
            {"max_model_len": True},
            {"max_model_len": 1.5},
            {"max_num_seqs": 0},
            {"max_num_seqs": True},
            {"max_num_batched_tokens": -1},
            {"max_num_batched_tokens": 1.5},
            {"max_num_batched_tokens": 2, "max_num_seqs": 4},
        ]
        for options in cases:
            with self.subTest(options=options), self.assertRaises(ValueError):
                service_command(self.service, 8127, **options)

    def test_invalid_recorded_configuration_cannot_be_hidden_by_override(self):
        path = self.service / "launch.json"
        original = path.read_bytes()
        try:
            launch = json.loads(original)
            for key, value in (
                ("max_model_len", 8193),
                ("max_num_batched_tokens", 0),
                ("max_num_seqs", True),
            ):
                broken = launch | {key: value}
                path.write_text(json.dumps(broken))
                with self.subTest(key=key), self.assertRaises(ValueError):
                    service_command(
                        self.service,
                        8127,
                        max_model_len=512,
                        max_num_batched_tokens=512,
                        max_num_seqs=4,
                    )
        finally:
            path.write_bytes(original)

    def test_historical_t03_bundle_is_loaded_without_migration(self):
        path = self.legacy_service / "launch.json"
        original = path.read_bytes()
        self.assertEqual(json.loads(original)["format"], LEGACY_SERVICE_FORMAT)
        command = service_command(self.legacy_service, 8127)
        self.assertEqual(self.option(command, "--max-model-len"), "512")
        self.assertEqual(self.option(command, "--max-num-batched-tokens"), "512")
        self.assertEqual(self.option(command, "--max-num-seqs"), "4")
        self.assertEqual(path.read_bytes(), original)

    def test_invalid_build_limits_leave_no_partial_output(self):
        destination = self.work / "invalid-build"
        with self.assertRaisesRegex(ValueError, "position limit"):
            build_service_bundle(
                self.model, self.artifact, destination, max_model_len=8193
            )
        self.assertFalse(destination.exists())


if __name__ == "__main__":
    unittest.main()
