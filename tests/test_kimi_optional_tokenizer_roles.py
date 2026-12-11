"""Real Kimi deployment coverage for unconfigured generation BOS/PAD roles."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from transformers import GenerationConfig

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.codec import encode_bytes
from mixed_tokenizer.deployment import build_tokenizer_deployment
from mixed_tokenizer.frontend import serialize_envelope
from mixed_tokenizer.transport import bytes_to_carrier
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer

ROOT = Path(__file__).resolve().parents[1]
MATERIALS = ROOT.parent / "model-materials"
KIMI_PROFILES = ("kimi-k26", "kimi-k3")
SOURCE_DIRECTORIES = {
    "kimi-k26": MATERIALS / "Kimi-K2.6",
    "kimi-k3": MATERIALS / "Kimi-K3",
}


class RealKimiOptionalTokenizerRoleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary = tempfile.TemporaryDirectory(prefix="kimi-optional-roles-")
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.fixtures = {}
        for profile in KIMI_PROFILES:
            bundle = ROOT / "artifacts/presearch-nine-v2" / profile / "bundle"
            artifact = bundle / "runtime/mixed_tokenizer.json"
            mapping = bundle / "trusted/byte_permutation.json"
            if not artifact.is_file() or not mapping.is_file():
                raise unittest.SkipTest(f"real {profile} bundle is unavailable")
            original_artifact = artifact.read_bytes()
            original_mapping = mapping.read_bytes()
            deployment = build_tokenizer_deployment(
                artifact, Path(cls.temporary.name) / profile
            )
            cls.fixtures[profile] = {
                "artifact": artifact,
                "mapping": mapping,
                "original_artifact": original_artifact,
                "original_mapping": original_mapping,
                "adapter": MixedVllmTokenizer(deployment),
            }

    def test_real_generation_and_deployment_optional_fields_are_none(self) -> None:
        for profile in KIMI_PROFILES:
            with self.subTest(profile=profile):
                generation = GenerationConfig.from_pretrained(
                    SOURCE_DIRECTORIES[profile], local_files_only=True
                )
                self.assertIsNone(generation.bos_token_id)
                self.assertIsNone(generation.pad_token_id)
                self.assertEqual(generation.eos_token_id, 163586)
                adapter = self.fixtures[profile]["adapter"]
                self.assertEqual(adapter.mixed.control_ids["generation_bos"], ())
                self.assertEqual(adapter.mixed.control_ids["generation_pad"], ())
                self.assertIsNone(adapter.bos_token)
                self.assertIsNone(adapter.bos_token_id)
                self.assertIsNone(adapter.pad_token)
                self.assertIsNone(adapter.pad_token_id)
                self.assertEqual(adapter.eos_token_id, 163585)
                config = json.loads(
                    (adapter.deployment_directory / "tokenizer_config.json").read_text()
                )
                self.assertIsNone(config["bos_token_id"])
                self.assertIsNone(config["pad_token_id"])
                self.assertEqual(config["eos_token_id"], 163585)
                # None is an unconfigured named role, not a loss of special identity.
                self.assertEqual(set(adapter.all_special_ids), adapter.mixed.special_ids)
                self.assertIn(163584, adapter.all_special_ids)
                self.assertIn(163839, adapter.all_special_ids)
                self.assertNotIn(0, (adapter.bos_token_id, adapter.pad_token_id))

    def test_real_service_envelope_and_decode_paths(self) -> None:
        for profile in KIMI_PROFILES:
            with self.subTest(profile=profile):
                fixture = self.fixtures[profile]
                adapter = fixture["adapter"]
                mixed = adapter.mixed
                permutation = load_trusted_mapping(
                    fixture["mapping"],
                    profile_id=mixed.profile_id,
                    artifact_digest=mixed.artifact_digest,
                    permutation_commitment=mixed.permutation_commitment,
                )
                plaintext = "Kimi service envelope: Aé中文😀".encode()
                encoded = plaintext.translate(permutation.table)
                envelope = serialize_envelope(
                    {
                        "format": "mixed-input-v1",
                        "profile_id": mixed.profile_id,
                        "artifact_sha256": mixed.artifact_digest,
                        "segments": [
                            {"kind": "ordinary", "bytes_b64": encode_bytes(encoded)},
                            {"kind": "added", "id": 163584},
                            {"kind": "added", "id": 163839},
                        ],
                    }
                )
                expected = mixed.encode_segment(encoded) + [163584, 163839]
                self.assertEqual(adapter.encode(envelope), expected)
                self.assertEqual(adapter(envelope)["input_ids"], expected)
                self.assertEqual(adapter([envelope])["input_ids"], [expected])
                carrier = "".join(
                    bytes_to_carrier(mixed.token_bytes(token_id))
                    for token_id in expected
                )
                ordinary_carrier = "".join(
                    bytes_to_carrier(mixed.token_bytes(token_id))
                    for token_id in expected[:-2]
                )
                self.assertEqual(
                    adapter.decode(expected, skip_special_tokens=False), carrier
                )
                self.assertEqual(
                    adapter.decode(expected, skip_special_tokens=True), ordinary_carrier
                )

    def test_production_artifact_and_permutation_bytes_are_unchanged(self) -> None:
        for profile in KIMI_PROFILES:
            with self.subTest(profile=profile):
                fixture = self.fixtures[profile]
                self.assertEqual(
                    fixture["artifact"].read_bytes(), fixture["original_artifact"]
                )
                self.assertEqual(
                    fixture["mapping"].read_bytes(), fixture["original_mapping"]
                )
                self.assertEqual(
                    json.loads(fixture["original_artifact"])["sha256"],
                    fixture["adapter"].mixed.artifact_digest,
                )


class ExistingDeploymentCompatibilityTests(unittest.TestCase):
    def test_nonempty_qwen_config_and_legacy_bundle_are_unchanged(self) -> None:
        qwen = ROOT / "artifacts/presearch-nine-v2/qwen36-27b"
        with tempfile.TemporaryDirectory(prefix="qwen-optional-roles-") as temporary:
            deployment = build_tokenizer_deployment(
                qwen / "bundle/runtime/mixed_tokenizer.json",
                Path(temporary) / "tokenizer",
            )
            self.assertEqual(
                (deployment / "tokenizer_config.json").read_bytes(),
                (qwen / "service/tokenizer/tokenizer_config.json").read_bytes(),
            )
            adapter = MixedVllmTokenizer(deployment)
            self.assertEqual(adapter.bos_token_id, 248044)
            self.assertEqual(adapter.pad_token_id, 248044)
            self.assertEqual(adapter.eos_token_id, 248046)

        legacy = MixedVllmTokenizer(
            ROOT / "artifacts/t03/e2e-legacy-inputs/P6/service/tokenizer"
        )
        self.assertEqual(legacy.model_max_length, 512)
        self.assertEqual(legacy.bos_token_id, 248044)
        self.assertEqual(legacy.pad_token_id, 248044)
        self.assertEqual(set(legacy.all_special_ids), legacy.mixed.special_ids)


if __name__ == "__main__":
    unittest.main()