"""Focused tests for the standalone offline P4 processor audit.

These tests use real pinned bytes and real tensors/PIL images. Processors, vision
models, and embeddings are never mocked.
"""
from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import audit_p4_processors as audit


class P4ProcessorAuditTests(unittest.TestCase):
    def test_scope_is_exactly_six_profiles_and_ten_modalities(self) -> None:
        self.assertEqual(
            audit.AUDIT_PROFILES,
            (
                "qwen36-27b",
                "qwen38-27b-current",
                "deepseek-v41-flash",
                "kimi-k26",
                "kimi-k3",
                "minimax-m3",
            ),
        )
        self.assertEqual(sum(map(len, audit.MODALITIES.values())), 10)
        self.assertEqual(
            {name for name, modes in audit.MODALITIES.items() if "video" in modes},
            {"qwen36-27b", "qwen38-27b-current", "kimi-k26", "minimax-m3"},
        )
        self.assertIn("no vision-tower forward", audit.SCOPE_STATEMENT)
        self.assertIn("embed_multimodal", audit.SCOPE_STATEMENT)
        self.assertIn("HTTP", audit.SCOPE_STATEMENT)

    def test_deterministic_media_uses_real_nonuniform_pil_numpy_data(self) -> None:
        image1, frames1, witness1 = audit.deterministic_media()
        image2, frames2, witness2 = audit.deterministic_media()
        self.assertIsInstance(image1, Image.Image)
        self.assertEqual(image1.mode, "RGB")
        self.assertEqual(image1.size, (64, 56))
        self.assertEqual(len(frames1), 4)
        self.assertTrue(all(isinstance(frame, Image.Image) for frame in frames1))
        self.assertGreater(np.asarray(image1).std(), 0)
        self.assertTrue(all(np.asarray(frame).std() > 0 for frame in frames1))
        self.assertEqual(witness1, witness2)
        self.assertEqual(len(set(witness1["video"]["frame_sha256"])), 4)

    def test_fresh_merge_preserves_exact_hashes_and_duplicate_provenance(self) -> None:
        name = "kimi-k3"
        profile = audit.PROFILES[name]
        original_root = audit.MATERIALS / profile.material_dir
        original_manifest_path = original_root / "material_manifest.json"
        original_manifest = json.loads(original_manifest_path.read_text(encoding="utf-8"))
        extra_manifest = json.loads(
            (
                audit.EXTRAS / profile.material_dir / profile.revision
                / "processor_material_manifest.json"
            ).read_text(encoding="utf-8")
        )
        original_paths = {item["path"] for item in original_manifest["files"]} - {"model_info.json"}
        extra_paths = {item["path"] for item in extra_manifest["files"]}
        expected_count = len(original_paths | extra_paths)
        source_hash_before = audit.sha256(original_manifest_path)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "merged"
            result = audit.build_merged_artifact(name, artifact_root=root)
            target = root / name
            self.assertEqual(result["file_count"], expected_count)
            self.assertEqual(len(result["files"]), expected_count)
            for record in result["files"]:
                path = target / record["path"]
                self.assertTrue(path.is_file(), record["path"])
                self.assertEqual(path.stat().st_size, record["bytes"])
                self.assertEqual(audit.sha256(path), record["sha256"])
                self.assertEqual(len(record["pinned_git_blob_sha1"]), 40)
            overlap = original_paths & extra_paths
            self.assertIn("kimi_k3_processor.py", overlap)
            for record in result["files"]:
                if record["path"] in overlap:
                    self.assertEqual(record["sources"], ["original", "extra"])
            self.assertTrue((target / "preprocessor_config.json").is_file())
            self.assertTrue((target / "processor_artifact_manifest.json").is_file())
            self.assertFalse(list(target.rglob("*.safetensors")))
            with self.assertRaisesRegex(FileExistsError, "refusing to overwrite"):
                audit.build_merged_artifact(name, artifact_root=root)
        self.assertEqual(audit.sha256(original_manifest_path), source_hash_before)

    def test_all_six_extra_manifests_match_real_bytes_and_git_blobs(self) -> None:
        for name in audit.AUDIT_PROFILES:
            with self.subTest(profile=name):
                profile = audit.PROFILES[name]
                source = audit.MATERIALS / profile.material_dir
                extra = audit.EXTRAS / profile.material_dir / profile.revision
                manifest = audit.load_json(extra / "processor_material_manifest.json")
                tree = audit.pinned_tree(source, profile)
                self.assertEqual(manifest["profile"], name)
                self.assertFalse(manifest["weights_downloaded"])
                self.assertTrue(manifest["files"])
                for record in manifest["files"]:
                    verified = audit.verify_pinned_bytes(
                        (extra / record["path"]).read_bytes(),
                        record,
                        tree["files"][record["path"]],
                        context=name,
                    )
                    self.assertEqual(verified["sha256"], record["sha256"])

    def test_same_size_tampering_is_rejected_by_git_blob_verification(self) -> None:
        name = "qwen36-27b"
        profile = audit.PROFILES[name]
        source = audit.MATERIALS / profile.material_dir
        extra = audit.EXTRAS / profile.material_dir / profile.revision
        manifest = audit.load_json(extra / "processor_material_manifest.json")
        tree = audit.pinned_tree(source, profile)
        record = manifest["files"][0]
        data = bytearray((extra / record["path"]).read_bytes())
        data[0] ^= 1
        self.assertEqual(len(data), record["bytes"])
        tampered_record = {**record, "sha256": audit.sha256_bytes(bytes(data))}
        with self.assertRaisesRegex(ValueError, "Git blob mismatch"):
            audit.verify_pinned_bytes(
                bytes(data), tampered_record, tree["files"][record["path"]], context="tampered"
            )

    def test_tokenizer_only_and_uniform_media_are_hard_failures(self) -> None:
        ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
        with self.assertRaisesRegex(audit.AuditAssertion, "tokenizer-only"):
            audit.require_media_output({"input_ids": ids}, ("pixel_values",))
        uniform = torch.ones((4, 3, 2, 2), dtype=torch.float32)
        with self.assertRaisesRegex(audit.AuditAssertion, "uniform"):
            audit.require_media_output(
                {"input_ids": ids, "pixel_values": uniform}, ("pixel_values",)
            )
        with self.assertRaisesRegex(audit.AuditAssertion, "no actual pixel"):
            audit.require_media_output({"input_ids": ids}, ("input_ids",))

    def test_real_nonuniform_pixel_output_has_numeric_witness(self) -> None:
        pixels = torch.arange(48, dtype=torch.float32).reshape(4, 3, 2, 2) / 255
        grid = torch.tensor([[1, 2, 2]], dtype=torch.long)
        ids = torch.tensor([[10, 248056, 248056, 11]], dtype=torch.long)
        result = audit.require_media_output(
            {"input_ids": ids, "pixel_values": pixels, "image_grid_thw": grid},
            ("pixel_values", "image_grid_thw"),
        )
        self.assertEqual(result["tensors"]["pixel_values"]["numel"], 48)
        self.assertEqual(len(result["tensors"]["pixel_values"]["sha256"]), 64)
        self.assertEqual(result["tensors"]["image_grid_thw"]["shape"], [1, 3])
        self.assertEqual(audit._token_count({"input_ids": ids}, 248056), 2)

    def test_malformed_media_rejection_must_be_real(self) -> None:
        rejected = audit.expect_rejection(
            lambda: Image.open(io.BytesIO(b"not-a-png")).convert("RGB")
        )
        self.assertEqual(rejected["status"], "PASS")
        self.assertTrue(rejected["exception_type"])
        with self.assertRaisesRegex(audit.AuditAssertion, "was accepted"):
            audit.expect_rejection(lambda: None)

    def test_material_path_gate_rejects_escape_and_weights(self) -> None:
        for value in ("../config.json", "/etc/passwd", "model.safetensors", "weights.bin"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                audit.safe_relative_name(value)
        self.assertEqual(audit.safe_relative_name("nested/config.json"), "nested/config.json")


if __name__ == "__main__":
    unittest.main()
