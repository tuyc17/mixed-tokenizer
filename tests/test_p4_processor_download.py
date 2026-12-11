"""Transactional tests for the pinned small-text downloader (not media E2E)."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import download_pinned_processor_materials as downloader


class PinnedProcessorDownloadTests(unittest.TestCase):
    def args(self, output):
        return [
            "download_pinned_processor_materials.py",
            "--profile", "qwen38-27b-current",
            "--file", "preprocessor_config.json",
            "--file", "video_preprocessor_config.json",
            "--output", str(output),
        ]

    def test_direct_commit_downloads_publish_only_complete_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "pinned"
            calls = []
            def fetch(*, repo_id, revision, filename, local_dir, token):
                calls.append((repo_id, revision, filename))
                path = Path(local_dir) / filename
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({"filename": filename}))
                return str(path)
            with patch.object(downloader, "hf_hub_download", side_effect=fetch), patch.object(
                downloader, "verify_pinned_file",
                side_effect=lambda profile, name, path: {"blob_id": "0" * 40},
            ), patch.object(
                sys, "argv", self.args(output)
            ), redirect_stdout(io.StringIO()):
                self.assertEqual(downloader.main(), 0)
            self.assertEqual([call[2] for call in calls], [
                "preprocessor_config.json", "video_preprocessor_config.json"
            ])
            self.assertTrue(all(call[1] == downloader.PROFILES[
                "qwen38-27b-current"
            ].revision for call in calls))
            manifest = json.loads((output / "processor_material_manifest.json").read_text())
            self.assertEqual(len(manifest["files"]), 2)
            self.assertFalse(manifest["weights_downloaded"])
            self.assertFalse(list(output.parent.glob(".*.partial-*")))

    def test_real_cached_tree_verifier_rejects_same_size_tampering(self):
        profile = downloader.PROFILES["qwen38-27b-current"]
        source = (
            Path(downloader.__file__).resolve().parents[1].parent
            / "model-materials" / profile.material_dir / "config.json"
        )
        entry = downloader.verify_pinned_file(profile, "config.json", source)
        self.assertEqual(len(entry["blob_id"]), 40)
        data = bytearray(source.read_bytes())
        data[0] ^= 1
        with tempfile.TemporaryDirectory() as tmp:
            tampered = Path(tmp) / "config.json"
            tampered.write_bytes(data)
            self.assertEqual(tampered.stat().st_size, source.stat().st_size)
            with self.assertRaisesRegex(ValueError, "Git blob mismatch"):
                downloader.verify_pinned_file(profile, "config.json", tampered)

    def test_failed_second_file_leaves_no_final_output_and_retains_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "pinned"
            calls = 0
            def fetch(*, local_dir, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise ConnectionError("injected network failure")
                path = Path(local_dir) / "preprocessor_config.json"
                path.write_text("{}")
                return str(path)
            with patch.object(downloader, "hf_hub_download", side_effect=fetch), patch.object(
                sys, "argv", self.args(output)
            ):
                with self.assertRaisesRegex(RuntimeError, "incomplete pinned download retained"):
                    downloader.main()
            self.assertFalse(output.exists())
            partial = list(output.parent.glob(".pinned.partial-*"))
            self.assertEqual(len(partial), 1)
            self.assertTrue((partial[0] / "preprocessor_config.json").is_file())


if __name__ == "__main__":
    unittest.main()
