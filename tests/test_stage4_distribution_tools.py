"""Stage-4 evidence-integrity guard regressions."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from verify_stage4_distribution import manifest_entries

if not __debug__:
    raise RuntimeError("Stage-4 distribution tests require assertions enabled")


class Stage4DistributionToolTests(unittest.TestCase):
    def test_optimized_python_is_rejected_before_argument_parsing(self):
        result = subprocess.run(
            [sys.executable, "-O", str(ROOT / "scripts/verify_stage4_distribution.py")],
            cwd=ROOT,
            env=dict(os.environ),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("requires assertions enabled", result.stderr)

    def test_subset_functional_report_cannot_feed_distribution(self):
        with tempfile.TemporaryDirectory(prefix="stage4-subset-gate-") as temp:
            root = Path(temp)
            functional = root / "subset.json"
            functional.write_text(
                json.dumps(
                    {
                        "status": "PASS_SUBSET",
                        "validation_scope": "mgram",
                        "complete_functional_matrix": False,
                    }
                )
            )
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/verify_stage4_distribution.py"),
                    "--functional",
                    str(functional),
                    "--output",
                    str(root / "output"),
                ],
                cwd=ROOT,
                env=dict(os.environ),
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("complete Stage-4 all-matrix PASS", result.stderr)

    def test_open_cleanup_gate_cannot_feed_distribution(self):
        with tempfile.TemporaryDirectory(prefix="stage4-cleanup-gate-") as temp:
            root = Path(temp)
            functional = root / "open-gates.json"
            functional.write_text(
                json.dumps(
                    {
                        "status": "PASS",
                        "validation_scope": "all",
                        "matrix_scope": "non-destructive-functional",
                        "complete_non_destructive_matrix": True,
                        "destructive_enginecore_included": False,
                        "resource_cleanup_gate_open": True,
                    }
                )
            )
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/verify_stage4_distribution.py"),
                    "--functional",
                    str(functional),
                    "--output",
                    str(root / "output"),
                ],
                cwd=ROOT,
                env=dict(os.environ),
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("clean resource cleanup", result.stderr)

    def test_destructive_enginecore_report_cannot_feed_distribution(self):
        with tempfile.TemporaryDirectory(prefix="stage4-destructive-gate-") as temp:
            root = Path(temp)
            functional = root / "destructive.json"
            functional.write_text(
                json.dumps(
                    {
                        "status": "PASS",
                        "validation_scope": "all",
                        "matrix_scope": "non-destructive-functional",
                        "complete_non_destructive_matrix": True,
                        "destructive_enginecore_included": True,
                        "resource_cleanup_gate_open": False,
                    }
                )
            )
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/verify_stage4_distribution.py"),
                    "--functional",
                    str(functional),
                    "--output",
                    str(root / "output"),
                ],
                cwd=ROOT,
                env=dict(os.environ),
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("non-destructive scope", result.stderr)

    def test_manifest_scan_excludes_only_the_root_manifest(self):
        with tempfile.TemporaryDirectory(prefix="stage4-manifest-coverage-") as temp:
            root = Path(temp)
            (root / "tokenizer").mkdir()
            for relative in (
                "manifest.json",
                "results.json",
                "tokenizer/manifest.json",
                "tokenizer/results.json",
                "tokenizer/mixed_tokenizer.json",
            ):
                (root / relative).write_text(relative)
            paths = {entry["path"] for entry in manifest_entries(root)}
            self.assertEqual(
                paths,
                {
                    "results.json",
                    "tokenizer/manifest.json",
                    "tokenizer/results.json",
                    "tokenizer/mixed_tokenizer.json",
                },
            )

    def test_manifest_scan_rejects_symlinks_explicitly(self):
        with tempfile.TemporaryDirectory(prefix="stage4-manifest-link-") as temp:
            root = Path(temp)
            target = root / "target.json"
            target.write_text("{}")
            link = root / "link.json"
            try:
                link.symlink_to(target)
            except OSError as exc:
                self.skipTest(f"symlinks unavailable: {type(exc).__name__}")
            with self.assertRaisesRegex(ValueError, "contains a symlink"):
                manifest_entries(root)


if __name__ == "__main__":
    unittest.main()
