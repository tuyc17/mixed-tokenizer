"""Offline synthetic tests for the freeze-aware Kimi F9 execution harness."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import run_p4_kimi_f9 as f9


class KimiF9HarnessTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.base = Path(self.temporary.name)
        self.root = self.base / "mixed-tokenizer"
        self.vllm = self.base / "vllm"
        self.llguidance = self.base / "llguidance"
        self.output = self.base / "outputs"
        for name in sorted(f9.REQUIRED_FREEZE_SOURCES):
            path = self.root / Path(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f"synthetic source: {name}\n".encode())
        self.evidence_path = self.base / "kimi-http-v1.json"
        self.evidence_document = {
            "format": f9.EVIDENCE_FORMAT, "status": "PASS",
            "scope": "synthetic tiny FP32 Kimi native/mixed HTTP scope",
        }
        self._write(self.evidence_path, self.evidence_document)
        self.freeze_id = "synthetic-kimi-f9-freeze"
        self.freeze_path = self.base / "source-freeze.json"
        self._refresh_freeze()
        self.root_patch = patch.multiple(
            f9, ROOT=self.root, VLLM_ROOT=self.vllm,
            LLGUIDANCE_ROOT=self.llguidance,
        )
        self.root_patch.start()

    def tearDown(self):
        self.root_patch.stop()
        self.temporary.cleanup()

    def _write(self, path: Path, value) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f9.canonical_json(value))

    def _refresh_freeze(self):
        sources = {}
        for name in sorted(f9.REQUIRED_FREEZE_SOURCES):
            sources[name] = hashlib.sha256((self.root / Path(name)).read_bytes()).hexdigest()
        self._write(self.freeze_path, {
            "schema": f9.FREEZE_SCHEMA, "id": self.freeze_id,
            "sources_sha256": sources,
        })
        self.freeze_sha = hashlib.sha256(self.freeze_path.read_bytes()).hexdigest()
        self.evidence_sha = hashlib.sha256(self.evidence_path.read_bytes()).hexdigest()

    def _kwargs(self, profile="kimi26", backend="xgrammar", attempt=1):
        return {
            "freeze_path": self.freeze_path, "freeze_id": self.freeze_id,
            "freeze_sha256": self.freeze_sha, "evidence_path": self.evidence_path,
            "evidence_sha256": self.evidence_sha, "output_root": self.output,
        }

    def _run_dir(self, profile="kimi26", backend="xgrammar", attempt=1):
        return self.output / profile / "runs" / f"{backend}-attempt{attempt}"

    def _result(self, profile, backend, attempt):
        alias = profile.tag
        run_dir = self._run_dir(alias, backend, attempt)
        run_dir.mkdir(parents=True, exist_ok=False)
        names = (
            "json/plain", "json/stream", "unconstrained/plain", "unconstrained/stream",
        )
        bad = {"image", "video"} if alias == "kimi26" else {"image"}
        def side():
            return {
                "status": "PASS",
                "cases": {
                    name: {
                        "media": {
                            "images": 1,
                            "predecoded_video_chunks": 2 if alias == "kimi26" else 0,
                        },
                        "processed_prompt_token_ids": [1, 2, 3],
                        "output_ids": [4, 5], "restored_text": "x",
                    } for name in names
                },
                "cache": {"media": {
                    "actual_processor_execution": 0,
                    "actual_vision_execution": 0,
                    "actual_projector_execution": 0,
                }},
                "bad_media": {name: {"status_code": 400} for name in bad},
            }
        raw = {
            "schema_version": 1, "status": "PASS",
            "profile": f9.ALIASES[alias], "backend": backend, "attempt": attempt,
            "run_dir": str(run_dir), "native": side(), "mixed": side(),
            "comparisons": {
                name: {
                    "processed_prompt_ids_equal": True,
                    "output_ids_equal": True, "restored_text_equal": True,
                } for name in names
            },
            "logs_sha256": {"native.log": "0" * 64, "mixed.log": "1" * 64},
            "media_scope": {
                "predecoded_video_chunks": 2 if alias == "kimi26" else 0,
                "encoded_video_decoding_claimed": False,
            },
        }
        raw_path = run_dir / "report.json"
        self._write(raw_path, raw)
        return raw

    def _runner(self, calls, after=None):
        def execute(profile, backend, attempt):
            self.assertEqual(f9.driver.LARGE_ARTIFACTS, self.output)
            calls.append((profile.tag, backend, attempt))
            result = self._result(profile, backend, attempt)
            if after is not None:
                after()
            return result
        return execute

    def test_missing_freeze_rejects_before_execution(self):
        calls = []
        kwargs = self._kwargs()
        kwargs["freeze_path"] = self.base / "missing-freeze.json"
        with self.assertRaises(f9.FreezeError):
            f9.run_f9("kimi26", "xgrammar", 1, runner=self._runner(calls), **kwargs)
        self.assertEqual(calls, [])
        self.assertFalse(self._run_dir().exists())

    def test_stale_source_rejects_before_execution(self):
        calls = []
        (self.root / "scripts/run_p4_kimi_http.py").write_bytes(b"stale before launch")
        with self.assertRaises(f9.FreezeError):
            f9.run_f9("kimi26", "xgrammar", 1, runner=self._runner(calls), **self._kwargs())
        self.assertEqual(calls, [])
        self.assertFalse(self._run_dir().exists())

    def test_post_source_drift_publishes_failed_without_rebinding(self):
        calls = []
        # Replace the pre-execution bytes only after the mocked driver returns.
        source = self.root / "scripts/p4_kimi_http_runtime.py"
        original = source.read_bytes()
        def mutate():
            source.write_bytes(original + b"post-execution drift")
        cell = f9.run_f9(
            "kimi26", "xgrammar", 1,
            runner=self._runner(calls, mutate), **self._kwargs(),
        )
        path = self._run_dir() / "f9-execution-cell.json"
        self.assertEqual(cell["status"], "FAILED")
        self.assertEqual(calls, [("kimi26", "xgrammar", 1)])
        self.assertEqual(cell["source_freeze"]["sha256"], self.freeze_sha)
        self.assertTrue(any(
            item["stage"] == "source_freeze"
            for item in cell["freeze_validation"]["post_errors"]
        ))
        self.assertEqual(path.parent, Path(cell["run_dir"]))
        self.assertEqual(
            hashlib.sha256((path.parent / "report.json").read_bytes()).hexdigest(),
            cell["execution_report"]["sha256"],
        )
        f9.validate_cell_report(cell, path)

    def test_post_evidence_drift_failed_and_rebinding_negative(self):
        calls = []
        original_evidence = f9.load_evidence(self.evidence_path, self.evidence_sha)
        def mutate():
            changed = dict(self.evidence_document)
            changed["scope"] = "attempted post-execution scope rebinding"
            self._write(self.evidence_path, changed)
        cell = f9.run_f9(
            "kimi3", "guidance", 2,
            runner=self._runner(calls, mutate), **self._kwargs("kimi3", "guidance", 2),
        )
        path = self._run_dir("kimi3", "guidance", 2) / "f9-execution-cell.json"
        self.assertEqual(cell["status"], "FAILED")
        self.assertEqual(cell["evidence_sha256"], self.evidence_sha)
        self.assertEqual(cell["scope"], original_evidence["scope"])
        f9.validate_cell_report(cell, path, original_evidence)
        rebound = copy.deepcopy(cell)
        rebound["evidence_sha256"] = hashlib.sha256(self.evidence_path.read_bytes()).hexdigest()
        rebound["scope"] = "attempted post-execution scope rebinding"
        with self.assertRaises(f9.SchemaError):
            f9.validate_cell_report(rebound, path, original_evidence)

    def test_pass_schema_preserves_complete_evidence_and_binding(self):
        calls = []
        cell = f9.run_f9(
            "kimi26", "xgrammar", 1, runner=self._runner(calls), **self._kwargs(),
        )
        path = self._run_dir() / "f9-execution-cell.json"
        evidence = f9.load_evidence(self.evidence_path, self.evidence_sha)
        f9.validate_cell_report(cell, path, evidence)
        self.assertEqual(cell["schema"], f9.CELL_SCHEMA)
        self.assertEqual(cell["feature"], "F9")
        self.assertEqual(cell["status"], "PASS")
        self.assertEqual(cell["source_freeze"], {
            "id": self.freeze_id, "path": str(self.freeze_path.resolve()),
            "sha256": self.freeze_sha,
        })
        self.assertEqual(cell["evidence"], str(self.evidence_path.resolve()))
        self.assertEqual(cell["evidence_sha256"], self.evidence_sha)
        self.assertEqual(cell["scope"], self.evidence_document["scope"])
        self.assertNotEqual(path.resolve(), Path(cell["evidence"]).resolve())
        self.assertEqual(cell["evidence_counts"]["http_requests_including_cache_and_rejections"], 14)
        self.assertEqual(cell["evidence_counts"]["native_mixed_comparison_pairs"], 4)
        self.assertEqual(len(cell["native"]["bad_media"]), 2)
        self.assertEqual(len(cell["mixed"]["bad_media"]), 2)
        self.assertTrue(cell["predecoded_video_scope_preserved"])
        wrong_scope = copy.deepcopy(cell)
        wrong_scope["scope"] = "wrong summary scope"
        with self.assertRaises(f9.SchemaError):
            f9.validate_cell_report(wrong_scope, path, evidence)
        same_as_evidence = copy.deepcopy(cell)
        same_as_evidence["evidence"] = str(path)
        with self.assertRaises(f9.SchemaError):
            f9.validate_cell_report(same_as_evidence, path)

    def test_existing_attempt_is_refused_before_execution(self):
        calls = []
        run_dir = self._run_dir()
        run_dir.mkdir(parents=True)
        marker = run_dir / "preserve.bin"
        marker.write_bytes(b"old immutable bytes")
        with self.assertRaises(f9.AttemptExists):
            f9.run_f9("kimi26", "xgrammar", 1, runner=self._runner(calls), **self._kwargs())
        self.assertEqual(calls, [])
        self.assertEqual(marker.read_bytes(), b"old immutable bytes")
        self.assertFalse((run_dir / "f9-execution-cell.json").exists())

    def test_atomic_publication_never_overwrites(self):
        run_dir = self._run_dir()
        run_dir.mkdir(parents=True)
        path = run_dir / "f9-execution-cell.json"
        f9.atomic_write_new(path, b"first immutable report")
        with self.assertRaises(f9.AttemptExists):
            f9.atomic_write_new(path, b"second forbidden replacement")
        self.assertEqual(path.read_bytes(), b"first immutable report")

    def test_llguidance_required_rust_sources_and_internal_symlink_positive(self):
        required = {
            "../llguidance/parser/src/scheme3.rs",
            "../llguidance/parser/src/scheme3/wire.rs",
            "../llguidance/Cargo.lock",
            "../llguidance/rust-toolchain.toml",
        }
        self.assertTrue(required <= f9.REQUIRED_FREEZE_SOURCES)
        declared = {}
        for name in sorted(f9.REQUIRED_FREEZE_SOURCES):
            resolved_name, path = f9.resolve_source(name)
            self.assertEqual(resolved_name, name)
            declared[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        records = f9.validate_sources(declared)
        self.assertEqual(len(records), len(f9.REQUIRED_FREEZE_SOURCES))
        internal = self.llguidance / "parser/src/scheme3_alias.rs"
        internal.symlink_to("scheme3.rs")
        _, resolved = f9.resolve_source("../llguidance/parser/src/scheme3_alias.rs")
        self.assertEqual(resolved, self.llguidance / "parser/src/scheme3.rs")
        self.assertTrue(resolved.is_relative_to(self.llguidance))

    def test_llguidance_cargo_toml_and_loaded_binary_positive(self):
        extras = {
            "../llguidance/parser/Cargo.toml": b"[package]\nname='scheme3'\n",
            "../llguidance/python/llguidance/_lib.abi3.so": b"\x7fELF\x00\x01\x80\xffbinary\x00",
        }
        declared = {}
        for name in sorted(f9.REQUIRED_FREEZE_SOURCES):
            declared[name] = hashlib.sha256((self.root / Path(name)).read_bytes()).hexdigest()
        for name, payload in extras.items():
            path = self.root / Path(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
            declared[name] = hashlib.sha256(payload).hexdigest()
        records = f9.validate_sources(declared)
        self.assertEqual(len(records), len(f9.REQUIRED_FREEZE_SOURCES) + len(extras))
        binary = next(record for record in records if record["name"].endswith("_lib.abi3.so"))
        self.assertEqual(binary["sha256"], hashlib.sha256(
            extras["../llguidance/python/llguidance/_lib.abi3.so"]
        ).hexdigest())
        self.assertEqual(binary["bytes"], len(extras[binary["name"]]))

    def test_llguidance_post_root_traversal_negative(self):
        for name in (
            "../llguidance/parser/src/../../outside.rs",
            "../llguidance/../vllm/vllm/platforms/cpu.py",
        ):
            with self.subTest(name=name), self.assertRaises(f9.FreezeError):
                f9.resolve_source(name)

    def test_llguidance_symlink_escape_negative(self):
        outside = self.base / "outside-scheme3.rs"
        outside.write_bytes(b"outside reviewed root")
        escape = self.llguidance / "parser/src/escape.rs"
        escape.symlink_to(outside)
        with self.assertRaisesRegex(f9.FreezeError, "under its root"):
            f9.resolve_source("../llguidance/parser/src/escape.rs")

    def test_cli_reads_freeze_and_evidence_from_environment(self):
        captured = {}
        fake_cell = {
            "status": "PASS", "run_dir": str(self._run_dir("kimi26", "guidance", 7)),
            "source_freeze": {"id": self.freeze_id, "path": str(self.freeze_path), "sha256": self.freeze_sha},
            "evidence_sha256": self.evidence_sha,
        }
        def fake_run(profile, backend, attempt, **kwargs):
            captured.update({"profile": profile, "backend": backend, "attempt": attempt, **kwargs})
            return fake_cell
        environment = {
            "P4_F9_SOURCE_FREEZE": str(self.freeze_path),
            "P4_F9_SOURCE_FREEZE_ID": self.freeze_id,
            "P4_F9_SOURCE_FREEZE_SHA256": self.freeze_sha,
            "P4_KIMI_F9_EVIDENCE": str(self.evidence_path),
            "P4_KIMI_F9_EVIDENCE_SHA256": self.evidence_sha,
        }
        with patch.dict(os.environ, environment), patch.object(f9, "run_f9", fake_run):
            result = f9.main([
                "run", "--profile", "kimi26", "--backend", "guidance",
                "--attempt", "7", "--output-root", str(self.output),
            ])
        self.assertEqual(result, 0)
        self.assertEqual(captured["freeze_path"], self.freeze_path)
        self.assertEqual(captured["freeze_id"], self.freeze_id)
        self.assertEqual(captured["freeze_sha256"], self.freeze_sha)
        self.assertEqual(captured["evidence_path"], self.evidence_path)
        self.assertEqual(captured["evidence_sha256"], self.evidence_sha)


if __name__ == "__main__":
    unittest.main()
