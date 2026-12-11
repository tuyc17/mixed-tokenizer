"""Synthetic-only tests for the MiniMax freeze-aware F9 launcher."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import run_p4_minimax_f9 as harness


class MiniMaxF9HarnessTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="p4-minimax-f9-test-")
        self.addCleanup(self.temporary.cleanup)
        workspace = Path(self.temporary.name)
        self.root = workspace / "repo"
        self.root.mkdir()
        self.sources = {}
        for name in sorted(harness.REQUIRED_FREEZE_SOURCES):
            path = self.root / Path(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f"synthetic frozen source: {name}\n".encode())
            self.sources[name] = harness.sha256_file(path)
        self.freeze_path = workspace / "source-freeze.json"
        self._write_json(
            self.freeze_path,
            {
                "schema": harness.FREEZE_SCHEMA,
                "id": "synthetic-final-source-freeze-v1",
                "sources_sha256": self.sources,
            },
        )
        self.evidence_path = workspace / "minimax-http-v1.json"
        self._write_json(
            self.evidence_path,
            {"schema": harness.MODEL_EVIDENCE_SCHEMA, "status": "PASS", "synthetic": True},
        )
        self.config = harness.CellConfig(
            backend="xgrammar",
            attempt=1,
            output_root=workspace / "output",
            freeze_path=self.freeze_path,
            freeze_id="synthetic-final-source-freeze-v1",
            freeze_sha256=harness.sha256_file(self.freeze_path),
            root=self.root,
            evidence_path=self.evidence_path,
            evidence_sha256=harness.sha256_file(self.evidence_path),
            scope="synthetic frozen-source F9 scope",
        )
        self.execution_calls = []

    @staticmethod
    def _write_json(path: Path, value: dict) -> None:
        path.write_bytes(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())

    def _executor(self, status="PASS", on_run=None):
        def execute(run_dir: Path, backend: str):
            self.execution_calls.append((run_dir, backend))
            run_dir.mkdir(parents=True, exist_ok=False)
            (run_dir / "native.log").write_bytes(b"synthetic native\n")
            (run_dir / "mixed.log").write_bytes(b"synthetic mixed\n")
            evidence = {
                "status": status,
                "verification": {"status": "PASS", "tests_run": 0},
                "build": {"status": "PASS", "synthetic": True},
                "results": {
                    "native": {"status": "PASS", "mask": "native-mask"},
                    "mixed": {"status": "PASS", "mask": "mixed-mask"},
                    "comparisons": {"synthetic": True},
                    "media_cache_and_400": {"synthetic": True},
                },
            }
            if on_run is not None:
                on_run()
            return evidence
        return execute

    def _report_path(self, config=None) -> Path:
        config = self.config if config is None else config
        return config.output_root / f"attempt{config.attempt}" / config.backend / "report.json"

    def _validate(self, path: Path, config=None):
        config = self.config if config is None else config
        return harness.validate_execution_cell_report(
            path,
            backend=config.backend,
            attempt=config.attempt,
            source_freeze={
                "id": config.freeze_id,
                "path": str(config.freeze_path.resolve()),
                "sha256": config.freeze_sha256,
            },
            evidence=str(config.evidence_path.resolve()),
            evidence_sha256=config.evidence_sha256,
            scope=config.scope,
        )

    def _assert_prestart_rejected(self, config=None):
        config = self.config if config is None else config
        with self.assertRaises(harness.FreezeError):
            harness.run_cell(config, executor=self._executor())
        self.assertEqual(self.execution_calls, [])
        self.assertFalse(self._report_path(config).exists())

    def test_schema_identity_and_complete_execution_evidence(self):
        result = harness.run_cell(self.config, executor=self._executor())
        path = self._report_path()
        before = path.read_bytes()
        report = self._validate(path)
        self.assertEqual(result, report)
        self.assertEqual(report["schema"], "scheme3-nine-model-p4-f9-execution-cell-v1")
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["profile"], "minimax3")
        self.assertEqual(report["backend"], "xgrammar")
        self.assertEqual(report["feature"], "F9")
        self.assertEqual(report["attempt"], 1)
        self.assertEqual(Path(report["run_dir"]), path.parent)
        self.assertEqual(set(report["source_freeze"]), {"id", "path", "sha256"})
        self.assertEqual(report["evidence"], str(self.evidence_path.resolve()))
        self.assertEqual(report["evidence_sha256"], self.config.evidence_sha256)
        self.assertEqual(report["scope"], self.config.scope)
        self.assertNotEqual(path.resolve(), Path(report["evidence"]).resolve())
        self.assertEqual(report["freeze_validation"]["pre_execution"]["checked_source_count"], len(self.sources))
        self.assertEqual(report["freeze_validation"]["post_execution"]["checked_source_count"], len(self.sources))
        self.assertEqual(report["execution"]["results"]["media_cache_and_400"], {"synthetic": True})
        self.assertEqual(report["execution_kind"], "synthetic_injected")
        self.assertTrue(report["report_publication"]["atomic"])
        self.assertTrue(report["report_publication"]["no_overwrite"])
        self.assertEqual(path.read_bytes(), before)
        self.assertFalse(list(path.parent.glob(".*.tmp-*")))

    def test_missing_freeze_refuses_before_execution(self):
        self.freeze_path.unlink()
        self._assert_prestart_rejected()

    def test_stale_freeze_sha_refuses_before_execution(self):
        self._assert_prestart_rejected(replace(self.config, freeze_sha256="0" * 64))

    def test_missing_required_source_refuses_before_execution(self):
        document = json.loads(self.freeze_path.read_text())
        del document["sources_sha256"]["scripts/run_p4_minimax_http.py"]
        self._write_json(self.freeze_path, document)
        config = replace(self.config, freeze_sha256=harness.sha256_file(self.freeze_path))
        self._assert_prestart_rejected(config)

    def test_pre_execution_source_drift_refuses_before_execution(self):
        source = self.root / "scripts/run_p4_minimax_http.py"
        source.write_bytes(source.read_bytes() + b"pre-execution drift\n")
        self._assert_prestart_rejected()

    def test_post_execution_source_drift_writes_failed_not_pass(self):
        source = self.root / "../vllm/vllm/platforms/cpu.py"
        def drift():
            source.write_bytes(source.read_bytes() + b"post-execution drift\n")
        result = harness.run_cell(self.config, executor=self._executor(on_run=drift))
        self.assertEqual(result["execution"]["status"], "PASS")
        self.assertEqual(result["status"], "FAILED")
        self.assertEqual(result["freeze_validation"]["post_execution"]["status"], "FAILED")
        persisted = self._validate(self._report_path())
        self.assertEqual(persisted["status"], "FAILED")

    def test_post_execution_freeze_file_drift_writes_failed(self):
        def drift():
            self.freeze_path.write_bytes(self.freeze_path.read_bytes() + b"\n")
        result = harness.run_cell(self.config, executor=self._executor(on_run=drift))
        self.assertEqual(result["status"], "FAILED")
        self.assertEqual(result["freeze_validation"]["post_execution"]["status"], "FAILED")

    def test_post_execution_total_evidence_drift_writes_failed(self):
        original_sha = self.config.evidence_sha256
        def drift():
            self.evidence_path.write_bytes(self.evidence_path.read_bytes() + b"\n")
        result = harness.run_cell(self.config, executor=self._executor(on_run=drift))
        self.assertEqual(result["status"], "FAILED")
        self.assertEqual(result["evidence_sha256"], original_sha)
        self.assertEqual(result["model_evidence_validation"]["post_execution"]["status"], "FAILED")

    def test_existing_attempt_is_never_overwritten(self):
        harness.run_cell(self.config, executor=self._executor())
        path = self._report_path()
        original = path.read_bytes()
        calls = len(self.execution_calls)
        with self.assertRaises(FileExistsError):
            harness.run_cell(self.config, executor=self._executor())
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(len(self.execution_calls), calls)

    def test_stale_reservation_fails_closed(self):
        run_dir = self._report_path().parent
        run_dir.parent.mkdir(parents=True)
        reservation = run_dir.parent / f".{self.config.backend}.f9-reservation.json"
        reservation.write_bytes(b"reserved crashed attempt\n")
        with self.assertRaises(FileExistsError):
            harness.run_cell(self.config, executor=self._executor())
        self.assertEqual(self.execution_calls, [])
        self.assertEqual(reservation.read_bytes(), b"reserved crashed attempt\n")
        self.assertFalse(run_dir.exists())

    def test_evidence_rebinding_and_cell_as_total_are_rejected(self):
        harness.run_cell(self.config, executor=self._executor())
        original_path = self._report_path()
        original = original_path.read_bytes()
        tampered_path = original_path.parent / "tampered-cell.json"
        document = json.loads(original)
        document["evidence"] = str(original_path.parent / "other-total.json")
        document["evidence_sha256"] = "0" * 64
        document["scope"] = "summary-time rebinding"
        self._write_json(tampered_path, document)
        with self.assertRaisesRegex(harness.FreezeError, "evidence"):
            self._validate(tampered_path)
        # Even if a caller adopts the substituted evidence fields, the cell and
        # total evidence may not be the same path.
        document["evidence"] = str(tampered_path)
        self._write_json(tampered_path, document)
        with self.assertRaisesRegex(harness.FreezeError, "differ"):
            harness.validate_execution_cell_report(
                tampered_path,
                backend=self.config.backend,
                attempt=self.config.attempt,
                source_freeze=document["source_freeze"],
                evidence=str(tampered_path),
                evidence_sha256=document["evidence_sha256"],
                scope=document["scope"],
            )
        self.assertEqual(original_path.read_bytes(), original)

    def test_canonical_aggregator_accepts_cell_and_rejects_summary_rebinding(self):
        harness.run_cell(self.config, executor=self._executor())
        path = self._report_path()
        original = path.read_bytes()
        summary_cell = {
            "status": "PASS",
            "attempt": self.config.attempt,
            "evidence": str(self.evidence_path.resolve()),
            "evidence_sha256": self.config.evidence_sha256,
            "scope": self.config.scope,
        }
        manifest = SimpleNamespace(
            by_alias=lambda alias: SimpleNamespace(canonical_profile="minimax-m3")
        )
        freeze = {
            "id": self.config.freeze_id,
            "sha256": self.config.freeze_sha256,
            "identity": harness.acceptance._path_identity(self.freeze_path.resolve()),
        }
        arguments = (
            manifest,
            summary_cell,
            {"path": str(path.resolve())},
            {"path": str(self.evidence_path.resolve())},
            freeze,
            ("minimax3", self.config.backend, "F9"),
        )
        harness.acceptance._validate_execution_cell_report(*arguments)
        summary_cell["evidence_sha256"] = "0" * 64
        with self.assertRaises(harness.acceptance.AcceptanceError):
            harness.acceptance._validate_execution_cell_report(*arguments)
        summary_cell["evidence_sha256"] = self.config.evidence_sha256
        summary_cell["scope"] = "summary-time scope replacement"
        with self.assertRaises(harness.acceptance.AcceptanceError):
            harness.acceptance._validate_execution_cell_report(*arguments)
        self.assertEqual(path.read_bytes(), original)

    def test_failed_execution_still_performs_post_freeze_validation(self):
        result = harness.run_cell(self.config, executor=self._executor(status="FAILED"))
        self.assertEqual(result["status"], "FAILED")
        self.assertEqual(result["freeze_validation"]["post_execution"]["status"], "PASS")
        self.assertEqual(result["model_evidence_validation"]["post_execution"]["status"], "PASS")

    def test_llguidance_reviewed_root_is_required_and_escape_rejected(self):
        required = {
            "../llguidance/parser/src/scheme3.rs",
            "../llguidance/parser/src/scheme3/wire.rs",
            "../llguidance/Cargo.lock",
            "../llguidance/rust-toolchain.toml",
        }
        self.assertTrue(required <= harness.REQUIRED_FREEZE_SOURCES)
        for name in sorted(required):
            resolved_name, path = harness._source_path(self.root, name)
            self.assertEqual(resolved_name, name)
            self.assertTrue(
                path.resolve().is_relative_to((self.root / "../llguidance").resolve())
            )
        internal = self.root / "../llguidance/parser/src/scheme3_alias.rs"
        internal.symlink_to("scheme3.rs")
        _, alias = harness._source_path(
            self.root, "../llguidance/parser/src/scheme3_alias.rs"
        )
        self.assertEqual(alias.resolve(), (self.root / "../llguidance/parser/src/scheme3.rs").resolve())
        for name in (
            "../llguidance/parser/src/../../outside.rs",
            "../llguidance/../vllm/vllm/platforms/cpu.py",
            "../other/Cargo.lock",
        ):
            with self.subTest(name=name), self.assertRaises(harness.FreezeError):
                harness._source_path(self.root, name)
        outside = Path(self.temporary.name) / "outside-scheme3.rs"
        outside.write_bytes(b"outside reviewed root")
        escape = self.root / "../llguidance/parser/src/escape.rs"
        escape.symlink_to(outside)
        with self.assertRaisesRegex(harness.FreezeError, "outside its reviewed root"):
            harness._source_path(self.root, "../llguidance/parser/src/escape.rs")

    def test_cli_and_environment_contract_support_large_output_root(self):
        env = {
            harness.ENV_FREEZE_ID: self.config.freeze_id,
            harness.ENV_FREEZE_PATH: str(self.freeze_path),
            harness.ENV_FREEZE_SHA256: self.config.freeze_sha256,
            harness.ENV_OUTPUT_ROOT: "/mnt/d/Constrained-Decoding/scheme3-outputs/p4-final",
        }
        config = harness.parse_config(["--backend", "guidance", "--attempt", "25"], env)
        self.assertEqual(config.backend, "guidance")
        self.assertEqual(config.attempt, 25)
        self.assertEqual(config.output_root, Path("/mnt/d/Constrained-Decoding/scheme3-outputs/p4-final"))
        self.assertEqual(config.freeze_path, self.freeze_path.resolve())
        self.assertEqual(config.evidence_path, harness.MODEL_EVIDENCE_PATH)
        self.assertEqual(config.evidence_sha256, harness.MODEL_EVIDENCE_SHA256)
        self.assertEqual(config.scope, harness.EVIDENCE_SCOPE)
        with self.assertRaises(SystemExit):
            harness.parse_config(["--backend", "xgrammar", "--attempt", "0"], env)


if __name__ == "__main__":
    unittest.main(verbosity=2)
