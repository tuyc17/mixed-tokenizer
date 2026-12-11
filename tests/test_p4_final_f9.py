"""Synthetic-only complete-inventory tests; never launch a real F9 server."""
from __future__ import annotations

import contextlib
from dataclasses import replace
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import jsonschema

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import aggregate_nine_model_acceptance as acceptance
import run_p4_final_f9 as harness
import completion_marker_v2_validator as p5_validator


class FinalF9InventoryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="p4-final-f9-test-")
        self.addCleanup(self.temporary.cleanup)
        self.workspace = Path(self.temporary.name)
        self.output = self.workspace / "fresh-output"
        self.report = self.output / harness.REPORT_NAME
        self.freeze_path = self.workspace / "published-freeze.json"
        self.freeze_path.write_bytes(b'{"schema":"synthetic-published-freeze","sources_sha256":{}}')
        self.reference = {
            "id": "synthetic-complete-f9-freeze",
            "path": str(self.freeze_path.resolve()),
            "sha256": hashlib.sha256(self.freeze_path.read_bytes()).hexdigest(),
        }
        self.reference_path = self.workspace / "freeze-reference.json"
        self.reference_path.write_bytes(harness._compact_json(self.reference))
        self.freeze = {
            **self.reference,
            "identity": acceptance._path_identity(self.freeze_path),
            "sources_sha256": {},
        }
        canonical = {
            "qwen36": "qwen36-27b",
            "qwen38": "qwen38-27b-current",
            "deepseek41": "deepseek41",
            "kimi26": "kimi-k26",
            "kimi3": "kimi-k3",
            "minimax3": "minimax-m3",
        }
        self.manifest = SimpleNamespace(
            by_alias=lambda alias: SimpleNamespace(canonical_profile=canonical[alias])
        )
        self.excluded = acceptance.ExclusionPolicy(frozenset(), {})
        self.context = harness.ValidationContext(
            reference=self.reference,
            freeze=self.freeze,
            manifest=self.manifest,
            excluded=self.excluded,
            revalidate_callback=lambda: self.freeze,
            provenance={"status": "PASS", "synthetic": True},
        )
        self.config = harness.RunConfig(
            freeze_reference=self.reference_path,
            output_root=self.output,
            report_path=self.report,
            python=Path("/usr/bin/python3"),
            root=harness.ROOT,
            kimi_evidence=self.workspace / "kimi-model-total.json",
            kimi_evidence_sha256="a" * 64,
        )
        self.calls = []
        self.job_objects = []

    @staticmethod
    def _key(spec):
        return spec.key

    def _write_cell(self, job: harness.Job, cell_status: str, model_status: str,
                    *, model_missing: bool = False):
        run_dir = job.report_path.parent
        run_dir.mkdir(parents=True, exist_ok=False)
        evidence = self.workspace / "model-total" / f"{job.spec.job_id}.json"
        evidence.parent.mkdir(parents=True, exist_ok=True)
        if not model_missing:
            evidence.write_bytes(harness._compact_json({
                "status": model_status,
                "scope": "synthetic native/mixed F9 model-total scope",
                "job_id": job.spec.job_id,
            }))
        evidence_sha = (
            hashlib.sha256(evidence.read_bytes()).hexdigest()
            if evidence.exists() else "0" * 64
        )
        document = {
            "schema": acceptance.P4_EXECUTION_CELL_SCHEMA,
            "status": cell_status,
            "profile": job.spec.driver_profile,
            "backend": job.spec.backend,
            "feature": "F9",
            "attempt": job.spec.attempt,
            "run_dir": str(run_dir.resolve()),
            "source_freeze": self.reference,
            "evidence": str(evidence.resolve()),
            "evidence_sha256": evidence_sha,
            "scope": "synthetic native/mixed F9 model-total scope",
            "native": {"synthetic_original_prompt_and_output_ids": True},
            "mixed": {"synthetic_original_prompt_and_output_ids": True},
        }
        job.report_path.write_bytes(harness._compact_json(document))

    def _executor(self, outcomes):
        def execute(job, environment, stdout, stderr):
            self.calls.append(job.spec.key)
            self.job_objects.append(job)
            stdout.write(f"synthetic stdout {job.spec.job_id}\n".encode())
            stderr.write(f"synthetic stderr {job.spec.job_id}\n".encode())
            self.assertEqual(environment["HF_HUB_OFFLINE"], "1")
            action = outcomes.get(job.spec.key, {})
            kind = action.get("kind", "report")
            if kind == "missing":
                return action.get("exit", 0)
            if kind == "raise":
                raise RuntimeError("synthetic process launch failure")
            if kind == "corrupt":
                job.report_path.parent.mkdir(parents=True, exist_ok=False)
                job.report_path.write_bytes(b'{"status":"PASS"')
                return action.get("exit", 0)
            cell_status = action.get("cell_status", "PASS")
            model_status = action.get("model_status", cell_status)
            self._write_cell(
                job, cell_status, model_status,
                model_missing=action.get("model_missing", False),
            )
            return action.get("exit", 0 if cell_status == "PASS" else 1)
        return execute

    def _run(self, outcomes=None):
        return harness.run_inventory(
            self.config, self.context,
            process_executor=self._executor(outcomes or {}),
        )

    @staticmethod
    def _write(path, document):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(harness._compact_json(document))

    def _authorization_fixture(self, name="valid"):
        base = self.workspace / name
        candidate_id = f"synthetic-{name}-candidate-v2"
        p5_root = base / "formal-p5-v2"
        f9_root = base / "formal-f9-v2"
        orchestration_root = base / "formal-orchestration-v4"
        orchestration_root.mkdir(parents=True)
        freeze_path = base / "candidate-v2" / "candidate-freeze.json"
        freeze = {
            "schema": acceptance.P4_SOURCE_FREEZE_SCHEMA,
            "id": candidate_id,
            "sources_sha256": {"scripts/run_p4_final_f9.py": "1" * 64},
            "source62_sha256": {
                name: hashlib.sha256(name.encode("utf-8")).hexdigest()
                for name in sorted(acceptance.p5_runner.SOURCE_FILES)
            },
            "terminal_marker": {
                "filename": "completion-marker-v2.json",
                "schema_id": "scheme3-p5-complete144-terminal-marker-v2",
                "schema": {
                    "path": "/mnt/d/Constrained-Decoding/scheme3-outputs/p5/v4-isolated-v1/p5-completion-marker-v2-schema.json",
                    "sha256": "0451646e08ae815c59c8a91c2fd1b6095d8ba64b270de8dff4e1cb3e5f828b56",
                },
                "validator": {
                    "path": "/mnt/d/Constrained-Decoding/scheme3-outputs/p5/v4-isolated-v1/completion_marker_v2_validator.py",
                    "sha256": "6db8918817876a36edb26d141484884da528c6a58396535e44dc866e3c197ba0",
                },
                "publisher": {
                    "path": "/mnt/d/Constrained-Decoding/scheme3-outputs/p5/v4-isolated-v1/p5_completion_marker_v2.py",
                    "sha256": "a3ebd2bceba4307f9cd389cab2997291664ca298f649a25b3179c67e2cd54205",
                },
            },
            "p4_gate_refusal": {
                "filename": "p4-gate-refusal.json",
                "log_filename": "p4-gate-refusal.log",
                "schema_id": "scheme3-p4-gate-refusal-v1",
                "schema": {
                    "path": "/mnt/d/Constrained-Decoding/scheme3-outputs/p5/implementation-v10-source62-final-v1/independent-candidate-audit-v4/p4-gate-refusal-v1-schema.json",
                    "sha256": "97985f11d507b30491d5cd97d99d7aafae9149b2db9a580a1aec3c2782f27422",
                },
                "example": {
                    "path": "/mnt/d/Constrained-Decoding/scheme3-outputs/p5/implementation-v10-source62-final-v1/independent-candidate-audit-v4/p4-gate-refusal-example.json",
                    "sha256": "33211a0f2df5efd1281c9283774d71f20bfa37b1a12b7f6a5e5112768d955baf",
                },
            },
            "p4_final_gate": {
                "launcher": {
                    "path": "/mnt/d/Constrained-Decoding/run_p4_final_f9_v2.sh",
                    "sha256": "c7e7fbc990ed8af93bf71114a7177bf2dd1635fa60f348b302f78fef316b7b29",
                },
            },
            "formal_p5_output_root": str(p5_root),
            "formal_f9_output_root": str(f9_root),
            "formal_orchestration_output_root": str(orchestration_root),
            "independent_final_audit_complete": False,
            "final_acceptance": False,
            "full_support_claimed": False,
        }
        self._write(freeze_path, freeze)
        freeze_sha = hashlib.sha256(freeze_path.read_bytes()).hexdigest()
        reference = {
            "id": candidate_id, "path": str(freeze_path), "sha256": freeze_sha,
        }
        reference_path = base / "candidate-v2" / "prepublished-reference.json"
        self._write(reference_path, reference)
        reference_sha = hashlib.sha256(reference_path.read_bytes()).hexdigest()
        candidate_path = base / "candidate-v2" / "candidate.json"
        candidate = {
            "id": candidate_id,
            "source_freeze": reference,
            "prepublished_reference_sha256": reference_sha,
            "independent_final_audit_complete": False,
            "final_acceptance": False,
            "full_support_claimed": False,
            "formal144_started": False,
            "f9_started": False,
        }
        self._write(candidate_path, candidate)
        candidate_sha = hashlib.sha256(candidate_path.read_bytes()).hexdigest()
        audit_path = base / "independent-audit-v2" / "audit-report.json"
        audit = {
            "schema": "independent-candidate-audit-v1",
            "candidate_id": candidate_id,
            "audit_passed": True,
            "material_failure_count": 0,
            "candidate_final_acceptance": False,
            "candidate_full_support_claimed": False,
            "real_model_formal_or_f9_execution_performed": False,
            "errors": [],
            "checks": [{
                "id": "formal_roots_and_attestation_absent_before_audit",
                "material": True, "status": "PASS",
            }],
            "input_sha256": {
                "candidate": candidate_sha,
                "freeze": freeze_sha,
                "reference": reference_sha,
            },
        }
        self._write(audit_path, audit)
        audit_sha = hashlib.sha256(audit_path.read_bytes()).hexdigest()
        authorization_path = base / "launch-authorization.json"
        authorization = {
            "schema": harness.LAUNCH_AUTHORIZATION_SCHEMA,
            "launch_authorized": True,
            "independent_final_audit_complete": True,
            "candidate": {
                "id": candidate_id, "path": str(candidate_path), "sha256": candidate_sha,
            },
            "freeze": {"path": str(freeze_path), "sha256": freeze_sha},
            "reference": {"path": str(reference_path), "sha256": reference_sha},
            "audit_report": {"path": str(audit_path), "sha256": audit_sha},
            "formal_p5_output_root": str(p5_root),
            "formal_f9_output_root": str(f9_root),
        }
        self._write(authorization_path, authorization)
        authorization_sha = hashlib.sha256(authorization_path.read_bytes()).hexdigest()
        config = replace(
            self.config, freeze_reference=reference_path,
            output_root=f9_root, report_path=f9_root / harness.REPORT_NAME,
            launch_authorization=authorization_path,
            launch_authorization_sha256=authorization_sha,
        )
        return SimpleNamespace(
            base=base, config=config, p5_root=p5_root, f9_root=f9_root,
            orchestration_root=orchestration_root,
            freeze_path=freeze_path, freeze=freeze, freeze_sha=freeze_sha,
            reference_path=reference_path, reference=reference, reference_sha=reference_sha,
            candidate_path=candidate_path, candidate=candidate, candidate_sha=candidate_sha,
            audit_path=audit_path, audit=audit, audit_sha=audit_sha,
            authorization_path=authorization_path, authorization=authorization,
            authorization_sha=authorization_sha,
        )

    def _allow_current_authorization(self, fixture):
        fixture.authorization_sha = hashlib.sha256(
            fixture.authorization_path.read_bytes()
        ).hexdigest()
        fixture.config = replace(
            fixture.config, launch_authorization=fixture.authorization_path,
            launch_authorization_sha256=fixture.authorization_sha,
        )
        return fixture.authorization_sha

    def _publish_completed_p5(self, fixture, executed_report_variant="normal"):
        """Synthetic terminal 144 with exact two-file pre-exec ERROR evidence."""
        keys = [
            (alias, backend, feature)
            for alias in acceptance.P5_ALIASES
            for backend in acceptance.P5_BACKENDS
            for feature in acceptance.P5_FEATURES
        ]
        preexec = set(keys[:2])
        failed = set(keys[:3])
        errors = set(preexec)
        if executed_report_variant in {"invalid", "invalid-raw"}:
            errors.add(keys[2])
        source62 = fixture.freeze["source62_sha256"]
        cells = []
        cell_documents = {}
        for key in keys:
            alias, backend, feature = key
            attempt = (
                fixture.p5_root / "cells" / alias / backend / feature / "attempts" / "0001"
            )
            attempt.mkdir(parents=True)
            work = attempt / "work"
            argv = ["synthetic-python", "synthetic-driver", alias, backend, feature]
            command = {
                "schema": "scheme3-p5-immutable-command-v1",
                "profile_alias": alias, "backend": backend, "feature": feature,
                "canonical_profile": f"canonical-{alias}",
                "argv": argv, "source_sha256": source62,
            }
            self._write(attempt / "command.json", command)
            status = "FAILED" if key in failed else "PASS"
            report_path = work / "report.json"
            report_binding = None
            if key in preexec:
                returncode = None
                execution_status = "NOT_RUN"
                outcome = "ERROR"
                reasons = ["EXECUTION_ERROR", "MISSING_REPORT"]
                report_status = "MISSING"
                error = "RuntimeError: synthetic pre-execution preparation failure"
                (attempt / "driver.log").write_text(
                    json.dumps(command, sort_keys=True)
                    + f"\nCELL_EXECUTION_ERROR {error}\n", encoding="utf-8"
                )
            else:
                work.mkdir()
                (attempt / "resource-monitor.jsonl").write_text(
                    json.dumps({
                        "timestamp_utc": "2026-12-08T00:00:00+00:00",
                        "mem_available_kib": 1024, "swap_free_kib": 0,
                        "owned_cell_rss_kib": 128, "owned_cell_members": [],
                    }) + "\n", encoding="utf-8"
                )
                self._write(attempt / "resource-summary.json", {
                    "schema": "scheme3-p5-cell-resource-summary-v1",
                    "sample_count": 1, "resource_aborted": False,
                    "owned_cell_groups_only": True, "matrix_wide_kill": False,
                })
                (attempt / "driver.log").write_text(
                    json.dumps(command, sort_keys=True) + "\n", encoding="utf-8"
                )
                returncode = 0 if status == "PASS" else 1
                execution_status = "PASS" if returncode == 0 else "FAIL"
                outcome = "FAIL" if status == "FAILED" else "PASS"
                reasons = ["EXECUTION_FAIL", "REPORT_FAIL"] if status == "FAILED" else []
                report_status = status
                error = None
                if key == keys[2] and executed_report_variant in {"missing", "invalid", "invalid-raw"}:
                    returncode = 0
                    execution_status = "PASS"
                    if executed_report_variant == "missing":
                        returncode = 1
                        execution_status = "FAIL"
                        reasons = ["EXECUTION_FAIL", "MISSING_REPORT"]
                        report_status = "MISSING"
                        outcome = "FAIL"
                    else:
                        reasons = ["INVALID_REPORT"]
                        report_status = "ERROR"
                        outcome = "ERROR"
                        error = "JSONDecodeError: synthetic corrupt report"
                        if executed_report_variant == "invalid-raw":
                            report_path.write_bytes(b'{"status":')
                            report_binding = {"path": str(report_path), "sha256": "pending"}
                else:
                    self._write(report_path, {
                        "status": status, "profile": f"canonical-{alias}",
                        "p5_feature": feature, "grammar_backend": backend,
                    })
                    report_binding = {"path": str(report_path), "sha256": "pending"}
            files = {
                name: hashlib.sha256((attempt / name).read_bytes()).hexdigest()
                for name in ("command.json", "driver.log")
            }
            if key not in preexec:
                for name in ("resource-monitor.jsonl", "resource-summary.json"):
                    files[name] = hashlib.sha256((attempt / name).read_bytes()).hexdigest()
            if report_binding is not None:
                report_binding["sha256"] = hashlib.sha256(report_path.read_bytes()).hexdigest()
                files["work/report.json"] = report_binding["sha256"]
            cell = {
                "schema": acceptance.p5_runner.CELL_SCHEMA,
                "profile_alias": alias, "backend": backend, "feature": feature,
                "canonical_profile": f"canonical-{alias}",
                "attempt": 1, "status": status, "outcome": outcome,
                "execution_status": execution_status, "returncode": returncode,
                "timed_out": False, "resource_aborted": False, "resource_abort": None,
                "owned_service_cleanup": [], "shared_http_lock": harness.LOCK_PATH,
                "native_architecture_or_model_quality_claims": False,
                "report_status": report_status, "failure_reasons": reasons,
                "argv": argv, "files_sha256": files,
            }
            if error is not None:
                cell["error"] = error
            cell_path = attempt / "cell.json"
            self._write(cell_path, cell)
            cell_documents[key] = cell
            cells.append({
                "key": list(key), "attempt": 1, "status": status, "outcome": outcome,
                "resource_sampling": (
                    "not_run_preexecution_na" if key in preexec
                    else "executed_monitor_and_summary"
                ),
                "cell": {
                    "path": str(cell_path),
                    "sha256": hashlib.sha256(cell_path.read_bytes()).hexdigest(),
                },
                "report": report_binding,
                "files_sha256": files,
            })
        failed_keys = sorted(failed)
        error_keys = sorted(errors)
        execution_failed = sorted(
            key for key in keys if "EXECUTION_FAIL" in cell_documents[key]["failure_reasons"]
        )
        missing_reports = sorted(
            key for key in keys if "MISSING_REPORT" in cell_documents[key]["failure_reasons"]
        )
        aggregate_path = fixture.p5_root / "aggregates" / "aggregate-0001.json"
        aggregate = {
            "schema": "scheme3-nine-model-p5-text-matrix-v1",
            "status": "FAILED" if failed else "PASS",
            "selected_pass": not failed,
            "expected_cells": 144, "observed_cells": 144,
            "passed_cells": 144 - len(failed),
            "failed_cells": [list(key) for key in failed_keys],
            "missing_cells": [], "inventory_complete": True,
            "execution_failed_cells": [list(key) for key in execution_failed],
            "missing_report_cells": [list(key) for key in missing_reports],
            "error_cells": [list(key) for key in error_keys],
            "source_sha256": source62, "source_sha256_after": source62,
            "source_unchanged": True, "complete_inventory": True, "serial_execution": True,
            "continue_on_cell_failure": True, "attempt0001_exactly_once_per_cell": True,
            "cell_assertions_relaxed": False, "resource_sampling_per_cell": True,
            "resource_abort_continues_after_owned_cell_cleanup": True,
            "matrix_wide_resource_kill": False, "resume_or_retry_used": False,
            "f1_f4_backend_independent_runtime_repetitions": True,
            "new_http_routes": False, "f9_in_scope": False,
        }
        self._write(aggregate_path, aggregate)
        counts = {
            "expected_cells": 144, "observed_cells": 144,
            "pass_cells": 144 - len(failed), "failed_cells": len(failed),
            "error_cells": len(errors), "incomplete_cells": 0, "missing_cells": 0,
        }
        marker_path = fixture.p5_root / "completion-marker-v2.json"
        marker = {
            "schema": "scheme3-p5-complete144-terminal-marker-v2",
            "created_utc": "2026-12-08T00:00:00+00:00",
            "candidate_id": fixture.candidate["id"],
            "launch_authorization": {
                "path": str(fixture.authorization_path), "sha256": fixture.authorization_sha,
            },
            "audit_report": fixture.authorization["audit_report"],
            "formal_p5_output_root": str(fixture.p5_root),
            "aggregate": {
                "path": str(aggregate_path),
                "sha256": hashlib.sha256(aggregate_path.read_bytes()).hexdigest(),
            },
            "expected_cells": 144, "observed_cells": 144,
            "inventory_complete": True, "attempt0001_exactly_once_per_cell": True,
            "source_unchanged": True, "source62_sha256": source62,
            "terminal": True, "status": aggregate["status"], "counts": counts,
            "failed_cells": [list(key) for key in failed_keys],
            "error_cells": [list(key) for key in error_keys], "cells": cells,
        }
        self._write(marker_path, marker)
        fixture.p5_marker_path = marker_path
        fixture.p5_marker = marker
        fixture.p5_aggregate_path = aggregate_path
        fixture.p5_aggregate = aggregate
        fixture.p5_keys = keys
        return marker

    def _mutate_p5_cell(self, fixture, key, mutator):
        entry = next(item for item in fixture.p5_marker["cells"] if tuple(item["key"]) == tuple(key))
        cell_path = Path(entry["cell"]["path"])
        cell = json.loads(cell_path.read_text(encoding="utf-8"))
        mutator(cell, entry, cell_path.parent)
        entry["status"] = cell["status"]
        entry["outcome"] = cell["outcome"]
        entry["files_sha256"] = cell["files_sha256"]
        self._write(cell_path, cell)
        entry["cell"]["sha256"] = hashlib.sha256(cell_path.read_bytes()).hexdigest()
        self._write(fixture.p5_marker_path, fixture.p5_marker)

    def _load_authorization(self, fixture):
        with patch.dict(os.environ, {
            harness.LAUNCH_AUTHORIZATION_ENV: str(fixture.authorization_path),
            harness.LAUNCH_AUTHORIZATION_SHA_ENV: fixture.authorization_sha,
        }), patch.object(
            p5_validator.matrix, "source_hashes", return_value=fixture.freeze["source62_sha256"]
        ):
            return harness.load_launch_authorization(fixture.config)

    def _assert_authorization_refused(self, fixture, match=None):
        # Re-allow mutated attestation bytes to exercise its internal schema and
        # bindings. A separate test proves an unallowlisted raw hash is refused.
        fixture.config = replace(
            fixture.config, launch_authorization=fixture.authorization_path
        )
        if fixture.authorization_path.is_file() and not fixture.authorization_path.is_symlink():
            self._allow_current_authorization(fixture)
        with patch.dict(os.environ, {
            harness.LAUNCH_AUTHORIZATION_ENV: str(fixture.authorization_path),
            harness.LAUNCH_AUTHORIZATION_SHA_ENV: fixture.authorization_sha,
        }), patch.object(
            p5_validator.matrix, "source_hashes", return_value=fixture.freeze["source62_sha256"]
        ):
            if match is None:
                with self.assertRaises(acceptance.AcceptanceError):
                    harness.load_launch_authorization(fixture.config)
            else:
                with self.assertRaisesRegex(acceptance.AcceptanceError, match):
                    harness.load_launch_authorization(fixture.config)
        if fixture.f9_root.exists():
            self.assertEqual(list(fixture.f9_root.iterdir()), [])
        self.assertEqual(self.calls, [])

    def _main_with_refusal(self, fixture, refusal_path=None):
        refusal_path = (
            refusal_path if refusal_path is not None
            else fixture.orchestration_root / "p4-gate-refusal.json"
        )
        fixture.config = replace(fixture.config, gate_refusal=refusal_path)
        argv = [
            "--freeze-reference", str(fixture.reference_path),
            "--output-root", str(fixture.f9_root),
            "--launch-authorization", str(fixture.authorization_path),
            "--launch-authorization-sha256", fixture.authorization_sha,
            "--p4-gate-refusal", str(refusal_path),
        ]
        stdout = io.StringIO()
        with patch.object(
            p5_validator.matrix, "source_hashes", return_value=fixture.freeze["source62_sha256"]
        ), contextlib.redirect_stdout(stdout):
            code = harness.main(argv)
        lines = [line for line in stdout.getvalue().splitlines() if line.strip()]
        self.assertTrue(lines)
        return code, json.loads(lines[-1]), refusal_path

    def _assert_refusal_record(self, fixture, result, refusal_path, expected_code):
        self.assertEqual(result["p4_gate_refusal"], str(refusal_path))
        raw = refusal_path.read_bytes()
        self.assertEqual(result["p4_gate_refusal_sha256"], hashlib.sha256(raw).hexdigest())
        document = acceptance._load_object(refusal_path)
        schema = acceptance._load_object(Path(fixture.freeze["p4_gate_refusal"]["schema"]["path"]))
        jsonschema.Draft202012Validator(
            schema, format_checker=jsonschema.FormatChecker()
        ).validate(document)
        self.assertEqual(set(document), {
            "schema", "created_utc", "status", "final_acceptance", "candidate",
            "freeze", "reference", "audit_report", "launch_authorization",
            "p5_aggregate", "terminal_marker", "formal_f9_output_root", "error",
            "log", "executed", "attempted_cells", "jobs",
        })
        self.assertEqual(document["schema"], "scheme3-p4-gate-refusal-v1")
        self.assertEqual(document["status"], "REFUSED")
        self.assertIs(document["final_acceptance"], False)
        for field in ("candidate", "freeze", "reference", "audit_report"):
            self.assertEqual(document[field], fixture.authorization[field])
        self.assertEqual(document["launch_authorization"], {
            "path": str(fixture.authorization_path), "sha256": fixture.authorization_sha,
        })
        self.assertEqual(document["p5_aggregate"], {
            "path": str(fixture.p5_aggregate_path),
            "sha256": acceptance.sha256_file(fixture.p5_aggregate_path),
        })
        marker_sha = (
            acceptance.sha256_file(fixture.p5_marker_path)
            if expected_code == "P5_MARKER_INVALID" else None
        )
        self.assertEqual(document["terminal_marker"], {
            "path": str(fixture.p5_marker_path), "sha256": marker_sha,
            "exists": expected_code == "P5_MARKER_INVALID",
        })
        self.assertEqual(document["formal_f9_output_root"], {
            "path": str(fixture.f9_root), "lexists": False,
        })
        self.assertEqual(document["error"]["code"], expected_code)
        self.assertEqual(document["error"]["stage"], "P5_TERMINAL_MARKER")
        self.assertTrue(document["error"]["message"])
        log_path = fixture.orchestration_root / fixture.freeze["p4_gate_refusal"]["log_filename"]
        self.assertEqual(document["log"], {
            "path": str(log_path), "sha256": acceptance.sha256_file(log_path),
        })
        self.assertEqual(result["p4_gate_refusal_log"], str(log_path))
        self.assertEqual(result["p4_gate_refusal_log_sha256"], document["log"]["sha256"])
        self.assertGreater(log_path.stat().st_size, 0)
        self.assertIn(expected_code, log_path.read_text(encoding="utf-8"))
        self.assertIs(document["executed"], False)
        self.assertEqual(document["attempted_cells"], 0)
        self.assertEqual(document["jobs"], [])
        self.assertFalse(fixture.f9_root.exists())
        self.assertFalse((fixture.f9_root / harness.REPORT_NAME).exists())
        self.assertEqual(self.calls, [])
        return document

    def _rebind_audit(self, fixture):
        self._write(fixture.audit_path, fixture.audit)
        fixture.audit_sha = hashlib.sha256(fixture.audit_path.read_bytes()).hexdigest()
        fixture.authorization["audit_report"]["sha256"] = fixture.audit_sha
        self._write(fixture.authorization_path, fixture.authorization)

    def _rebind_candidate_and_audit(self, fixture):
        self._write(fixture.candidate_path, fixture.candidate)
        fixture.candidate_sha = hashlib.sha256(fixture.candidate_path.read_bytes()).hexdigest()
        fixture.authorization["candidate"]["sha256"] = fixture.candidate_sha
        fixture.audit["input_sha256"]["candidate"] = fixture.candidate_sha
        self._rebind_audit(fixture)

    def _assert_all_twelve_once(self, published):
        expected = [spec.key for spec in harness.build_inventory()]
        self.assertEqual(self.calls, expected)
        self.assertEqual(len(set(self.calls)), 12)
        self.assertEqual(len(published.document["cells"]), 12)
        self.assertEqual(len(published.document["jobs"]), 12)
        self.assertTrue(all(job["invocation"] == 1 for job in published.document["jobs"]))
        self.assertTrue(all(job["retry_to_pass"] is False for job in published.document["jobs"]))
        self.assertEqual(len({job["job_sha256"] for job in published.document["jobs"]}), 12)
        for job in published.document["jobs"]:
            self.assertNotIn("all", job["argv"])
            for stream in ("stdout", "stderr"):
                record = job[stream]
                self.assertEqual(
                    acceptance.sha256_file(Path(record["path"])), record["sha256"]
                )

    def test_early_valid_failed_cell_does_not_prevent_later_cells(self):
        first = harness.build_inventory()[0].key
        published = self._run({first: {
            "cell_status": "FAILED", "model_status": "FAILED", "exit": 1,
        }})
        self._assert_all_twelve_once(published)
        cells = published.document["cells"]
        self.assertEqual(cells[0]["status"], "FAILED")
        self.assertEqual(cells[0]["reported_status"], "FAILED")
        self.assertEqual(cells[0]["strict_validation_status"], "VALID")
        self.assertEqual(cells[1]["status"], "PASS")
        self.assertEqual(cells[-1]["status"], "PASS")
        counts = published.document["counts"]["f9"]
        self.assertEqual(counts, {
            "required": 12, "recorded": 12, "attempted": 12,
            "pass": 11, "failed": 1, "error": 0, "incomplete": 0,
        })
        self.assertEqual(published.document["status"], "FAILED")
        self.assertTrue(published.document["execution_complete"])
        self.assertFalse(published.document["final_acceptance"])
        self.assertFalse(published.document["overall_p4_complete"])
        self.assertEqual(published.sha256, hashlib.sha256(published.path.read_bytes()).hexdigest())
        self.assertEqual(
            published.sha256_path.read_text(),
            f"{published.sha256}  {published.path.name}\n",
        )
        intrinsic = published.document["intrinsic_text_only_f9"]
        self.assertEqual(intrinsic["logical_aggregator_cell_count"], 6)
        self.assertFalse(intrinsic["included_in_executed_cells"])
        self.assertFalse(intrinsic["executed_by_this_runner"])
        self.assertTrue({"glm52", "glm53", "deepseek-v4-flash"}.isdisjoint(
            cell["profile"] for cell in cells
        ))

    def test_failed_cell_with_pass_model_total_is_error_and_does_not_stop(self):
        first = harness.build_inventory()[0].key
        published = self._run({first: {
            "cell_status": "FAILED", "model_status": "PASS", "exit": 1,
        }})
        self._assert_all_twelve_once(published)
        cell = published.document["cells"][0]
        self.assertEqual(cell["status"], "ERROR")
        self.assertEqual(cell["reported_status"], "FAILED")
        self.assertIn("model-total evidence status mismatch", cell["validation_error"])
        self.assertEqual(published.document["cells"][1]["status"], "PASS")
        self.assertEqual(published.document["counts"]["f9"]["failed"], 0)
        self.assertEqual(published.document["counts"]["f9"]["error"], 1)
        self.assertEqual(published.document["counts"]["f9"]["pass"], 11)
        self.assertFalse(published.document["execution_complete"])
        self.assertFalse(published.document["final_acceptance"])

    def test_missing_cell_report_is_incomplete_not_pass_and_later_cells_run(self):
        first = harness.build_inventory()[0].key
        published = self._run({first: {"kind": "missing", "exit": 0}})
        self._assert_all_twelve_once(published)
        cell = published.document["cells"][0]
        self.assertEqual(cell["status"], "INCOMPLETE")
        self.assertNotEqual(cell["status"], "PASS")
        self.assertIsNone(cell["cell_report_sha256"])
        self.assertIn("missing", cell["validation_error"])
        self.assertEqual(published.document["cells"][1]["status"], "PASS")
        self.assertEqual(published.document["counts"]["f9"]["incomplete"], 1)
        self.assertEqual(published.document["counts"]["f9"]["pass"], 11)
        self.assertEqual(published.document["status"], "INCOMPLETE")
        self.assertFalse(published.document["final_acceptance"])

    def test_missing_model_total_evidence_is_error_not_pass(self):
        first = harness.build_inventory()[0].key
        published = self._run({first: {"model_missing": True}})
        self._assert_all_twelve_once(published)
        cell = published.document["cells"][0]
        self.assertEqual(cell["status"], "ERROR")
        self.assertEqual(cell["reported_status"], "PASS")
        self.assertNotEqual(cell["status"], "PASS")
        self.assertIn("evidence unavailable", cell["validation_error"])
        self.assertEqual(published.document["cells"][1]["status"], "PASS")
        self.assertEqual(published.document["counts"]["f9"]["error"], 1)
        self.assertEqual(published.document["counts"]["f9"]["pass"], 11)
        self.assertFalse(published.document["final_acceptance"])

    def test_corrupt_cell_json_is_error_not_pass_and_later_cells_run(self):
        first = harness.build_inventory()[0].key
        published = self._run({first: {"kind": "corrupt", "exit": 0}})
        self._assert_all_twelve_once(published)
        cell = published.document["cells"][0]
        self.assertEqual(cell["status"], "ERROR")
        self.assertNotEqual(cell["status"], "PASS")
        self.assertIsNotNone(cell["cell_report_sha256"])
        self.assertIn("invalid JSON", cell["validation_error"])
        self.assertEqual(published.document["cells"][1]["status"], "PASS")
        self.assertEqual(published.document["counts"]["f9"]["error"], 1)

    def test_process_error_is_recorded_and_inventory_still_completes(self):
        first = harness.build_inventory()[0].key
        published = self._run({first: {"kind": "raise"}})
        self._assert_all_twelve_once(published)
        self.assertEqual(published.document["cells"][0]["status"], "ERROR")
        self.assertIn(
            "synthetic process launch failure",
            published.document["jobs"][0]["process_error"]["message"],
        )
        self.assertIn(
            "synthetic process launch failure",
            published.document["cells"][0]["validation_error"],
        )
        self.assertEqual(published.document["cells"][1]["status"], "PASS")

    def test_exact_frozen_modality_scope_and_fresh_root_no_overwrite(self):
        inventory = harness.build_inventory()
        self.assertEqual(len(inventory), 12)
        modalities = {spec.alias: spec.modalities for spec in inventory}
        self.assertEqual(modalities, {
            "qwen36": ("image", "video"),
            "qwen38": ("image", "video"),
            "deepseek41": ("image",),
            "kimi26": ("image", "predecoded_video_chunks"),
            "kimi3": ("image",),
            "minimax3": ("image", "video"),
        })
        published = self._run()
        self._assert_all_twelve_once(published)
        self.assertEqual(published.document["counts"]["f9"]["pass"], 12)
        self.assertEqual(published.document["status"], "PASS")
        self.assertFalse(published.document["final_acceptance"])
        original = published.path.read_bytes()
        with self.assertRaises(FileExistsError):
            self._run()
        self.assertEqual(published.path.read_bytes(), original)
        self.assertEqual(len(self.calls), 12)

    def test_missing_launch_authorization_refuses_before_output_or_job(self):
        fixture = self._authorization_fixture("missing-authorization")
        missing = replace(
            fixture.config, launch_authorization=None, launch_authorization_sha256=None
        )
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(
                acceptance.AcceptanceError, harness.LAUNCH_AUTHORIZATION_ENV
            ):
                harness.load_launch_authorization(missing)
            with self.assertRaisesRegex(
                acceptance.AcceptanceError, harness.LAUNCH_AUTHORIZATION_SHA_ENV
            ):
                harness.load_launch_authorization(replace(
                    missing, launch_authorization=fixture.authorization_path
                ))
        self.assertFalse(fixture.f9_root.exists())
        self.assertFalse(fixture.p5_root.exists())
        self.assertEqual(self.calls, [])

    def test_tampered_authorization_audit_paths_and_hashes_refuse(self):
        for name, field, value in (
            ("schema", "schema", "wrong-schema"),
            ("launch", "launch_authorized", False),
            ("audit-complete", "independent_final_audit_complete", False),
        ):
            with self.subTest(name=name):
                fixture = self._authorization_fixture(f"tamper-{name}")
                fixture.authorization[field] = value
                self._write(fixture.authorization_path, fixture.authorization)
                self._assert_authorization_refused(fixture)
        for name, passed, failures in (
            ("audit-failed", False, 1),
            ("material-failure", True, 1),
        ):
            with self.subTest(name=name):
                fixture = self._authorization_fixture(name)
                fixture.audit["audit_passed"] = passed
                fixture.audit["material_failure_count"] = failures
                self._rebind_audit(fixture)
                self._assert_authorization_refused(fixture, "schema/PASS")
        with self.subTest(name="candidate-flag-flipped-and-fully-rebound"):
            fixture = self._authorization_fixture("candidate-flip")
            fixture.candidate["independent_final_audit_complete"] = True
            self._rebind_candidate_and_audit(fixture)
            self._assert_authorization_refused(fixture, "pre-audit")
        with self.subTest(name="external-attestation-sha-not-allowlisted"):
            fixture = self._authorization_fixture("external-attestation-sha")
            fixture.config = replace(fixture.config, launch_authorization_sha256="0" * 64)
            with self.assertRaisesRegex(
                acceptance.AcceptanceError, "raw SHA256.*independent allowlist"
            ):
                harness.load_launch_authorization(fixture.config)
            self.assertFalse(fixture.f9_root.exists())
        with self.subTest(name="unexpected-attestation-field"):
            fixture = self._authorization_fixture("extra-attestation-field")
            fixture.authorization["unexpected"] = True
            self._write(fixture.authorization_path, fixture.authorization)
            self._assert_authorization_refused(fixture, "exact nine-field")
        with self.subTest(name="failed-material-audit-check"):
            fixture = self._authorization_fixture("failed-material-check")
            fixture.audit["checks"][0]["status"] = "FAILED"
            self._rebind_audit(fixture)
            self._assert_authorization_refused(fixture, "failed material check")
        with self.subTest(name="audit-claims-formal-execution"):
            fixture = self._authorization_fixture("audit-formal-execution")
            fixture.audit["real_model_formal_or_f9_execution_performed"] = True
            self._rebind_audit(fixture)
            self._assert_authorization_refused(fixture, "non-execution")
        with self.subTest(name="wrong-file-hash"):
            fixture = self._authorization_fixture("wrong-hash")
            fixture.authorization["freeze"]["sha256"] = "0" * 64
            self._write(fixture.authorization_path, fixture.authorization)
            self._assert_authorization_refused(fixture, "SHA256 mismatch")
        with self.subTest(name="missing-candidate"):
            fixture = self._authorization_fixture("missing-candidate")
            fixture.authorization["candidate"]["path"] = str(
                fixture.base / "missing-candidate.json"
            )
            self._write(fixture.authorization_path, fixture.authorization)
            self._assert_authorization_refused(fixture, "unavailable")
        with self.subTest(name="authorization-is-directory"):
            fixture = self._authorization_fixture("directory-authorization")
            directory = fixture.base / "authorization-directory"
            directory.mkdir()
            fixture.authorization_path = directory
            self._assert_authorization_refused(fixture, "not a regular file")
        with self.subTest(name="authorization-is-symlink"):
            fixture = self._authorization_fixture("symlink-authorization")
            link = fixture.base / "authorization-link.json"
            link.symlink_to(fixture.authorization_path)
            fixture.authorization_path = link
            self._assert_authorization_refused(fixture, "not a regular file|symlink|non-canonical")
        with self.subTest(name="reference-is-symlink-and-cli-does-not-hide-it"):
            fixture = self._authorization_fixture("symlink-reference")
            link = fixture.base / "reference-link.json"
            link.symlink_to(fixture.reference_path)
            fixture.config = harness.parse_config([
                "--freeze-reference", str(link),
                "--output-root", str(fixture.f9_root),
                "--launch-authorization", str(fixture.authorization_path),
                "--launch-authorization-sha256", fixture.authorization_sha,
            ])
            self.assertEqual(fixture.config.freeze_reference, link)
            fixture.authorization["reference"]["path"] = str(link)
            self._write(fixture.authorization_path, fixture.authorization)
            self._assert_authorization_refused(fixture, "not a regular file|symlink|non-canonical")

    def test_wrong_or_preexisting_formal_roots_refuse_before_output_or_job(self):
        fixture = self._authorization_fixture("wrong-f9-root")
        wrong_root = fixture.base / "different-f9-root"
        fixture.config = replace(
            fixture.config, output_root=wrong_root,
            report_path=wrong_root / harness.REPORT_NAME,
        )
        self._assert_authorization_refused(fixture, "differs from --output-root")
        fixture = self._authorization_fixture("missing-p5-root")
        self._assert_authorization_refused(fixture, "P5 root.*unavailable")
        fixture = self._authorization_fixture("p5-without-terminal-marker")
        fixture.p5_root.mkdir(parents=True)
        self._assert_authorization_refused(fixture, "completion aggregate.*unavailable")
        fixture = self._authorization_fixture("existing-f9-root")
        fixture.f9_root.mkdir(parents=True)
        self._assert_authorization_refused(fixture, "formal F9 root must not exist")
        self.assertEqual(self.calls, [])

    def test_wrong_freeze_binding_refuses_before_output_or_job(self):
        fixture = self._authorization_fixture("wrong-freeze")
        wrong_path = fixture.base / "candidate-v2" / "wrong-freeze.json"
        wrong_freeze = dict(fixture.freeze, id="synthetic-wrong-freeze-id")
        self._write(wrong_path, wrong_freeze)
        fixture.authorization["freeze"] = {
            "path": str(wrong_path),
            "sha256": hashlib.sha256(wrong_path.read_bytes()).hexdigest(),
        }
        self._write(fixture.authorization_path, fixture.authorization)
        self._assert_authorization_refused(fixture, "freeze schema/id/sources")

    def test_valid_synthetic_launch_authorization_binds_all_identities(self):
        fixture = self._authorization_fixture("valid-authorization")
        self._publish_completed_p5(fixture)
        proof = self._load_authorization(fixture)
        self.assertEqual(proof["schema"], harness.LAUNCH_AUTHORIZATION_SCHEMA)
        self.assertTrue(proof["launch_authorized"])
        self.assertTrue(proof["independent_final_audit_complete"])
        self.assertTrue(proof["candidate_pre_audit_flag_remains_false"])
        self.assertTrue(proof["audit_passed"])
        self.assertEqual(proof["audit_material_failure_count"], 0)
        self.assertEqual(proof["formal_p5_output_root"], str(fixture.p5_root))
        self.assertEqual(proof["formal_f9_output_root"], str(fixture.f9_root))
        self.assertEqual(proof["launcher"], fixture.freeze["p4_final_gate"]["launcher"])
        self.assertEqual(proof["gate_refusal_schema"], fixture.freeze["p4_gate_refusal"]["schema"])
        self.assertEqual(proof["gate_refusal_example"], fixture.freeze["p4_gate_refusal"]["example"])
        self.assertEqual(
            proof["sha256"], hashlib.sha256(fixture.authorization_path.read_bytes()).hexdigest()
        )
        completion = proof["p5_completion"]
        self.assertEqual(completion["actual_counts"], {
            "expected_cells": 144, "observed_cells": 144, "pass_cells": 141,
            "failed_cells": 3, "error_cells": 2,
            "incomplete_cells": 0, "missing_cells": 0,
        })
        self.assertEqual(completion["marker_path"], str(fixture.p5_marker_path))
        self.assertEqual(
            completion["marker_sha256"],
            hashlib.sha256(fixture.p5_marker_path.read_bytes()).hexdigest(),
        )
        self.assertEqual(
            completion["aggregate_sha256"],
            hashlib.sha256(fixture.p5_aggregate_path.read_bytes()).hexdigest(),
        )
        self.assertEqual(completion["audit_report"], fixture.authorization["audit_report"])
        self.assertEqual(completion["shared_validator"], {
            "path": fixture.freeze["terminal_marker"]["validator"]["path"],
            "sha256": "6db8918817876a36edb26d141484884da528c6a58396535e44dc866e3c197ba0",
            "schema_path": fixture.freeze["terminal_marker"]["schema"]["path"],
            "schema_sha256": "0451646e08ae815c59c8a91c2fd1b6095d8ba64b270de8dff4e1cb3e5f828b56",
            "publisher": fixture.freeze["terminal_marker"]["publisher"],
        })
        self.assertEqual(completion["shared_validator"]["publisher"]["sha256"], "a3ebd2bceba4307f9cd389cab2997291664ca298f649a25b3179c67e2cd54205")
        candidate_on_disk = json.loads(fixture.candidate_path.read_text())
        self.assertIs(candidate_on_disk["independent_final_audit_complete"], False)
        self.assertFalse(fixture.f9_root.exists())
        self.assertTrue(fixture.p5_root.is_dir())
        self.assertEqual(self.calls, [])

    def test_real_two_file_preexec_variants_and_invalid_markers(self):
        fixture = self._authorization_fixture("preexec-real-two-file-valid")
        self._publish_completed_p5(fixture)
        proof = self._load_authorization(fixture)
        completion = proof["p5_completion"]
        self.assertEqual(completion["evidence_variant_counts"]["preexecution_not_run"], 2)
        for key in fixture.p5_keys[:2]:
            entry = next(item for item in fixture.p5_marker["cells"] if item["key"] == list(key))
            self.assertEqual(set(entry["files_sha256"]), {"command.json", "driver.log"})
            cell = json.loads(Path(entry["cell"]["path"]).read_text(encoding="utf-8"))
            attempt = Path(entry["cell"]["path"]).parent
            self.assertIsNone(cell["returncode"])
            self.assertEqual(cell["execution_status"], "NOT_RUN")
            self.assertEqual(cell["failure_reasons"], ["EXECUTION_ERROR", "MISSING_REPORT"])
            self.assertFalse((attempt / "work/report.json").exists())
            self.assertFalse((attempt / "resource-monitor.jsonl").exists())
        self.assertFalse(fixture.f9_root.exists())

        with self.subTest(name="preexec-third-file-padding-rejected"):
            fixture = self._authorization_fixture("preexec-padding")
            self._publish_completed_p5(fixture)
            def pad(cell, entry, attempt):
                self._write(attempt / "resource-summary.json", {"padding": True})
                cell["files_sha256"]["resource-summary.json"] = hashlib.sha256(
                    (attempt / "resource-summary.json").read_bytes()
                ).hexdigest()
            self._mutate_p5_cell(fixture, fixture.p5_keys[0], pad)
            self._assert_authorization_refused(fixture, "pre-execution NOT_RUN cells require exactly")
        with self.subTest(name="preexec-returncode-execution-mismatch"):
            fixture = self._authorization_fixture("preexec-returncode")
            self._publish_completed_p5(fixture)
            def wrong_execution(cell, entry, attempt):
                cell["returncode"] = 0
                cell["execution_status"] = "PASS"
            self._mutate_p5_cell(fixture, fixture.p5_keys[0], wrong_execution)
            self._assert_authorization_refused(fixture, "invalid pre-execution NOT_RUN semantic variant")
        with self.subTest(name="preexec-undeclared-monitor-rejected"):
            fixture = self._authorization_fixture("preexec-monitor")
            self._publish_completed_p5(fixture)
            key = fixture.p5_keys[0]
            entry = next(item for item in fixture.p5_marker["cells"] if item["key"] == list(key))
            (Path(entry["cell"]["path"]).parent / "resource-monitor.jsonl").write_text("{}\n")
            self._assert_authorization_refused(fixture, "pre-execution evidence padding/leftover")
        with self.subTest(name="preexec-reason-binding-required"):
            fixture = self._authorization_fixture("preexec-reason")
            self._publish_completed_p5(fixture)
            def drop_reason(cell, entry, attempt):
                cell["failure_reasons"] = ["MISSING_REPORT"]
            self._mutate_p5_cell(fixture, fixture.p5_keys[0], drop_reason)
            self._assert_authorization_refused(fixture, "invalid pre-execution NOT_RUN semantic variant")
        with self.subTest(name="exactly-two-preexec-enforced"):
            fixture = self._authorization_fixture("preexec-three")
            self._publish_completed_p5(fixture)
            def third_preexec(cell, entry, attempt):
                for relative in (
                    "resource-monitor.jsonl", "resource-summary.json", "work/report.json"
                ):
                    path = attempt / Path(relative)
                    if path.exists():
                        path.unlink()
                cell.update({
                    "status": "FAILED", "outcome": "ERROR", "returncode": None,
                    "execution_status": "NOT_RUN", "report_status": "MISSING",
                    "failure_reasons": ["EXECUTION_ERROR", "MISSING_REPORT"],
                    "error": "RuntimeError: third synthetic preparation failure",
                })
                with (attempt / "driver.log").open("a", encoding="utf-8") as stream:
                    stream.write(f"CELL_EXECUTION_ERROR {cell['error']}\n")
                cell["files_sha256"] = {
                    name: hashlib.sha256((attempt / name).read_bytes()).hexdigest()
                    for name in ("command.json", "driver.log")
                }
                entry["report"] = None
                entry["resource_sampling"] = "not_run_preexecution_na"
                # Keep marker/aggregate counts and lists truthful so the shared
                # validator succeeds and P4's exactly-two rule is what rejects.
                key_list = list(fixture.p5_keys[3])
                aggregate = fixture.p5_aggregate
                aggregate["passed_cells"] -= 1
                aggregate["failed_cells"] = sorted(
                    [*aggregate["failed_cells"], key_list]
                )
                aggregate["error_cells"] = sorted(
                    [*aggregate["error_cells"], key_list]
                )
                aggregate["missing_report_cells"] = sorted(
                    [*aggregate["missing_report_cells"], key_list]
                )
                self._write(fixture.p5_aggregate_path, aggregate)
                fixture.p5_marker["aggregate"]["sha256"] = hashlib.sha256(
                    fixture.p5_aggregate_path.read_bytes()
                ).hexdigest()
                fixture.p5_marker["counts"]["pass_cells"] -= 1
                fixture.p5_marker["counts"]["failed_cells"] += 1
                fixture.p5_marker["counts"]["error_cells"] += 1
                fixture.p5_marker["failed_cells"] = sorted(
                    [*fixture.p5_marker["failed_cells"], key_list]
                )
                fixture.p5_marker["error_cells"] = sorted(
                    [*fixture.p5_marker["error_cells"], key_list]
                )
            self._mutate_p5_cell(fixture, fixture.p5_keys[3], third_preexec)
            self._assert_authorization_refused(fixture, "exactly two pre-exec")

    def test_executed_missing_invalid_report_variants_and_tamper_rejection(self):
        for variant, expected_kind, expected_errors in (
            ("missing", "executed_error_four_file", 2),
            ("invalid", "executed_error_four_file", 3),
            ("invalid-raw", "executed_invalid_raw_report", 3),
        ):
            with self.subTest(name=f"valid-{variant}"):
                fixture = self._authorization_fixture(f"executed-{variant}-valid")
                self._publish_completed_p5(fixture, executed_report_variant=variant)
                proof = self._load_authorization(fixture)
                completion = proof["p5_completion"]
                self.assertEqual(completion["actual_counts"]["error_cells"], expected_errors)
                self.assertEqual(completion["evidence_variant_counts"][expected_kind], 1)
                key = fixture.p5_keys[2]
                entry = next(item for item in fixture.p5_marker["cells"] if item["key"] == list(key))
                expected_files = 5 if variant == "invalid-raw" else 4
                self.assertEqual(len(entry["files_sha256"]), expected_files)
                cell = json.loads(Path(entry["cell"]["path"]).read_text(encoding="utf-8"))
                self.assertIsNotNone(cell["returncode"])
                self.assertNotEqual(cell["execution_status"], "NOT_RUN")
                self.assertFalse(fixture.f9_root.exists())

        with self.subTest(name="executed-four-file-without-report-reason-rejected"):
            fixture = self._authorization_fixture("executed-four-no-reason")
            self._publish_completed_p5(fixture)
            def remove_report_without_reason(cell, entry, attempt):
                (attempt / "work/report.json").unlink()
                del cell["files_sha256"]["work/report.json"]
                entry["report"] = None
            self._mutate_p5_cell(fixture, fixture.p5_keys[2], remove_report_without_reason)
            self._assert_authorization_refused(fixture, "four-file executed cell requires")
        with self.subTest(name="missing-report-must-actually-be-absent"):
            fixture = self._authorization_fixture("executed-missing-present")
            self._publish_completed_p5(fixture, executed_report_variant="missing")
            key = fixture.p5_keys[2]
            entry = next(item for item in fixture.p5_marker["cells"] if item["key"] == list(key))
            report = Path(entry["cell"]["path"]).parent / "work/report.json"
            self._write(report, {"status": "FAILED"})
            self._assert_authorization_refused(fixture, "MISSING_REPORT requires report_status=MISSING")
        with self.subTest(name="raw-invalid-report-requires-five-file-binding"):
            fixture = self._authorization_fixture("executed-invalid-regular-four")
            self._publish_completed_p5(fixture, executed_report_variant="invalid")
            key = fixture.p5_keys[2]
            entry = next(item for item in fixture.p5_marker["cells"] if item["key"] == list(key))
            report = Path(entry["cell"]["path"]).parent / "work/report.json"
            report.write_bytes(b'{"status":')
            self._assert_authorization_refused(fixture, "regular INVALID_REPORT file must be hash-bound")
        with self.subTest(name="raw-invalid-report-marker-hash-required"):
            fixture = self._authorization_fixture("executed-invalid-raw-hash")
            self._publish_completed_p5(fixture, executed_report_variant="invalid-raw")
            key = fixture.p5_keys[2]
            def rebind_cell_only(cell, entry, attempt):
                report = attempt / "work/report.json"
                report.write_bytes(b"tampered raw report")
                cell["files_sha256"]["work/report.json"] = hashlib.sha256(
                    report.read_bytes()
                ).hexdigest()
            self._mutate_p5_cell(fixture, key, rebind_cell_only)
            self._assert_authorization_refused(fixture, "file binding hash mismatch")
        with self.subTest(name="executed-monitor-must-be-nonempty"):
            fixture = self._authorization_fixture("executed-empty-monitor")
            self._publish_completed_p5(fixture)
            def empty_monitor(cell, entry, attempt):
                monitor = attempt / "resource-monitor.jsonl"
                monitor.write_bytes(b"")
                cell["files_sha256"]["resource-monitor.jsonl"] = hashlib.sha256(b"").hexdigest()
            self._mutate_p5_cell(fixture, fixture.p5_keys[3], empty_monitor)
            self._assert_authorization_refused(fixture, "nonempty regular file")

    def test_missing_tampered_or_wrongly_authorized_p5_marker_refuses_f9(self):
        with self.subTest(name="missing-terminal-marker"):
            fixture = self._authorization_fixture("p5-missing-marker")
            self._publish_completed_p5(fixture)
            fixture.p5_marker_path.unlink()
            self._assert_authorization_refused(fixture, "P5_MARKER_MISSING")
        with self.subTest(name="nonterminal-marker"):
            fixture = self._authorization_fixture("p5-nonterminal")
            self._publish_completed_p5(fixture)
            fixture.p5_marker["terminal"] = False
            self._write(fixture.p5_marker_path, fixture.p5_marker)
            self._assert_authorization_refused(fixture, "P5_MARKER_INVALID")
        with self.subTest(name="wrong-authorization-binding"):
            fixture = self._authorization_fixture("p5-wrong-auth")
            self._publish_completed_p5(fixture)
            fixture.p5_marker["launch_authorization"]["sha256"] = "0" * 64
            self._write(fixture.p5_marker_path, fixture.p5_marker)
            self._assert_authorization_refused(fixture, "file binding hash mismatch")
        with self.subTest(name="missing-one-of-144-cells"):
            fixture = self._authorization_fixture("p5-missing-cell")
            self._publish_completed_p5(fixture)
            alias, backend, feature = fixture.p5_keys[0]
            (
                fixture.p5_root / "cells" / alias / backend / feature
                / "attempts" / "0001" / "cell.json"
            ).unlink()
            self._assert_authorization_refused(fixture, "on-disk cell inventory/attempt0001 exclusivity")
        with self.subTest(name="retry-attempt-forbidden"):
            fixture = self._authorization_fixture("p5-retry")
            self._publish_completed_p5(fixture)
            alias, backend, feature = fixture.p5_keys[0]
            (
                fixture.p5_root / "cells" / alias / backend / feature
                / "attempts" / "0002"
            ).mkdir()
            self._assert_authorization_refused(fixture, "attempt directory mismatch")
        with self.subTest(name="marker-count-tamper"):
            fixture = self._authorization_fixture("p5-count-tamper")
            self._publish_completed_p5(fixture)
            fixture.p5_marker["counts"]["pass_cells"] = 144
            self._write(fixture.p5_marker_path, fixture.p5_marker)
            self._assert_authorization_refused(fixture, "marker counts mismatch")
        with self.subTest(name="declared-cell-file-hash-tamper"):
            fixture = self._authorization_fixture("p5-file-tamper")
            self._publish_completed_p5(fixture)
            alias, backend, feature = fixture.p5_keys[0]
            driver_log = (
                fixture.p5_root / "cells" / alias / backend / feature
                / "attempts" / "0001" / "driver.log"
            )
            driver_log.write_bytes(b"tampered")
            self._assert_authorization_refused(fixture, "file binding hash mismatch")
        with self.subTest(name="aggregate-tamper-breaks-marker-binding"):
            fixture = self._authorization_fixture("p5-aggregate-tamper")
            self._publish_completed_p5(fixture)
            fixture.p5_aggregate["passed_cells"] = 144
            self._write(fixture.p5_aggregate_path, fixture.p5_aggregate)
            self._assert_authorization_refused(fixture, "file binding hash mismatch")

    def test_machine_generated_marker_refusals_are_schema_valid_and_hash_bound(self):
        for name, code in (
            ("missing", "P5_MARKER_MISSING"),
            ("invalid", "P5_MARKER_INVALID"),
        ):
            with self.subTest(name=name):
                fixture = self._authorization_fixture(f"refusal-{name}")
                self._publish_completed_p5(fixture)
                if code == "P5_MARKER_MISSING":
                    fixture.p5_marker_path.unlink()
                else:
                    fixture.p5_marker_path.write_bytes(b'{"terminal":')
                exit_code, result, refusal_path = self._main_with_refusal(fixture)
                self.assertEqual(exit_code, 2)
                self.assertIn(code, result["error"])
                document = self._assert_refusal_record(
                    fixture, result, refusal_path, code
                )
                self.assertEqual(document["error"]["code"], code)
                if code == "P5_MARKER_MISSING":
                    # Atomic new-file publication never overwrites either file.
                    original = refusal_path.read_bytes()
                    log_path = fixture.orchestration_root / fixture.freeze["p4_gate_refusal"]["log_filename"]
                    original_log = log_path.read_bytes()
                    second_code, second, _ = self._main_with_refusal(fixture)
                    self.assertEqual(second_code, 2)
                    self.assertIn("p4_gate_refusal_error", second)
                    self.assertNotIn("p4_gate_refusal", second)
                    self.assertEqual(refusal_path.read_bytes(), original)
                    self.assertEqual(log_path.read_bytes(), original_log)

    def test_refusal_record_cannot_launder_other_gate_failures(self):
        with self.subTest(name="authorization-failure"):
            fixture = self._authorization_fixture("refusal-auth-failure")
            self._publish_completed_p5(fixture)
            fixture.p5_marker_path.unlink()
            fixture.authorization["launch_authorized"] = False
            self._write(fixture.authorization_path, fixture.authorization)
            self._allow_current_authorization(fixture)
            exit_code, result, refusal_path = self._main_with_refusal(fixture)
            self.assertEqual(exit_code, 2)
            self.assertNotIn("p4_gate_refusal", result)
            self.assertFalse(refusal_path.exists())
            self.assertFalse(refusal_path.with_suffix(".log").exists())
            self.assertFalse(fixture.f9_root.exists())
        with self.subTest(name="aggregate-missing-cannot-be-represented"):
            fixture = self._authorization_fixture("refusal-no-aggregate")
            self._publish_completed_p5(fixture)
            fixture.p5_marker_path.unlink()
            fixture.p5_aggregate_path.unlink()
            exit_code, result, refusal_path = self._main_with_refusal(fixture)
            self.assertEqual(exit_code, 2)
            self.assertNotIn("p4_gate_refusal", result)
            self.assertFalse(refusal_path.exists())
            self.assertFalse(refusal_path.with_suffix(".log").exists())
        with self.subTest(name="nonregular-marker-has-no-hashable-invalid-record"):
            fixture = self._authorization_fixture("refusal-marker-directory")
            self._publish_completed_p5(fixture)
            fixture.p5_marker_path.unlink()
            fixture.p5_marker_path.mkdir()
            exit_code, result, refusal_path = self._main_with_refusal(fixture)
            self.assertEqual(exit_code, 2)
            self.assertNotIn("p4_gate_refusal", result)
            self.assertFalse(refusal_path.exists())
            self.assertFalse(refusal_path.with_suffix(".log").exists())
        with self.subTest(name="outside-owner-orchestration-root"):
            fixture = self._authorization_fixture("refusal-outside-root")
            self._publish_completed_p5(fixture)
            fixture.p5_marker_path.unlink()
            outside = fixture.base / "not-owner-root" / "p4-gate-refusal.json"
            exit_code, result, refusal_path = self._main_with_refusal(fixture, outside)
            self.assertEqual(exit_code, 2)
            self.assertIn("p4_gate_refusal_error", result)
            self.assertNotIn("p4_gate_refusal", result)
            self.assertFalse(outside.exists())
            self.assertFalse(outside.with_suffix(".log").exists())
            self.assertFalse(fixture.f9_root.exists())
        self.assertEqual(self.calls, [])

    def test_missing_published_reference_refuses_before_any_job_or_output(self):
        fixture = self._authorization_fixture("missing-reference")
        fixture.reference_path.unlink()
        argv = [
            "--freeze-reference", str(fixture.reference_path),
            "--output-root", str(fixture.f9_root),
        ]
        stdout = io.StringIO()
        with patch.dict(os.environ, {
            harness.LAUNCH_AUTHORIZATION_ENV: str(fixture.authorization_path),
            harness.LAUNCH_AUTHORIZATION_SHA_ENV: fixture.authorization_sha,
        }), contextlib.redirect_stdout(stdout):
            code = harness.main(argv)
        self.assertEqual(code, 2)
        self.assertIn("REFUSED", stdout.getvalue())
        self.assertIn("reference", stdout.getvalue())
        self.assertFalse(fixture.f9_root.exists())
        self.assertFalse(fixture.p5_root.exists())
        self.assertEqual(self.calls, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
