#!/usr/bin/env python3
"""Execute and report the complete frozen-source twelve-cell P4/F9 inventory.

Every real cell is invoked exactly once, even after an earlier FAILED, ERROR, or
INCOMPLETE result. Existing model drivers retain all native/mixed prompt,
output-ID, transport, media, cache, and fail-closed assertions. This module is
only an orchestrator and an evidence collector; it never starts a server itself.

A published source-freeze reference and a separate independent launch
authorization are validated before the fresh output root is created. The
candidate's own pre-audit flag must remain false; only the auditor's attestation
can authorize launch. The resulting http-summary-v4-shaped report always contains exactly
twelve multimodal records. PASS/FAILED records are additionally checked with the
canonical aggregator's execution-cell validator. Missing evidence is never PASS:
missing final cell reports are INCOMPLETE and corrupt/inconsistent evidence is
ERROR. Text-only profiles are declared for aggregator-owned intrinsic N/A
handling, not executed or inserted into the F9 cell list.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import posixpath
import stat
import subprocess
import sys
import tempfile
import time
import traceback
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import aggregate_nine_model_acceptance as acceptance

BACKENDS = ("xgrammar", "guidance")
LOCK_PATH = "/tmp/scheme3-p4-http.lock"
REPORT_NAME = "http-summary-v4.json"
LAUNCH_AUTHORIZATION_ENV = "P4_FINAL_LAUNCH_AUTHORIZATION"
LAUNCH_AUTHORIZATION_SHA_ENV = "P4_FINAL_LAUNCH_AUTHORIZATION_SHA256"
LAUNCH_AUTHORIZATION_SCHEMA = "scheme3-nine-model-launch-authorization-v1"
GATE_REFUSAL_ENV = "P4_FINAL_F9_GATE_REFUSAL"
RUNNER_SOURCE = "scripts/run_p4_final_f9.py"
RUNNER_TEST = "tests/test_p4_final_f9.py"
TEXT_ONLY_ALIASES = ("glm52", "glm53", "deepseek-v4-flash")
REQUIRED_ORCHESTRATION_SOURCES = frozenset(
    acceptance.F9_REQUIRED_FREEZE_SOURCES
    | {
        RUNNER_SOURCE,
        RUNNER_TEST,
        "scripts/p4_native_output.py",
        "scripts/run_p4_qwen_http.py",
        "tests/test_p4_qwen_http.py",
        "scripts/run_p4_minimax_f9.py",
        "tests/test_p4_minimax_f9.py",
        "scripts/run_p4_kimi_f9.py",
        "tests/test_p4_kimi_f9.py",
        "scripts/run_p4_deepseek_f9.py",
        "tests/test_p4_deepseek_f9.py",
    }
)


@dataclass(frozen=True)
class Attempts:
    qwen: int = 1
    minimax: int = 25
    deepseek: int = 24
    kimi: int = 1

    def validate(self) -> None:
        for name, value in vars(self).items():
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} attempt must be a positive integer")


@dataclass(frozen=True)
class RunConfig:
    freeze_reference: Path
    output_root: Path
    report_path: Path
    python: Path
    launch_authorization: Path | None = None
    launch_authorization_sha256: str | None = None
    gate_refusal: Path | None = None
    attempts: Attempts = Attempts()
    root: Path = ROOT
    kimi_evidence: Path = ROOT / "verification/reports/nine-model-p4/kimi-http-v1.json"
    kimi_evidence_sha256: str | None = None


@dataclass(frozen=True)
class CellSpec:
    index: int
    alias: str
    family: str
    driver_profile: str
    backend: str
    attempt: int
    modalities: tuple[str, ...]

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.alias, self.backend, "F9")

    @property
    def job_id(self) -> str:
        return f"{self.index:02d}-{self.alias}-{self.backend}-F9"


@dataclass(frozen=True)
class Job:
    spec: CellSpec
    argv: tuple[str, ...]
    cwd: Path
    report_path: Path
    job_sha256: str


@dataclass
class ValidationContext:
    """Canonical validator bindings plus an explicit post-inventory recheck."""

    reference: dict[str, str]
    freeze: dict
    manifest: Any
    excluded: Any
    revalidate_callback: Callable[[], dict]
    provenance: dict

    def validate_cell(
        self,
        cell: dict,
        report_record: dict,
        model_evidence: dict,
        key: tuple[str, str, str],
    ) -> None:
        # Keep model-total status equality strict. In particular, FAILED cell +
        # PASS model-total evidence becomes ERROR, never an observed FAILED.
        acceptance._validate_execution_cell_report(
            self.manifest, cell, report_record, model_evidence, self.freeze, key
        )

    def revalidate(self) -> dict:
        current = self.revalidate_callback()
        acceptance._require(current == self.freeze, "post-inventory source freeze changed")
        return current


@dataclass(frozen=True)
class PublishedReport:
    document: dict
    path: Path
    sha256: str
    sha256_path: Path


@dataclass(frozen=True)
class PublishedGateRefusal:
    document: dict
    path: Path
    sha256: str
    log_path: Path
    log_sha256: str


ProcessExecutor = Callable[[Job, dict[str, str], Any, Any], int]
Progress = Callable[[dict], None]


def _compact_json(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _error_record(error: BaseException) -> dict:
    return {
        "type": f"{type(error).__module__}.{type(error).__name__}",
        "message": str(error),
        "traceback": traceback.format_exc(),
    }


def _load_json_bytes(raw: bytes, path: Path) -> dict:
    try:
        value = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=acceptance._unique_object,
            parse_constant=acceptance._invalid_constant,
        )
    except (UnicodeError, json.JSONDecodeError, ValueError) as error:
        raise acceptance.AcceptanceError(f"invalid JSON object {path}: {error}") from error
    acceptance._require(isinstance(value, dict), f"expected JSON object: {path}")
    return value


def build_inventory(attempts: Attempts = Attempts()) -> tuple[CellSpec, ...]:
    """The exact frozen modality/backend scope; no text-only executed cells."""
    attempts.validate()
    families = (
        ("qwen36", "qwen", "qwen36-27b", attempts.qwen, ("image", "video")),
        ("qwen38", "qwen", "qwen38-27b-current", attempts.qwen, ("image", "video")),
        ("deepseek41", "deepseek", "deepseek41", attempts.deepseek, ("image",)),
        ("kimi26", "kimi", "kimi26", attempts.kimi, ("image", "predecoded_video_chunks")),
        ("kimi3", "kimi", "kimi3", attempts.kimi, ("image",)),
        ("minimax3", "minimax", "minimax3", attempts.minimax, ("image", "video")),
    )
    return tuple(
        CellSpec(index, alias, family, driver_profile, backend, attempt, modalities)
        for index, (alias, family, driver_profile, attempt, modalities) in enumerate(
            families, start=1
        )
        for backend in BACKENDS
    )


def cell_report_path(config: RunConfig, spec: CellSpec) -> Path:
    root = config.output_root
    if spec.family == "qwen":
        return root / spec.alias / "runs" / f"{spec.backend}-attempt{spec.attempt}" / "report.json"
    if spec.family == "minimax":
        return root / f"attempt{spec.attempt}" / spec.backend / "report.json"
    if spec.family == "deepseek":
        return root / spec.backend / f"attempt-{spec.attempt}" / "report.json"
    if spec.family == "kimi":
        return root / spec.alias / "runs" / f"{spec.backend}-attempt{spec.attempt}" / "f9-execution-cell.json"
    raise ValueError(f"unknown F9 driver family: {spec.family}")


def _python_command(config: RunConfig, script: str) -> list[str]:
    return [str(config.python), str(config.root / "scripts" / script)]


def _locked(command: list[str]) -> list[str]:
    # util-linux flock accepts an argv command directly; no shell/retry wrapper.
    return ["flock", "-x", LOCK_PATH, *command]


def cell_argv(config: RunConfig, spec: CellSpec, reference: dict[str, str]) -> tuple[str, ...]:
    output = str(config.output_root)
    attempt = str(spec.attempt)
    if spec.family == "qwen":
        command = _python_command(config, "run_p4_qwen_http.py") + [
            "run", "--profile", spec.driver_profile, "--backend", spec.backend,
            "--attempt", attempt, "--large-output-root", output,
            "--source-freeze", reference["path"],
            "--source-freeze-id", reference["id"],
            "--source-freeze-sha256", reference["sha256"],
        ]
        return tuple(_locked(command))
    if spec.family == "minimax":
        command = _python_command(config, "run_p4_minimax_f9.py") + [
            "--backend", spec.backend, "--attempt", attempt, "--output-root", output,
            "--source-freeze", reference["path"],
            "--source-freeze-id", reference["id"],
            "--source-freeze-sha256", reference["sha256"],
        ]
        return tuple(_locked(command))
    if spec.family == "deepseek":
        # DeepSeek takes the same shared lock internally around execute_cell.
        return tuple(_python_command(config, "run_p4_deepseek_f9.py") + [
            "--backend", spec.backend, "--attempt", attempt,
            "--freeze-path", reference["path"], "--freeze-id", reference["id"],
            "--freeze-sha256", reference["sha256"], "--output-root", output,
            "--lock-path", LOCK_PATH,
        ])
    if spec.family == "kimi":
        command = _python_command(config, "run_p4_kimi_f9.py") + [
            "run", "--profile", spec.driver_profile, "--backend", spec.backend,
            "--attempt", attempt, "--output-root", output,
            "--freeze", reference["path"], "--freeze-id", reference["id"],
            "--freeze-sha256", reference["sha256"],
            "--evidence", str(config.kimi_evidence),
        ]
        if config.kimi_evidence_sha256 is not None:
            command += ["--evidence-sha256", config.kimi_evidence_sha256]
        return tuple(_locked(command))
    raise ValueError(f"unknown F9 driver family: {spec.family}")


def make_job(config: RunConfig, spec: CellSpec, reference: dict[str, str]) -> Job:
    argv = cell_argv(config, spec, reference)
    report_path = cell_report_path(config, spec)
    identity = {
        "schema": "scheme3-nine-model-p4-f9-single-shot-job-v1",
        "job_id": spec.job_id,
        "profile": spec.alias,
        "driver_profile": spec.driver_profile,
        "backend": spec.backend,
        "feature": "F9",
        "attempt": spec.attempt,
        "modalities": list(spec.modalities),
        "argv": list(argv),
        "cwd": str(config.root),
        "cell_report": str(report_path),
        "invocation": 1,
        "retry_to_pass": False,
    }
    return Job(spec, argv, config.root, report_path, hashlib.sha256(_compact_json(identity)).hexdigest())


def subprocess_executor(job: Job, environment: dict[str, str], stdout, stderr) -> int:
    completed = subprocess.run(
        list(job.argv), cwd=job.cwd, env=environment,
        stdout=stdout, stderr=stderr, check=False,
    )
    return completed.returncode


def execute_job(
    job: Job,
    config: RunConfig,
    process_executor: ProcessExecutor,
) -> dict:
    log_dir = config.output_root / "_jobs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = log_dir / f"{job.spec.job_id}.stdout.log"
    stderr_path = log_dir / f"{job.spec.job_id}.stderr.log"
    environment = os.environ.copy()
    environment.update({
        "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "VLLM_TARGET_DEVICE": "cpu", "VLLM_NO_USAGE_STATS": "1", "PYTHONFAULTHANDLER": "1",
        "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPYCACHEPREFIX": "/tmp/scheme3-tmp/pycache",
        "TMPDIR": "/tmp/scheme3-tmp", "OMP_NUM_THREADS": "1",
    })
    started = _utc_now()
    monotonic = time.monotonic()
    exit_code = None
    launch_error = None
    try:
        with stdout_path.open("xb") as stdout, stderr_path.open("xb") as stderr:
            exit_code = process_executor(job, environment, stdout, stderr)
            if type(exit_code) is not int:
                raise TypeError("process executor did not return an integer exit code")
    except Exception as error:
        launch_error = _error_record(error)
    finished = _utc_now()
    return {
        "schema": "scheme3-nine-model-p4-f9-single-shot-job-v1",
        "job_id": job.spec.job_id,
        "job_sha256": job.job_sha256,
        "profile": job.spec.alias,
        "driver_profile": job.spec.driver_profile,
        "backend": job.spec.backend,
        "feature": "F9",
        "attempt": job.spec.attempt,
        "modalities": list(job.spec.modalities),
        "invocation": 1,
        "retry_to_pass": False,
        "argv": list(job.argv),
        "cwd": str(job.cwd),
        "started_at": started,
        "finished_at": finished,
        "duration_seconds": max(0.0, time.monotonic() - monotonic),
        "exit_code": exit_code,
        "process_error": launch_error,
        "stdout": {"path": str(stdout_path), "sha256": acceptance.sha256_file(stdout_path)},
        "stderr": {"path": str(stderr_path), "sha256": acceptance.sha256_file(stderr_path)},
        "expected_cell_report": str(job.report_path),
        "cell_report_sha256": None,
    }


def _empty_cell(job: Job) -> dict:
    spec = job.spec
    return {
        "profile": spec.alias,
        "backend": spec.backend,
        "feature": "F9",
        "status": "INCOMPLETE",
        "attempt": spec.attempt,
        "evidence": None,
        "evidence_sha256": None,
        "scope": None,
        "cell_report": str(job.report_path),
        "cell_report_sha256": None,
        "reported_status": None,
        "job_id": spec.job_id,
        "job_sha256": job.job_sha256,
        "modalities": list(spec.modalities),
        "native_and_mixed_driver_contract_preserved": True,
        "strict_validation_status": "NOT_VALIDATED",
        "validation_error": None,
        "final_acceptance_eligible": False,
    }


def _evidence_counts(document: dict, alias: str) -> dict | None:
    """Copy/compute descriptive request counts without changing cell status."""
    if isinstance(document.get("evidence_counts"), dict):
        return dict(document["evidence_counts"])
    native = document.get("native")
    mixed = document.get("mixed")
    comparisons = document.get("comparisons")
    if alias == "minimax3":
        results = document.get("execution", {}).get("results", {})
        if not isinstance(results, dict):
            return None
        native, mixed = results.get("native"), results.get("mixed")
        comparisons = results.get("comparisons")
        if not isinstance(native, dict) or not isinstance(mixed, dict):
            return None
        native_cases = {key: native.get(key) for key in ("plain", "repeat", "stream") if isinstance(native.get(key), dict)}
        mixed_cases = {key: mixed.get(key) for key in ("plain", "repeat", "stream") if isinstance(mixed.get(key), dict)}
        native_cache = {"repeat": native.get("repeat")} if "repeat" in native else {}
        mixed_cache = {"repeat": mixed.get("repeat")} if "repeat" in mixed else {}
        native_bad = native.get("bad_media", {})
        mixed_bad = mixed.get("bad_media", {})
    elif alias == "deepseek41":
        if not isinstance(native, dict) or not isinstance(mixed, dict):
            return None
        flows = ("plain", "stream", "guided_plain", "guided_stream", "repeat_request")
        native_cases = {key: native.get(key) for key in flows if isinstance(native.get(key), dict)}
        mixed_cases = {key: mixed.get(key) for key in flows if isinstance(mixed.get(key), dict)}
        cache = document.get("cache_binding", {})
        bad = document.get("http400_binding", {})
        native_cache = cache.get("native", {}) if isinstance(cache, dict) else {}
        mixed_cache = cache.get("mixed", {}) if isinstance(cache, dict) else {}
        native_bad = bad.get("native", {}) if isinstance(bad, dict) else {}
        mixed_bad = bad.get("mixed", {}) if isinstance(bad, dict) else {}
        comparisons = document.get("plain_stream_guided_repeat", {})
        native_cache = {"repeat": native_cache} if native_cache else {}
        mixed_cache = {"repeat": mixed_cache} if mixed_cache else {}
        native_bad = {"image": native_bad} if native_bad else {}
        mixed_bad = {"image": mixed_bad} if mixed_bad else {}
    else:
        if not isinstance(native, dict) or not isinstance(mixed, dict):
            return None
        native_cases = native.get("cases", {})
        mixed_cases = mixed.get("cases", {})
        native_cache = native.get("cache", {})
        mixed_cache = mixed.get("cache", {})
        native_bad = native.get("bad_media", {})
        mixed_bad = mixed.get("bad_media", {})
    if not all(isinstance(value, dict) for value in (
        native_cases, mixed_cases, native_cache, mixed_cache, native_bad, mixed_bad, comparisons
    )):
        return None
    counts = {
        "native_matrix_cases": len(native_cases),
        "mixed_matrix_cases": len(mixed_cases),
        "native_mixed_comparison_pairs": len(comparisons),
        "native_cache_repeats": len(native_cache),
        "mixed_cache_repeats": len(mixed_cache),
        "native_fail_closed_rejections": len(native_bad),
        "mixed_fail_closed_rejections": len(mixed_bad),
    }
    counts["matrix_requests_native_and_mixed"] = counts["native_matrix_cases"] + counts["mixed_matrix_cases"]
    counts["cache_repeat_requests"] = counts["native_cache_repeats"] + counts["mixed_cache_repeats"]
    counts["fail_closed_rejections"] = counts["native_fail_closed_rejections"] + counts["mixed_fail_closed_rejections"]
    counts["http_requests_including_cache_and_rejections"] = (
        counts["matrix_requests_native_and_mixed"] + counts["cache_repeat_requests"] + counts["fail_closed_rejections"]
    )
    return counts


def collect_cell(job: Job, job_record: dict, context: ValidationContext) -> dict:
    """Classify one outcome without rewriting its underlying report/status."""
    cell = _empty_cell(job)
    path = job.report_path
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        if job_record["process_error"] is not None:
            cell["status"] = "ERROR"
            cell["strict_validation_status"] = "ERROR"
            cell["validation_error"] = (
                "process/launcher error and final execution-cell report is missing: "
                + job_record["process_error"]["message"]
            )
        else:
            cell["validation_error"] = "final execution-cell report is missing"
        return cell
    except OSError as error:
        cell["status"] = "ERROR"
        cell["validation_error"] = f"execution-cell report is unreadable: {error}"
        return cell

    cell["cell_report_sha256"] = hashlib.sha256(raw).hexdigest()
    try:
        document = _load_json_bytes(raw, path)
        reported_status = document.get("status")
        cell["reported_status"] = reported_status if isinstance(reported_status, str) else None
        for field in ("evidence", "evidence_sha256", "scope"):
            cell[field] = document.get(field)
        if reported_status == "RUNNING":
            cell["validation_error"] = "execution-cell report remains RUNNING"
            return cell
        if reported_status not in {"PASS", "FAILED"}:
            raise acceptance.AcceptanceError(
                f"execution-cell terminal status is not PASS/FAILED: {reported_status!r}"
            )
        cell["status"] = reported_status
        if job_record["process_error"] is not None:
            raise acceptance.AcceptanceError("process/launcher error accompanies the cell report")
        if reported_status == "PASS" and job_record["exit_code"] != 0:
            raise acceptance.AcceptanceError(
                f"PASS cell has non-PASS process exit {job_record['exit_code']!r}"
            )
        if reported_status == "FAILED" and job_record["exit_code"] in {0, None}:
            raise acceptance.AcceptanceError(
                f"FAILED cell requires a failing process exit, got {job_record['exit_code']!r}"
            )
        label = f"F9 {job.spec.alias}/{job.spec.backend}"
        report_record = acceptance._evidence(
            path, cell["cell_report_sha256"], context.excluded, f"{label}.cell_report"
        )
        evidence_path = acceptance._input_path(cell["evidence"], f"{label}.evidence")
        model_evidence = acceptance._evidence(
            evidence_path, cell["evidence_sha256"], context.excluded, f"{label}.model_total"
        )
        context.validate_cell(cell, report_record, model_evidence, job.spec.key)
        cell["strict_validation_status"] = "VALID"
        cell["model_total_status_consistency"] = "VALID"
        counts = _evidence_counts(document, job.spec.alias)
        if counts is not None:
            cell["evidence_counts"] = counts
        # FAILED is an observed result only with canonically valid FAILED
        # model-total evidence. It never contributes to final PASS.
        cell["final_acceptance_eligible"] = reported_status == "PASS"
        return cell
    except Exception as error:
        # Keep reported_status unchanged while exposing evidence inconsistency.
        cell["status"] = "ERROR"
        cell["strict_validation_status"] = "ERROR"
        cell["validation_error"] = f"{type(error).__name__}: {error}"
        cell["final_acceptance_eligible"] = False
        return cell


def _atomic_write_new(path: Path, payload: bytes) -> None:
    if os.path.lexists(path):
        raise FileExistsError(f"refusing to overwrite F9 report artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if os.path.lexists(path):
            raise FileExistsError(f"refusing to overwrite F9 report artifact: {path}")
        os.link(temporary, path)
        try:
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        except OSError:
            # The same-directory hard-link publication remains atomic/no-overwrite.
            pass
    finally:
        temporary.unlink(missing_ok=True)


def _status_counts(cells: list[dict]) -> dict:
    return {
        "required": len(cells),
        "recorded": len(cells),
        "attempted": len(cells),
        "pass": sum(cell["status"] == "PASS" for cell in cells),
        "failed": sum(cell["status"] == "FAILED" for cell in cells),
        "error": sum(cell["status"] == "ERROR" for cell in cells),
        "incomplete": sum(cell["status"] == "INCOMPLETE" for cell in cells),
    }


def run_inventory(
    config: RunConfig,
    context: ValidationContext,
    *,
    process_executor: ProcessExecutor = subprocess_executor,
    progress: Progress | None = None,
) -> PublishedReport:
    """Run all cells once and always publish the complete actual-outcome report."""
    config.attempts.validate()
    if os.path.lexists(config.output_root):
        raise FileExistsError(f"F9 output root must be fresh: {config.output_root}")
    report_path = config.report_path.resolve(strict=False)
    output_root = config.output_root.resolve(strict=False)
    acceptance._require(
        report_path != output_root and report_path.is_relative_to(output_root),
        "complete report must be a new file inside the fresh output root",
    )
    inventory = build_inventory(config.attempts)
    acceptance._require(len(inventory) == 12, "F9 inventory must contain exactly twelve cells")
    acceptance._require(
        len({spec.key for spec in inventory}) == 12
        and not {spec.alias for spec in inventory}.intersection(TEXT_ONLY_ALIASES),
        "F9 inventory keys/modality scope mismatch",
    )
    config.output_root.mkdir(parents=True, exist_ok=False)
    cells = []
    jobs = []
    for spec in inventory:
        job = make_job(config, spec, context.reference)
        job_record = execute_job(job, config, process_executor)
        cell = collect_cell(job, job_record, context)
        job_record["cell_report_sha256"] = cell["cell_report_sha256"]
        cells.append(cell)
        jobs.append(job_record)
        if progress is not None:
            progress({
                "job_id": spec.job_id, "profile": spec.alias, "backend": spec.backend,
                "feature": "F9", "status": cell["status"],
                "reported_status": cell["reported_status"],
                "exit_code": job_record["exit_code"], "cell_report": cell["cell_report"],
                "cell_report_sha256": cell["cell_report_sha256"],
            })

    global_errors = []
    try:
        context.revalidate()
    except Exception as error:
        # Preserve all actual outcomes but make global drift fail closed.
        global_errors.append({"stage": "post_inventory_source_freeze", **_error_record(error)})
    counts = _status_counts(cells)
    overall_p4_complete = (
        counts["pass"] == 12 and counts["failed"] == counts["error"] == counts["incomplete"] == 0
        and not global_errors
    )
    execution_complete = counts["error"] == counts["incomplete"] == 0 and not global_errors
    status = (
        "PASS" if overall_p4_complete else
        "FAILED" if counts["failed"] or counts["error"] or global_errors else
        "INCOMPLETE"
    )
    profiles_pass = sum(
        all(cell["status"] == "PASS" for cell in cells if cell["profile"] == alias)
        for alias in dict.fromkeys(spec.alias for spec in inventory)
    )
    document = {
        "schema": acceptance.P4_SUMMARY_SCHEMA,
        "format": "http-summary-v4-complete-execution-v1",
        "status": status,
        "status_scope": "F9_ONLY",
        "overall_p4_complete": overall_p4_complete,
        # Even twelve F9 PASS cells do not constitute final F1-F9 acceptance.
        "final_acceptance": False,
        "final_matrix_aggregation_pending": True,
        "inventory_complete": len(cells) == 12,
        "execution_complete": execution_complete,
        "scope": "final frozen-source scoped native/mixed multimodal HTTP; actual complete-inventory outcomes; unified acceptance pending",
        "source_freeze": context.reference,
        "cells": cells,
        "jobs": jobs,
        "jobs_sha256": hashlib.sha256(_compact_json(jobs)).hexdigest(),
        "http_cells_pass": counts["pass"],
        "http_cells_failed": counts["failed"],
        "http_cells_error": counts["error"],
        "http_cells_incomplete": counts["incomplete"],
        "http_cells_attempted": counts["attempted"],
        "http_cells_recorded": counts["recorded"],
        "http_cells_required": 12,
        "http_profiles_pass": profiles_pass,
        "http_profiles_required": 6,
        "counts": {"f9": counts},
        "reporting_policy": {
            "single_shot_cells": True,
            "cell_failures_do_not_stop_remaining_cells": True,
            "retry_to_pass": False,
            "skip_or_deselect_after_failure": False,
            "status_rewrite_of_underlying_cell_reports": False,
            "missing_cell_report_status": "INCOMPLETE",
            "corrupt_or_inconsistent_evidence_status": "ERROR",
            "valid_failed_requires_failed_model_total_evidence": True,
            "model_total_status_consistency_validator_weakened": False,
            "native_mixed_prompt_output_id_transport_assertions_modified": False,
        },
        "intrinsic_text_only_f9": {
            "aliases": list(TEXT_ONLY_ALIASES),
            "backends": list(BACKENDS),
            "status": "N/A",
            "logical_aggregator_cell_count": 6,
            "included_in_executed_cells": False,
            "executed_by_this_runner": False,
            "http_requests": 0,
        },
        "validation": {
            "pre_execution": context.provenance,
            "post_inventory_global_errors": global_errors,
            "canonical_execution_cell_validator": "aggregate_nine_model_acceptance._validate_execution_cell_report",
            "pass_only_legacy_builder_invoked": False,
        },
        "generator": {
            "path": str(Path(__file__).resolve()),
            "sha256": acceptance.sha256_file(Path(__file__).resolve()),
            "orchestration_only": True,
            "real_f9_execution_requested": True,
        },
        "report_publication": {
            "atomic": True,
            "no_overwrite": True,
            "sha256_sidecar": str(report_path) + ".sha256",
        },
    }
    payload = acceptance._json_bytes(document)
    _atomic_write_new(report_path, payload)
    report_sha = hashlib.sha256(payload).hexdigest()
    sha_path = Path(str(report_path) + ".sha256")
    _atomic_write_new(sha_path, f"{report_sha}  {report_path.name}\n".encode("ascii"))
    return PublishedReport(document, report_path, report_sha, sha_path)


def _absolute_path(value: Any, label: str) -> Path:
    acceptance._require(
        isinstance(value, str) and len(value) >= 2 and "\0" not in value,
        f"{label} path must be nonempty and NUL-free",
    )
    path = Path(value)
    acceptance._require(
        path.is_absolute() and path.as_posix() == value
        and posixpath.normpath(value) == value
        and not value.endswith("/")
        and ".." not in PurePosixPath(value).parts,
        f"{label} path must be canonical absolute POSIX: {value!r}",
    )
    return path


def _require_no_symlink_ancestors(path: Path, label: str) -> None:
    for ancestor in path.parents:
        if not os.path.lexists(ancestor):
            continue
        try:
            metadata = ancestor.lstat()
        except OSError as error:
            raise acceptance.AcceptanceError(
                f"{label} ancestor is unavailable: {ancestor}: {error}"
            ) from error
        acceptance._require(
            stat.S_ISDIR(metadata.st_mode) and not ancestor.is_symlink(),
            f"{label} has a symlink/non-directory ancestor: {ancestor}",
        )


def _authorized_file(value: Any, label: str) -> tuple[Path, str]:
    """Reject missing/non-file/symlink paths and return the raw-byte binding."""
    path = _absolute_path(value, label)
    try:
        _require_no_symlink_ancestors(path, label)
        metadata = path.lstat()
        acceptance._require(
            stat.S_ISREG(metadata.st_mode) and not path.is_symlink(),
            f"{label} is not a regular file or is a symlink",
        )
        acceptance._require(
            path.resolve(strict=True) == path,
            f"{label} resolves through a symlink or non-canonical path",
        )
        digest = acceptance.sha256_file(path)
    except OSError as error:
        raise acceptance.AcceptanceError(f"{label} is unavailable: {error}") from error
    return path, digest


def _authorization_binding(
    value: Any, label: str, *, with_id: bool = False
) -> tuple[dict, Path, dict]:
    expected_fields = {"path", "sha256"} | ({"id"} if with_id else set())
    acceptance._require(
        isinstance(value, dict) and set(value) == expected_fields,
        f"{label} binding fields mismatch",
    )
    path, actual_sha = _authorized_file(value["path"], label)
    declared_sha = acceptance._sha(value["sha256"], f"{label}.sha256")
    acceptance._require(actual_sha == declared_sha, f"{label} SHA256 mismatch")
    result = {"path": str(path), "sha256": actual_sha}
    if with_id:
        candidate_id = value["id"]
        acceptance._require(
            isinstance(candidate_id, str) and bool(candidate_id)
            and "\n" not in candidate_id and "\r" not in candidate_id,
            f"{label}.id must be a single nonempty line",
        )
        result = {"id": candidate_id, **result}
    document = acceptance._load_object(path)
    return result, path, document


def _fresh_formal_root(value: Any, label: str) -> str:
    path = _absolute_path(value, label)
    acceptance._require(not os.path.lexists(path), f"{label} must not exist before launch")
    _require_no_symlink_ancestors(path, label)
    try:
        resolved = path.resolve(strict=False)
    except OSError as error:
        raise acceptance.AcceptanceError(f"{label} cannot be resolved: {error}") from error
    acceptance._require(
        resolved == path,
        f"{label} resolves through a symlink or non-canonical path",
    )
    return str(path)


def _existing_formal_root(value: Any, label: str) -> Path:
    path = _absolute_path(value, label)
    try:
        _require_no_symlink_ancestors(path, label)
        metadata = path.lstat()
        acceptance._require(
            stat.S_ISDIR(metadata.st_mode) and not path.is_symlink(),
            f"{label} must be a real non-symlink directory",
        )
        acceptance._require(path.resolve(strict=True) == path, f"{label} path drift")
    except OSError as error:
        raise acceptance.AcceptanceError(f"{label} is unavailable: {error}") from error
    return path


class P5MarkerGateError(acceptance.AcceptanceError):
    """A refusal-record-eligible failure after full authorization validation."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        authorization: dict,
        p5_aggregate: dict,
        marker_path: Path,
        marker_exists: bool,
        marker_sha256: str | None,
    ):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.stage = "P5_TERMINAL_MARKER"
        self.authorization = authorization
        self.p5_aggregate = p5_aggregate
        self.marker_path = marker_path
        self.marker_exists = marker_exists
        self.marker_sha256 = marker_sha256


def validate_completed_authorized_p5(
    p5_root: Path,
    freeze: dict,
    launch_authorization: dict,
    external_authorization_sha256: str,
) -> dict:
    """Use P5's shared schema/semantic validator; P4 adds external trust checks."""
    p5_root = _existing_formal_root(str(p5_root), "authorized formal P5 root")
    source_files = frozenset(acceptance.p5_runner.SOURCE_FILES)
    acceptance._require(len(source_files) == 62, "P5 frozen source contract is not 62 files")
    frozen62 = freeze.get("source62_sha256")
    acceptance._require(
        isinstance(frozen62, dict) and set(frozen62) == source_files and len(frozen62) == 62,
        "freeze source62_sha256 does not exactly match the P5 62-file inventory",
    )
    for name, digest in frozen62.items():
        acceptance._sha(digest, f"freeze source62 {name}")
    expected_authorization = {
        "path": launch_authorization.get("path"),
        "sha256": launch_authorization.get("sha256"),
    }
    acceptance._require(
        launch_authorization.get("sha256") == external_authorization_sha256,
        "P5 authorization external SHA256 mismatch",
    )
    try:
        import completion_marker_v2_validator as shared
    except Exception as error:
        raise acceptance.AcceptanceError(
            f"P5 shared completion-marker v2 validator is unavailable: {error}"
        ) from error
    acceptance._require(
        shared.MARKER_SCHEMA == "scheme3-p5-complete144-terminal-marker-v2"
        and shared.MARKER_FILENAME == "completion-marker-v2.json",
        "P5 shared validator marker v2 identity mismatch",
    )
    terminal_contract = freeze.get("terminal_marker")
    acceptance._require(
        isinstance(terminal_contract, dict)
        and set(terminal_contract) == {"filename", "schema_id", "schema", "validator", "publisher"}
        and terminal_contract.get("filename") == shared.MARKER_FILENAME
        and terminal_contract.get("schema_id") == shared.MARKER_SCHEMA,
        "freeze terminal_marker must use the exact v2 filename/schema_id/five-field contract",
    )
    schema_binding = terminal_contract["schema"]
    validator_binding = terminal_contract["validator"]
    publisher_binding = terminal_contract["publisher"]
    for label, binding in (
        ("schema", schema_binding), ("validator", validator_binding),
        ("publisher", publisher_binding),
    ):
        acceptance._require(
            isinstance(binding, dict) and set(binding) == {"path", "sha256"},
            f"freeze terminal_marker.{label} binding must contain exactly path/sha256",
        )
    schema_path, schema_sha = _authorized_file(
        schema_binding["path"], "freeze-bound P5 marker v2 schema"
    )
    validator_path, validator_sha = _authorized_file(
        validator_binding["path"], "freeze-bound P5 marker v2 validator"
    )
    publisher_path, publisher_sha = _authorized_file(
        publisher_binding["path"], "freeze-bound P5 marker v2 publisher"
    )
    acceptance._require(
        schema_sha == acceptance._sha(
            schema_binding["sha256"], "freeze terminal_marker.schema.sha256"
        ),
        "freeze-bound P5 marker v2 schema SHA256 mismatch",
    )
    acceptance._require(
        validator_sha == acceptance._sha(
            validator_binding["sha256"], "freeze terminal_marker.validator.sha256"
        ) and Path(shared.__file__).resolve() == validator_path,
        "imported P5 shared validator path/SHA256 differs from freeze binding",
    )
    acceptance._require(
        publisher_sha == acceptance._sha(
            publisher_binding["sha256"], "freeze terminal_marker.publisher.sha256"
        ),
        "freeze-bound P5 marker v2 publisher SHA256 mismatch",
    )

    # The refusal schema requires an existing raw aggregate even when the marker
    # is absent. Aggregate absence is a distinct, non-record-eligible gate error.
    aggregate_path, aggregate_sha = _authorized_file(
        str(p5_root / "aggregates" / "aggregate-0001.json"), "P5 completion aggregate"
    )
    acceptance._load_object(aggregate_path)
    aggregate_binding = {"path": str(aggregate_path), "sha256": aggregate_sha}
    marker_path = p5_root / shared.MARKER_FILENAME
    if not os.path.lexists(marker_path):
        raise P5MarkerGateError(
            "P5_MARKER_MISSING", "P5 terminal completion marker v2 is missing",
            authorization=launch_authorization, p5_aggregate=aggregate_binding,
            marker_path=marker_path, marker_exists=False, marker_sha256=None,
        )
    marker_path, marker_sha = _authorized_file(str(marker_path), "P5 terminal marker v2")
    try:
        result = shared.load_and_validate_completion_marker(marker_path, schema_path)
        marker = result["marker"]
        acceptance._require(
            result["marker_sha256"] == marker_sha
            and result["aggregate_sha256"] == aggregate_sha
            and result["aggregate_path"] == str(aggregate_path)
            and result["authorization_sha256"] == external_authorization_sha256
            and result["authorization_path"] == str(expected_authorization["path"])
            and marker.get("launch_authorization") == expected_authorization
            and marker.get("audit_report") == launch_authorization.get("audit_report")
            and marker.get("candidate_id") == launch_authorization.get("candidate", {}).get("id")
            and marker.get("formal_p5_output_root") == str(p5_root)
            and marker.get("source62_sha256") == frozen62
            and result["aggregate"].get("source_sha256") == frozen62
            and result["aggregate"].get("source_sha256_after") == frozen62
            and result.get("final_acceptance") is False
            and result.get("full_support_claimed") is False,
            "P5 shared validator result/external authorization/freeze binding mismatch",
        )
        resource_counts = result["resource_sampling_counts"]
        acceptance._require(
            resource_counts.get(shared.PREEXEC) == 2
            and resource_counts.get(shared.EXECUTED) == 142,
            f"P5 marker requires exactly two pre-exec and 142 executed cells: {resource_counts}",
        )
    except Exception as error:
        raise P5MarkerGateError(
            "P5_MARKER_INVALID", f"{type(error).__name__}: {error}",
            authorization=launch_authorization, p5_aggregate=aggregate_binding,
            marker_path=marker_path, marker_exists=True, marker_sha256=marker_sha,
        ) from error

    preexecution_errors = [
        entry["key"] for entry in marker["cells"]
        if entry["resource_sampling"] == shared.PREEXEC
    ]
    variant_counts = {}
    for binding in result["cell_bindings"].values():
        variant = binding["variant"]
        variant_counts[variant] = variant_counts.get(variant, 0) + 1
    return {
        "marker_path": str(marker_path),
        "marker_sha256": marker_sha,
        "aggregate_path": str(aggregate_path),
        "aggregate_sha256": aggregate_sha,
        "authorization_path": expected_authorization["path"],
        "authorization_sha256": expected_authorization["sha256"],
        "audit_report": launch_authorization["audit_report"],
        "source62_sha256": frozen62,
        "actual_counts": result["counts"],
        "preexecution_error_cells": preexecution_errors,
        "resource_sampling_counts": resource_counts,
        "evidence_variant_counts": dict(sorted(variant_counts.items())),
        "external_allowlist_authorization_verified": True,
        "shared_validator": {
            "path": str(validator_path),
            "sha256": validator_sha,
            "schema_path": str(schema_path),
            "schema_sha256": schema_sha,
            "publisher": {"path": str(publisher_path), "sha256": publisher_sha},
        },
        "final_acceptance": False,
        "full_support_claimed": False,
    }


def _validate_freeze_operational_contracts(freeze: dict) -> dict:
    """Verify owner/launcher bindings from the immutable candidate freeze."""
    refusal = freeze.get("p4_gate_refusal")
    acceptance._require(
        isinstance(refusal, dict)
        and set(refusal) == {"filename", "log_filename", "schema_id", "schema", "example"}
        and refusal.get("filename") == "p4-gate-refusal.json"
        and refusal.get("log_filename") == "p4-gate-refusal.log"
        and refusal.get("schema_id") == "scheme3-p4-gate-refusal-v1",
        "freeze p4_gate_refusal must use the exact owner five-field contract",
    )
    verified = {}
    for name in ("schema", "example"):
        binding = refusal[name]
        acceptance._require(
            isinstance(binding, dict) and set(binding) == {"path", "sha256"},
            f"freeze p4_gate_refusal.{name} binding must contain exactly path/sha256",
        )
        path, digest = _authorized_file(binding["path"], f"freeze P4 refusal {name}")
        acceptance._require(
            digest == acceptance._sha(binding["sha256"], f"freeze P4 refusal {name} SHA256"),
            f"freeze P4 refusal {name} raw SHA256 mismatch",
        )
        acceptance._load_object(path)
        verified[name] = {"path": str(path), "sha256": digest}
    final_gate = freeze.get("p4_final_gate")
    launcher_binding = final_gate.get("launcher") if isinstance(final_gate, dict) else None
    acceptance._require(
        isinstance(launcher_binding, dict) and set(launcher_binding) == {"path", "sha256"},
        "freeze p4_final_gate.launcher binding must contain exactly path/sha256",
    )
    launcher_path, launcher_sha = _authorized_file(
        launcher_binding["path"], "freeze P4 final gate launcher"
    )
    acceptance._require(
        launcher_sha == acceptance._sha(
            launcher_binding["sha256"], "freeze P4 final gate launcher SHA256"
        ),
        "freeze P4 final gate launcher raw SHA256 mismatch",
    )
    return {
        "refusal": refusal,
        "schema": verified["schema"],
        "example": verified["example"],
        "launcher": {"path": str(launcher_path), "sha256": launcher_sha},
    }


def load_launch_authorization(config: RunConfig) -> dict:
    """Validate the F9-only-stage authorization before any output/job exists.

    The candidate remains a pre-audit object with its own completion flag false.
    The attestation's expected raw SHA-256 comes only from the independent CLI/
    environment allowlist, never from any document read by this gate.
    """
    raw_reference = (
        os.fspath(config.launch_authorization)
        if config.launch_authorization is not None
        else os.environ.get(LAUNCH_AUTHORIZATION_ENV)
    )
    expected_authorization_sha = (
        config.launch_authorization_sha256
        if config.launch_authorization_sha256 is not None
        else os.environ.get(LAUNCH_AUTHORIZATION_SHA_ENV)
    )
    acceptance._require(
        isinstance(raw_reference, str) and bool(raw_reference),
        f"--launch-authorization or {LAUNCH_AUTHORIZATION_ENV} is required",
    )
    expected_authorization_sha = acceptance._sha(
        expected_authorization_sha,
        f"--launch-authorization-sha256 or {LAUNCH_AUTHORIZATION_SHA_ENV}",
    )
    authorization_path, authorization_sha = _authorized_file(
        raw_reference, "launch authorization"
    )
    acceptance._require(
        authorization_sha == expected_authorization_sha,
        "launch authorization raw SHA256 does not match independent allowlist",
    )
    authorization = acceptance._load_object(authorization_path)
    required = {
        "schema", "launch_authorized", "independent_final_audit_complete",
        "candidate", "freeze", "reference", "audit_report",
        "formal_p5_output_root", "formal_f9_output_root",
    }
    acceptance._require(
        set(authorization) == required
        and authorization.get("schema") == LAUNCH_AUTHORIZATION_SCHEMA,
        "launch authorization must match the exact nine-field schema",
    )
    acceptance._require(
        authorization["launch_authorized"] is True
        and authorization["independent_final_audit_complete"] is True,
        "independent auditor has not authorized launch",
    )
    candidate, _, candidate_document = _authorization_binding(
        authorization["candidate"], "authorized candidate", with_id=True
    )
    freeze, _, freeze_document = _authorization_binding(
        authorization["freeze"], "authorized freeze"
    )
    reference, reference_path, reference_document = _authorization_binding(
        authorization["reference"], "authorized freeze reference"
    )
    audit_report, _, audit_document = _authorization_binding(
        authorization["audit_report"], "authorized audit report"
    )
    acceptance._require(
        str(reference_path) == str(config.freeze_reference),
        "authorization reference path differs from --freeze-reference",
    )
    acceptance._require(
        freeze_document.get("schema") == acceptance.P4_SOURCE_FREEZE_SCHEMA
        and freeze_document.get("id") == candidate["id"]
        and freeze_document.get("final_acceptance") is False
        and freeze_document.get("full_support_claimed") is False
        and isinstance(freeze_document.get("sources_sha256"), dict),
        "authorized freeze schema/id/sources/non-acceptance flags mismatch",
    )
    expected_freeze_reference = {
        "id": candidate["id"], "path": freeze["path"], "sha256": freeze["sha256"],
    }
    acceptance._require(
        set(reference_document) == {"id", "path", "sha256"}
        and reference_document == expected_freeze_reference,
        "authorized reference does not exactly bind candidate id and freeze",
    )
    acceptance._require(
        candidate_document.get("id") == candidate["id"]
        and candidate_document.get("source_freeze") == expected_freeze_reference
        and candidate_document.get("prepublished_reference_sha256") == reference["sha256"],
        "candidate id/source_freeze/prepublished-reference binding mismatch",
    )
    for field in (
        "independent_final_audit_complete", "final_acceptance", "full_support_claimed",
        "formal144_started", "f9_started",
    ):
        acceptance._require(
            candidate_document.get(field) is False,
            f"candidate required pre-audit {field}=false was changed",
        )
    acceptance._require(
        audit_document.get("schema") == "independent-candidate-audit-v1"
        and audit_document.get("audit_passed") is True
        and type(audit_document.get("material_failure_count")) is int
        and audit_document["material_failure_count"] == 0
        and audit_document.get("candidate_final_acceptance") is False
        and audit_document.get("candidate_full_support_claimed") is False
        and audit_document.get("real_model_formal_or_f9_execution_performed") is False
        and audit_document.get("errors") == [],
        "independent audit schema/PASS/zero-material/non-execution flags mismatch",
    )
    acceptance._require(
        audit_document.get("candidate_id") == candidate["id"],
        "audit report candidate id mismatch",
    )
    audit_inputs = audit_document.get("input_sha256")
    acceptance._require(
        isinstance(audit_inputs, dict)
        and set(audit_inputs) == {"candidate", "freeze", "reference"},
        "audit input_sha256 must contain exactly candidate/freeze/reference",
    )
    for name, binding in (
        ("candidate", candidate), ("freeze", freeze), ("reference", reference)
    ):
        acceptance._require(
            audit_inputs.get(name) == binding["sha256"],
            f"audit report {name} SHA256 binding mismatch",
        )
    checks = audit_document.get("checks")
    acceptance._require(
        isinstance(checks, list) and bool(checks)
        and all(
            isinstance(check, dict)
            and (check.get("material") is not True or check.get("status") == "PASS")
            for check in checks
        ),
        "independent audit contains a failed material check",
    )
    sequencing = [
        check for check in checks
        if check.get("id") == "formal_roots_and_attestation_absent_before_audit"
    ]
    acceptance._require(
        len(sequencing) == 1
        and sequencing[0].get("material") is True
        and sequencing[0].get("status") == "PASS",
        "independent audit lacks the passing pre-audit root/attestation sequencing check",
    )
    f9_root = _fresh_formal_root(
        authorization["formal_f9_output_root"], "authorized formal F9 root"
    )
    p5_root_path = _absolute_path(
        authorization["formal_p5_output_root"], "authorized formal P5 root"
    )
    acceptance._require(str(p5_root_path) != f9_root, "formal P5/F9 roots must differ")
    acceptance._require(
        freeze_document.get("formal_p5_output_root") == str(p5_root_path)
        and freeze_document.get("formal_f9_output_root") == f9_root,
        "authorization formal roots do not exactly match the immutable freeze",
    )
    acceptance._require(
        f9_root == str(config.output_root),
        "authorization formal F9 root differs from --output-root",
    )
    p5_root = _existing_formal_root(str(p5_root_path), "authorized formal P5 root")
    operational = _validate_freeze_operational_contracts(freeze_document)
    authorization_binding = {
        **authorization, "path": str(authorization_path), "sha256": authorization_sha,
    }
    p5_completion = validate_completed_authorized_p5(
        p5_root, freeze_document, authorization_binding, expected_authorization_sha
    )
    return {
        "schema": LAUNCH_AUTHORIZATION_SCHEMA,
        "path": str(authorization_path),
        "sha256": authorization_sha,
        "launch_authorized": True,
        "independent_final_audit_complete": True,
        "candidate": candidate,
        "candidate_pre_audit_flag_remains_false": True,
        "freeze": freeze,
        "reference": reference,
        "audit_report": audit_report,
        "audit_passed": True,
        "audit_material_failure_count": 0,
        "formal_p5_output_root": str(p5_root),
        "formal_f9_output_root": f9_root,
        "launcher": operational["launcher"],
        "gate_refusal_schema": operational["schema"],
        "gate_refusal_example": operational["example"],
        "p5_completion": p5_completion,
    }


def publish_gate_refusal(
    config: RunConfig, error: P5MarkerGateError
) -> PublishedGateRefusal:
    """Atomically publish the auditor's refusal contract after an eligible gate."""
    acceptance._require(
        isinstance(error, P5MarkerGateError)
        and error.code in {"P5_MARKER_MISSING", "P5_MARKER_INVALID"}
        and error.stage == "P5_TERMINAL_MARKER"
        and config.gate_refusal is not None,
        "only an eligible P5 terminal-marker error with an explicit output may be recorded",
    )
    expected = error.authorization
    launch_path, launch_sha = _authorized_file(
        expected.get("path"), "refusal launch authorization"
    )
    acceptance._require(
        launch_sha == expected.get("sha256"),
        "refusal launch authorization raw SHA256 drift",
    )
    raw_authorization = acceptance._load_object(launch_path)
    expected_raw = {
        key: value for key, value in expected.items() if key not in {"path", "sha256"}
    }
    acceptance._require(
        raw_authorization == expected_raw,
        "refusal launch authorization content drift",
    )
    candidate, _, _ = _authorization_binding(
        raw_authorization["candidate"], "refusal candidate", with_id=True
    )
    freeze, _, freeze_document = _authorization_binding(
        raw_authorization["freeze"], "refusal freeze"
    )
    reference, _, _ = _authorization_binding(
        raw_authorization["reference"], "refusal reference"
    )
    audit_report, _, _ = _authorization_binding(
        raw_authorization["audit_report"], "refusal audit report"
    )
    acceptance._require(
        candidate == expected["candidate"] and freeze == expected["freeze"]
        and reference == expected["reference"] and audit_report == expected["audit_report"],
        "refusal authorization binding drift",
    )
    f9_root = Path(_fresh_formal_root(
        raw_authorization["formal_f9_output_root"], "refusal formal F9 root"
    ))
    p5_root = _existing_formal_root(
        raw_authorization["formal_p5_output_root"], "refusal formal P5 root"
    )
    acceptance._require(
        str(f9_root) == str(config.output_root)
        and str(Path(config.freeze_reference)) == reference["path"]
        and freeze_document.get("formal_f9_output_root") == str(f9_root)
        and freeze_document.get("formal_p5_output_root") == str(p5_root),
        "refusal CLI/freeze formal root drift",
    )
    aggregate, aggregate_path, _ = _authorization_binding(
        error.p5_aggregate, "refusal P5 aggregate"
    )
    acceptance._require(
        aggregate_path == p5_root / "aggregates" / "aggregate-0001.json",
        "refusal aggregate path is not canonical aggregate-0001.json",
    )
    marker_path = _absolute_path(str(error.marker_path), "refusal terminal marker")
    acceptance._require(
        marker_path == p5_root / "completion-marker-v2.json",
        "refusal terminal marker path is not canonical marker v2",
    )
    if error.code == "P5_MARKER_MISSING":
        acceptance._require(
            error.marker_exists is False and error.marker_sha256 is None
            and not os.path.lexists(marker_path),
            "P5_MARKER_MISSING refusal requires a still-absent marker",
        )
    else:
        actual_marker_path, marker_sha = _authorized_file(
            str(marker_path), "refusal invalid terminal marker"
        )
        acceptance._require(
            error.marker_exists is True and actual_marker_path == marker_path
            and error.marker_sha256 == marker_sha,
            "P5_MARKER_INVALID refusal marker identity/raw SHA256 drift",
        )
    orchestration_root = _existing_formal_root(
        freeze_document.get("formal_orchestration_output_root"),
        "freeze-bound owner orchestration root",
    )
    operational = _validate_freeze_operational_contracts(freeze_document)
    refusal_contract = operational["refusal"]
    refusal_path = _absolute_path(
        os.fspath(config.gate_refusal), "P4 gate refusal output"
    )
    log_path = orchestration_root / refusal_contract["log_filename"]
    acceptance._require(
        refusal_path == orchestration_root / refusal_contract["filename"],
        "P4 gate refusal CLI path differs from freeze filename/owner root",
    )
    _require_no_symlink_ancestors(refusal_path, "P4 gate refusal output")
    acceptance._require(
        refusal_path.parent == orchestration_root and log_path.parent == orchestration_root
        and refusal_path != log_path
        and orchestration_root not in {f9_root, p5_root}
        and not refusal_path.is_relative_to(f9_root)
        and not refusal_path.is_relative_to(p5_root)
        and not log_path.is_relative_to(f9_root)
        and not log_path.is_relative_to(p5_root)
        and not os.path.lexists(refusal_path) and not os.path.lexists(log_path),
        "refusal and dedicated log must be new freeze-named files in the owner orchestration root",
    )
    schema_binding = operational["schema"]
    schema_path = Path(schema_binding["path"])
    schema = acceptance._load_object(schema_path)
    import jsonschema
    validator = jsonschema.Draft202012Validator(
        schema, format_checker=jsonschema.FormatChecker()
    )
    created = _utc_now()
    log_payload = _compact_json({
        "schema": "scheme3-p4-gate-refusal-log-v1",
        "created_utc": created,
        "status": "REFUSED",
        "error": {"code": error.code, "stage": error.stage, "message": str(error)},
        "launch_authorization_sha256": launch_sha,
        "p5_aggregate_sha256": aggregate["sha256"],
        "formal_f9_output_root": str(f9_root),
        "executed": False, "attempted_cells": 0, "jobs": [],
    }) + b"\n"
    _atomic_write_new(log_path, log_payload)
    actual_log_path, log_sha = _authorized_file(str(log_path), "P4 refusal diagnostic log")
    acceptance._require(
        actual_log_path == log_path and actual_log_path.stat().st_size > 0,
        "P4 refusal diagnostic log must be closed, nonempty and hashable",
    )
    document = {
        "schema": "scheme3-p4-gate-refusal-v1",
        "created_utc": created,
        "status": "REFUSED",
        "final_acceptance": False,
        "candidate": candidate,
        "freeze": freeze,
        "reference": reference,
        "audit_report": audit_report,
        "launch_authorization": {"path": str(launch_path), "sha256": launch_sha},
        "p5_aggregate": aggregate,
        "terminal_marker": {
            "path": str(marker_path), "sha256": error.marker_sha256,
            "exists": error.marker_exists,
        },
        "formal_f9_output_root": {"path": str(f9_root), "lexists": False},
        "error": {"code": error.code, "stage": error.stage, "message": str(error)},
        "log": {"path": str(log_path), "sha256": log_sha},
        "executed": False,
        "attempted_cells": 0,
        "jobs": [],
    }
    validator.validate(document)
    payload = acceptance._json_bytes(document)
    _atomic_write_new(refusal_path, payload)
    refusal_sha = hashlib.sha256(refusal_path.read_bytes()).hexdigest()
    published = acceptance._load_object(refusal_path)
    validator.validate(published)
    acceptance._require(
        refusal_sha == hashlib.sha256(payload).hexdigest()
        and acceptance.sha256_file(log_path) == log_sha
        and not os.path.lexists(f9_root),
        "published refusal/log/F9 root changed during publication",
    )
    return PublishedGateRefusal(document, refusal_path, refusal_sha, log_path, log_sha)


def load_validation_context(config: RunConfig) -> ValidationContext:
    """Require an existing published reference and validate all frozen bytes."""
    reference_path = config.freeze_reference.resolve(strict=True)
    acceptance._require(reference_path.is_file(), "freeze reference is not a regular file")
    reference_document = acceptance._load_object(reference_path)
    acceptance._require(
        set(reference_document) == {"id", "path", "sha256"},
        "freeze reference must contain exactly id/path/sha256",
    )
    acceptance._require(
        isinstance(reference_document.get("path"), str)
        and Path(reference_document["path"]).is_absolute(),
        "published freeze path must be absolute",
    )
    manifest = acceptance.load_p5_text_manifest(acceptance.DEFAULT_MANIFEST)
    actual_text_only = {
        alias for alias in acceptance.P5_ALIASES
        if manifest.by_alias(alias).modalities == ("text",)
    }
    acceptance._require(
        actual_text_only == set(TEXT_ONLY_ALIASES),
        "manifest text-only aliases differ from intrinsic F9 N/A scope",
    )
    for spec in build_inventory():
        profile = manifest.by_alias(spec.alias)
        actual_modalities = tuple(item for item in profile.modalities if item != "text")
        expected_modalities = (
            ("image", "video")
            if "video" in spec.modalities or "predecoded_video_chunks" in spec.modalities
            else ("image",)
        )
        acceptance._require(
            actual_modalities == expected_modalities,
            f"manifest modality mismatch for {spec.alias}: {actual_modalities}",
        )
    _, exclusion_provenance, excluded = acceptance._load_exclusions(
        acceptance.DEFAULT_P4_EXCLUSIONS
    )
    freeze = acceptance._load_f9_source_freeze(
        {"source_freeze": reference_document}, excluded
    )
    missing = sorted(REQUIRED_ORCHESTRATION_SOURCES - set(freeze["sources_sha256"]))
    acceptance._require(
        not missing,
        f"published freeze lacks complete F9 orchestration sources: {missing}",
    )
    reference = {"id": freeze["id"], "path": freeze["path"], "sha256": freeze["sha256"]}
    provenance = {
        "status": "PASS",
        "reference": {
            "path": str(reference_path),
            "sha256": acceptance.sha256_file(reference_path),
        },
        "manifest": {"path": str(manifest.path), "sha256": manifest.source_sha256},
        "p4_exclusions": exclusion_provenance,
        "checked_source_count": len(freeze["sources_sha256"]),
        "required_orchestration_sources": sorted(REQUIRED_ORCHESTRATION_SOURCES),
        "source_freeze_pre_published": True,
    }

    def revalidate() -> dict:
        return acceptance._load_f9_source_freeze({"source_freeze": reference}, excluded)

    return ValidationContext(reference, freeze, manifest, excluded, revalidate, provenance)


def parse_config(argv: list[str] | None = None) -> RunConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-reference", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--python", type=Path, default=ROOT / ".venv-t03/bin/python")
    parser.add_argument(
        "--launch-authorization", type=Path,
        default=os.environ.get(LAUNCH_AUTHORIZATION_ENV),
        help="independent auditor attestation path (or P4_FINAL_LAUNCH_AUTHORIZATION)",
    )
    parser.add_argument(
        "--launch-authorization-sha256",
        default=os.environ.get(LAUNCH_AUTHORIZATION_SHA_ENV),
        help="independently allowlisted raw attestation SHA-256",
    )
    parser.add_argument(
        "--p4-gate-refusal", type=Path,
        default=os.environ.get(GATE_REFUSAL_ENV),
        help="new refusal record path in the freeze-bound owner orchestration root",
    )
    parser.add_argument("--qwen-attempt", type=int, default=1)
    parser.add_argument("--minimax-attempt", type=int, default=25)
    parser.add_argument("--deepseek-attempt", type=int, default=24)
    parser.add_argument("--kimi-attempt", type=int, default=1)
    parser.add_argument(
        "--kimi-evidence", type=Path,
        default=Path(os.environ.get(
            "P4_KIMI_F9_EVIDENCE",
            ROOT / "verification/reports/nine-model-p4/kimi-http-v1.json",
        )),
    )
    parser.add_argument(
        "--kimi-evidence-sha256", default=os.environ.get("P4_KIMI_F9_EVIDENCE_SHA256")
    )
    args = parser.parse_args(argv)
    attempts = Attempts(args.qwen_attempt, args.minimax_attempt, args.deepseek_attempt, args.kimi_attempt)
    try:
        attempts.validate()
    except ValueError as error:
        parser.error(str(error))
    # abspath normalizes CLI paths without resolving away a supplied symlink;
    # the independent authorization gate must inspect that exact lexical path.
    output_root = Path(os.path.abspath(os.fspath(args.output_root)))
    report_path = Path(os.path.abspath(os.fspath(
        args.report if args.report is not None else output_root / REPORT_NAME
    )))
    return RunConfig(
        freeze_reference=Path(os.path.abspath(os.fspath(args.freeze_reference))),
        output_root=output_root,
        report_path=report_path,
        python=args.python.resolve(strict=False),
        launch_authorization=args.launch_authorization,
        launch_authorization_sha256=args.launch_authorization_sha256,
        gate_refusal=(
            Path(os.path.abspath(os.fspath(args.p4_gate_refusal)))
            if args.p4_gate_refusal is not None else None
        ),
        attempts=attempts,
        kimi_evidence=args.kimi_evidence.resolve(strict=False),
        kimi_evidence_sha256=args.kimi_evidence_sha256,
    )


def main(argv: list[str] | None = None) -> int:
    config = None
    try:
        config = parse_config(argv)
        authorization = load_launch_authorization(config)
        if os.path.lexists(config.output_root):
            raise FileExistsError(f"F9 output root must be fresh: {config.output_root}")
        context = load_validation_context(config)
        context.provenance["launch_authorization"] = authorization
        published = run_inventory(config, context, progress=lambda item: print(
            json.dumps(item, sort_keys=True), flush=True
        ))
    except Exception as error:
        result = {
            "status": "REFUSED", "final_acceptance": False,
            "error": f"{type(error).__name__}: {error}",
        }
        if (
            isinstance(error, P5MarkerGateError) and config is not None
            and config.gate_refusal is not None
        ):
            try:
                refusal = publish_gate_refusal(config, error)
                result.update({
                    "p4_gate_refusal": str(refusal.path),
                    "p4_gate_refusal_sha256": refusal.sha256,
                    "p4_gate_refusal_log": str(refusal.log_path),
                    "p4_gate_refusal_log_sha256": refusal.log_sha256,
                })
            except Exception as refusal_error:
                result["p4_gate_refusal_error"] = (
                    f"{type(refusal_error).__name__}: {refusal_error}"
                )
        print(json.dumps(result, sort_keys=True), flush=True)
        return 2
    print(json.dumps({
        "status": published.document["status"],
        "final_acceptance": False,
        "report": str(published.path),
        "report_sha256": published.sha256,
        "report_sha256_sidecar": str(published.sha256_path),
        "counts": published.document["counts"],
    }, sort_keys=True), flush=True)
    return 0 if published.document["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
