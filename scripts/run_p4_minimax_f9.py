#!/usr/bin/env python3
"""Freeze-aware fresh F9 launcher for the existing MiniMax HTTP fixture.

Historical attempts and model-level reports are never edited. Offline unit
tests inject a synthetic executor and never start a server.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import sys
import time
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import aggregate_nine_model_acceptance as acceptance
import run_p4_minimax_http as base

CELL_SCHEMA = acceptance.P4_EXECUTION_CELL_SCHEMA
FREEZE_SCHEMA = acceptance.P4_SOURCE_FREEZE_SCHEMA
PROFILE = "minimax3"
FEATURE = "F9"
BACKENDS = ("xgrammar", "guidance")
HARNESS_SOURCE = "scripts/run_p4_minimax_f9.py"
HARNESS_TEST = "tests/test_p4_minimax_f9.py"
AGGREGATOR_SOURCE = "scripts/aggregate_nine_model_acceptance.py"
REQUIRED_FREEZE_SOURCES = frozenset(
    acceptance.F9_REQUIRED_FREEZE_SOURCES
    | frozenset(base._http_source_hashes())
    | {HARNESS_SOURCE, HARNESS_TEST, AGGREGATOR_SOURCE}
)
MODEL_EVIDENCE_PATH = base.FINAL_REPORT
MODEL_EVIDENCE_SHA256 = "251b57cba1cbb8c341df8a8f94165da0da2f34745e8f45b5bac01be006931a5c"
MODEL_EVIDENCE_SCHEMA = "nine-model-p4/minimax-http-v1"
EVIDENCE_SCOPE = "P4 scoped native/mixed multimodal HTTP; final frozen-source aggregation pending"
ENV_FREEZE_ID = "P4_MINIMAX_F9_FREEZE_ID"
ENV_FREEZE_PATH = "P4_MINIMAX_F9_FREEZE_PATH"
ENV_FREEZE_SHA256 = "P4_MINIMAX_F9_FREEZE_SHA256"
ENV_OUTPUT_ROOT = "P4_MINIMAX_F9_OUTPUT_ROOT"
SHA256_ALPHABET = frozenset("0123456789abcdef")


class FreezeError(RuntimeError):
    """A freeze or bound model evidence is missing, stale, or inconsistent."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise FreezeError(message)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise FreezeError(f"duplicate JSON object key: {key}")
        result[key] = value
    return result


def _json_object(raw: bytes, path: Path) -> dict:
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object)
    except (UnicodeError, json.JSONDecodeError) as error:
        raise FreezeError(f"invalid JSON object {path}: {error}") from error
    _require(isinstance(value, dict), f"expected JSON object: {path}")
    return value


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path) -> str:
    try:
        return _sha256_bytes(path.read_bytes())
    except OSError as error:
        raise FreezeError(f"cannot read source {path}: {error}") from error


def _valid_sha(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and SHA256_ALPHABET.issuperset(value)
    )


def _source_path(root: Path, name: Any) -> tuple[str, Path]:
    """Apply the canonical aggregator's source-name rules at a chosen root."""
    _require(isinstance(name, str) and bool(name), "source name must be nonempty")
    relative = PurePosixPath(name)
    _require(
        relative.as_posix() == name and "\\" not in name,
        f"source path is not canonical POSIX: {name!r}",
    )
    if name.startswith("../vllm/"):
        _require(
            relative.parts[:2] == ("..", "vllm")
            and ".." not in relative.parts[2:],
            f"external source escapes vllm root: {name}",
        )
        allowed_root = root / "../vllm"
    elif name.startswith("../llguidance/"):
        _require(
            relative.parts[:2] == ("..", "llguidance")
            and ".." not in relative.parts[2:],
            f"external source escapes llguidance root: {name}",
        )
        allowed_root = root / "../llguidance"
    elif name.startswith(("scripts/", "src/mixed_tokenizer/", "tests/")):
        _require(".." not in relative.parts, f"repository source escapes ROOT: {name}")
        allowed_root = root
    else:
        raise FreezeError(f"source is outside reviewed roots: {name}")
    candidate = root / Path(name)
    resolved = candidate.resolve(strict=False)
    reviewed_root = allowed_root.resolve(strict=False)
    _require(
        resolved == reviewed_root or reviewed_root in resolved.parents,
        f"source resolves outside its reviewed root: {name}",
    )
    return name, candidate


def validate_freeze(
    path: Path,
    *,
    expected_id: str,
    expected_sha256: str,
    root: Path = ROOT,
    required_sources: frozenset[str] = REQUIRED_FREEZE_SOURCES,
) -> dict:
    """Hash the exact manifest bytes and every declared current source."""
    _require(isinstance(expected_id, str) and bool(expected_id), "freeze id is required")
    _require(_valid_sha(expected_sha256), "freeze SHA-256 must be lowercase hex")
    try:
        manifest_path = path.resolve(strict=True)
        _require(manifest_path.is_file(), f"freeze is not a file: {manifest_path}")
        raw = manifest_path.read_bytes()
    except OSError as error:
        raise FreezeError(f"freeze manifest unavailable: {path}: {error}") from error
    actual_sha = _sha256_bytes(raw)
    _require(
        actual_sha == expected_sha256,
        f"freeze SHA mismatch: expected {expected_sha256}, actual {actual_sha}",
    )
    document = _json_object(raw, manifest_path)
    _require(
        document.get("schema") == FREEZE_SCHEMA
        and document.get("id") == expected_id
        and isinstance(document.get("sources_sha256"), dict),
        "freeze schema/id/sources mismatch",
    )
    declared = document["sources_sha256"]
    missing = sorted(required_sources - set(declared))
    _require(not missing, f"freeze lacks required sources: {missing}")
    current = {}
    for raw_name in sorted(declared):
        name, candidate = _source_path(root, raw_name)
        expected = declared[raw_name]
        _require(_valid_sha(expected), f"invalid source SHA for {name}")
        try:
            resolved = candidate.resolve(strict=True)
            _require(resolved.is_file(), f"source is not a file: {name}")
            actual = sha256_file(resolved)
        except OSError as error:
            raise FreezeError(f"frozen source unavailable: {name}: {error}") from error
        _require(
            actual == expected,
            f"frozen source drift for {name}: expected {expected}, actual {actual}",
        )
        current[name] = actual
    return {
        "source_freeze": {
            "id": expected_id,
            "path": str(manifest_path),
            "sha256": actual_sha,
        },
        "sources_sha256": current,
        "checked_source_count": len(current),
    }


@dataclass(frozen=True)
class CellConfig:
    backend: str
    attempt: int
    output_root: Path
    freeze_path: Path
    freeze_id: str
    freeze_sha256: str
    root: Path = ROOT
    evidence_path: Path = MODEL_EVIDENCE_PATH
    evidence_sha256: str = MODEL_EVIDENCE_SHA256
    scope: str = EVIDENCE_SCOPE


def _cell_paths(config: CellConfig) -> tuple[Path, Path]:
    return (
        config.output_root / f"attempt{config.attempt}" / config.backend,
        config.output_root / f"attempt{config.attempt}" / config.backend / "report.json",
    )


def validate_model_evidence(config: CellConfig, cell_path: Path) -> dict:
    """Bind the exact MiniMax total report; never substitute the cell for it."""
    _require(_valid_sha(config.evidence_sha256), "invalid model evidence SHA")
    _require(isinstance(config.scope, str) and bool(config.scope), "scope is required")
    try:
        path = config.evidence_path.resolve(strict=True)
        raw = path.read_bytes()
    except OSError as error:
        raise FreezeError(f"model evidence unavailable: {config.evidence_path}: {error}") from error
    _require(path != cell_path.resolve(), "cell_report must differ from total evidence")
    actual = _sha256_bytes(raw)
    _require(actual == config.evidence_sha256, "model evidence SHA mismatch")
    document = _json_object(raw, path)
    _require(
        document.get("schema") == MODEL_EVIDENCE_SCHEMA
        and document.get("status") == "PASS",
        "model evidence schema/status mismatch",
    )
    return {
        "evidence": str(path),
        "evidence_sha256": actual,
        "scope": config.scope,
    }


def parse_config(
    argv: list[str] | None = None, environ: dict[str, str] | None = None
) -> CellConfig:
    env = os.environ if environ is None else environ
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=BACKENDS, required=True)
    parser.add_argument("--attempt", type=int, required=True)
    parser.add_argument(
        "--output-root",
        default=env.get(ENV_OUTPUT_ROOT, str(ROOT / "artifacts/p4-minimax-f9")),
    )
    parser.add_argument("--source-freeze", default=env.get(ENV_FREEZE_PATH), required=env.get(ENV_FREEZE_PATH) is None)
    parser.add_argument("--source-freeze-id", default=env.get(ENV_FREEZE_ID), required=env.get(ENV_FREEZE_ID) is None)
    parser.add_argument("--source-freeze-sha256", default=env.get(ENV_FREEZE_SHA256), required=env.get(ENV_FREEZE_SHA256) is None)
    args = parser.parse_args(argv)
    if type(args.attempt) is not int or args.attempt < 1:
        parser.error("--attempt must be a positive integer")
    return CellConfig(
        backend=args.backend,
        attempt=args.attempt,
        output_root=Path(args.output_root).resolve(),
        freeze_path=Path(args.source_freeze).resolve(),
        freeze_id=args.source_freeze_id,
        freeze_sha256=args.source_freeze_sha256,
    )


def _comparisons(results: dict) -> None:
    if not all(mode in results for mode in ("native", "mixed")):
        return
    native_processor = base._first_processor(results["native"])
    mixed_processor = base._first_processor(results["mixed"])
    for key in ("plain", "repeat", "stream"):
        native_case = results["native"].get(key, {})
        mixed_case = results["mixed"].get(key, {})
        comparison = {
            "token_ids_equal": native_case.get("token_ids") == mixed_case.get("token_ids"),
            "text_equal": native_case.get("text") == mixed_case.get("text"),
            "original_token_text_equal": native_case.get("original_token_text") == mixed_case.get("original_token_text"),
            "native_output_ids": native_case.get("token_ids"),
            "mixed_output_ids": mixed_case.get("token_ids"),
            "native_text": native_case.get("text"),
            "mixed_restored_text": mixed_case.get("text"),
        }
        if key == "plain":
            comparison.update(
                {
                    "processed_prompt_ids_equal": bool(native_case.get("processed_prompt_token_ids")) and native_case.get("processed_prompt_token_ids") == mixed_case.get("processed_prompt_token_ids"),
                    "processor_image_sha256_equal": bool(native_processor.get("pixel_sha256")) and native_processor.get("pixel_sha256") == mixed_processor.get("pixel_sha256"),
                    "processor_video_sha256_equal": bool(native_processor.get("video_pixel_sha256")) and native_processor.get("video_pixel_sha256") == mixed_processor.get("video_pixel_sha256"),
                }
            )
        results.setdefault("comparisons", {})[key] = comparison


def _execution_passes(verification: dict, build: dict | None, results: dict) -> bool:
    comparisons = results.get("comparisons", {})
    return (
        verification.get("status") == "PASS"
        and build is not None
        and all(
            results.get(mode, {}).get("status") == "PASS"
            and all(results.get(mode, {}).get("checks", {}).values())
            for mode in ("native", "mixed")
        )
        and len(comparisons) == 3
        and all(
            all(item[key] for key in ("token_ids_equal", "text_equal", "original_token_text_equal"))
            for item in comparisons.values()
        )
        and all(
            comparisons["plain"][key]
            for key in ("processed_prompt_ids_equal", "processor_image_sha256_equal", "processor_video_sha256_equal")
        )
    )


def execute_base_pair(run_dir: Path, backend: str) -> dict:
    """Run the existing real verifier without writing its historical schema."""
    verification = base.offline_verification()
    if verification.get("status") != "PASS":
        return {
            "status": "FAILED",
            "verification": verification,
            "build": None,
            "results": {},
            "source_files_sha256": base._http_source_hashes(),
        }
    build = base.build_model(run_dir)
    results = {}
    for mode in ("native", "mixed"):
        try:
            results[mode] = base.run_server(build, run_dir, mode, backend)
        except BaseException as exc:
            results[mode] = base.exception_record(exc, f"{mode}/{backend} F9 request validation")
    _comparisons(results)
    passed = _execution_passes(verification, build, results)
    return {
        "status": "PASS" if passed else "FAILED",
        "verification": verification,
        "build": build,
        "results": results,
        "source_files_sha256": base._http_source_hashes(),
        "network_downloads": False,
        "new_http_routes": False,
        "historical_reports_modified": False,
        "production_performance_or_quality_claimed": False,
        "quantization_compatibility_claimed": False,
    }


def _reserve_attempt(config: CellConfig, freeze_reference: dict, evidence: dict) -> tuple[Path, Path, Path]:
    if config.backend not in BACKENDS:
        raise ValueError(f"unsupported backend: {config.backend}")
    if type(config.attempt) is not int or config.attempt < 1:
        raise ValueError("attempt must be a positive integer")
    run_dir, report_path = _cell_paths(config)
    if run_dir.exists() or report_path.exists():
        raise FileExistsError(f"refusing existing F9 attempt: {run_dir}")
    attempt_dir = run_dir.parent
    attempt_dir.mkdir(parents=True, exist_ok=True)
    reservation = attempt_dir / f".{config.backend}.f9-reservation.json"
    payload = base.canonical_json(
        {
            "schema": "minimax-f9-attempt-reservation-v1",
            "profile": PROFILE,
            "backend": config.backend,
            "feature": FEATURE,
            "attempt": config.attempt,
            "source_freeze": freeze_reference,
            **evidence,
        }
    )
    # O_EXCL atomically reserves this backend/attempt before build_model creates
    # run_dir. A stale reservation also fails closed; it is never reused.
    with reservation.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    if run_dir.exists() or report_path.exists():
        raise FileExistsError(f"attempt appeared after reservation: {run_dir}")
    return run_dir, report_path, reservation


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_write_new(path: Path, payload: bytes) -> None:
    """Persist and publish new bytes atomically; never replace an old report."""
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}-{time.time_ns()}")
    try:
        with temporary.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        _fsync_directory(path.parent)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def validate_execution_cell_report(
    path: Path,
    *,
    backend: str,
    attempt: int,
    source_freeze: dict,
    evidence: str,
    evidence_sha256: str,
    scope: str,
) -> dict:
    """Validate canonical identity and immutable model-evidence binding."""
    report = _json_object(path.read_bytes(), path)
    _require(report.get("schema") == CELL_SCHEMA, "execution-cell schema mismatch")
    _require(report.get("status") in {"PASS", "FAILED"}, "invalid cell status")
    _require(report.get("profile") == PROFILE, "cell profile mismatch")
    _require(report.get("backend") == backend, "cell backend mismatch")
    _require(report.get("feature") == FEATURE, "cell feature mismatch")
    _require(type(report.get("attempt")) is int and report["attempt"] == attempt and attempt >= 1, "cell attempt mismatch")
    run_dir = Path(report.get("run_dir", ""))
    _require(run_dir.resolve(strict=True) == path.parent.resolve(strict=True), "run_dir is not the report parent")
    reference = report.get("source_freeze")
    _require(
        isinstance(reference, dict)
        and set(reference) == {"id", "path", "sha256"}
        and reference == source_freeze,
        "cell source_freeze mismatch",
    )
    _require(
        report.get("evidence") == evidence
        and report.get("evidence_sha256") == evidence_sha256
        and report.get("scope") == scope
        and isinstance(scope, str)
        and bool(scope),
        "execution evidence/evidence_sha256/scope mismatch",
    )
    _require(path.resolve() != Path(report["evidence"]).resolve(), "cell_report must differ from total evidence")
    return report


Executor = Callable[[Path, str], dict]


def run_cell(config: CellConfig, *, executor: Executor | None = None) -> dict:
    """Execute one fresh cell, with fail-closed pre/post freeze validation."""
    _, report_target = _cell_paths(config)
    pre_evidence = validate_model_evidence(config, report_target)
    pre = validate_freeze(
        config.freeze_path,
        expected_id=config.freeze_id,
        expected_sha256=config.freeze_sha256,
        root=config.root,
    )
    freeze_reference = pre["source_freeze"]
    run_dir, report_path, reservation = _reserve_attempt(config, freeze_reference, pre_evidence)
    execution = None
    execution_error = None
    try:
        execution = (executor or execute_base_pair)(run_dir, config.backend)
        _require(isinstance(execution, dict), "executor did not return an object")
    except BaseException as exc:
        execution_error = base.exception_record(exc, "MiniMax F9 execution")
    post = None
    post_error = None
    post_evidence = None
    post_evidence_error = None
    try:
        post = validate_freeze(
            config.freeze_path,
            expected_id=config.freeze_id,
            expected_sha256=config.freeze_sha256,
            root=config.root,
        )
        _require(
            post["source_freeze"] == freeze_reference
            and post["sources_sha256"] == pre["sources_sha256"],
            "pre/post freeze identity or source set changed",
        )
    except BaseException as exc:
        post_error = base.exception_record(exc, "MiniMax F9 post-execution freeze")
    try:
        post_evidence = validate_model_evidence(config, report_path)
        _require(post_evidence == pre_evidence, "pre/post model evidence binding changed")
    except BaseException as exc:
        post_evidence_error = base.exception_record(exc, "MiniMax F9 post-execution evidence")
    passed = (
        execution_error is None
        and post_error is None
        and post_evidence_error is None
        and execution is not None
        and execution.get("status") == "PASS"
    )
    if not run_dir.exists():
        run_dir.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": CELL_SCHEMA,
        "status": "PASS" if passed else "FAILED",
        "profile": PROFILE,
        "backend": config.backend,
        "feature": FEATURE,
        "attempt": config.attempt,
        "run_dir": str(run_dir.resolve()),
        "source_freeze": freeze_reference,
        **pre_evidence,
        "freeze_validation": {
            "pre_execution": {"status": "PASS", **pre},
            "post_execution": {"status": "PASS", **post} if post is not None else {"status": "FAILED", "error": post_error},
        },
        "model_evidence_validation": {
            "pre_execution": {"status": "PASS", **pre_evidence},
            "post_execution": {"status": "PASS", **post_evidence} if post_evidence is not None else {"status": "FAILED", "error": post_evidence_error},
        },
        "execution": execution,
        "execution_error": execution_error,
        "execution_kind": "real_http" if executor is None else "synthetic_injected",
        "attempt_reservation": {"path": str(reservation), "sha256": sha256_file(reservation)},
        "report_publication": {
            "atomic": True,
            "no_overwrite": True,
            "method": "same-directory fsync plus no-overwrite hard link",
        },
        "historical_attempt24_or_model_report_modified": False,
        "summary_time_rebinding_can_repair_this_cell": False,
    }
    _require(Path(report["run_dir"]) == run_dir.resolve(), "run_dir resolution mismatch")
    _require(report["source_freeze"] == freeze_reference, "freeze reference changed")
    _require(report_path != Path(report["evidence"]), "cell and model evidence paths collide")
    atomic_write_new(report_path, base.canonical_json(report))
    return report


def main(argv: list[str] | None = None) -> int:
    config = parse_config(argv)
    try:
        report = run_cell(config)
    except (FreezeError, FileExistsError, ValueError) as error:
        print(json.dumps({"status": "FAILED", "error": str(error)}), flush=True)
        return 2
    print(
        json.dumps(
            {
                "status": report["status"],
                "cell_report": str(Path(report["run_dir"]) / "report.json"),
                "source_freeze": report["source_freeze"],
                "evidence": report["evidence"],
                "evidence_sha256": report["evidence_sha256"],
            }
        ),
        flush=True,
    )
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
