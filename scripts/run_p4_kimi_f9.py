#!/usr/bin/env python3
"""Freeze-aware fresh F9 execution cells for the existing Kimi HTTP driver.

This module does not publish source freezes or start a server by itself. Server
lifecycles remain in run_p4_kimi_http.run_pair and must be serialized by the
existing /tmp/scheme3-p4-http.lock in the invoking command.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import sys
import traceback
import uuid

import run_p4_kimi_http as driver

ROOT = Path(__file__).resolve().parents[1]
VLLM_ROOT = ROOT.parent / "vllm"
LLGUIDANCE_ROOT = ROOT.parent / "llguidance"
CELL_SCHEMA = "scheme3-nine-model-p4-f9-execution-cell-v1"
FREEZE_SCHEMA = "scheme3-nine-model-p4-source-freeze-v1"
EVIDENCE_FORMAT = "nine-model-p4-kimi-http-v1"
DEFAULT_EVIDENCE = ROOT / "verification/reports/nine-model-p4/kimi-http-v1.json"
DEFAULT_OUTPUT_ROOT = Path(
    "/mnt/d/Constrained-Decoding/scheme3-outputs/p4-final"
)
ALIASES = {"kimi26": "kimi-k26", "kimi3": "kimi-k3"}
BACKENDS = ("xgrammar", "guidance")
REQUIRED_FREEZE_SOURCES = frozenset({
    "../vllm/vllm/v1/structured_output/backend_xgrammar.py",
    "../vllm/vllm/v1/structured_output/backend_guidance.py",
    "../vllm/vllm/config/reasoning.py",
    "../vllm/vllm/platforms/cpu.py",
    "../vllm/vllm/v1/worker/cpu_model_runner.py",
    "../vllm/vllm/v1/worker/gpu_model_runner.py",
    "../llguidance/parser/src/scheme3.rs",
    "../llguidance/parser/src/scheme3/wire.rs",
    "../llguidance/Cargo.lock",
    "../llguidance/rust-toolchain.toml",
    "src/mixed_tokenizer/runtime.py",
    "src/mixed_tokenizer/vllm_reasoning.py",
    "scripts/run_p4_kimi_http.py",
    "scripts/p4_kimi_http_runtime.py",
    "scripts/run_p4_kimi_f9.py",
    "scripts/verify_p4_kimi_http_weights.py",
    "scripts/build_p4_kimi_fixtures.py",
})
SHA_ALPHABET = frozenset("0123456789abcdef")


class F9Error(ValueError):
    """Base error before a fresh execution cell is published."""


class FreezeError(F9Error):
    """A freeze/evidence input is missing, stale, or drifted."""


class AttemptExists(F9Error):
    """An attempt or destination report already exists."""


class SchemaError(F9Error):
    """An execution-cell object violates the canonical schema."""


def canonical_json(value) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha(value: object, label: str) -> str:
    if not (
        isinstance(value, str) and len(value) == 64
        and set(value).issubset(SHA_ALPHABET)
    ):
        raise FreezeError(f"{label} must be a lowercase SHA256")
    return value


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise FreezeError(f"duplicate JSON object key: {key}")
        result[key] = value
    return result


def _invalid_constant(value: str) -> None:
    raise FreezeError(f"nonstandard JSON number: {value}")


def load_object(path: Path) -> dict:
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_invalid_constant,
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise FreezeError(f"cannot read JSON object {path}: {error}") from error
    if not isinstance(value, dict):
        raise FreezeError(f"expected JSON object: {path}")
    return value


def resolve_source(name: object) -> tuple[str, Path]:
    if not isinstance(name, str) or not name:
        raise FreezeError("freeze source name must be a nonempty string")
    relative = PurePosixPath(name)
    if relative.as_posix() != name or "\\" in name:
        raise FreezeError(f"freeze source path is not canonical POSIX: {name!r}")
    if name.startswith("../vllm/"):
        if relative.parts[:2] != ("..", "vllm") or ".." in relative.parts[2:]:
            raise FreezeError(f"freeze external source escapes vllm root: {name}")
        expected_root = VLLM_ROOT.resolve(strict=True)
    elif name.startswith("../llguidance/"):
        if relative.parts[:2] != ("..", "llguidance") or ".." in relative.parts[2:]:
            raise FreezeError(f"freeze external source escapes llguidance root: {name}")
        expected_root = LLGUIDANCE_ROOT.resolve(strict=True)
    elif name.startswith(("scripts/", "src/mixed_tokenizer/", "tests/")):
        if ".." in relative.parts:
            raise FreezeError(f"freeze repository source escapes ROOT: {name}")
        expected_root = ROOT.resolve(strict=True)
    else:
        raise FreezeError(f"freeze source is outside reviewed roots: {name}")
    try:
        resolved = (ROOT / Path(name)).resolve(strict=True)
    except OSError as error:
        raise FreezeError(f"freeze source unavailable: {name}: {error}") from error
    if not resolved.is_file() or not resolved.is_relative_to(expected_root):
        raise FreezeError(f"freeze source is not a regular file under its root: {name}")
    return name, resolved


def validate_sources(declared: object) -> list[dict]:
    if not isinstance(declared, dict) or not declared:
        raise FreezeError("source-freeze sources_sha256 must be a nonempty object")
    missing = sorted(REQUIRED_FREEZE_SOURCES - set(declared))
    if missing:
        raise FreezeError(f"source freeze lacks required Kimi/F9 sources: {missing}")
    records = []
    for raw_name in sorted(declared):
        name, path = resolve_source(raw_name)
        expected = _sha(declared[raw_name], f"sources_sha256.{name}")
        actual = sha256_file(path)
        if actual != expected:
            raise FreezeError(
                f"frozen source drift: {name}: expected {expected}, actual {actual}"
            )
        records.append({
            "name": name, "path": str(path), "bytes": path.stat().st_size,
            "sha256": actual,
        })
    return records


def load_freeze(path: Path, expected_id: str, expected_sha256: str) -> dict:
    if not isinstance(expected_id, str) or not expected_id:
        raise FreezeError("a nonempty source-freeze id is required")
    expected_sha256 = _sha(expected_sha256, "source-freeze SHA256")
    try:
        resolved = Path(path).resolve(strict=True)
    except OSError as error:
        raise FreezeError(f"source freeze unavailable: {path}: {error}") from error
    if not resolved.is_file():
        raise FreezeError(f"source freeze is not a file: {resolved}")
    actual_sha = sha256_file(resolved)
    if actual_sha != expected_sha256:
        raise FreezeError(
            f"source-freeze manifest SHA mismatch: expected {expected_sha256}, actual {actual_sha}"
        )
    document = load_object(resolved)
    if (
        document.get("schema") != FREEZE_SCHEMA
        or document.get("id") != expected_id
        or not isinstance(document.get("sources_sha256"), dict)
    ):
        raise FreezeError("source-freeze schema/id/sources mismatch")
    declared = dict(document["sources_sha256"])
    validation = validate_sources(declared)
    return {
        "reference": {
            "id": expected_id, "path": str(resolved), "sha256": actual_sha,
        },
        "declared_sources_sha256": declared,
        "validation": validation,
    }


def revalidate_freeze(state: dict) -> list[dict]:
    reference = state["reference"]
    current = load_freeze(
        Path(reference["path"]), reference["id"], reference["sha256"],
    )
    if current["declared_sources_sha256"] != state["declared_sources_sha256"]:
        raise FreezeError("source-freeze declarations changed during execution")
    return current["validation"]


def load_evidence(path: Path, expected_sha256: str | None = None) -> dict:
    try:
        resolved = Path(path).resolve(strict=True)
    except OSError as error:
        raise FreezeError(f"Kimi aggregate evidence unavailable: {path}: {error}") from error
    if not resolved.is_file():
        raise FreezeError(f"Kimi aggregate evidence is not a file: {resolved}")
    actual_sha = sha256_file(resolved)
    if expected_sha256 is not None and actual_sha != _sha(
        expected_sha256, "aggregate evidence SHA256"
    ):
        raise FreezeError(
            f"aggregate evidence SHA mismatch: expected {expected_sha256}, actual {actual_sha}"
        )
    document = load_object(resolved)
    if document.get("format") != EVIDENCE_FORMAT or document.get("status") != "PASS":
        raise FreezeError("aggregate evidence is not the final PASS Kimi v1 report")
    scope = document.get("scope")
    if not isinstance(scope, str) or not scope:
        raise FreezeError("aggregate evidence scope must be a nonempty string")
    return {
        "path": str(resolved), "sha256": actual_sha, "scope": scope,
        "format": document["format"], "status": document["status"],
    }


def revalidate_evidence(state: dict) -> dict:
    current = load_evidence(Path(state["path"]), state["sha256"])
    if current != state:
        raise FreezeError("aggregate evidence identity/scope changed during execution")
    return current


def evidence_counts(result: dict) -> dict:
    native = result.get("native") or {}
    mixed = result.get("mixed") or {}
    counts = {
        "native_matrix_cases": len(native.get("cases") or {}),
        "mixed_matrix_cases": len(mixed.get("cases") or {}),
        "native_mixed_comparison_pairs": len(result.get("comparisons") or {}),
        "native_cache_repeats": len(native.get("cache") or {}),
        "mixed_cache_repeats": len(mixed.get("cache") or {}),
        "native_fail_closed_rejections": len(native.get("bad_media") or {}),
        "mixed_fail_closed_rejections": len(mixed.get("bad_media") or {}),
    }
    counts["matrix_requests_native_and_mixed"] = (
        counts["native_matrix_cases"] + counts["mixed_matrix_cases"]
    )
    counts["cache_repeat_requests"] = (
        counts["native_cache_repeats"] + counts["mixed_cache_repeats"]
    )
    counts["fail_closed_rejections"] = (
        counts["native_fail_closed_rejections"] + counts["mixed_fail_closed_rejections"]
    )
    counts["http_requests_including_cache_and_rejections"] = (
        counts["matrix_requests_native_and_mixed"]
        + counts["cache_repeat_requests"] + counts["fail_closed_rejections"]
    )
    return counts


def validate_complete_pass(cell: dict) -> None:
    alias = cell["profile"]
    expected_bad = 2 if alias == "kimi26" else 1
    counts = evidence_counts(cell)
    expected = {
        "native_matrix_cases": 4, "mixed_matrix_cases": 4,
        "native_mixed_comparison_pairs": 4,
        "native_cache_repeats": 1, "mixed_cache_repeats": 1,
        "native_fail_closed_rejections": expected_bad,
        "mixed_fail_closed_rejections": expected_bad,
        "matrix_requests_native_and_mixed": 8, "cache_repeat_requests": 2,
        "fail_closed_rejections": 2 * expected_bad,
        "http_requests_including_cache_and_rejections": 10 + 2 * expected_bad,
    }
    if counts != expected:
        raise SchemaError(f"incomplete F9 native/mixed/media/cache/400 evidence: {counts}")
    if cell.get("native", {}).get("status") != "PASS" or cell.get(
        "mixed", {}
    ).get("status") != "PASS":
        raise SchemaError("PASS cell lacks native/mixed PASS evidence")
    for comparison in cell["comparisons"].values():
        if not (
            comparison.get("processed_prompt_ids_equal")
            and comparison.get("output_ids_equal")
            and comparison.get("restored_text_equal")
        ):
            raise SchemaError("PASS cell contains a failed native/mixed comparison")


def validate_cell_report(
    cell: dict, report_path: Path, expected_evidence: dict | None = None,
    require_exists: bool = True,
) -> None:
    path = report_path.resolve(strict=require_exists)
    if (
        cell.get("schema") != CELL_SCHEMA
        or cell.get("status") not in {"PASS", "FAILED"}
        or cell.get("profile") not in ALIASES
        or cell.get("backend") not in BACKENDS
        or cell.get("feature") != "F9"
        or type(cell.get("attempt")) is not int
        or cell["attempt"] < 1
    ):
        raise SchemaError("execution-cell schema/status/profile/backend/F9/attempt mismatch")
    try:
        run_dir = Path(cell["run_dir"]).resolve(strict=True)
    except (KeyError, OSError, TypeError) as error:
        raise SchemaError(f"invalid execution-cell run_dir: {error}") from error
    if run_dir != path.parent:
        raise SchemaError("run_dir must equal the execution-cell report parent")
    freeze = cell.get("source_freeze")
    if not isinstance(freeze, dict) or set(freeze) != {"id", "path", "sha256"}:
        raise SchemaError("source_freeze must contain exactly id/path/sha256")
    if not isinstance(freeze["id"], str) or not freeze["id"] or not isinstance(
        freeze["path"], str
    ) or not freeze["path"]:
        raise SchemaError("invalid source-freeze id/path")
    try:
        evidence_sha = _sha(cell.get("evidence_sha256"), "cell evidence_sha256")
        _sha(freeze["sha256"], "cell source_freeze.sha256")
    except FreezeError as error:
        raise SchemaError(str(error)) from error
    if not isinstance(cell.get("evidence"), str) or not isinstance(
        cell.get("scope"), str
    ) or not cell["scope"]:
        raise SchemaError("cell evidence path/scope is missing")
    if Path(cell["evidence"]).resolve() == path:
        raise SchemaError("cell_report must differ from aggregate evidence")
    execution = cell.get("execution_report")
    if cell["status"] == "PASS" and not isinstance(execution, dict):
        raise SchemaError("PASS cell lacks its underlying execution report binding")
    if execution is not None:
        if not isinstance(execution, dict) or set(execution) != {"path", "sha256"}:
            raise SchemaError("execution_report must contain exactly path/sha256")
        raw_path = Path(execution["path"]).resolve(strict=True)
        if raw_path.parent != run_dir or raw_path == path or raw_path == Path(cell["evidence"]).resolve():
            raise SchemaError("underlying execution report path is invalid")
        try:
            _sha(execution["sha256"], "execution_report.sha256")
        except FreezeError as error:
            raise SchemaError(str(error)) from error
        if sha256_file(raw_path) != execution["sha256"]:
            raise SchemaError("underlying execution report hash changed")
    if expected_evidence is not None:
        expected = {
            "evidence": expected_evidence["path"],
            "evidence_sha256": expected_evidence["sha256"],
            "scope": expected_evidence["scope"],
        }
        actual = {key: cell.get(key) for key in expected}
        if actual != expected:
            raise SchemaError(f"aggregate evidence rebinding is forbidden: {actual} != {expected}")
    if cell["status"] == "PASS":
        validate_complete_pass(cell)


def atomic_write_new(path: Path, payload: bytes) -> None:
    path = path.resolve(strict=False)
    if path.exists():
        raise AttemptExists(f"execution-cell report already exists: {path}")
    if not path.parent.is_dir():
        raise AttemptExists(f"execution-cell parent is unavailable: {path.parent}")
    temporary = path.parent / f".{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}"
    descriptor = None
    try:
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = None
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError as error:
            raise AttemptExists(f"refusing to overwrite execution-cell report: {path}") from error
        os.unlink(temporary)
        try:
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        except OSError:
            # The hard-link publication itself is already atomic and no-overwrite.
            pass
    finally:
        if descriptor is not None:
            os.close(descriptor)
        if temporary.exists():
            temporary.unlink()


def _error_record(error: BaseException) -> dict:
    return {
        "type": f"{type(error).__module__}.{type(error).__name__}",
        "message": str(error), "traceback": traceback.format_exc(),
    }


def run_f9(
    profile: str, backend: str, attempt: int, *,
    freeze_path: Path, freeze_id: str, freeze_sha256: str,
    evidence_path: Path = DEFAULT_EVIDENCE, evidence_sha256: str | None = None,
    output_root: Path = DEFAULT_OUTPUT_ROOT, runner=None,
) -> dict:
    if profile not in ALIASES or backend not in BACKENDS:
        raise F9Error("unsupported Kimi profile/backend")
    if type(attempt) is not int or attempt < 1:
        raise F9Error("attempt must be a positive integer")
    freeze = load_freeze(freeze_path, freeze_id, freeze_sha256)
    evidence = load_evidence(evidence_path, evidence_sha256)
    output_root = Path(output_root).resolve(strict=False)
    run_dir = output_root / profile / "runs" / f"{backend}-attempt{attempt}"
    cell_path = run_dir / "f9-execution-cell.json"
    raw_path = run_dir / "report.json"
    if run_dir.exists() or cell_path.exists():
        raise AttemptExists(f"fresh F9 attempt already exists: {run_dir}")
    if cell_path.resolve(strict=False) == Path(evidence["path"]):
        raise AttemptExists("execution-cell path must differ from aggregate evidence")
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    profile_object = driver.PROFILES[ALIASES[profile]]
    execute = driver.run_pair if runner is None else runner
    result = None
    execution_error = None
    previous_output = driver.LARGE_ARTIFACTS
    driver.LARGE_ARTIFACTS = output_root
    try:
        result = execute(profile_object, backend, attempt)
    except Exception as error:  # Preserve a FAILED cell if the driver raises out.
        execution_error = _error_record(error)
    finally:
        driver.LARGE_ARTIFACTS = previous_output
    if not run_dir.exists():
        run_dir.mkdir(parents=True, exist_ok=False)
    run_dir = run_dir.resolve(strict=True)
    if result is not None:
        if not isinstance(result, dict):
            execution_error = {
                "type": "builtins.TypeError", "message": "run_pair returned a non-object",
            }
            result = None
        elif Path(result["run_dir"]).resolve(strict=True) != run_dir:
            raise AttemptExists("underlying driver run_dir differs from fresh F9 attempt")
    post_errors = []
    post_sources = None
    post_evidence = None
    for label, validate in (("source_freeze", lambda: revalidate_freeze(freeze)),
                            ("aggregate_evidence", lambda: revalidate_evidence(evidence))):
        try:
            value = validate()
            if label == "source_freeze":
                post_sources = value
            else:
                post_evidence = value
        except Exception as error:
            post_errors.append({"stage": label, **_error_record(error)})
    if execution_error is not None:
        post_errors.append({"stage": "execution", **execution_error})
    base = copy.deepcopy(result) if isinstance(result, dict) else {}
    result_pass = isinstance(result, dict) and result.get("status") == "PASS"
    status = "PASS" if result_pass and not post_errors else "FAILED"
    cell = {
        **base,
        "schema": CELL_SCHEMA, "status": status, "profile": profile,
        "canonical_profile": ALIASES[profile], "backend": backend,
        "feature": "F9", "attempt": attempt, "run_dir": str(run_dir),
        "source_freeze": copy.deepcopy(freeze["reference"]),
        "evidence": evidence["path"], "evidence_sha256": evidence["sha256"],
        "scope": evidence["scope"], "evidence_counts": evidence_counts(base),
        "freeze_validation": {
            "pre": freeze["validation"], "post": post_sources,
            "post_errors": post_errors,
        },
        "aggregate_evidence_validation": {
            "pre": evidence, "post": post_evidence,
            "post_rebinding_permitted": False,
        },
        "predecoded_video_scope_preserved": True,
        "encoded_video_decoding_claimed": False,
    }
    if raw_path.exists():
        cell["execution_report"] = {
            "path": str(raw_path.resolve(strict=True)),
            "sha256": sha256_file(raw_path),
        }
    if cell_path.resolve(strict=False) == Path(cell["evidence"]):
        raise AttemptExists("execution-cell and aggregate evidence paths collide")
    validate_cell_report(cell, cell_path, require_exists=False)
    atomic_write_new(cell_path, canonical_json(cell))
    validate_cell_report(cell, cell_path, evidence)
    return cell


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run",))
    parser.add_argument("--profile", choices=(*ALIASES, "all"), required=True)
    parser.add_argument("--backend", choices=(*BACKENDS, "all"), required=True)
    parser.add_argument("--attempt", type=int, required=True)
    parser.add_argument("--freeze", type=Path,
                        default=os.environ.get("P4_F9_SOURCE_FREEZE"))
    parser.add_argument("--freeze-id", default=os.environ.get("P4_F9_SOURCE_FREEZE_ID"))
    parser.add_argument("--freeze-sha256",
                        default=os.environ.get("P4_F9_SOURCE_FREEZE_SHA256"))
    parser.add_argument("--evidence", type=Path,
                        default=Path(os.environ.get("P4_KIMI_F9_EVIDENCE", DEFAULT_EVIDENCE)))
    parser.add_argument("--evidence-sha256",
                        default=os.environ.get("P4_KIMI_F9_EVIDENCE_SHA256"))
    parser.add_argument("--output-root", type=Path,
                        default=Path(os.environ.get(
                            "P4_KIMI_F9_OUTPUT_ROOT", DEFAULT_OUTPUT_ROOT
                        )))
    args = parser.parse_args(argv)
    if not args.freeze or not args.freeze_id or not args.freeze_sha256:
        parser.error(
            "freeze path/id/SHA256 are required via CLI or P4_F9_SOURCE_FREEZE[_ID/_SHA256]"
        )
    profiles = list(ALIASES) if args.profile == "all" else [args.profile]
    backends = list(BACKENDS) if args.backend == "all" else [args.backend]
    failed = False
    try:
        for profile in profiles:
            for backend in backends:
                cell = run_f9(
                    profile, backend, args.attempt,
                    freeze_path=args.freeze, freeze_id=args.freeze_id,
                    freeze_sha256=args.freeze_sha256, evidence_path=args.evidence,
                    evidence_sha256=args.evidence_sha256, output_root=args.output_root,
                )
                failed |= cell["status"] != "PASS"
                print(json.dumps({
                    "profile": profile, "backend": backend, "feature": "F9",
                    "status": cell["status"],
                    "report": str(Path(cell["run_dir"]) / "f9-execution-cell.json"),
                    "source_freeze": cell["source_freeze"],
                    "evidence_sha256": cell["evidence_sha256"],
                }, sort_keys=True), flush=True)
    except (F9Error, OSError) as error:
        print(f"F9 execution rejected: {error}", file=sys.stderr)
        return 2
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
