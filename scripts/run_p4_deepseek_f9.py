#!/usr/bin/env python3
"""Freeze-aware, no-overwrite F9 launcher for fresh DeepSeek-V4.1 HTTP cells.

This launcher does not build or publish a source freeze and never invokes the
legacy inline run_pair/report aggregator. The caller supplies an exact published
scheme3 source-freeze identity through CLI flags or environment variables.
Every listed source is recomputed before execution and again before any PASS
report can be published.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import dataclasses
import fcntl
import hashlib
import json
import os
import re
import sys
import tempfile
import traceback
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import run_p4_deepseek_http as legacy
from mixed_tokenizer.codec import canonical_json

SCHEMA = "scheme3-nine-model-p4-f9-execution-cell-v1"
FREEZE_SCHEMA = "scheme3-nine-model-p4-source-freeze-v1"
PROFILE = "deepseek41"
FEATURE = "F9"
FLOW_KEYS = ("plain", "stream", "guided_plain", "guided_stream", "repeat_request")
ENV_PREFIX = "P4_DEEPSEEK_F9_"
DEFAULT_OUTPUT_ROOT = ROOT / "verification/evidence/deepseek-http-f9"
DEFAULT_LOCK_PATH = Path("/tmp/scheme3-p4-http.lock")
EVIDENCE_REPOSITORY_PATH = "verification/reports/nine-model-p4/deepseek-http-v1.json"
EVIDENCE_PATH = ROOT / EVIDENCE_REPOSITORY_PATH
MAX_FREEZE_BYTES = 4 * 1024 * 1024
SHA256_RE = re.compile(r"[0-9a-f]{64}")

# Exact canonical names from aggregator-implementation-v1.json, plus this new
# launcher and the original DeepSeek HTTP byte/media/build binding sources.
REQUIRED_FROZEN_SOURCES = frozenset({
    "../llguidance/Cargo.lock",
    "../llguidance/parser/src/scheme3.rs",
    "../llguidance/parser/src/scheme3/wire.rs",
    "../llguidance/rust-toolchain.toml",
    "../vllm/vllm/config/reasoning.py",
    "../vllm/vllm/platforms/cpu.py",
    "../vllm/vllm/v1/structured_output/backend_guidance.py",
    "../vllm/vllm/v1/structured_output/backend_xgrammar.py",
    "../vllm/vllm/v1/worker/cpu_model_runner.py",
    "../vllm/vllm/v1/worker/gpu_model_runner.py",
    "scripts/p4_deepseek_http_runtime.py",
    "scripts/run_p4_deepseek_http.py",
    "scripts/run_p4_deepseek_f9.py",
    "src/mixed_tokenizer/build.py",
    "src/mixed_tokenizer/frontend.py",
    "src/mixed_tokenizer/media.py",
    "src/mixed_tokenizer/runtime.py",
    "src/mixed_tokenizer/transport.py",
    "src/mixed_tokenizer/vllm_reasoning.py",
})


class FreezeError(RuntimeError):
    """A missing, malformed, stale, or drifting source freeze."""


class EvidenceBindingError(RuntimeError):
    """A missing, malformed, or drifting DeepSeek total evidence binding."""


@dataclasses.dataclass(frozen=True)
class FreezeReference:
    id: str
    path: Path
    sha256: str
    sources_sha256: dict[str, str]

    def cell_binding(self) -> dict:
        # Exact key contract required by the strict aggregator.
        return {
            "id": self.id,
            "path": str(self.path),
            "sha256": self.sha256,
        }


@dataclasses.dataclass(frozen=True)
class EvidenceBinding:
    evidence: str
    absolute_path: Path
    evidence_sha256: str
    scope: str

    def cell_fields(self) -> dict:
        return {
            "evidence": self.evidence,
            "evidence_sha256": self.evidence_sha256,
            "scope": copy.deepcopy(self.scope),
        }


def read_evidence_binding(path: Path = EVIDENCE_PATH) -> EvidenceBinding:
    path = path.resolve()
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise EvidenceBindingError(f"total evidence is missing or unreadable: {error}") from error
    try:
        document = json.loads(raw, object_pairs_hook=_no_duplicate_object)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise EvidenceBindingError(f"invalid total evidence JSON: {error}") from error
    if not isinstance(document, dict) or document.get("status") != "PASS":
        raise EvidenceBindingError("DeepSeek total evidence must be a PASS JSON object")
    scope = document.get("scope")
    if not isinstance(scope, str) or not scope:
        raise EvidenceBindingError("DeepSeek total evidence requires a non-empty scope string")
    try:
        repository_path = path.relative_to(ROOT).as_posix()
    except ValueError as error:
        raise EvidenceBindingError("total evidence must be inside the repository") from error
    if repository_path != EVIDENCE_REPOSITORY_PATH:
        raise EvidenceBindingError(
            f"total evidence path must be exactly {EVIDENCE_REPOSITORY_PATH}"
        )
    return EvidenceBinding(
        repository_path, path, hashlib.sha256(raw).hexdigest(), copy.deepcopy(scope)
    )


def verify_evidence_binding(reference: EvidenceBinding) -> None:
    current = read_evidence_binding(reference.absolute_path)
    if current.cell_fields() != reference.cell_fields():
        raise EvidenceBindingError(
            "DeepSeek total evidence path/SHA256/scope drifted; refusing to rebind the cell"
        )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _no_duplicate_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _load_json(raw: bytes) -> dict:
    try:
        value = json.loads(raw, object_pairs_hook=_no_duplicate_object)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise FreezeError(f"invalid source-freeze JSON: {error}") from error
    if not isinstance(value, dict):
        raise FreezeError("source freeze must be a JSON object")
    return value


def resolve_repo_path(value: str | os.PathLike) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def validate_source_name(name: str) -> None:
    if (
        not isinstance(name, str)
        or not name
        or "\\" in name
        or name.startswith("/")
        or PurePosixPath(name).as_posix() != name
    ):
        raise FreezeError(f"unsafe or non-canonical source name: {name!r}")
    parts = PurePosixPath(name).parts
    if name.startswith(("../vllm/", "../llguidance/")):
        tail = parts[2:]
        if not tail or any(part in {"", ".", ".."} for part in tail):
            raise FreezeError(f"unsafe external source name: {name}")
        return
    if any(part in {"", ".", ".."} for part in parts):
        raise FreezeError(f"source traversal is forbidden: {name}")
    if not name.startswith(("scripts/", "src/mixed_tokenizer/", "tests/")):
        raise FreezeError(f"source root is not allowed by the freeze schema: {name}")


def source_path(name: str, root: Path = ROOT) -> Path:
    validate_source_name(name)
    if name.startswith("../vllm/"):
        allowed_root = root / "../vllm"
    elif name.startswith("../llguidance/"):
        allowed_root = root / "../llguidance"
    else:
        allowed_root = root
    # Resolve existing symlinks (and missing leaf paths) before containment.
    # Lexical validation alone would allow an in-root symlink to escape the
    # reviewed checkout. Returning the checked resolved path also preserves the
    # launcher's prior behavior and avoids reopening an unchecked symlink route.
    unresolved = root / Path(name)
    resolved = unresolved.resolve(strict=False)
    reviewed_root = allowed_root.resolve(strict=False)
    if resolved != reviewed_root and reviewed_root not in resolved.parents:
        raise FreezeError(f"source resolves outside its reviewed root: {name}")
    return resolved


def _read_freeze(path: Path) -> tuple[bytes, dict]:
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise FreezeError(f"source freeze is missing or unreadable: {path}: {error}") from error
    if len(raw) > MAX_FREEZE_BYTES:
        raise FreezeError("source freeze exceeds the bounded manifest size")
    return raw, _load_json(raw)


def read_freeze_reference(
    expected_id: str,
    path_value: str | os.PathLike,
    expected_sha256: str,
) -> FreezeReference:
    path = resolve_repo_path(path_value)
    expected_sha256 = expected_sha256.lower()
    if not isinstance(expected_id, str) or not expected_id or len(expected_id) > 256:
        raise FreezeError("freeze id must be a non-empty bounded string")
    if SHA256_RE.fullmatch(expected_sha256) is None:
        raise FreezeError("freeze sha256 must be exactly 64 lowercase hexadecimal digits")
    raw, document = _read_freeze(path)
    actual_sha256 = hashlib.sha256(raw).hexdigest()
    if actual_sha256 != expected_sha256:
        raise FreezeError(
            f"source-freeze digest mismatch: expected {expected_sha256}, got {actual_sha256}"
        )
    if document.get("schema") != FREEZE_SCHEMA:
        raise FreezeError(
            f"source-freeze schema must be {FREEZE_SCHEMA}, got {document.get('schema')!r}"
        )
    if document.get("id") != expected_id:
        raise FreezeError("CLI/environment freeze id does not match the manifest")
    sources = document.get("sources_sha256")
    if not isinstance(sources, dict) or not sources:
        raise FreezeError("source freeze requires a non-empty sources_sha256 object")
    normalized = {}
    for name, expected in sources.items():
        validate_source_name(name)
        if not isinstance(expected, str) or SHA256_RE.fullmatch(expected) is None:
            raise FreezeError(f"invalid source hash for {name}")
        normalized[name] = expected
    missing = sorted(REQUIRED_FROZEN_SOURCES - normalized.keys())
    if missing:
        raise FreezeError(f"source freeze is missing required F9 sources: {missing}")
    return FreezeReference(expected_id, path, expected_sha256, normalized)


def verify_current_sources(reference: FreezeReference, root: Path = ROOT) -> dict[str, str]:
    # Re-read the manifest too: replacing it after the pre-check is drift even if
    # every source happened to remain unchanged.
    reread = read_freeze_reference(reference.id, reference.path, reference.sha256)
    if reread.sources_sha256 != reference.sources_sha256:
        raise FreezeError("source-freeze source map changed between checks")
    actual = {}
    drift = []
    for name in sorted(reference.sources_sha256):
        path = source_path(name, root)
        try:
            observed = sha256(path)
        except OSError as error:
            observed = f"MISSING:{error}"
        actual[name] = observed
        expected = reference.sources_sha256[name]
        if observed != expected:
            drift.append({"name": name, "expected": expected, "actual": observed})
    if drift:
        raise FreezeError("frozen source drift: " + json.dumps(drift, sort_keys=True))
    return actual


def resolve_output_root(value: str | os.PathLike) -> Path:
    return resolve_repo_path(value)


def reserve_attempt(output_root: Path, backend: str, attempt: int) -> Path:
    run_dir = output_root / backend / f"attempt-{attempt}"
    if run_dir.exists() or run_dir.is_symlink():
        raise FileExistsError(f"attempt directory already exists: {run_dir}")
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    # exist_ok=False is the no-overwrite reservation; no reset/rmtree is used.
    run_dir.mkdir(exist_ok=False)
    return run_dir.resolve()


def publish_no_overwrite(path: Path, content: bytes) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"refusing to overwrite report: {path}")
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False
        ) as stream:
            temporary_name = stream.name
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        # Atomic same-filesystem publication with link(2) EEXIST semantics.
        os.link(temporary_name, path)
        try:
            directory_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError:
            # Some DrvFs mounts do not support directory fsync. link(2) still
            # supplies the required atomic, no-overwrite publication operation.
            pass
    finally:
        if temporary_name is not None:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass


@contextlib.contextmanager
def exclusive_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _assert_native_mixed_parity(native: dict, mixed: dict, mixed_media: dict) -> None:
    # Preserve all original full-ID, restored-text, guided JSON, prompt, media,
    # cache, and malformed-media checks without invoking legacy run_pair (which
    # would publish an inline report before the post-freeze verification).
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(legacy.NATIVE_FIXTURE, local_files_only=True)
    original_prompt = mixed_media["prompt_binding"]["native_token_ids"]
    assert len(original_prompt) == 34 and original_prompt.count(129264) == 1
    expected_prompt = native["stream"]["prompt_token_ids"]
    assert len(expected_prompt) == 37 and expected_prompt.count(129264) == 4
    image_index = original_prompt.index(129264)
    assert expected_prompt[:image_index] == original_prompt[:image_index]
    assert expected_prompt[image_index:image_index + 4] == [129264] * 4
    assert expected_prompt[image_index + 4:] == original_prompt[image_index + 1:]
    assert mixed["stream"]["prompt_token_ids"] == expected_prompt
    configured_eos = json.loads((legacy.NATIVE_FIXTURE / "config.json").read_text())["eos_token_id"]
    for key in FLOW_KEYS:
        assert native[key]["output_ids"] == mixed[key]["output_ids"], key
        assert native[key]["restored_text"] == mixed[key]["restored_text"], key
        if key in {"plain", "repeat_request"}:
            assert len(native[key]["output_ids"]) == 12
        if key.startswith("guided_"):
            for mode, value in (("native", native[key]), ("mixed", mixed[key])):
                assert json.loads(value["restored_text"]) == {"city": "Paris"}
                content_ids = copy.deepcopy(value["output_ids"])
                if content_ids and content_ids[-1] == configured_eos:
                    content_ids.pop()
                assert tokenizer.decode(
                    content_ids, skip_special_tokens=False
                ) == value["restored_text"], (key, mode)
    for mode in (native, mixed):
        assert mode["status"] == "PASS"
        assert mode["image_forward_count"] >= 1
        assert mode["repeat_processor_vit_aligner_recompute_events"] == []
        assert any(event["hit"] for event in mode["repeat_cache_events"])
        assert mode["bad_media"]["status"] == 400
        assert mode["bad_media"]["processing_events_after_rejection"] == []


def _load_direct_binding(path: Path) -> dict:
    evidence = json.loads(path.read_text())
    if (
        evidence.get("status") != "PASS"
        or evidence.get("real_native_and_permuted_native_models") is not True
        or evidence.get("generic_qwen_substitute") is not False
    ):
        raise RuntimeError("direct native/permuted-native parity binding is not PASS")
    return {"path": str(path.resolve()), "sha256": sha256(path), "evidence": evidence}


def execute_cell(backend: str, run_dir: Path) -> dict:
    original_runs = legacy.RUNS
    # Keep generated sitecustomize files inside this fresh attempt rather than
    # resetting the runtime directories referenced by historical attempts.
    legacy.RUNS = run_dir / "runtime-evidence"
    try:
        native_media, mixed_media = legacy.media()
        native = legacy.run_mode("native", backend, run_dir, native_media, mixed_media)
        mixed = legacy.run_mode("mixed", backend, run_dir, native_media, mixed_media)
    finally:
        legacy.RUNS = original_runs
    _assert_native_mixed_parity(native, mixed, mixed_media)
    direct_binding = _load_direct_binding(original_runs / "parity.json")
    build_path = original_runs / "build.json"
    build_evidence = json.loads(build_path.read_text())
    if build_evidence.get("status") != "PASS":
        raise RuntimeError("original mixed build binding is not PASS")
    flows = {}
    full_ids = {}
    for key in FLOW_KEYS:
        n, m = native[key], mixed[key]
        flows[key] = {
            "output_ids_equal": n["output_ids"] == m["output_ids"],
            "restored_text_equal": n["restored_text"] == m["restored_text"],
        }
        full_ids[key] = {
            "output_ids": n["output_ids"],
            "restored_text_sha256": hashlib.sha256(n["restored_text"].encode()).hexdigest(),
            "native_prompt_token_ids": n["prompt_token_ids"],
            "mixed_prompt_token_ids": m["prompt_token_ids"],
            "native_original_token_ids_returned": n["original_token_ids_returned"],
            "mixed_original_token_ids_returned": m["original_token_ids_returned"],
        }
    cache = {}
    http400 = {}
    for name, value in (("native", native), ("mixed", mixed)):
        cache[name] = {
            "event_log_byte_offset_before_request": value["repeat_event_log_byte_offset_before_request"],
            "cache_events": value["repeat_cache_events"],
            "processor_vit_aligner_recompute_events": value["repeat_processor_vit_aligner_recompute_events"],
            "fresh_cache_hit": any(event["hit"] for event in value["repeat_cache_events"]),
        }
        http400[name] = copy.deepcopy(value["bad_media"])
    return {
        "native": native,
        "mixed": mixed,
        "native_mixed_plain_stream_guided_repeat_original_ids_and_text_equal": True,
        "plain_stream_guided_repeat": flows,
        "full_id_binding": full_ids,
        "media_binding": copy.deepcopy(mixed_media["prompt_binding"]),
        "cache_binding": cache,
        "http400_binding": http400,
        "direct_binding": direct_binding,
        "build_binding": {
            "path": str(build_path.resolve()),
            "sha256": sha256(build_path),
            "evidence": build_evidence,
        },
        "grammar_handle": legacy.grammar_handle(backend),
    }


def validate_execution_report(
    report: dict,
    report_path: Path | None = None,
    expected_evidence: EvidenceBinding | None = None,
) -> None:
    required = {
        "schema", "status", "profile", "backend", "feature", "attempt", "run_dir",
        "source_freeze", "evidence", "evidence_sha256", "scope",
    }
    if not required <= report.keys():
        raise ValueError(f"execution report is missing fields: {sorted(required - report.keys())}")
    if report["schema"] != SCHEMA or report["profile"] != PROFILE or report["feature"] != FEATURE:
        raise ValueError("execution report schema/profile/feature mismatch")
    if report["backend"] not in {"xgrammar", "guidance"}:
        raise ValueError("invalid execution backend")
    if type(report["attempt"]) is not int or report["attempt"] <= 0:
        raise ValueError("execution attempt must be a positive integer")
    run_dir = Path(report["run_dir"]).resolve()
    if run_dir.name != f"attempt-{report['attempt']}":
        raise ValueError("run_dir and positive attempt disagree")
    if report_path is not None and run_dir != report_path.parent.resolve():
        raise ValueError("run_dir must be the execution report's parent directory")
    if report_path is not None and report_path.resolve() == EVIDENCE_PATH.resolve():
        raise ValueError("cell report and DeepSeek total evidence must be different files")
    if report["evidence"] != EVIDENCE_REPOSITORY_PATH:
        raise ValueError("cell evidence must use the canonical DeepSeek total-evidence path")
    if SHA256_RE.fullmatch(report["evidence_sha256"]) is None:
        raise ValueError("invalid DeepSeek total-evidence SHA256")
    if not isinstance(report["scope"], str) or not report["scope"]:
        raise ValueError("cell scope must copy the non-empty DeepSeek total-evidence scope")
    if expected_evidence is not None:
        actual_fields = {
            key: report[key] for key in ("evidence", "evidence_sha256", "scope")
        }
        if actual_fields != expected_evidence.cell_fields():
            raise ValueError("cell report attempts to rebind DeepSeek evidence SHA256/scope/path")
    freeze = report["source_freeze"]
    if set(freeze) != {"id", "path", "sha256"}:
        raise ValueError("source_freeze must contain exactly id/path/sha256")
    if not isinstance(freeze["id"], str) or not freeze["id"]:
        raise ValueError("invalid report freeze id")
    if SHA256_RE.fullmatch(freeze["sha256"]) is None:
        raise ValueError("invalid report freeze digest")
    if report["status"] not in {"PASS", "FAILED"}:
        raise ValueError("invalid execution status")
    if report["status"] == "FAILED":
        return
    for key in (
        "native", "mixed", "plain_stream_guided_repeat", "full_id_binding",
        "media_binding", "cache_binding", "http400_binding", "direct_binding",
        "native_mixed_plain_stream_guided_repeat_original_ids_and_text_equal",
    ):
        if key not in report:
            raise ValueError(f"PASS report is missing original evidence binding: {key}")
    if report["native_mixed_plain_stream_guided_repeat_original_ids_and_text_equal"] is not True:
        raise ValueError("PASS report lacks full native/mixed parity")
    if set(report["plain_stream_guided_repeat"]) != set(FLOW_KEYS):
        raise ValueError("PASS report does not cover all original request flows")
    if set(report["full_id_binding"]) != set(FLOW_KEYS):
        raise ValueError("PASS report does not bind full IDs for every flow")
    if report["media_binding"].get("exact_original_id_match") is not True:
        raise ValueError("PASS report lacks exact original media/token-ID binding")
    if report["direct_binding"]["evidence"].get("status") != "PASS":
        raise ValueError("PASS report lacks direct real-model parity")
    for mode in ("native", "mixed"):
        if report[mode].get("status") != "PASS":
            raise ValueError(f"PASS report contains non-PASS {mode} execution")
        if report["cache_binding"][mode]["processor_vit_aligner_recompute_events"]:
            raise ValueError("PASS report contains repeat media recomputation")
        if report["cache_binding"][mode]["fresh_cache_hit"] is not True:
            raise ValueError("PASS report lacks a fresh repeat cache hit")
        bad = report["http400_binding"][mode]
        if bad["status"] != 400 or bad["processing_events_after_rejection"]:
            raise ValueError("PASS report lacks fail-closed malformed-media evidence")


def make_report(
    reference: FreezeReference,
    evidence_binding: EvidenceBinding,
    backend: str,
    attempt: int,
    run_dir: Path,
    pre_sources: dict[str, str],
    execution: dict | None,
    error: str | None,
    failure_traceback: str | None,
    post_error: str | None,
) -> dict:
    combined_error = error
    if post_error:
        combined_error = (
            f"post-execution source-freeze verification FAILED: {post_error}"
            if not combined_error
            else combined_error + f"; post-execution source-freeze verification FAILED: {post_error}"
        )
    report = {
        "schema": SCHEMA,
        "status": "FAILED" if combined_error else "PASS",
        "profile": PROFILE,
        "backend": backend,
        "feature": FEATURE,
        "attempt": attempt,
        "run_dir": str(run_dir.resolve()),
        "source_freeze": reference.cell_binding(),
        **evidence_binding.cell_fields(),
        "source_freeze_validation": {
            "pre": "PASS",
            "post": "FAILED" if post_error else "PASS",
            "pre_source_count": len(pre_sources),
            "pre_sources_sha256": pre_sources,
            "post_error": post_error,
        },
        "error": combined_error,
        "traceback": failure_traceback,
    }
    if execution:
        report.update(execution)
    return report


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--backend", required=True, choices=("xgrammar", "guidance"))
    result.add_argument("--attempt", required=True, type=int)
    result.add_argument("--freeze-id", default=os.environ.get(ENV_PREFIX + "FREEZE_ID"))
    result.add_argument("--freeze-path", default=os.environ.get(ENV_PREFIX + "FREEZE_PATH"))
    result.add_argument("--freeze-sha256", default=os.environ.get(ENV_PREFIX + "FREEZE_SHA256"))
    result.add_argument(
        "--output-root",
        default=os.environ.get(ENV_PREFIX + "OUTPUT_ROOT", str(DEFAULT_OUTPUT_ROOT)),
        help="Fresh cell root; /mnt/d/Constrained-Decoding/scheme3-outputs/p4-final is supported.",
    )
    result.add_argument(
        "--lock-path", default=os.environ.get(ENV_PREFIX + "LOCK_PATH", str(DEFAULT_LOCK_PATH))
    )
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if type(args.attempt) is not int or args.attempt <= 0:
        print(json.dumps({"status": "REFUSED", "error": "attempt must be a positive integer"}))
        return 2
    missing = [
        name for name in ("freeze_id", "freeze_path", "freeze_sha256")
        if not getattr(args, name)
    ]
    if missing:
        print(json.dumps({"status": "REFUSED", "error": f"missing freeze CLI/environment values: {missing}"}))
        return 2
    try:
        reference = read_freeze_reference(args.freeze_id, args.freeze_path, args.freeze_sha256)
        pre_sources = verify_current_sources(reference)
        evidence_binding = read_evidence_binding()
    except (FreezeError, EvidenceBindingError) as error:
        # No attempt directory, server, request, or output report is created.
        print(json.dumps({"status": "REFUSED", "phase": "pre-source-freeze/evidence", "error": str(error)}))
        return 2
    output_root = resolve_output_root(args.output_root)
    try:
        run_dir = reserve_attempt(output_root, args.backend, args.attempt)
    except OSError as error:
        print(json.dumps({"status": "REFUSED", "phase": "reserve-attempt", "error": str(error)}))
        return 2
    execution = None
    error_text = None
    failure_traceback = None
    try:
        with exclusive_lock(resolve_repo_path(args.lock_path)):
            execution = execute_cell(args.backend, run_dir)
    except Exception as error:
        error_text = repr(error)
        failure_traceback = traceback.format_exc()
    post_error = None
    post_errors = []
    try:
        verify_current_sources(reference)
    except Exception as error:
        post_errors.append("source freeze: " + repr(error))
    try:
        verify_evidence_binding(evidence_binding)
    except Exception as error:
        post_errors.append("total evidence: " + repr(error))
    if post_errors:
        post_error = "; ".join(post_errors)
    report = make_report(
        reference, evidence_binding, args.backend, args.attempt, run_dir, pre_sources,
        execution, error_text, failure_traceback, post_error,
    )
    report_path = run_dir / "report.json"
    try:
        validate_execution_report(report, report_path, evidence_binding)
        content = canonical_json(report)
        publish_no_overwrite(report_path, content)
        published = _load_json(report_path.read_bytes())
        validate_execution_report(published, report_path, evidence_binding)
        if canonical_json(published) != content:
            raise RuntimeError("published execution report bytes differ from the validated report")
    except Exception as error:
        print(json.dumps({"status": "REFUSED", "phase": "publish", "error": repr(error)}))
        return 2
    print(json.dumps({
        "status": report["status"], "report": str(report_path),
        "source_freeze": report["source_freeze"], "error": report["error"],
    }))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
