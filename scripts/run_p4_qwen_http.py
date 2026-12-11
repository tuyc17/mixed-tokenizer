#!/usr/bin/env python3
"""Isolated, profile-driven native/mixed Qwen P4 HTTP acceptance.

The native side uses existing chat-completions media content. The mixed side
uses existing completion media envelopes. No HTTP route or shared source is
modified. Random tiny MM weights are transformed by an invertible hidden-basis
permutation derived from the reviewed byte permutation, never mocked.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import os
import shutil
import shlex
import sys
import tempfile
import time
import traceback
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from build_p4_qwen_fixtures import PROFILES as FIXTURE_PROFILES
from build_p4_qwen_fixtures import output_dir as fixture_dir
from build_p4_qwen_fixtures import synthetic_inputs
from mixed_tokenizer.build import build_bundle, load_trusted_mapping
from mixed_tokenizer.codec import canonical_json
from mixed_tokenizer.deployment import build_tokenizer_deployment, verify_deployment
from mixed_tokenizer.frontend import (
    TrustedFrontend, TrustedOutputDecoder, serialize_envelope,
)
from mixed_tokenizer.grammar_build import build_profile
from mixed_tokenizer.grammar_options import frontend_options_from_vllm
from mixed_tokenizer.media import serialize_media_envelope, validate_video_metadata
from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.profiles import PROFILES as MODEL_PROFILES
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.service import service_environment
from mixed_tokenizer.transport import carrier_to_bytes, encode_envelope
from mixed_tokenizer.trusted_constraints import GrammarSpec, TrustedGrammarFactory
from run_task02_e2e import free_port, server
from p4_native_output import replay_native_openai

ARTIFACTS = ROOT / "artifacts" / "p4-qwen-http"
LARGE_ARTIFACTS = Path(os.environ.get(
    "P4_QWEN_LARGE_OUTPUT_ROOT",
    "/mnt/d/Constrained-Decoding/scheme3-outputs/p4-final",
))
FINAL_REPORT = ROOT / "verification" / "reports" / "nine-model-p4" / "qwen-http-v1.json"
LOCK = "/tmp/scheme3-p4-http.lock"
EXECUTION_CELL_SCHEMA = "scheme3-nine-model-p4-f9-execution-cell-v1"
SOURCE_FREEZE_SCHEMA = "scheme3-nine-model-p4-source-freeze-v1"
CELL_SCOPE = "P4 scoped native/mixed multimodal HTTP; final frozen-source aggregation pending"
REQUIRED_FREEZE_SOURCES = frozenset({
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
    "scripts/p4_kimi_http_runtime.py",
    "scripts/p4_minimax_http_runtime.py",
    "scripts/p4_native_output.py",
    "scripts/p4_qwen_http_runtime.py",
    "scripts/run_p4_deepseek_http.py",
    "scripts/run_p4_kimi_http.py",
    "scripts/run_p4_minimax_http.py",
    "scripts/run_p4_qwen_http.py",
    "src/mixed_tokenizer/runtime.py",
    "src/mixed_tokenizer/vllm_reasoning.py",
})
PROCESSOR_FILES = ("preprocessor_config.json", "video_preprocessor_config.json")
SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string", "enum": ["Paris"]}},
    "required": ["city"], "additionalProperties": False,
}
RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "p4_qwen_city", "strict": True, "schema": SCHEMA},
}
STOP_IDS = [248044, 248045, 248046, 248047]
TIMESTAMP_TEXT = "<0.0 seconds>"
TIMESTAMP_TEXTS = ("<0.0 seconds>", "<0.5 seconds>", "<1.0 seconds>")


def without_trailing_generation_eos(token_ids) -> list[int]:
    """Remove only terminal stop controls from an emitted-byte view."""
    result = list(token_ids)
    while result and result[-1] in STOP_IDS:
        result.pop()
    return result


@dataclass(frozen=True)
class Profile:
    name: str
    tag: str
    native: Path
    output: Path
    processor_source: Path


PROFILES = {
    "qwen38-27b-current": Profile(
        "qwen38-27b-current", "qwen38", fixture_dir(FIXTURE_PROFILES["qwen38-27b-current"]),
        ARTIFACTS / "qwen38", ROOT / "artifacts/p4-processors/qwen38-27b-current",
    ),
    "qwen36-27b": Profile(
        "qwen36-27b", "qwen36", fixture_dir(FIXTURE_PROFILES["qwen36-27b"]),
        ARTIFACTS / "qwen36", ROOT / "artifacts/p4-processors/qwen36-27b",
    ),
}


def reference_source(profile: Profile) -> Path:
    return ROOT.parent / "model-materials" / MODEL_PROFILES[profile.name].material_dir


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class SourceFreezeError(ValueError):
    """A published freeze or its current source bytes fail closed."""


@dataclass(frozen=True)
class SourceFreeze:
    reference: dict[str, str]
    sources_sha256: dict[str, str]
    root: Path


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise SourceFreezeError(f"duplicate JSON object key: {key}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise SourceFreezeError(f"nonstandard JSON number: {value}")


def _sha256_value(value: object, label: str) -> str:
    if not (
        isinstance(value, str)
        and len(value) == 64
        and set(value).issubset(frozenset("0123456789abcdef"))
    ):
        raise SourceFreezeError(f"{label}: expected lowercase SHA-256")
    return value


def _freeze_source_path(name: object, root: Path) -> tuple[str, Path]:
    if not isinstance(name, str) or not name:
        raise SourceFreezeError("freeze source name must be a nonempty string")
    relative = PurePosixPath(name)
    if relative.as_posix() != name or "\\" in name:
        raise SourceFreezeError(f"freeze source path is not canonical POSIX: {name!r}")
    if name.startswith("../vllm/"):
        external_root = "vllm"
        if relative.parts[:2] != ("..", "vllm") or ".." in relative.parts[2:]:
            raise SourceFreezeError(f"freeze external source escapes vllm root: {name}")
    elif name.startswith("../llguidance/"):
        external_root = "llguidance"
        if relative.parts[:2] != ("..", "llguidance") or ".." in relative.parts[2:]:
            raise SourceFreezeError(f"freeze external source escapes llguidance root: {name}")
    elif name.startswith(("scripts/", "src/mixed_tokenizer/", "tests/")):
        external_root = None
        if ".." in relative.parts:
            raise SourceFreezeError(f"freeze repository source escapes ROOT: {name}")
    else:
        raise SourceFreezeError(f"freeze source is outside the reviewed source roots: {name}")
    path = root / Path(name)
    allowed_root = root / f"../{external_root}" if external_root is not None else root
    resolved = path.resolve(strict=False)
    allowed = allowed_root.resolve(strict=False)
    if resolved != allowed and allowed not in resolved.parents:
        raise SourceFreezeError(f"freeze source resolves outside its reviewed root: {name}")
    return name, path


def load_source_freeze(reference: dict, *, root: Path | None = None) -> SourceFreeze:
    """Load an already-published manifest and recompute every declared source."""
    root = (ROOT if root is None else root).resolve()
    if not isinstance(reference, dict) or set(reference) != {"id", "path", "sha256"}:
        raise SourceFreezeError("source freeze reference requires exactly id/path/sha256")
    freeze_id = reference["id"]
    if not isinstance(freeze_id, str) or not freeze_id:
        raise SourceFreezeError("source freeze id must be nonempty")
    expected_manifest_sha = _sha256_value(reference["sha256"], "source_freeze.sha256")
    raw_path = reference["path"]
    if not isinstance(raw_path, str) or not raw_path:
        raise SourceFreezeError("source freeze path must be nonempty")
    manifest_path = Path(raw_path)
    if not manifest_path.is_absolute():
        manifest_path = root / manifest_path
    try:
        manifest_path = manifest_path.resolve(strict=True)
        if not manifest_path.is_file():
            raise SourceFreezeError(f"source freeze is not a regular file: {manifest_path}")
        manifest_bytes = manifest_path.read_bytes()
    except OSError as error:
        raise SourceFreezeError(f"source freeze unavailable: {manifest_path}: {error}") from error
    actual_manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    if actual_manifest_sha != expected_manifest_sha:
        raise SourceFreezeError(
            f"source freeze manifest SHA mismatch: {manifest_path}: "
            f"expected {expected_manifest_sha}, actual {actual_manifest_sha}"
        )
    try:
        manifest = json.loads(
            manifest_bytes.decode("utf-8"),
            object_pairs_hook=_unique_json_object,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeError, json.JSONDecodeError) as error:
        raise SourceFreezeError(f"invalid source freeze JSON: {manifest_path}: {error}") from error
    if not isinstance(manifest, dict):
        raise SourceFreezeError("source freeze manifest must be a JSON object")
    declared = manifest.get("sources_sha256")
    declared_keys = set(declared) if isinstance(declared, dict) else set()
    if (
        manifest.get("schema") != SOURCE_FREEZE_SCHEMA
        or manifest.get("id") != freeze_id
        or not isinstance(declared, dict)
        or not REQUIRED_FREEZE_SOURCES <= declared_keys
    ):
        missing = sorted(REQUIRED_FREEZE_SOURCES - declared_keys)
        raise SourceFreezeError(
            "source freeze schema/id/required-sources mismatch; "
            f"missing required sources: {missing}"
        )
    normalized_reference = {
        "id": freeze_id,
        "path": str(manifest_path),
        "sha256": actual_manifest_sha,
    }
    current = {}
    failures = []
    for raw_name, expected in declared.items():
        name, path = _freeze_source_path(raw_name, root)
        expected_sha = _sha256_value(expected, f"sources_sha256.{name}")
        try:
            resolved = path.resolve(strict=True)
            if not resolved.is_file():
                raise OSError("not a regular file")
            actual = sha256(resolved)
        except OSError as error:
            failures.append(f"{name}: unavailable: {error}")
            continue
        current[name] = actual
        if actual != expected_sha:
            failures.append(f"{name}: expected {expected_sha}, actual {actual}")
    if failures:
        raise SourceFreezeError("frozen source drift: " + "; ".join(failures))
    return SourceFreeze(normalized_reference, current, root)


def verify_source_freeze(freeze: SourceFreeze, *, phase: str) -> dict:
    """Re-read the pinned manifest and recompute all sources at a phase boundary."""
    loaded = load_source_freeze(freeze.reference, root=freeze.root)
    if loaded.reference != freeze.reference or loaded.sources_sha256 != freeze.sources_sha256:
        raise SourceFreezeError(f"{phase}: source freeze identity or declarations changed")
    return {
        "phase": phase,
        "status": "PASS",
        "source_freeze": dict(freeze.reference),
        "sources_sha256": dict(loaded.sources_sha256),
    }


def _execution_evidence(path: Path, *, expected_sha: str | None = None) -> dict:
    try:
        resolved = path.resolve(strict=True)
        if not resolved.is_file():
            raise OSError("not a regular file")
        actual = sha256(resolved)
    except OSError as error:
        raise SourceFreezeError(f"execution evidence unavailable: {path}: {error}") from error
    if expected_sha is not None and actual != expected_sha:
        raise SourceFreezeError(
            f"execution evidence drift: {resolved}: expected {expected_sha}, actual {actual}"
        )
    return {"path": str(resolved), "sha256": actual}


def validate_execution_cell_report(
    report: dict,
    report_path: Path,
    *,
    profile: Profile,
    backend: str,
    attempt: int,
    run_dir: Path,
    freeze: SourceFreeze,
    evidence: dict,
) -> None:
    """Validate the execution-time identity before any report state is published."""
    expected = {
        "schema": EXECUTION_CELL_SCHEMA,
        "profile": profile.name,
        "backend": backend,
        "feature": "F9",
        "attempt": attempt,
        "run_dir": str(run_dir),
        "source_freeze": freeze.reference,
        "evidence": evidence["path"],
        "evidence_sha256": evidence["sha256"],
        "scope": CELL_SCOPE,
    }
    if type(attempt) is not int or attempt < 1:
        raise SourceFreezeError("execution cell attempt must be a positive integer")
    for name, value in expected.items():
        if report.get(name) != value:
            raise SourceFreezeError(f"execution cell {name} binding mismatch")
    if report.get("status") not in {"RUNNING", "PASS", "FAILED"}:
        raise SourceFreezeError("execution cell status/schema mismatch")
    try:
        resolved_report = report_path.resolve(strict=False)
        resolved_run = run_dir.resolve(strict=True)
        # FAILED must remain publishable even if the bound evidence was deleted.
        resolved_evidence = Path(evidence["path"]).resolve(strict=False)
    except OSError as error:
        raise SourceFreezeError(f"execution cell path validation failed: {error}") from error
    if (
        resolved_report.parent != resolved_run
        or Path(report["run_dir"]).resolve(strict=False) != resolved_run
        or resolved_report == resolved_evidence
    ):
        raise SourceFreezeError("execution cell run_dir/evidence identity mismatch")
    if report["status"] == "PASS":
        if not {"native", "mixed", "media", "comparisons", "assertions"} <= set(report):
            raise SourceFreezeError("PASS execution cell lacks original HTTP evidence")
        if report.get("freeze_validation", {}).get("post_execution", {}).get("status") != "PASS":
            raise SourceFreezeError("PASS execution cell lacks post-execution freeze validation")
        if report.get("evidence_validation", {}).get("post_execution", {}).get("status") != "PASS":
            raise SourceFreezeError("PASS execution cell lacks post-execution evidence validation")


class ExecutionReportWriter:
    """Atomically publish a new attempt report and only advance its own state."""

    def __init__(self, path: Path, validator) -> None:
        self.path = path
        self.validator = validator
        self.current_sha = None
        self.current_inode = None

    def write(self, report: dict) -> None:
        self.validator(report)
        payload = canonical_json(report)
        if self.current_sha is not None:
            try:
                stat = self.path.stat()
                unchanged = (
                    (stat.st_dev, stat.st_ino) == self.current_inode
                    and sha256(self.path) == self.current_sha
                )
            except OSError:
                unchanged = False
            if not unchanged:
                raise FileExistsError(f"refusing to replace a changed execution report: {self.path}")
        descriptor, raw_temporary = tempfile.mkstemp(
            prefix=".report.", suffix=".tmp", dir=self.path.parent
        )
        temporary = Path(raw_temporary)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            if self.current_sha is None:
                # Hard-link publication is atomic and fails rather than overwriting.
                os.link(temporary, self.path)
            else:
                os.replace(temporary, self.path)
            directory = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            temporary.unlink(missing_ok=True)
        stat = self.path.stat()
        self.current_inode = (stat.st_dev, stat.st_ino)
        self.current_sha = hashlib.sha256(payload).hexdigest()


def tensor_sha(value) -> str:
    import torch
    return hashlib.sha256(
        value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def deterministic_permutation(profile_id: str) -> BytePermutation:
    domain = b"mixed-tokenizer/p4-qwen-http-v1\0" + profile_id.encode("ascii")
    table = bytes(sorted(
        range(256), key=lambda value: hashlib.sha256(domain + bytes([value])).digest()
    ))
    return BytePermutation(table)


def hidden_permutation(permutation: BytePermutation, width: int) -> list[int]:
    order = sorted(range(width), key=lambda value: (permutation.table[value], value))
    if sorted(order) != list(range(width)) or order == list(range(width)):
        raise AssertionError("hidden permutation must be a non-identity bijection")
    return order


def transform_state(state: dict, order: list[int]) -> tuple[dict, list[str]]:
    import torch
    index = torch.tensor(order, dtype=torch.long)
    inverse = [0] * len(order)
    for new, old in enumerate(order):
        inverse[old] = new
    inverse_index = torch.tensor(inverse, dtype=torch.long)
    columns = {"lm_head.weight", "model.language_model.embed_tokens.weight"}
    rows = {"model.visual.merger.linear_fc2.weight"}
    vector_rows = {"model.visual.merger.linear_fc2.bias"}
    for layer in range(4):
        prefix = f"model.language_model.layers.{layer}"
        columns.update({
            f"{prefix}.mlp.gate_proj.weight", f"{prefix}.mlp.up_proj.weight",
        })
        rows.add(f"{prefix}.mlp.down_proj.weight")
        vector_rows.update({
            f"{prefix}.input_layernorm.weight", f"{prefix}.post_attention_layernorm.weight",
        })
        if layer < 3:
            columns.update({
                f"{prefix}.linear_attn.in_proj_a.weight",
                f"{prefix}.linear_attn.in_proj_b.weight",
                f"{prefix}.linear_attn.in_proj_qkv.weight",
                f"{prefix}.linear_attn.in_proj_z.weight",
            })
            rows.add(f"{prefix}.linear_attn.out_proj.weight")
        else:
            columns.update({
                f"{prefix}.self_attn.q_proj.weight", f"{prefix}.self_attn.k_proj.weight",
                f"{prefix}.self_attn.v_proj.weight",
            })
            rows.add(f"{prefix}.self_attn.o_proj.weight")
    vector_rows.add("model.language_model.norm.weight")
    expected = columns | rows | vector_rows
    if not expected <= set(state):
        raise ValueError(f"native Qwen state is missing transform tensors: {sorted(expected - set(state))}")
    transformed = {}
    for name, value in state.items():
        if name in columns:
            # h'[j] = h[order[j]], so every hidden-channel column uses order.
            value = torch.index_select(value, 1, index)
        elif name in rows or name in vector_rows:
            value = torch.index_select(value, 0, index)
        transformed[name] = value.contiguous()
    for name in expected:
        value = transformed[name]
        dim = 1 if name in columns else 0
        restore_order = inverse
        restored = torch.index_select(value, dim, torch.tensor(restore_order, dtype=torch.long))
        if not torch.equal(restored, state[name]):
            raise AssertionError(f"non-invertible weight transform: {name}")
    return transformed, sorted(expected)


def _copy_new(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    shutil.copyfile(source, destination)


def build_fixture(profile: Profile) -> dict:
    if (profile.output / "build-manifest.json").exists():
        return json.loads((profile.output / "build-manifest.json").read_text())
    if profile.output.exists():
        raise FileExistsError(f"refusing to replace existing evidence: {profile.output}")
    profile.output.mkdir(parents=True)
    native_manifest = json.loads((profile.native / "sha256_manifest.json").read_text())
    native_files = {item["path"]: item["sha256"] for item in native_manifest["files"]}
    for name, expected in native_files.items():
        if sha256(profile.native / name) != expected:
            raise ValueError(f"native fixture hash mismatch: {name}")
    native_model = profile.output / "native-model"
    native_model.mkdir()
    for name in native_files:
        _copy_new(profile.native / name, native_model / name)
    for name in PROCESSOR_FILES:
        _copy_new(profile.processor_source / name, native_model / name)
    config = json.loads((profile.native / "config.json").read_text())
    if config.get("model_type") != "qwen3_5" or config.get("architectures") != ["Qwen3_5ForConditionalGeneration"]:
        raise ValueError("P4 HTTP requires the native MM Qwen fixture")
    permutation = deterministic_permutation(profile.name)
    bundle = profile.output / "trusted-bundle"
    build_bundle(reference_source(profile), bundle, permutation=permutation, model_profile=profile.name)
    artifact = bundle / "runtime/mixed_tokenizer.json"
    trusted_map = bundle / "trusted/byte_permutation.json"
    deployment = profile.output / "mixed-deployment"
    mixed_model = deployment / "model"
    mixed_model.mkdir(parents=True)
    for name in ("config.json", "generation_config.json", *PROCESSOR_FILES):
        _copy_new(native_model / name, mixed_model / name)
    from safetensors import safe_open
    from safetensors.torch import save_file
    with safe_open(str(profile.native / "model.safetensors"), framework="pt", device="cpu") as handle:
        state = {name: handle.get_tensor(name) for name in handle.keys()}
    order = hidden_permutation(permutation, config["text_config"]["hidden_size"])
    transformed, changed = transform_state(state, order)
    save_file(transformed, str(mixed_model / "model.safetensors"), metadata={"format": "pt"})
    build_tokenizer_deployment(artifact, deployment / "tokenizer")
    profile_evidence = build_profile(
        reference_source(profile), artifact, trusted_map, deployment / "tokenizer", model_profile=profile.name
    )
    runtime = MixedTokenizer.from_file(artifact)
    mapping = load_trusted_mapping(
        trusted_map, profile_id=runtime.profile_id, artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )
    frontend = TrustedFrontend(
        reference_source(profile), mapping, profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment, model_profile=profile.name,
    )
    from transformers import AutoTokenizer
    native_tokenizer = AutoTokenizer.from_pretrained(profile.native, local_files_only=True)
    timestamp_ids = {
        text: native_tokenizer(text, add_special_tokens=False).input_ids for text in TIMESTAMP_TEXTS
    }
    for text, ids in timestamp_ids.items():
        timestamp_envelope = serialize_envelope(frontend.prepare_text(text))
        if encode_envelope(timestamp_envelope, runtime) != ids:
            raise AssertionError("native/mixed fixed timestamp IDs differ")
    runtime_adapter = profile.output / "runtime-adapter"
    runtime_adapter.mkdir()
    (runtime_adapter / "sitecustomize.py").write_text(
        "from p4_qwen_http_runtime import install_runtime_adapters\n"
        "install_runtime_adapters()\n", encoding="utf-8"
    )
    launch = {
        "format": "p4-qwen-http-launch-v1", "profile": profile.name,
        "model": "model", "tokenizer": "tokenizer", "tokenizer_mode": "mixed_bytes",
        "native_weights_sha256": sha256(profile.native / "model.safetensors"),
        "mixed_weights_sha256": sha256(mixed_model / "model.safetensors"),
        "hidden_permutation_sha256": hashlib.sha256(bytes(order)).hexdigest(),
        "permutation_commitment": runtime.permutation_commitment,
        "timestamp_text": TIMESTAMP_TEXT, "timestamp_token_ids": timestamp_ids,
        "model_files_sha256": {
            path.name: sha256(path) for path in sorted(mixed_model.iterdir()) if path.is_file()
        },
    }
    (deployment / "launch.json").write_bytes(canonical_json(launch))
    manifest = {
        "format": "p4-qwen-http-build-v1", "profile": profile.name,
        "source_model": MODEL_PROFILES[profile.name].model_id,
        "source_revision": MODEL_PROFILES[profile.name].revision,
        "native_model": str(native_model), "mixed_deployment": str(deployment),
        "artifact": str(artifact), "trusted_map": str(trusted_map),
        "runtime_adapter": str(runtime_adapter), "launch": launch,
        "processor_sources_sha256": {
            name: sha256(profile.processor_source / name) for name in PROCESSOR_FILES
        },
        "tokenizer_deployment": verify_deployment(deployment / "tokenizer"),
        "grammar_profile": profile_evidence,
        "weight_transform": {
            "kind": "byte-permutation-derived invertible hidden-basis permutation",
            "changed_tensor_count": len(changed), "unchanged_tensor_count": len(state) - len(changed),
            "changed_tensors": changed,
            "native_tensor_sha256": {name: tensor_sha(state[name]) for name in changed},
            "mixed_tensor_sha256": {name: tensor_sha(transformed[name]) for name in changed},
            "native_weights_sha256": launch["native_weights_sha256"],
            "mixed_weights_sha256": launch["mixed_weights_sha256"],
            "parameter_count": sum(value.numel() for value in state.values()),
            "tensor_count": len(state), "hidden_permutation": order,
            "token_ids_permuted": False, "sampler_or_output_mocked": False,
        },
    }
    (profile.output / "build-manifest.json").write_bytes(canonical_json(manifest))
    return manifest


def verify_build(profile: Profile) -> dict:
    manifest = json.loads((profile.output / "build-manifest.json").read_text())
    launch = manifest["launch"]
    for name, expected in launch["model_files_sha256"].items():
        path = profile.output / "mixed-deployment/model" / name
        if sha256(path) != expected:
            raise ValueError(f"mixed model file hash mismatch: {name}")
    verify_deployment(profile.output / "mixed-deployment/tokenizer")
    from safetensors import safe_open
    with safe_open(str(profile.native / "model.safetensors"), framework="pt", device="cpu") as handle:
        native = {name: handle.get_tensor(name) for name in handle.keys()}
    with safe_open(str(profile.output / "mixed-deployment/model/model.safetensors"), framework="pt", device="cpu") as handle:
        mixed = {name: handle.get_tensor(name) for name in handle.keys()}
    import torch
    order = manifest["weight_transform"]["hidden_permutation"]
    changed = set(manifest["weight_transform"]["changed_tensors"])
    byte_changed = []
    for name in native:
        equal = torch.equal(native[name], mixed[name])
        if name not in changed and not equal:
            raise AssertionError(f"non-target tensor changed: {name}")
        if not equal:
            byte_changed.append(name)
    if not byte_changed:
        raise AssertionError("hidden-basis transform did not change any weights")
    manifest["weight_transform"]["byte_changed_tensor_count"] = len(byte_changed)
    manifest["weight_transform"]["byte_changed_tensors"] = byte_changed
    manifest["weight_transform"]["value_invariant_transform_targets"] = sorted(
        changed - set(byte_changed)
    )
    evidence = {"modalities": {}}
    hidden_values = {}
    logits_values = {}
    from collections import Counter
    from transformers import Qwen3_5ForConditionalGeneration
    config = json.loads((profile.native / "config.json").read_text())
    inputs_by_modality = synthetic_inputs(config)
    for mode, directory in (
        ("native", profile.native), ("mixed", profile.output / "mixed-deployment/model")
    ):
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            directory, local_files_only=True, dtype=torch.float32, attn_implementation="eager",
        ).eval()
        counts = Counter()
        handles = [
            model.model.visual.register_forward_hook(lambda *args: counts.update(visual=1)),
            model.model.visual.merger.register_forward_hook(lambda *args: counts.update(projector=1)),
        ]
        for modality, item in inputs_by_modality.items():
            before = counts.copy()
            kwargs = {
                "input_ids": item["input_ids"].unsqueeze(0),
                "attention_mask": torch.ones((1, len(item["input_ids"])), dtype=torch.long),
                "mm_token_type_ids": item["mm_token_type_ids"].unsqueeze(0),
                "use_cache": False, "return_dict": True, "output_hidden_states": True,
                "logits_to_keep": 1,
            }
            if modality == "image":
                kwargs.update(pixel_values=item["pixel_values"], image_grid_thw=item["grid_thw"])
            else:
                kwargs.update(pixel_values_videos=item["pixel_values"], video_grid_thw=item["grid_thw"])
            with torch.no_grad():
                output = model(**kwargs)
            hidden = output.hidden_states[-1]
            delta = counts - before
            if delta != Counter(visual=1, projector=1):
                raise AssertionError(f"real vision/projector execution mismatch: {mode}/{modality}: {delta}")
            if not torch.isfinite(hidden).all() or not torch.isfinite(output.logits).all():
                raise AssertionError(f"non-finite {mode}/{modality} forward output")
            hidden_values[modality, mode] = hidden
            logits_values[modality, mode] = output.logits
            evidence["modalities"].setdefault(modality, {})[mode] = {
                "shape": list(hidden.shape), "hidden_sha256": tensor_sha(hidden),
                "logits_sha256": tensor_sha(output.logits), "execution_counts": dict(delta),
            }
        for handle in handles:
            handle.remove()
        del model
    for modality, values in evidence["modalities"].items():
        native_hidden = hidden_values[modality, "native"]
        mixed_hidden = hidden_values[modality, "mixed"]
        native_logits = logits_values[modality, "native"]
        mixed_logits = logits_values[modality, "mixed"]
        hidden_difference = (native_hidden[..., order] - mixed_hidden).abs().max().item()
        logit_difference = (native_logits - mixed_logits).abs().max().item()
        values["max_abs_permuted_hidden_difference"] = hidden_difference
        values["max_abs_original_token_logit_difference"] = logit_difference
        torch.testing.assert_close(mixed_hidden, native_hidden[..., order], rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(mixed_logits, native_logits, rtol=1e-4, atol=1e-5)
    manifest["forward_evidence"] = evidence
    return manifest

def service_command(
    profile: Profile, mode: str, backend: str, port: int,
    source_freeze: dict | None = None,
) -> tuple[list[str], dict[str, str]]:
    launch = json.loads((profile.output / "mixed-deployment/launch.json").read_text())
    launch_timestamps = launch["timestamp_token_ids"]
    if not isinstance(launch_timestamps, dict):
        from transformers import AutoTokenizer
        native_tokenizer = AutoTokenizer.from_pretrained(profile.native, local_files_only=True)
        launch_timestamps = {
            text: native_tokenizer(text, add_special_tokens=False).input_ids for text in TIMESTAMP_TEXTS
        }
    environment = service_environment()
    environment.update({
        "VLLM_TARGET_DEVICE": "cpu", "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1",
        "P4_QWEN_TIMESTAMP_IDS": json.dumps(launch_timestamps, separators=(",", ":")),
        "P4_QWEN_HTTP": profile.name,
        "PYTHONPATH": os.pathsep.join([
            str(profile.output / "runtime-adapter"), str(ROOT / "scripts"), str(ROOT / "src"),
            environment.get("PYTHONPATH", ""),
        ]),
    })
    if source_freeze is not None:
        environment["P4_QWEN_SOURCE_FREEZE_JSON"] = json.dumps(
            source_freeze, sort_keys=True, separators=(",", ":")
        )
    if mode == "native":
        model = tokenizer = profile.output / "native-model"
        served = "qwen-native"
        environment["VLLM_PLUGINS"] = ""
    else:
        model, tokenizer = profile.output / "mixed-deployment/model", profile.output / "mixed-deployment/tokenizer"
        served = "mixed-tiny"
    command = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", str(model), "--tokenizer", str(tokenizer),
        "--served-model-name", served, "--host", "127.0.0.1", "--port", str(port),
        "--dtype", "bfloat16", "--max-model-len", "256", "--max-num-seqs", "1",
        "--max-num-batched-tokens", "256", "--enforce-eager",
        "--limit-mm-per-prompt", json.dumps({"image": 1, "video": 1}, separators=(",", ":")),
        "--generation-config", "vllm",
        "--mm-processor-kwargs", json.dumps({
            "images_kwargs": {"min_pixels": 1024, "max_pixels": 4096},
            "videos_kwargs": {"do_sample_frames": False, "cap_pixels_per_frame": False},
        }, separators=(",", ":")),
        "--media-io-kwargs", json.dumps({
            "video": {"num_frames": 2, "fps": 1, "total_num_frames": 2, "duration": 2},
        }, separators=(",", ":")),
        "--structured-outputs-config", json.dumps({"backend": backend, "disable_any_whitespace": True}, separators=(",", ":")),
    ]
    if mode == "mixed":
        command.extend([
            "--tokenizer-mode", "mixed_bytes", "--middleware",
            "mixed_tokenizer.service_guard.MixedRequestGuard",
        ])
    return command, environment


def _png_data(array: np.ndarray) -> str:
    import base64
    buffer = io.BytesIO()
    Image.fromarray(array, mode="RGB").save(buffer, format="PNG", optimize=False)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def prepare_qwen_media(frontend: TrustedFrontend, text: str, modality: str, media, metadata=None) -> dict:
    """Reuse generic trusted segmentation and strict v2 framing for Qwen controls."""
    from mixed_tokenizer.codec import encode_bytes
    if modality == "image":
        if not isinstance(media, Image.Image):
            raise TypeError("Qwen image input must be a PIL image")
        array = np.asarray(media.convert("RGB"), dtype=np.uint8)
        shape = list(array.shape)
        raw = array.tobytes(order="C")
        item = {"modality": "image", "shape": shape}
    else:
        if not isinstance(media, np.ndarray) or media.dtype != np.uint8 or media.ndim != 4 or media.shape[-1] != 3:
            raise ValueError("Qwen video input must be uint8 THWC RGB")
        array = np.ascontiguousarray(media)
        shape = list(array.shape)
        raw = array.tobytes(order="C")
        item = {"modality": "video", "shape": shape, "metadata": validate_video_metadata(metadata, shape)}
    item.update(data_b64=encode_bytes(raw), sha256=hashlib.sha256(raw).hexdigest())
    text_envelope = frontend.prepare_text(text)
    envelope = {**text_envelope, "format": "mixed-input-v2", "media": [item]}
    return envelope


def make_media_cases(profile: Profile, frontend: TrustedFrontend, runtime: MixedTokenizer) -> dict:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(profile.native, local_files_only=True)
    image_array = np.arange(64 * 64 * 3, dtype=np.uint8).reshape(64, 64, 3)
    image = Image.fromarray(image_array, mode="RGB")
    video_array = np.arange(2 * 64 * 64 * 3, dtype=np.uint8).reshape(2, 64, 64, 3)
    metadata = {
        "total_num_frames": 2, "fps": 1.0, "duration": 2.0,
        "frames_indices": [0, 1], "height": 64, "width": 64,
    }
    result = {}
    for modality in ("image", "video"):
        messages = [{
            "role": "user", "content": [{"type": modality}, {"type": "text", "text": "Describe."}],
        }]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        if modality == "image":
            content = [{
                "type": "image_url", "image_url": {"url": "data:image/png;base64," + _png_data(image_array)},
            }, {"type": "text", "text": "Describe."}]
            envelope = prepare_qwen_media(frontend, text, "image", image)
            raw = image_array.tobytes()
        else:
            content = [{
                "type": "video_url", "video_url": {"url": "data:video/jpeg;base64," + ",".join(_png_data(frame) for frame in video_array)},
            }, {"type": "text", "text": "Describe."}]
            envelope = prepare_qwen_media(frontend, text, "video", video_array, metadata)
            raw = video_array.tobytes()
        serialized = serialize_media_envelope(envelope)
        inner_payload = {key: value for key, value in envelope.items() if key != "media"}
        inner_payload["format"] = "mixed-input-v1"
        inner = serialize_envelope(inner_payload)
        result[modality] = {
            "messages": [{"role": "user", "content": content}],
            "native_prompt_text": text,
            "native_prompt_token_ids": tokenizer(text, add_special_tokens=False).input_ids,
            "mixed_envelope": serialized, "mixed_prompt_token_ids": encode_envelope(inner, runtime),
            "media_sha256": hashlib.sha256(raw).hexdigest(),
        }
    return result


def http_json(base: str, path: str, payload: dict) -> tuple[int, dict]:
    request = urllib.request.Request(
        base + path, data=canonical_json(payload), headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        body = error.read(4096).decode("utf-8", errors="replace")
        return error.code, {"error": body}


def http_stream(base: str, path: str, payload: dict) -> list[dict]:
    request = urllib.request.Request(
        base + path, data=canonical_json(payload | {"stream": True}),
        headers={"Content-Type": "application/json"},
    )
    events = []
    done = False
    with urllib.request.urlopen(request, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                done = True
                break
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError("server returned an SSE error")
            events.append(event)
    if not done:
        raise RuntimeError("SSE response is incomplete")
    return events


def read_events(path: Path, offset: int) -> tuple[int, list[dict]]:
    from p4_qwen_http_runtime import EVENT_PREFIX
    data = path.read_bytes()
    text = data[offset:].decode("utf-8", errors="replace")
    events = []
    for line in text.splitlines():
        position = line.find(EVENT_PREFIX)
        if position >= 0:
            try:
                events.append(json.loads(line[position + len(EVENT_PREFIX):]))
            except json.JSONDecodeError:
                pass
    return len(data), events


def _legacy_inverse_text(mapping, frames: list[str], *, stream: bool) -> str:
    """Independent old-path audit; never used as the restored user display."""
    if not stream:
        return mapping.restore(carrier_to_bytes("".join(frames))).decode("utf-8")
    decoder = TrustedOutputDecoder(mapping)
    return "".join(
        decoder.feed_bytes(carrier_to_bytes(frame)) for frame in frames
    ) + decoder.finish()


def execute_request(
    mode: str, base: str, media: dict, *, stream: bool, constrained: bool,
    grammar_handle: str | None, mapping: BytePermutation | None,
    reference_tokenizer,
) -> dict:
    if mode == "native":
        path = "/v1/chat/completions"
        payload = {
            "model": "qwen-native", "messages": media["messages"],
            "max_tokens": 24, "temperature": 0.0, "seed": 20261203,
            "return_token_ids": True, "return_prompt_token_ids": True, "skip_special_tokens": False,
            "stream": stream, "stream_options": {"include_usage": False},
        }
    else:
        path = "/v1/completions"
        payload = {
            "model": "mixed-tiny", "prompt": media["mixed_envelope"],
            "max_tokens": 24, "temperature": 0.0, "seed": 20261203,
            "return_token_ids": True, "skip_special_tokens": False,
            "stream": stream, "stream_options": {"include_usage": False},
        }
    if not stream:
        payload.pop("stream_options", None)
    if constrained:
        if mode == "native":
            payload["response_format"] = copy.deepcopy(RESPONSE_FORMAT)
            payload["structured_outputs"] = {
                "json": copy.deepcopy(SCHEMA), "disable_any_whitespace": True,
            }
        if mode == "mixed":
            if not grammar_handle:
                raise AssertionError("missing mixed grammar handle")
            payload["structured_outputs"] = {"serialized_grammar_handle": grammar_handle}
    response = None
    events = None
    if not stream:
        status, response = http_json(base, path, payload)
        if status != 200:
            raise RuntimeError(f"HTTP {status}: {response}")
    else:
        events = http_stream(base, path, payload)
    replay = replay_native_openai(
        reference_tokenizer, payload, mode=mode, stream=stream,
        response=response, events=events, request_id=f"p4-qwen-{mode}",
    )
    legacy_inverse = None
    if mode == "mixed":
        legacy_inverse = _legacy_inverse_text(
            mapping, [record["text"] for record in replay["events"]], stream=stream
        )
    return {
        "output_ids": replay["output_ids"],
        # Native chat keeps parsed content.  Mixed user text is native-ID display.
        "restored_text": (
            replay["response_text"] if mode == "native" else replay["native_text"]
        ),
        "native_display_text": replay["native_text"],
        "native_display_frames": replay["native_frames"],
        "native_display_contract": replay["native_display_contract"],
        "native_events": replay["events"],
        "legacy_inverse_text": legacy_inverse,
        "finish_reason": replay["finish_reason"],
        "stop_reason": replay["stop_reason"],
        "response_prompt_token_ids": replay["prompt_token_ids"],
    }

def malformed_media_request(mode: str, modality: str, media: dict) -> tuple[str, dict, str]:
    """Build one fail-closed negative without changing the valid request case."""
    if mode == "mixed":
        envelope = json.loads(media["mixed_envelope"].removeprefix("mixed-input-v2:"))
        envelope["media"][0]["sha256"] = "0" * 64
        payload = {
            "model": "mixed-tiny", "prompt": serialize_media_envelope(envelope),
            "max_tokens": 1, "temperature": 0.0,
        }
        return "/v1/completions", payload, "media_digest_mismatch"
    bad_messages = copy.deepcopy(media["messages"])
    url_key = modality + "_url"
    content = bad_messages[0]["content"][0][url_key]
    original = content["url"]
    prefix, _encoded = original.split(";base64,", 1)
    content["url"] = prefix + ";base64,!invalid"
    return "/v1/chat/completions", {
        "model": "qwen-native", "messages": bad_messages,
        "max_tokens": 1, "temperature": 0.0,
    }, "invalid_base64"


def execute_matrix(
    profile: Profile, mode: str, backend: str, log: Path,
    media_cases: dict, grammar_handle: str | None, mapping: BytePermutation | None,
    reference_tokenizer, source_freeze: SourceFreeze | None = None,
) -> dict:
    command, environment = service_command(
        profile, mode, backend, free_port(),
        None if source_freeze is None else source_freeze.reference,
    )
    if mode == "mixed":
        environment["MIXED_GRAMMAR_DIRECTORY"] = str(log.parent / "grammars")
    output = {"command": command, "cases": {}, "cache": {}, "bad_media": {}}
    with server(command, environment, log) as (base, _pid):
        _, startup_events = read_events(log, 0)
        if not any(event.get("kind") == "adapter_installed" for event in startup_events):
            raise AssertionError(f"runtime adapter was not installed: {mode}")
        if source_freeze is not None and not any(
            event.get("kind") == "adapter_installed"
            and event.get("source_freeze") == source_freeze.reference
            for event in startup_events
        ):
            raise AssertionError(f"runtime adapter freeze binding mismatch: {mode}")
        for modality, media in media_cases.items():
            for constrained in (False, True):
                label = "json" if constrained else "unconstrained"
                for stream in (False, True):
                    offset = log.stat().st_size if log.exists() else 0
                    case = execute_request(
                        mode, base, media, stream=stream, constrained=constrained,
                        grammar_handle=grammar_handle, mapping=mapping,
                        reference_tokenizer=reference_tokenizer,
                    )
                    new_offset, events = read_events(log, offset)
                    case["response_text"] = case["restored_text"]
                    case["oracle_text"] = reference_tokenizer.decode(case["output_ids"], skip_special_tokens=False)
                    emitted_ids = without_trailing_generation_eos(case["output_ids"]) if mode == "mixed" else list(case["output_ids"])
                    case["emitted_token_ids"] = emitted_ids
                    case["emitted_oracle_text"] = reference_tokenizer.decode(emitted_ids, skip_special_tokens=False)
                    if mode == "mixed" and case["legacy_inverse_text"] != case["emitted_oracle_text"]:
                        raise AssertionError(f"mixed emitted bytes did not restore original token text: {modality}/{label}/{stream}")
                    case["inverse_raw_audit_matches_emitted_oracle"] = (
                        mode != "mixed"
                        or case["legacy_inverse_text"] == case["emitted_oracle_text"]
                    )
                    case["restored_text"] = case["native_display_text"]
                    prompts = [event for event in events if event.get("kind") == "prompt"]
                    case.update({
                        "initial_prompt_token_ids": media[
                            "native_prompt_token_ids" if mode == "native" else "mixed_prompt_token_ids"
                        ],
                        "processed_prompt_token_ids": (prompts[-1].get("prompt_token_ids") if prompts else case.get("response_prompt_token_ids")),
                        "processor_calls": sum(event.get("kind") == "context_processor" for event in events),
                        "vision_calls": sum(event.get("kind") == "visual" for event in events),
                        "projector_calls": sum(event.get("kind") == "projector" for event in events),
                        "events": events, "log_offset": new_offset,
                    })
                    output["cases"][f"{modality}/{label}/{'stream' if stream else 'plain'}"] = case
                    (log.parent / f"{mode}-partial.json").write_bytes(canonical_json(output))
                    first_for_modality = not constrained and not stream
                    if case["processed_prompt_token_ids"] is None:
                        raise AssertionError(f"missing processed prompt evidence: {mode}/{modality}/{label}/{stream}")
                    if first_for_modality and case["processor_calls"] < 1:
                        raise AssertionError(f"real HF processor did not execute: {mode}/{modality}/{label}/{stream}")
                    if first_for_modality and (case["vision_calls"] < 1 or case["projector_calls"] < 1):
                        raise AssertionError(f"vision/projector did not execute: {mode}/{modality}/{label}/{stream}")
                    if constrained:
                        json_ids = without_trailing_generation_eos(case["output_ids"])
                        case["json_token_ids"] = json_ids
                        case["json_text"] = reference_tokenizer.decode(json_ids, skip_special_tokens=False)
                        if json.loads(case["json_text"]) != {"city": "Paris"}:
                            raise AssertionError(f"invalid constrained JSON: {mode}/{modality}/{stream}")
                    if not constrained and not stream:
                        repeat_offset = log.stat().st_size
                        repeated = execute_request(
                            mode, base, media, stream=False, constrained=False,
                            grammar_handle=grammar_handle, mapping=mapping,
                            reference_tokenizer=reference_tokenizer,
                        )
                        repeated["restored_text"] = repeated["native_display_text"]
                        _, repeat_events = read_events(log, repeat_offset)
                        processor_calls = sum(event.get("kind") == "context_processor" for event in repeat_events)
                        output["cache"][modality] = {
                            "output_ids_equal": repeated["output_ids"] == case["output_ids"],
                            "restored_text_equal": repeated["restored_text"] == case["restored_text"],
                            "repeat_processor_calls": processor_calls,
                            "repeat_vision_calls": sum(event.get("kind") == "visual" for event in repeat_events),
                        }
                        if repeated["output_ids"] != case["output_ids"] or repeated["restored_text"] != case["restored_text"]:
                            raise AssertionError(f"cache repeat changed output: {mode}/{modality}")
                        if processor_calls != 0:
                            raise AssertionError(f"identical media did not hit processor cache: {mode}/{modality}")
        for modality, media in media_cases.items():
            path, payload, negative = malformed_media_request(mode, modality, media)
            offset = log.stat().st_size if log.exists() else 0
            status, response = http_json(base, path, payload)
            _, negative_events = read_events(log, offset)
            processor_calls = sum(event.get("kind") == "context_processor" for event in negative_events)
            vision_calls = sum(event.get("kind") == "visual" for event in negative_events)
            output["bad_media"][modality] = {
                "negative": negative, "http_status": status, "response": response,
                "processor_calls": processor_calls, "vision_calls": vision_calls,
                "fail_closed": status == 400 and processor_calls == 0 and vision_calls == 0,
            }
            if status != 400 or processor_calls or vision_calls:
                raise AssertionError(
                    f"bad media did not fail closed before processing: {mode}/{modality}: "
                    f"status={status}, processor={processor_calls}, vision={vision_calls}"
                )
    return output

def _execute_pair_evidence(
    profile: Profile, backend: str, run_dir: Path, report: dict, freeze: SourceFreeze,
) -> None:
    """Execute the original real native/mixed HTTP evidence matrix unchanged."""
    artifact = profile.output / "trusted-bundle/runtime/mixed_tokenizer.json"
    trusted_map = profile.output / "trusted-bundle/trusted/byte_permutation.json"
    runtime = MixedTokenizer.from_file(artifact)
    mapping = load_trusted_mapping(
        trusted_map, profile_id=runtime.profile_id, artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )
    frontend = TrustedFrontend(
        reference_source(profile), mapping, profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment, model_profile=profile.name,
    )
    factory = TrustedGrammarFactory(
        source_dir=reference_source(profile), artifact=artifact, trusted_map=trusted_map,
        profile=profile.output / "mixed-deployment/tokenizer/grammar_profile.json",
        output_dir=run_dir / "grammars", backend=backend, model_profile=profile.name,
    )
    compiled = factory.response_format(RESPONSE_FORMAT)
    grammar_handle = compiled["handle"]
    expected_prefix = "mgram_" if backend == "xgrammar" else "lgram_"
    if not grammar_handle.startswith(expected_prefix):
        raise AssertionError(f"wrong grammar backend artifact: {grammar_handle}")
    report["grammar"] = compiled
    from transformers import AutoTokenizer
    native_for_timestamps = AutoTokenizer.from_pretrained(profile.native, local_files_only=True)
    timestamp_bindings = {text: native_for_timestamps(text, add_special_tokens=False).input_ids for text in TIMESTAMP_TEXTS}
    for text, ids in timestamp_bindings.items():
        encoded = encode_envelope(serialize_envelope(frontend.prepare_text(text)), runtime)
        if encoded != ids:
            raise AssertionError(f"native/mixed timestamp binding mismatch: {text}")
    report["timestamp_bindings"] = timestamp_bindings
    media_cases = make_media_cases(profile, frontend, runtime)
    from transformers import AutoTokenizer
    reference_tokenizer = AutoTokenizer.from_pretrained(profile.native, local_files_only=True)
    report["media"] = {
        modality: {"media_sha256": values["media_sha256"],
                   "native_prompt_token_ids": values["native_prompt_token_ids"],
                   "mixed_prompt_token_ids": values["mixed_prompt_token_ids"]}
        for modality, values in media_cases.items()
    }
    for values in media_cases.values():
        if values["native_prompt_token_ids"] != values["mixed_prompt_token_ids"]:
            raise AssertionError("initial native/mixed chat prompt IDs differ")
    report["native"] = execute_matrix(
        profile, "native", backend, run_dir / "native.log",
        media_cases, None, None, reference_tokenizer,
        source_freeze=freeze,
    )
    report["mixed"] = execute_matrix(
        profile, "mixed", backend, run_dir / "mixed.log",
        media_cases, grammar_handle, mapping, reference_tokenizer,
        source_freeze=freeze,
    )
    comparisons = {}
    for key, native in report["native"]["cases"].items():
        mixed = report["mixed"]["cases"][key]
        for mode, case in (("native", native), ("mixed", mixed)):
            stream_key = key.replace("/plain", "/stream").replace("/stream", "/stream")
            if key.endswith("/plain"):
                stream_case = report[mode]["cases"][stream_key]
                if case["output_ids"] != stream_case["output_ids"]:
                    raise AssertionError(f"plain/stream IDs differ: {mode}/{key}")
                if case["restored_text"] != stream_case["restored_text"] or case.get("response_text") != stream_case.get("response_text"):
                    raise AssertionError(f"plain/stream text differs: {mode}/{key}")
        comparison = {
            "processed_prompt_ids_equal": native["processed_prompt_token_ids"] == mixed["processed_prompt_token_ids"],
            "output_ids_equal": native["output_ids"] == mixed["output_ids"],
            "restored_text_equal": native["restored_text"] == mixed["restored_text"],
            "native_output_ids": native["output_ids"], "mixed_output_ids": mixed["output_ids"],
            "native_text": native["restored_text"], "mixed_restored_text": mixed["restored_text"],
            "native_processed_prompt_ids": native["processed_prompt_token_ids"],
            "mixed_processed_prompt_ids": mixed["processed_prompt_token_ids"],
        }
        comparisons[key] = comparison
        if not all(comparison[name] for name in (
            "processed_prompt_ids_equal", "output_ids_equal", "restored_text_equal"
        )):
            raise AssertionError(f"native/mixed mismatch: {key}: {comparison}")
    for mode in ("native", "mixed"):
        if set(report[mode]["bad_media"]) != {"image", "video"}:
            raise AssertionError(f"missing image/video malformed-media evidence: {mode}")
    report["comparisons"] = comparisons
    report["assertions"] = {
        "native_and_mixed_image_video": True,
        "unconstrained_and_response_format_json": True,
        "xgrammar_and_guidance_independent": backend in {"xgrammar", "guidance"},
        "plain_stream_ids_and_text_equal": True,
        "original_token_ids_and_text_restored": True,
        "processor_cache_hits": True,
        "bad_media_fail_closed": True,
        "real_processor_vision_projector_execution": True,
        "native_mixed_prompt_and_output_parity": True,
        "tiny_text_bridge_used": False, "new_http_route_added": False,
        "quality_or_performance_claimed": False,
    }


def run_pair(
    profile: Profile, backend: str, attempt: int, freeze: SourceFreeze, *,
    output_root: Path | None = None, evidence_path: Path | None = None,
) -> dict:
    """Run one immutable F9 cell with pre/post source and evidence binding."""
    if type(attempt) is not int or attempt < 1:
        raise ValueError("attempt must be a positive integer")
    if backend not in {"xgrammar", "guidance"}:
        raise ValueError(f"unsupported backend: {backend}")
    output_root = (LARGE_ARTIFACTS if output_root is None else output_root).resolve()
    pre_validation = verify_source_freeze(freeze, phase="pre_execution")
    evidence = _execution_evidence(FINAL_REPORT if evidence_path is None else evidence_path)
    run_dir = output_root / profile.tag / "runs" / f"{backend}-attempt{attempt}"
    # mkdir is the atomic attempt reservation; historical attempts are never reused.
    run_dir.mkdir(parents=True, exist_ok=False)
    report_path = run_dir / "report.json"
    report = {
        "schema": EXECUTION_CELL_SCHEMA,
        "format": "p4-qwen-http-pair-v1",
        "profile": profile.name,
        "backend": backend,
        "feature": "F9",
        "attempt": attempt,
        "status": "RUNNING",
        "run_dir": str(run_dir),
        "source_freeze": dict(freeze.reference),
        "evidence": evidence["path"],
        "evidence_sha256": evidence["sha256"],
        "scope": CELL_SCOPE,
        "freeze_validation": {"pre_execution": pre_validation},
        "evidence_validation": {
            "pre_execution": {"phase": "pre_execution", "status": "PASS", "evidence": evidence},
        },
        "large_output_root": str(output_root),
        "resource_coordination": {
            "shared_http_lock": LOCK,
            "outer_lock_required": True,
            "lock_covers_complete_native_then_mixed_driver_lifetime": True,
        },
        "build_manifest_sha256": sha256(profile.output / "build-manifest.json"),
        "native_weights_sha256": sha256(profile.native / "model.safetensors"),
        "mixed_weights_sha256": sha256(profile.output / "mixed-deployment/model/model.safetensors"),
        "reproduction_command": reproduction_command(
            profile, backend, attempt, freeze.reference, output_root=output_root,
        ),
    }

    def validate(value: dict) -> None:
        validate_execution_cell_report(
            value, report_path, profile=profile, backend=backend, attempt=attempt,
            run_dir=run_dir, freeze=freeze, evidence=evidence,
        )

    writer = ExecutionReportWriter(report_path, validate)
    # The freeze and total-evidence bindings exist before any model/server launch.
    writer.write(report)
    try:
        _execute_pair_evidence(profile, backend, run_dir, report, freeze)
        try:
            report["freeze_validation"]["post_execution"] = verify_source_freeze(
                freeze, phase="post_execution"
            )
        except Exception as error:
            report["freeze_validation"]["post_execution"] = {
                "phase": "post_execution", "status": "FAILED",
                "error": {"type": type(error).__name__, "message": str(error)},
            }
            raise
        try:
            current_evidence = _execution_evidence(
                Path(report["evidence"]), expected_sha=report["evidence_sha256"]
            )
            if current_evidence["path"] != report["evidence"]:
                raise SourceFreezeError("execution evidence path was rebound during execution")
            report["evidence_validation"]["post_execution"] = {
                "phase": "post_execution", "status": "PASS", "evidence": current_evidence,
            }
        except Exception as error:
            report["evidence_validation"]["post_execution"] = {
                "phase": "post_execution", "status": "FAILED",
                "error": {"type": type(error).__name__, "message": str(error)},
            }
            raise
        report["status"] = "PASS"
    except Exception as error:
        report["status"] = "FAILED"
        for partial_mode in ("native", "mixed"):
            partial_path = run_dir / f"{partial_mode}-partial.json"
            if partial_path.exists():
                report[f"{partial_mode}_partial"] = json.loads(partial_path.read_text())
        report["error"] = {
            "type": f"{type(error).__module__}.{type(error).__name__}",
            "message": str(error), "traceback": traceback.format_exc(),
        }
    finally:
        report["logs_sha256"] = {
            path.name: sha256(path) for path in sorted(run_dir.glob("*.log"))
        }
        # Final PASS/FAILED replaces only this attempt's own RUNNING inode.
        writer.write(report)
    return report


def reproduction_command(
    profile: Profile, backend: str, attempt: int, source_freeze: dict, *,
    output_root: Path | None = None,
) -> str:
    output_root = LARGE_ARTIFACTS if output_root is None else output_root
    inner = " ".join([
        "HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1",
        "VLLM_TARGET_DEVICE=cpu VLLM_NO_USAGE_STATS=1",
        shlex.quote(sys.executable), shlex.quote(str(Path(__file__).resolve())),
        "run", "--profile", shlex.quote(profile.name), "--backend", backend,
        "--attempt", str(attempt),
        "--large-output-root", shlex.quote(str(output_root)),
        "--source-freeze", shlex.quote(source_freeze["path"]),
        "--source-freeze-id", shlex.quote(source_freeze["id"]),
        "--source-freeze-sha256", shlex.quote(source_freeze["sha256"]),
    ])
    return (
        f"cd {shlex.quote(str(ROOT))} && "
        f"flock -x {LOCK} -c {shlex.quote(inner)}"
    )


def build_reproduction_command(profile: Profile) -> str:
    return " ".join([
        f"cd {shlex.quote(str(ROOT))} &&",
        "HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1",
        "VLLM_TARGET_DEVICE=cpu VLLM_NO_USAGE_STATS=1",
        shlex.quote(sys.executable), shlex.quote(str(Path(__file__).resolve())),
        "build", "--profile", shlex.quote(profile.name),
    ])


def aggregate(selected: list[Profile]) -> dict:
    profiles = []
    failed = False
    for profile in selected:
        build_path = profile.output / "build-manifest.json"
        build = json.loads(build_path.read_text())
        transform = build["weight_transform"]
        runs = {}
        for backend in ("xgrammar", "guidance"):
            run_root = profile.output / "runs"
            candidates = list(run_root.glob(f"{backend}-attempt*/report.json")) if run_root.exists() else []
            attempts = sorted(
                (json.loads(path.read_text()) for path in candidates),
                key=lambda item: item["attempt"],
            )
            latest = attempts[-1] if attempts else None
            history = [{
                "attempt": item["attempt"], "status": item["status"],
                "report": str(Path(item["run_dir"]) / "report.json"),
                "error_type": (item.get("error") or {}).get("type"),
                "logs_sha256": item.get("logs_sha256", {}),
            } for item in attempts]
            run_record = {
                "attempt_count": len(attempts),
                "attempts": history,
                "prior_failures": [
                    str(Path(item["run_dir"]) / "report.json")
                    for item in attempts[:-1] if item["status"] != "PASS"
                ],
                "latest": latest,
            }
            if latest is None or latest["status"] != "PASS":
                failed = True
            else:
                if latest["build_manifest_sha256"] != sha256(build_path):
                    raise ValueError(f"latest build manifest hash mismatch: {profile.name}/{backend}")
                if latest["native_weights_sha256"] != transform["native_weights_sha256"]:
                    raise ValueError(f"latest native weights hash mismatch: {profile.name}/{backend}")
                if latest["mixed_weights_sha256"] != transform["mixed_weights_sha256"]:
                    raise ValueError(f"latest mixed weights hash mismatch: {profile.name}/{backend}")
                source_freeze = latest.get("source_freeze")
                if latest.get("schema") != EXECUTION_CELL_SCHEMA or not isinstance(source_freeze, dict):
                    failed = True
                    run_record["current_exact_reproduction_command"] = None
                    run_record["final_freeze_aware_rerun_required"] = True
                else:
                    run_record["current_exact_reproduction_command"] = reproduction_command(
                        profile, backend, latest["attempt"], source_freeze,
                        output_root=Path(latest["large_output_root"]),
                    )
                for filename, expected in latest.get("logs_sha256", {}).items():
                    if sha256(Path(latest["run_dir"]) / filename) != expected:
                        raise ValueError(f"latest log hash mismatch: {profile.name}/{backend}/{filename}")
                    log_text = (Path(latest["run_dir"]) / filename).read_text(errors="replace")
                    for marker in ("data:image/png;base64,", "data:video/jpeg;base64,", "\"data_b64\""):
                        if marker in log_text:
                            raise AssertionError(f"raw media marker leaked into latest log: {filename}")
                run_record["raw_media_or_envelope_markers_absent_from_latest_logs"] = True
                native = latest["native"]
                mixed = latest["mixed"]
                per_side = len(native["cases"]) + len(native["cache"]) + len(native["bad_media"])
                if len(native["cases"]) != 8 or len(mixed["cases"]) != 8:
                    raise AssertionError("latest PASS does not contain eight cases per side")
                run_record["evidence_counts"] = {
                    "native_matrix_cases": len(native["cases"]),
                    "mixed_matrix_cases": len(mixed["cases"]),
                    "native_cache_repeats": len(native["cache"]),
                    "mixed_cache_repeats": len(mixed["cache"]),
                    "native_fail_closed_rejections": len(native["bad_media"]),
                    "mixed_fail_closed_rejections": len(mixed["bad_media"]),
                    "native_mixed_comparison_pairs": len(latest["comparisons"]),
                    "http_requests_including_cache_and_rejections": per_side * 2,
                }
            runs[backend] = run_record
        failed_builds = sorted(
            str(path) for path in ARTIFACTS.glob(profile.tag + ".build-failed-*") if path.is_dir()
        )
        profiles.append({
            "profile": profile.name,
            "source_model": build["source_model"], "source_revision": build["source_revision"],
            "build_manifest": str(build_path), "build_manifest_sha256": sha256(build_path),
            "build_reproduction_command": build_reproduction_command(profile),
            "artifact": build["artifact"], "artifact_sha256": sha256(Path(build["artifact"])),
            "trusted_map": build["trusted_map"], "trusted_map_sha256": sha256(Path(build["trusted_map"])),
            "weight_transform": {
                key: transform[key] for key in (
                    "kind", "tensor_count", "parameter_count", "changed_tensor_count",
                    "unchanged_tensor_count", "byte_changed_tensor_count",
                    "native_weights_sha256", "mixed_weights_sha256", "token_ids_permuted",
                    "sampler_or_output_mocked",
                )
            },
            "forward_evidence": build["forward_evidence"],
            "preserved_failed_build_directories": failed_builds,
            "runs": runs,
        })
    latest_records = [
        profile["runs"][backend]
        for profile in profiles for backend in ("xgrammar", "guidance")
        if "evidence_counts" in profile["runs"][backend]
    ]
    summary = {
        "profiles_with_latest_pass": sum(all("evidence_counts" in item["runs"][backend] for backend in ("xgrammar", "guidance")) for item in profiles),
        "backend_pairs_with_latest_pass": len(latest_records),
        "native_mixed_comparison_pairs": sum(item["evidence_counts"]["native_mixed_comparison_pairs"] for item in latest_records),
        "matrix_requests_native_and_mixed": sum(item["evidence_counts"]["native_matrix_cases"] + item["evidence_counts"]["mixed_matrix_cases"] for item in latest_records),
        "cache_repeat_requests": sum(item["evidence_counts"]["native_cache_repeats"] + item["evidence_counts"]["mixed_cache_repeats"] for item in latest_records),
        "fail_closed_rejections": sum(item["evidence_counts"]["native_fail_closed_rejections"] + item["evidence_counts"]["mixed_fail_closed_rejections"] for item in latest_records),
        "latest_http_requests_total": sum(item["evidence_counts"]["http_requests_including_cache_and_rejections"] for item in latest_records),
        "real_hf_native_mixed_image_video_forwards": sum(len(item["forward_evidence"]["modalities"]) * 2 for item in profiles),
    }
    verification_path = ARTIFACTS / "verification-status.json"
    verification = json.loads(verification_path.read_text()) if verification_path.exists() else {"status": "MISSING"}
    if verification.get("status") != "PASS":
        failed = True
    summary["focused_and_fixture_tests_run"] = sum(
        command.get("tests_run") or 0 for command in verification.get("commands", [])
    )
    return {
        "format": "nine-model-p4-qwen-http-v1", "status": "FAIL" if failed else "PASS",
        "scope": "real native/mixed Qwen MM HTTP; random tiny multimodal weights; no quality/performance claim",
        "summary": summary,
        "profiles": profiles,
        "verification": verification,
        "report_reproduction_command": " ".join([
            f"cd {shlex.quote(str(ROOT))} &&", shlex.quote(sys.executable),
            shlex.quote(str(Path(__file__).resolve())), "report", "--profile", "all",
        ]),
        "source_files_sha256": {
            "scripts/run_p4_qwen_http.py": sha256(ROOT / "scripts/run_p4_qwen_http.py"),
            "scripts/p4_qwen_http_runtime.py": sha256(ROOT / "scripts/p4_qwen_http_runtime.py"),
            "tests/test_p4_qwen_http.py": sha256(ROOT / "tests/test_p4_qwen_http.py"),
        },
        "resource_coordination": {
            "lock": "/tmp/scheme3-p4-http.lock",
            "latest_http_runs_executed_under_lock": True,
            "lock_covers_complete_native_then_mixed_driver_lifetime": True,
            "build_unit_test_and_report_commands_require_lock": False,
            "pre_lock_attempts_preserved_unchanged": True,
        },
        "constraints": {
            "network_used": False, "full_weights_downloaded": False,
            "shared_source_or_existing_driver_modified_by_this_task": False,
            "processor_artifacts_modified": False, "model_materials_modified": False,
            "new_http_route_added": False, "tiny_text_bridge_used": False,
            "mocked_model_outputs": False, "sampler_or_weights_replaced_at_runtime": False,
        },
        "limitations": [
            "Random tiny multimodal weights establish execution and equivalence only; no semantic-quality or performance claim.",
            "Offline CPU BF16 vLLM services; eager execution; temperature 0; seed 20261203; max 24 output tokens; max model length 256.",
            "One 64x64 RGB image and one two-frame 64x64 RGB clip; two frames are required by temporal_patch_size=2.",
            "Native video carries two lossless PNG frames in a jpeg-sequence data URL; mixed carries the identical raw RGB bytes; codec generality is not claimed.",
            "Only the fixed video timestamp strings <0.0 seconds>, <0.5 seconds>, and <1.0 seconds> are bridged after independent native/mixed ID verification; arbitrary timestamp text remains rejected.",
            "Native constrained requests use response_format/json_schema; mixed requests use the existing trusted serialized grammar handle for the identical schema.",
            "Trailing generation EOS IDs remain in full output-ID/text parity but are excluded only from the emitted-carrier-byte oracle.",
            "Earlier failed attempts and failed build directories are retained as failure evidence, not rewritten as passes.",
        ],
    }

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "verify", "run", "report"))
    parser.add_argument("--profile", choices=(*PROFILES, "all"), default="qwen38-27b-current")
    parser.add_argument("--backend", choices=("xgrammar", "guidance", "all"), default="xgrammar")
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument(
        "--large-output-root", type=Path, default=LARGE_ARTIFACTS,
        help="new attempt root (env: P4_QWEN_LARGE_OUTPUT_ROOT)",
    )
    parser.add_argument(
        "--source-freeze", default=os.environ.get("P4_QWEN_SOURCE_FREEZE"),
        help="published freeze manifest path (env: P4_QWEN_SOURCE_FREEZE)",
    )
    parser.add_argument(
        "--source-freeze-id", default=os.environ.get("P4_QWEN_SOURCE_FREEZE_ID"),
        help="published freeze id (env: P4_QWEN_SOURCE_FREEZE_ID)",
    )
    parser.add_argument(
        "--source-freeze-sha256", default=os.environ.get("P4_QWEN_SOURCE_FREEZE_SHA256"),
        help="published freeze byte SHA-256 (env: P4_QWEN_SOURCE_FREEZE_SHA256)",
    )
    args = parser.parse_args(argv)
    freeze = None
    if args.command == "run":
        if type(args.attempt) is not int or args.attempt < 1:
            print("Qwen F9 run rejected: --attempt must be a positive integer", file=sys.stderr)
            return 2
        missing = [
            name for name, value in (
                ("--source-freeze", args.source_freeze),
                ("--source-freeze-id", args.source_freeze_id),
                ("--source-freeze-sha256", args.source_freeze_sha256),
            ) if not value
        ]
        if missing:
            print(
                "Qwen F9 run rejected before attempt/server creation; missing " + ", ".join(missing),
                file=sys.stderr,
            )
            return 2
        try:
            freeze = load_source_freeze({
                "id": args.source_freeze_id,
                "path": args.source_freeze,
                "sha256": args.source_freeze_sha256,
            })
        except (OSError, ValueError) as error:
            print(f"Qwen F9 freeze preflight rejected: {error}", file=sys.stderr)
            return 2
    selected = list(PROFILES.values()) if args.profile == "all" else [PROFILES[args.profile]]
    failed = False
    for profile in selected:
        if args.command == "build":
            manifest = build_fixture(profile)
            manifest = verify_build(profile)
            (profile.output / "build-manifest.json").write_bytes(canonical_json(manifest))
            result = {"profile": profile.name, "status": "PASS", "build": str(profile.output / "build-manifest.json")}
        elif args.command == "verify":
            manifest = verify_build(profile)
            result = {"profile": profile.name, "status": "PASS", "forward_evidence": manifest["forward_evidence"]}
        elif args.command == "run":
            backends = ("xgrammar", "guidance") if args.backend == "all" else (args.backend,)
            for backend in backends:
                try:
                    result = run_pair(
                        profile, backend, args.attempt, freeze,
                        output_root=args.large_output_root,
                    )
                except (OSError, ValueError) as error:
                    failed = True
                    print(json.dumps({
                        "profile": profile.name, "backend": backend, "status": "FAILED",
                        "error": str(error), "attempt_preserved_without_overwrite": True,
                    }), flush=True)
                    continue
                failed |= result["status"] != "PASS"
                print(json.dumps({"profile": profile.name, "backend": backend, "status": result["status"], "report": str(Path(result["run_dir"]) / "report.json")}), flush=True)
            continue
        else:
            continue
        print(json.dumps(result), flush=True)
    if args.command == "report":
        report = aggregate(selected)
        FINAL_REPORT.parent.mkdir(parents=True, exist_ok=True)
        FINAL_REPORT.write_bytes(canonical_json(report))
        FINAL_REPORT.with_suffix(".sha256").write_text(
            f"{sha256(FINAL_REPORT)}  {FINAL_REPORT.name}\n", encoding="utf-8"
        )
        failed |= report["status"] != "PASS"
        print(f"report={FINAL_REPORT}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())