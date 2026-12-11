#!/usr/bin/env python3
"""Offline native/mixed Kimi K2.6/K3 P4 HTTP acceptance on tiny FP32 fixtures.

K3 is image-only. K2.6 accepts one image plus exactly two pre-decoded RGB video
chunks; no encoded-video decoding or quality/performance claim is made.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import os
import shlex
import shutil
import sys
import time
import traceback
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from build_p4_kimi_fixtures import _load_tokenizer_class
from mixed_tokenizer.build import build_bundle, load_trusted_mapping
from mixed_tokenizer.codec import canonical_json, encode_bytes
from mixed_tokenizer.deployment import build_tokenizer_deployment, verify_deployment
from mixed_tokenizer.frontend import TrustedFrontend, TrustedOutputDecoder, serialize_envelope
from mixed_tokenizer.grammar_build import build_profile
from mixed_tokenizer.grammar_options import frontend_options_from_vllm
from mixed_tokenizer.legacy_bindings import build_legacy_parser_bindings
from mixed_tokenizer.media import serialize_media_envelope
from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.profiles import PROFILES as MODEL_PROFILES
from mixed_tokenizer.reference import load_reference
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.service import service_environment
from mixed_tokenizer.tiktoken_native import native_tiktoken_encoding
from mixed_tokenizer.transport import bytes_to_carrier, carrier_to_bytes, encode_envelope
from mixed_tokenizer.trusted_constraints import TrustedGrammarFactory
from run_task02_e2e import free_port, server
from p4_native_output import replay_native_openai

ARTIFACTS = ROOT / "artifacts" / "p4-kimi-http"
LARGE_ARTIFACTS = Path(os.environ.get(
    "P4_KIMI_LARGE_OUTPUT_ROOT", "/mnt/d/Constrained-Decoding/scheme3-outputs/p4-kimi"
))
FINAL_REPORT = ROOT / "verification" / "reports" / "nine-model-p4" / "kimi-http-v1.json"
NATIVE_REPORT = ROOT / "verification" / "reports" / "nine-model-p4" / "kimi-fixtures-v7.json"
NATIVE_REPORT_SHA256 = "e73aef34a10ccd90e74d9f9a794cf21e7529c7474ccb7190420e202c5de2ea30"
NATIVE_REVIEW = ROOT / "verification" / "reports" / "nine-model-p4" / "kimi-native-code-review-v2.json"
NATIVE_REVIEW_SHA256 = "8b1388e6769692bf11bbedb1a8df9d0a9172db19763aedb176660ea2e8a287f7"
DIRECT_VERIFIER = ROOT / "scripts" / "verify_p4_kimi_http_weights.py"
LOCK = "/tmp/scheme3-p4-http.lock"
VLLM_ROOT = ROOT.parent / "vllm"
FROZEN_WORKER_SHA256 = {
    "vllm/platforms/cpu.py": "b3ce5ff3342fd552ceaed98550d3dc0965a3f06d613314a59ab50187b2166655",
    "vllm/v1/worker/cpu_model_runner.py": "d10af2ee9602c60f0c9fc3504e3c7b3d30d72888388f469e6256fedc0d99ec68",
    "vllm/v1/worker/gpu_model_runner.py": "6b51560718d40c9722514da3ceef02e67d8b1c1034b783c24f901ab84ce76fd0",
}
SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string", "enum": ["Paris"]}},
    "required": ["city"], "additionalProperties": False,
}
RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "p4_kimi_city", "strict": True, "schema": SCHEMA},
}
EOS_IDS = [163586]
CHUNK_PROMPTS = (
    "0.0 seconds<|media_begin|>video<|media_content|><|media_pad|><|media_end|>",
    "4.0 seconds<|media_begin|>video<|media_content|><|media_pad|><|media_end|>",
)
OPEN = "<|open|>"
CLOSE = "<|" + "close|>"
SEP = "<|sep|>"
K3_LITERALS = {
    "think_open": OPEN + "think" + SEP,
    "think_close": CLOSE + "think" + SEP,
    "response_open": OPEN + "response" + SEP,
    "response_close": CLOSE + "response" + SEP,
    "message_close": CLOSE + "message" + SEP,
}
K3_TEMPLATE = r'''{% for message in messages %}{{ '<|open|>message role="' + message['role'] + '"<|sep|>' }}{% if message['content'] is string %}{{ message['content'] }}{% else %}{% for part in message['content'] %}{% if part['type'] in ['image', 'image_url'] %}{{ '<|kimi_image_placeholder|>' }}{% elif part['type'] == 'text' %}{{ part['text'] }}{% else %}{{ raise_exception('K3 fixture supports only text/image') }}{% endif %}{% endfor %}{% endif %}{{ '@CLOSE@message<|sep|>' }}{{ '<|end_of_msg|>' }}{% endfor %}{% if add_generation_prompt %}{{ '<|open|>message role="assistant"<|sep|>' }}{{ '<|open|>response<|sep|>' }}{% endif %}'''.replace("@CLOSE@", CLOSE)


@dataclass(frozen=True)
class Profile:
    name: str
    tag: str
    native: Path
    output: Path
    weights_sha256: str


PROFILES = {
    "kimi-k26": Profile(
        "kimi-k26", "kimi26", ROOT / "artifacts/p4-tiny/kimi26", ARTIFACTS / "kimi26",
        "4dd592d1885c97487bf149594bb3a08e10ed1a77e3d633f6c6c80cbf5f8fa646",
    ),
    "kimi-k3": Profile(
        "kimi-k3", "kimi3", ROOT / "artifacts/p4-tiny/kimi3", ARTIFACTS / "kimi3",
        "ae5dadb7282d1b2010a40b4ad284998fd56afd7b15e276d9add9573859a31b89",
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def large_profile_output(profile: Profile) -> Path:
    return LARGE_ARTIFACTS / profile.tag


def read_attempt_report(path: Path, profile: Profile, backend: str | None = None) -> dict:
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        name = path.parent.name
        try:
            attempt = int(name.rsplit("attempt", 1)[1])
        except (IndexError, ValueError):
            attempt = -1
        return {
            "schema_version": 1, "profile": profile.name, "backend": backend,
            "attempt": attempt, "run_dir": str(path.parent),
            "status": "INVALID_INTERRUPTED", "report": str(path),
            "report_sha256": sha256(path),
            "error": {
                "type": f"{type(error).__module__}.{type(error).__name__}",
                "message": "unreadable/truncated report preserved byte-for-byte after interruption",
            },
        }


def attempt_report_paths(profile: Profile, kind: str, backend: str | None = None) -> list[Path]:
    pattern = "attempt*/report.json" if backend is None else f"{backend}-attempt*/report.json"
    paths = []
    for root in (profile.output / kind, large_profile_output(profile) / kind):
        if root.exists():
            paths.extend(root.glob(pattern))
    return sorted(set(paths))


def worker_source_evidence() -> list[dict]:
    evidence = []
    for relative, expected in FROZEN_WORKER_SHA256.items():
        path = VLLM_ROOT / relative
        actual = sha256(path)
        evidence.append({
            "path": str(path), "relative_path": relative, "size_bytes": path.stat().st_size,
            "actual_sha256": actual, "global_freeze_sha256": expected,
            "matches_global_freeze": actual == expected,
        })
    return evidence


def reference_source(profile: Profile) -> Path:
    return ROOT.parent / "model-materials" / MODEL_PROFILES[profile.name].material_dir


def native_tokenizer(profile: Profile, native_model: Path):
    cls = _load_tokenizer_class(native_model, "_p4_http_" + profile.tag)
    return cls.from_pretrained(str(native_model), local_files_only=True)


def encode_native(tokenizer, text: str) -> list[int]:
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def deterministic_permutation(profile: Profile) -> BytePermutation:
    domain = b"mixed-tokenizer/p4-kimi-http-v1\0" + profile.name.encode("ascii")
    table = bytes(sorted(
        range(256), key=lambda value: hashlib.sha256(domain + bytes([value])).digest()
    ))
    return BytePermutation(table)


def deterministic_hidden_order(profile: Profile, permutation: BytePermutation, width: int) -> list[int]:
    seed = hashlib.sha256(
        profile.name.encode() + b"|p4-http-hidden-basis-v1|"
        + permutation.table
    ).digest()
    # Fixed SHA256 counter stream, independently reproducible from trusted bytes.
    values = []
    counter = 0
    while len(values) < width:
        values.extend(hashlib.sha256(seed + counter.to_bytes(4, "big")).digest())
        counter += 1
    return sorted(range(width), key=lambda index: (bytes(values[index]), index))


def transform_state(state: dict, order: list[int], width: int = 32):
    """Permute only residual hidden bases; keep token rows and latent bases fixed."""
    import torch

    index = torch.tensor(order, dtype=torch.long)
    transformed = {}
    rules = {}
    input_suffixes = (
        "fused_qkv_a_proj.weight", "fused_qkv_a_g_proj.weight",
        "in_proj_qkvgfab.weight",
        "q_a_proj.weight", "kv_a_proj_with_mqa.weight",
        "q_proj.weight", "k_proj.weight", "v_proj.weight",
        "mlp.gate_up_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight",
        "shared_experts.gate_up_proj.weight", "shared_experts.gate_proj.weight",
        "shared_experts.up_proj.weight", "routed_expert_down_proj.weight",
        "self_attention_res_proj.weight", "mlp_res_proj.weight",
        "output_attn_res_proj.weight", "block_sparse_moe.gate.weight",
        "mlp.gate.weight",
    )
    output_suffixes = (
        "mlp.down_proj.weight", "shared_experts.down_proj.weight",
        "routed_expert_up_proj.weight",
    )
    for name, value in state.items():
        result = value.clone()
        dims = []
        if name in {"language_model.model.embed_tokens.weight", "language_model.lm_head.weight"}:
            dims = [1]
        elif name in {
            "mm_projector.linear_2.weight", "mm_projector.linear_2.bias",
            "mm_projector.post_norm.weight",
        }:
            dims = [0]
        elif name.startswith("language_model."):
            if value.ndim == 1 and "norm" in name and value.shape[0] == width:
                dims = [0]
            elif value.ndim == 3 and "w13_weight" in name and value.shape[-1] == width:
                dims = [2]
            elif value.ndim == 3 and "w2_weight" in name and value.shape[1] == width:
                dims = [1]
            elif value.ndim == 2:
                if name.endswith("self_attn.o_proj.weight") and tuple(value.shape) == (width, width):
                    # Attention-head inputs and latent caches keep their native
                    # internal basis; only the residual output basis permutes.
                    dims = [0]
                else:
                    if name.endswith(output_suffixes) and value.shape[0] == width:
                        dims.append(0)
                    if name.endswith(input_suffixes) and value.shape[1] == width:
                        dims.append(1)
        for dim in dims:
            if result.shape[dim] != width:
                raise AssertionError((name, dim, result.shape))
            result = torch.index_select(result, dim, index)
        transformed[name] = result
        if dims:
            rules[name] = dims
    if len(rules) < 20:
        raise AssertionError(f"hidden-basis transform matched too few tensors: {len(rules)}")
    return transformed, rules


def _copy_fixture_files(source: Path, destination: Path, *, weights: bool) -> dict[str, str]:
    destination.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for path in sorted(source.iterdir()):
        if not path.is_file():
            continue
        if not weights and path.name == "model.safetensors":
            continue
        target = destination / path.name
        shutil.copyfile(path, target)
        hashes[path.name] = sha256(target)
    return hashes


def _prepare_launch_bindings(profile: Profile, native_model: Path, runtime: MixedTokenizer) -> dict:
    tokenizer = native_tokenizer(profile, native_model)
    bindings = {}
    oracle = {}
    launch = {}
    if profile.name == "kimi-k3":
        placeholder = "<|kimi_image_placeholder|>"
        native_full = (
            "<|media_begin|>image 28x28<|media_content|>"
            "<|media_pad|><|media_end|>"
        )
        mixed_pad = bytes_to_carrier(runtime.token_bytes(163605))
        mixed_full = (
            "<|media_begin|>image 28x28<|media_content|>"
            + mixed_pad + "<|media_end|>"
        )
        for text, original in (
            (placeholder, placeholder), (native_full, native_full), (mixed_full, native_full)
        ):
            bindings[text] = encode_native(tokenizer, original)
            oracle[text] = original
        launch["image_placeholder_ids"] = bindings[placeholder]
        launch["video_placeholder_ids"] = []
        launch["chunk_prompt_ids"] = []
    else:
        image_dummy = "<|media_begin|>image<|media_content|><|media_pad|><|media_end|>"
        bindings[image_dummy] = encode_native(tokenizer, image_dummy)
        oracle[image_dummy] = image_dummy
        native_pad = "<|media_pad|>"
        mixed_pad = bytes_to_carrier(runtime.token_bytes(163605))
        for count in range(1, 4):
            original = native_pad * count
            ids = encode_native(tokenizer, original)
            for text in (original, mixed_pad * count):
                bindings[text] = ids
                oracle[text] = original
        placeholder = "<|kimi_k25_video_placeholder|>"
        bindings[placeholder] = encode_native(tokenizer, placeholder)
        oracle[placeholder] = placeholder
        chunk_ids = []
        for text in CHUNK_PROMPTS:
            ids = encode_native(tokenizer, text)
            bindings[text] = ids
            oracle[text] = text
            chunk_ids.append(ids)
        launch["image_placeholder_ids"] = []
        launch["video_placeholder_ids"] = bindings[placeholder]
        launch["chunk_prompt_ids"] = chunk_ids
    if any(not ids for ids in bindings.values()):
        raise AssertionError("empty processor binding")
    launch["native_text_ids"] = bindings
    launch["native_text_oracle"] = oracle
    launch["generation_eos_ids"] = list(runtime.control_ids["generation_eos"])
    launch["tokenizer_eos_ids"] = list(runtime.control_ids["tokenizer_eos"])
    launch["engine_eos_ids"] = sorted(set(
        runtime.control_ids["generation_eos"]
    ) | set(runtime.control_ids["tokenizer_eos"]))
    return launch


def build_fixture(profile: Profile) -> dict:
    if sha256(NATIVE_REPORT) != NATIVE_REPORT_SHA256:
        raise AssertionError("HTTP must be bound to the frozen final native v7 report")
    if sha256(NATIVE_REVIEW) != NATIVE_REVIEW_SHA256:
        raise AssertionError("HTTP must be bound to the final PASS native review v2")
    if sha256(profile.native / "model.safetensors") != profile.weights_sha256:
        raise AssertionError("native Kimi fixture weights differ from frozen v7")
    manifest_path = profile.output / "build-manifest.json"
    if manifest_path.exists():
        return json.loads(manifest_path.read_text())
    if profile.output.exists():
        raise FileExistsError(f"partial HTTP build is preserved, refusing overwrite: {profile.output}")
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    profile.output.mkdir()
    spec = MODEL_PROFILES[profile.name]
    source = reference_source(profile)
    bundle_dir = profile.output / "trusted-bundle"
    permutation = deterministic_permutation(profile)
    bundle_result = build_bundle(
        source, bundle_dir, permutation=permutation, model_profile=profile.name,
    )
    artifact = bundle_dir / "runtime/mixed_tokenizer.json"
    trusted_map = bundle_dir / "trusted/byte_permutation.json"
    runtime = MixedTokenizer.from_file(artifact)
    mapping = load_trusted_mapping(
        trusted_map, profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )
    bundle = {
        "runtime_path": str(bundle_result.runtime_path),
        "trusted_mapping_path": str(bundle_result.trusted_mapping_path),
        "profile_id": bundle_result.profile_id,
        "artifact_digest": bundle_result.artifact_digest,
        "permutation_commitment": runtime.permutation_commitment,
        "ordinary_count": bundle_result.ordinary_count,
        "added_count": bundle_result.added_count,
        "merge_count": bundle_result.merge_count,
        "model_vocab_size": bundle_result.model_vocab_size,
    }
    order = deterministic_hidden_order(profile, mapping, 32)
    if order == list(range(32)) or len(set(order)) != 32:
        raise AssertionError("hidden basis must be a nonidentity permutation")

    native_model = profile.output / "native-model"
    native_hashes = _copy_fixture_files(profile.native, native_model, weights=True)
    if profile.name == "kimi-k3":
        (native_model / "chat_template.jinja").write_text(K3_TEMPLATE, encoding="utf-8")
        native_hashes["chat_template.jinja"] = sha256(native_model / "chat_template.jinja")

    legacy_bindings = None
    parser_evidence = {"profile": profile.name, "native_parser": "kimi_k2"}
    if profile.name == "kimi-k3":
        reference = load_reference(source, spec)
        encoding = native_tiktoken_encoding(reference)
        native_encode = lambda text, **kwargs: encoding.encode(text, allowed_special="all")
        native_decode = lambda ids, **kwargs: encoding.decode(list(ids))
        legacy_bindings = build_legacy_parser_bindings(
            runtime, mapping, "kimi_k3", K3_LITERALS, native_encode, native_decode
        )
        transcript = (
            K3_LITERALS["think_open"] + "plan" + K3_LITERALS["think_close"]
            + K3_LITERALS["response_open"] + "answer" + K3_LITERALS["response_close"]
            + K3_LITERALS["message_close"]
        )
        transcript_ids = native_encode(transcript)
        if native_decode(transcript_ids) != transcript:
            raise AssertionError("K3 legacy transcript is not lossless")
        parser_evidence.update({
            "legacy_parser": "kimi_k3", "legacy_bindings_sha256": hashlib.sha256(
                canonical_json(legacy_bindings)
            ).hexdigest(),
            "legacy_role_token_ids": legacy_bindings["configs"]["kimi_k3"]["roles"],
            "legacy_transcript_sha256": hashlib.sha256(transcript.encode()).hexdigest(),
            "legacy_transcript_token_ids": transcript_ids,
            "http_tool_call_parser_coverage_claimed": False,
        })

    deployment = profile.output / "mixed-deployment/tokenizer"
    kwargs = {} if legacy_bindings is None else {"legacy_parser_bindings": legacy_bindings}
    build_tokenizer_deployment(artifact, deployment, **kwargs)
    grammar_record = build_profile(
        source, artifact, trusted_map, deployment, model_profile=spec
    )
    deployment_record = verify_deployment(deployment)
    from safetensors import safe_open
    from safetensors.torch import save_file
    with safe_open(str(profile.native / "model.safetensors"), framework="pt", device="cpu") as handle:
        native_state = {name: handle.get_tensor(name) for name in handle.keys()}
    mixed_state, rules = transform_state(native_state, order)
    mixed_model = profile.output / "mixed-deployment/model"
    mixed_hashes = _copy_fixture_files(profile.native, mixed_model, weights=False)
    save_file(mixed_state, str(mixed_model / "model.safetensors"), metadata={"format": "pt"})
    mixed_hashes["model.safetensors"] = sha256(mixed_model / "model.safetensors")
    if profile.name == "kimi-k3":
        shutil.copyfile(native_model / "chat_template.jinja", mixed_model / "chat_template.jinja")
        mixed_hashes["chat_template.jinja"] = sha256(mixed_model / "chat_template.jinja")

    adapter = profile.output / "runtime-adapter"
    adapter.mkdir()
    (adapter / "sitecustomize.py").write_text(
        "from p4_kimi_http_runtime import install_runtime_adapters\n"
        "install_runtime_adapters()\n", encoding="utf-8"
    )
    launch = _prepare_launch_bindings(profile, native_model, runtime)
    launch["runtime_adapter_sha256"] = sha256(adapter / "sitecustomize.py")
    launch["model_files_sha256"] = mixed_hashes
    launch["chat_template_sha256"] = (
        native_hashes.get("chat_template.jinja") if profile.name == "kimi-k3" else None
    )
    manifest = {
        "schema_version": 1, "status": "BUILT", "profile": profile.name,
        "source_model": spec.model_id, "source_revision": spec.revision,
        "source_manifest_sha256": spec.manifest_sha256,
        "native_report": str(NATIVE_REPORT), "native_report_sha256": NATIVE_REPORT_SHA256,
        "native_review": str(NATIVE_REVIEW), "native_review_sha256": NATIVE_REVIEW_SHA256,
        "native_fixture": str(profile.native), "native_weights_sha256": profile.weights_sha256,
        "native_model_files_sha256": native_hashes,
        "artifact": str(artifact), "artifact_sha256": sha256(artifact),
        "trusted_map": str(trusted_map), "trusted_map_sha256": sha256(trusted_map),
        "bundle": bundle, "deployment": deployment_record, "grammar_profile": grammar_record,
        "parser_evidence": parser_evidence,
        "weight_transform": {
            "kind": "deterministic nonidentity residual hidden-basis permutation",
            "hidden_permutation": order, "hidden_size": 32,
            "derivation": "SHA256(profile|domain|trusted byte permutation) counter stream",
            "token_rows_permuted": False, "latent_or_vision_internal_bases_permuted": False,
            "tensor_count": len(mixed_state), "changed_tensor_count": len(rules),
            "changed_tensors": {name: dims for name, dims in sorted(rules.items())},
            "parameter_count": sum(value.numel() for value in mixed_state.values()),
            "source_model_sha256": profile.weights_sha256,
            "mixed_model_sha256": mixed_hashes["model.safetensors"],
        },
        "launch": launch,
        "media_scope": {
            "kimi-k3": "one 28x28 RGB image; image-only",
            "kimi-k26": "one 28x28 RGB image plus two pre-decoded chunks of four 28x28 RGB frames",
        }[profile.name],
        "encoded_video_decoding_claimed": False,
        "production_quality_or_performance_claimed": False,
    }
    manifest_path.write_bytes(canonical_json(manifest))
    verify_build(profile)
    return json.loads(manifest_path.read_text())


def verify_build(profile: Profile) -> dict:
    manifest = json.loads((profile.output / "build-manifest.json").read_text())
    launch = manifest["launch"]
    deployment = profile.output / "mixed-deployment/tokenizer"
    verify_deployment(deployment)
    for name, expected in launch["model_files_sha256"].items():
        path = profile.output / "mixed-deployment/model" / name
        if sha256(path) != expected:
            raise AssertionError(f"mixed model hash mismatch: {name}")
    from safetensors import safe_open
    with safe_open(str(profile.native / "model.safetensors"), framework="pt", device="cpu") as handle:
        native = {name: handle.get_tensor(name) for name in handle.keys()}
    with safe_open(str(profile.output / "mixed-deployment/model/model.safetensors"), framework="pt", device="cpu") as handle:
        mixed = {name: handle.get_tensor(name) for name in handle.keys()}
    import torch
    expected, rules = transform_state(native, manifest["weight_transform"]["hidden_permutation"])
    if set(rules) != set(manifest["weight_transform"]["changed_tensors"]):
        raise AssertionError("weight-transform rule set drift")
    byte_changed = []
    for name in native:
        if not torch.equal(expected[name], mixed[name]):
            raise AssertionError(f"weight transform mismatch: {name}")
        if not torch.equal(native[name], mixed[name]):
            byte_changed.append(name)
    if len(byte_changed) < 10:
        raise AssertionError("nonidentity transform did not change enough real weights")
    runtime = MixedTokenizer.from_file(manifest["artifact"])
    mapping = load_trusted_mapping(
        Path(manifest["trusted_map"]), profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )
    frontend = TrustedFrontend(
        reference_source(profile), mapping, profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
        model_profile=profile.name, mixed_runtime=runtime,
    )
    for text, expected_ids in launch["native_text_ids"].items():
        original = launch["native_text_oracle"][text]
        envelope = serialize_envelope(frontend.prepare_text(original))
        if encode_envelope(envelope, runtime) != expected_ids:
            raise AssertionError(f"native processor binding mismatch for {text!r}")
    manifest["weight_transform"]["byte_changed_tensor_count"] = len(byte_changed)
    manifest["weight_transform"]["byte_changed_tensors"] = sorted(byte_changed)
    manifest["weight_transform"]["value_invariant_transform_targets"] = sorted(set(rules) - set(byte_changed))
    manifest["status"] = "VERIFIED"
    manifest["verification"] = {
        "deployment_verified": True, "all_transformed_tensors_recomputed_exactly": True,
        "non_target_tensors_byte_identical": True,
        "native_processor_id_bindings_verified_through_trusted_envelopes": True,
        "legacy_k3_bindings_constructed": profile.name == "kimi-k3",
        "full_native_mixed_http_forward_deferred_to_server_matrix": True,
    }
    (profile.output / "build-manifest.json").write_bytes(canonical_json(manifest))
    return manifest


def build_reproduction_command(profile: Profile) -> str:
    return " ".join(shlex.quote(part) for part in [
        str(ROOT / ".venv-t03/bin/python"), str(ROOT / "scripts/run_p4_kimi_http.py"),
        "build", "--profile", profile.name,
    ])


def service_launch_bindings(build: dict, profile: Profile) -> dict:
    launch = copy.deepcopy(build["launch"])
    runtime = MixedTokenizer.from_file(build["artifact"])
    current = _prepare_launch_bindings(profile, profile.output / "native-model", runtime)
    for key in ("image_placeholder_ids", "video_placeholder_ids", "chunk_prompt_ids"):
        if launch[key] != current[key]:
            raise AssertionError(f"launch binding drift: {key}")
    for text, ids in current["native_text_ids"].items():
        if text in launch["native_text_ids"] and launch["native_text_ids"][text] != ids:
            raise AssertionError("native processor launch binding drift")
    # Add only newly supported, native-tokenizer-derived dummy bindings in memory;
    # never rewrite the already verified build manifest for server compatibility.
    launch["native_text_ids"] = current["native_text_ids"]
    launch["native_text_oracle"] = current["native_text_oracle"]
    for key in ("generation_eos_ids", "tokenizer_eos_ids", "engine_eos_ids"):
        launch[key] = current[key]
    return launch


def service_command(build: dict, profile: Profile, mode: str, backend: str, port: int):
    launch = service_launch_bindings(build, profile)
    environment = service_environment()
    environment.update({
        "VLLM_TARGET_DEVICE": "cpu", "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1", "HF_HUB_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1",
        "P4_KIMI_HTTP": profile.name,
        "P4_KIMI_NATIVE_TEXT_IDS": json.dumps(launch["native_text_ids"], separators=(",", ":")),
        "P4_KIMI_IMAGE_PLACEHOLDER_IDS": json.dumps(launch["image_placeholder_ids"]),
        "P4_KIMI_VIDEO_PLACEHOLDER_IDS": json.dumps(launch["video_placeholder_ids"]),
        "P4_KIMI_CHUNK_PROMPT_IDS": json.dumps(launch["chunk_prompt_ids"]),
        "PYTHONPATH": os.pathsep.join([
            str(profile.output / "runtime-adapter"), str(ROOT / "scripts"), str(ROOT / "src"),
            environment.get("PYTHONPATH", ""),
        ]),
    })
    if mode == "native":
        model = tokenizer = profile.output / "native-model"
        served = "kimi-native"
        environment["VLLM_PLUGINS"] = ""
        environment.pop("P4_KIMI_MIXED_DEPLOYMENT", None)
    else:
        model = profile.output / "mixed-deployment/model"
        tokenizer = profile.output / "mixed-deployment/tokenizer"
        served = "mixed-tiny"
        environment["P4_KIMI_MIXED_DEPLOYMENT"] = str(tokenizer)
        for key in ("generation_eos_ids", "tokenizer_eos_ids", "engine_eos_ids"):
            environment["P4_KIMI_" + key.upper()] = json.dumps(launch[key])
    if profile.name == "kimi-k3":
        environment["VLLM_KIMI_K3_GEMM_AR"] = "0"
        environment["VLLM_ENABLE_GEMM_RS"] = "0"
    limits = {"vision_chunk": 3} if profile.name == "kimi-k26" else {"image": 1}
    command = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", str(model), "--tokenizer", str(tokenizer),
        "--attention-backend", "KIMI_HTTP_CPU_MLA",
        "--served-model-name", served, "--host", "127.0.0.1", "--port", str(port),
        "--trust-remote-code", "--model-impl", "vllm",
        "--dtype", "float32", "--max-model-len", "256", "--max-num-seqs", "1",
        "--max-num-batched-tokens", "256", "--enforce-eager",
        "--limit-mm-per-prompt", json.dumps(limits, separators=(",", ":")),
        "--generation-config", "vllm",
        "--structured-outputs-config", json.dumps(
            {"backend": backend, "disable_any_whitespace": True}, separators=(",", ":")
        ),
    ]
    if profile.name == "kimi-k26":
        command.extend(["--chat-template-content-format", "openai"])
    if profile.name == "kimi-k3":
        command.extend([
            "--chat-template", str(profile.output / "native-model/chat_template.jinja"),
            "--block-size", "128",
            "--no-enable-prefix-caching",
        ])
    if mode == "mixed":
        command.extend([
            "--tokenizer-mode", "mixed_bytes", "--middleware",
            "mixed_tokenizer.service_guard.MixedRequestGuard",
        ])
    else:
        command.extend(["--tokenizer-mode", "hf"])
    return command, environment


def _png_url(image: Image.Image) -> tuple[str, str]:
    import base64
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=False)
    raw = buffer.getvalue()
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii"), hashlib.sha256(raw).hexdigest()


def _media_item(modality: str, array: np.ndarray, prompt: str | None = None) -> dict:
    raw = np.ascontiguousarray(array, dtype=np.uint8).tobytes(order="C")
    item = {
        "modality": modality, "shape": list(array.shape),
        "data_b64": encode_bytes(raw), "sha256": hashlib.sha256(raw).hexdigest(),
    }
    if prompt is not None:
        item["prompt"] = prompt
    return item


def make_media_cases(profile: Profile, build: dict) -> dict:
    from p4_kimi_http_runtime import encode_predecoded_video

    runtime = MixedTokenizer.from_file(build["artifact"])
    mapping = load_trusted_mapping(
        Path(build["trusted_map"]), profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )
    frontend = TrustedFrontend(
        reference_source(profile), mapping, profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
        model_profile=profile.name, mixed_runtime=runtime,
    )
    tokenizer = native_tokenizer(profile, profile.output / "native-model")
    base = np.arange(28 * 28 * 3, dtype=np.int32).reshape(28, 28, 3)
    image_array = ((base * 7 + np.array([13, 41, 83])) % 251).astype(np.uint8)
    image = Image.fromarray(image_array, mode="RGB")
    image_url, image_uuid = _png_url(image)
    native_content = [
        {"type": "image_url", "image_url": {"url": image_url}, "uuid": "p4-kimi-image-" + image_uuid},
    ]
    template_content = [{"type": "image"}]
    media = [_media_item("image", image_array)]
    modality = "image"
    media_digest = hashlib.sha256(image_array.tobytes()).hexdigest()
    if profile.name == "kimi-k26":
        chunks = []
        for chunk_index in range(2):
            frames = []
            for frame_index in range(4):
                salt = 31 * chunk_index + 17 * frame_index
                array = ((base * 5 + np.array([salt, salt + 29, salt + 61])) % 256).astype(np.uint8)
                frames.append(Image.fromarray(array, mode="RGB"))
            chunks.append(frames)
        video_url = encode_predecoded_video(chunks, list(CHUNK_PROMPTS))
        video_uuid = hashlib.sha256(video_url.encode()).hexdigest()
        native_content.append({
            "type": "video_url", "video_url": {"url": video_url},
            "uuid": "p4-kimi-video-" + video_uuid,
        })
        template_content.append({"type": "video"})
        for chunk, prompt in zip(chunks, CHUNK_PROMPTS, strict=True):
            array = np.stack([np.asarray(frame, dtype=np.uint8) for frame in chunk])
            media.append(_media_item("video_chunk", array, prompt))
        modality = "image+predecoded_video"
        media_digest = hashlib.sha256(canonical_json(media)).hexdigest()
    native_content.append({"type": "text", "text": "Describe the supplied visual input."})
    template_content.append({"type": "text", "text": "Describe the supplied visual input."})
    messages = [{"role": "user", "content": native_content}]
    template_messages = [{"role": "user", "content": template_content}]
    kwargs = {"thinking": False} if profile.name == "kimi-k3" else {}
    text = tokenizer.apply_chat_template(
        template_messages, tokenize=False, add_generation_prompt=True, **kwargs
    )
    if profile.name == "kimi-k26":
        # Native OpenAI chat resolution expands the pre-decoded video into two
        # pinned chunk prompts before MM apply(); mirror that real raw prompt.
        placeholder_text = "<|kimi_k25_video_placeholder|>"
        if text.count(placeholder_text) != 1:
            raise AssertionError("K2.6 fixture video placeholder is not unique")
        text = text.replace(placeholder_text, "".join(CHUNK_PROMPTS), 1)
    native_ids = encode_native(tokenizer, text)
    text_envelope = frontend.prepare_text(text)
    envelope = {**text_envelope, "format": "mixed-input-v2", "media": media}
    serialized = serialize_media_envelope(envelope)
    inner_payload = {key: value for key, value in envelope.items() if key != "media"}
    inner_payload["format"] = "mixed-input-v1"
    inner = serialize_envelope(inner_payload)
    mixed_ids = encode_envelope(inner, runtime)
    if native_ids != mixed_ids:
        raise AssertionError("native/mixed raw prompt IDs differ before HTTP")
    return {modality: {
        "messages": messages, "native_prompt_text": text,
        "native_prompt_token_ids": native_ids, "mixed_envelope": serialized,
        "mixed_prompt_token_ids": mixed_ids, "media_sha256": media_digest,
        "predecoded_video_chunks": 2 if profile.name == "kimi-k26" else 0,
        "encoded_video_decoding_claimed": False,
    }}


def malformed_payload(mode: str, media: dict, modality: str) -> dict:
    if mode == "native":
        messages = copy.deepcopy(media["messages"])
        content = messages[0]["content"]
        if modality == "image":
            content[0]["image_url"]["url"] = "data:application/octet-stream;base64,AA=="
        else:
            from p4_kimi_http_runtime import PREdecoded_PREFIX
            video_parts = [part for part in content if part["type"] == "video_url"]
            if len(video_parts) != 1:
                raise ValueError("video negative requires a K2.6 video request")
            video_parts[0]["video_url"]["url"] = PREdecoded_PREFIX + "!!!"
        return {"messages": messages}
    from mixed_tokenizer.codec import parse_json
    from mixed_tokenizer.media import MEDIA_INPUT_PREFIX, serialize_media_envelope
    envelope = media["mixed_envelope"]
    payload = parse_json(envelope[len(MEDIA_INPUT_PREFIX):].encode("ascii"))
    index = 0 if modality == "image" else next(
        index for index, item in enumerate(payload["media"]) if item["modality"] == "video_chunk"
    )
    payload["media"][index]["sha256"] = "0" * 64
    return {"prompt": serialize_media_envelope(payload)}


def http_json(base: str, path: str, payload: dict) -> tuple[int, dict]:
    request = urllib.request.Request(
        base + path, data=canonical_json(payload), headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, {"error": error.read(4096).decode("utf-8", errors="replace")}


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
    from p4_kimi_http_runtime import EVENT_PREFIX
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


def without_trailing_generation_eos(token_ids) -> list[int]:
    result = list(token_ids)
    while result and result[-1] in EOS_IDS:
        result.pop()
    return result


def structured_validation_ids(token_ids, reference_tokenizer) -> list[int]:
    result = list(token_ids)
    grammar_stops = {163585, 163586}  # pinned native role EOS + generation EOS
    while result and result[-1] in grammar_stops:
        result.pop()
    return result


def _legacy_inverse_text(mapping, frames: list[str], *, stream: bool) -> str:
    """Independent old-path audit; never used as the restored user display."""
    decoder = TrustedOutputDecoder(mapping)
    if not stream:
        return decoder.feed_bytes(carrier_to_bytes(frames[0])) + decoder.finish()
    return "".join(
        decoder.feed_bytes(carrier_to_bytes(frame)) for frame in frames
    ) + decoder.finish()


def response_chunk_text(mode: str, choice: dict) -> str:
    if mode == "native":
        delta = choice.get("delta")
        if isinstance(delta, dict) and "content" in delta:
            return delta.get("content") or ""
    return choice.get("text") or ""


def execute_request(
    mode: str, base: str, media: dict, *, stream: bool, constrained: bool,
    grammar_handle: str | None, mapping: BytePermutation | None, reference_tokenizer,
) -> dict:
    if mode == "native":
        path = "/v1/chat/completions"
        payload = {
            "model": "kimi-native", "messages": media["messages"],
            "max_tokens": 24 if constrained else 6, "temperature": 0.0, "seed": 20261203,
            "return_token_ids": True, "return_prompt_token_ids": True,
            "skip_special_tokens": False, "include_stop_str_in_output": True,
            "stream": stream,
            "stream_options": {"include_usage": False},
        }
    else:
        path = "/v1/completions"
        payload = {
            "model": "mixed-tiny", "prompt": media["mixed_envelope"],
            "max_tokens": 24 if constrained else 6, "temperature": 0.0, "seed": 20261203,
            "return_token_ids": True, "skip_special_tokens": False,
            "include_stop_str_in_output": True, "stream": stream,
            "stream_options": {"include_usage": False},
        }
    if not stream:
        payload.pop("stream_options", None)
    if constrained:
        if mode == "native":
            payload["response_format"] = RESPONSE_FORMAT
            payload["structured_outputs"] = {
                "json": SCHEMA, "disable_any_whitespace": True,
            }
        else:
            payload["structured_outputs"] = {
                "serialized_grammar_handle": grammar_handle,
            }
    response = None
    events = None
    if stream:
        events = http_stream(base, path, payload)
    else:
        status, response = http_json(base, path, payload)
        if status != 200:
            raise RuntimeError(f"HTTP {status}: {response}")
    replay = replay_native_openai(
        reference_tokenizer, payload, mode=mode, stream=stream,
        response=response, events=events, request_id=f"p4-kimi-{mode}",
    )
    output_ids = replay["output_ids"]
    legacy_inverse = None
    if mode == "mixed":
        legacy_inverse = _legacy_inverse_text(
            mapping, [record["text"] for record in replay["events"]], stream=stream
        )
    full_restored_text = reference_tokenizer.decode(output_ids, skip_special_tokens=False)
    emitted_ids = without_trailing_generation_eos(output_ids)
    emitted_text = reference_tokenizer.decode(emitted_ids, skip_special_tokens=False)
    if mode == "mixed" and legacy_inverse != emitted_text:
        raise AssertionError("mixed emitted bytes did not restore the original token text")
    native_response_text_matches_oracle = (
        replay["response_text"] == full_restored_text if mode == "native" else None
    )
    structured_output = None
    json_validation_ids = None
    if constrained:
        json_validation_ids = structured_validation_ids(output_ids, reference_tokenizer)
        json_text = reference_tokenizer.decode(json_validation_ids, skip_special_tokens=False)
        try:
            structured_output = json.loads(json_text)
        except json.JSONDecodeError as error:
            raise AssertionError(
                f"structured output is not one JSON value: output_ids={output_ids}, "
                f"json_validation_ids={json_validation_ids}, text={json_text!r}"
            ) from error
        if structured_output != {"city": "Paris"}:
            raise AssertionError(f"structured output mismatch: {json_text!r}")
    return {
        "output_ids": output_ids,
        "restored_text": replay["native_text"],
        # Parsed native content remains parsed; mixed transport is not semantic text.
        "response_text": (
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
        "emitted_token_ids": emitted_ids,
        "json_validation_token_ids": json_validation_ids,
        "native_api_prompt_token_ids": replay["prompt_token_ids"] if mode == "native" else None,
        "native_response_text_matches_oracle": native_response_text_matches_oracle,
        "inverse_raw_audit_matches_emitted_oracle": (
            mode != "mixed" or legacy_inverse == emitted_text
        ),
        "mixed_emitted_byte_oracle_verified": mode == "mixed",
        "structured_output": structured_output,
    }

def execute_matrix(
    profile: Profile, build: dict, mode: str, backend: str, logfile: Path,
    media_cases: dict, grammar_handle: str | None, mapping: BytePermutation | None,
    reference_tokenizer,
) -> dict:
    from collections import Counter

    port = free_port()
    command, environment = service_command(build, profile, mode, backend, port)
    if mode == "mixed":
        environment["MIXED_GRAMMAR_DIRECTORY"] = str(logfile.parent / "grammars")
    result = {
        "mode": mode, "backend": backend, "port": port,
        "server_module": "vllm.entrypoints.openai.api_server",
        "new_route_added": False, "cases": {}, "cache": {}, "bad_media": {},
        "status": "RUNNING", "server_command": command,
    }
    partial_path = logfile.parent / f"{mode}-partial.json"

    def write():
        partial_path.write_bytes(canonical_json(result))

    write()
    with server(command, environment, logfile) as (base, server_pid):
        result["server_pid"] = server_pid
        startup_offset = logfile.stat().st_size if logfile.exists() else 0
        _, startup_events = read_events(logfile, 0)
        result["startup_adapter_events"] = sum(
            event.get("kind") == "adapter_installed" for event in startup_events
        )
        if result["startup_adapter_events"] < 1:
            raise AssertionError("scoped runtime adapter was not installed")

        def one_request(media: dict, *, stream: bool, constrained: bool):
            offset = logfile.stat().st_size if logfile.exists() else startup_offset
            case = execute_request(
                mode, base, media, stream=stream, constrained=constrained,
                grammar_handle=grammar_handle, mapping=mapping,
                reference_tokenizer=reference_tokenizer,
            )
            _, events = read_events(logfile, offset)
            counts = Counter(event.get("kind") for event in events)
            prompts = [event for event in events if event.get("kind") == "prompt"]
            if not prompts:
                raise AssertionError(f"missing actual processed prompt event: {mode}")
            processed = prompts[-1].get("prompt_token_ids")
            if not isinstance(processed, list) or not processed:
                raise AssertionError("invalid processed prompt token IDs")
            case.update({
                "processed_prompt_token_ids": processed,
                "event_counts": dict(counts),
                "actual_processor_execution": counts["context_processor"],
                "actual_vision_execution": counts["visual"],
                "actual_projector_execution": counts["projector"],
                "stream": stream, "constrained": constrained,
            })
            return case

        for modality, media in media_cases.items():
            for constraint_name, constrained in (("unconstrained", False), ("json", True)):
                for transport in ("plain", "stream"):
                    key = f"{modality}/{constraint_name}/{transport}"
                    case = one_request(media, stream=transport == "stream", constrained=constrained)
                    if not constrained and transport == "plain":
                        if any(case[name] < 1 for name in (
                            "actual_processor_execution", "actual_vision_execution",
                            "actual_projector_execution",
                        )):
                            raise AssertionError(f"first {mode} request did not execute real MM stack")
                    result["cases"][key] = case
                    write()
            repeat_key = f"{modality}/unconstrained/plain"
            original = result["cases"][repeat_key]
            repeat = one_request(media, stream=False, constrained=False)
            for name in (
                "actual_processor_execution", "actual_vision_execution", "actual_projector_execution"
            ):
                if repeat[name] != 0:
                    raise AssertionError(f"cache repeat re-executed {name}: {mode} {repeat[name]}")
            if any(repeat[name] != original[name] for name in (
                "processed_prompt_token_ids", "output_ids", "restored_text"
            )):
                raise AssertionError("cache repeat changed processed prompt/output evidence")
            repeat["cache_reused"] = True
            result["cache"][modality] = repeat
            write()

        bad_modalities = ("image", "video") if profile.name == "kimi-k26" else ("image",)
        media = next(iter(media_cases.values()))
        for modality in bad_modalities:
            offset = logfile.stat().st_size if logfile.exists() else startup_offset
            malformed = malformed_payload(mode, media, modality)
            if mode == "native":
                path = "/v1/chat/completions"
                payload = {
                    "model": "kimi-native", "messages": malformed["messages"],
                    "max_tokens": 1, "temperature": 0.0, "return_token_ids": True,
                }
            else:
                path = "/v1/completions"
                payload = {
                    "model": "mixed-tiny", "prompt": malformed["prompt"],
                    "max_tokens": 1, "temperature": 0.0, "return_token_ids": True,
                }
            status, response = http_json(base, path, payload)
            _, events = read_events(logfile, offset)
            counts = Counter(event.get("kind") for event in events)
            forbidden = sum(counts[name] for name in ("context_processor", "visual", "projector"))
            record = {
                "status_code": status, "response_error_type": (
                    response.get("error", {}).get("type")
                    if isinstance(response.get("error"), dict) else "redacted"
                ),
                "event_counts": dict(counts), "processor_or_vision_calls": forbidden,
                "rejected_before_processor_or_vision": status == 400 and forbidden == 0,
                "raw_response_retained": False,
            }
            result["bad_media"][modality] = record
            if not record["rejected_before_processor_or_vision"]:
                raise AssertionError(f"malformed {modality} did not fail closed with HTTP 400: {record}")
            write()
    result["status"] = "PASS"
    result["log_sha256"] = sha256(logfile)
    write()
    return result


def direct_source_evidence() -> dict[str, str]:
    return {
        "scripts/run_p4_kimi_http.py": sha256(ROOT / "scripts/run_p4_kimi_http.py"),
        "scripts/p4_native_output.py": sha256(ROOT / "scripts/p4_native_output.py"),
        "scripts/p4_kimi_http_runtime.py": sha256(ROOT / "scripts/p4_kimi_http_runtime.py"),
        "scripts/verify_p4_kimi_http_weights.py": sha256(DIRECT_VERIFIER),
        "scripts/build_p4_kimi_fixtures.py": sha256(ROOT / "scripts/build_p4_kimi_fixtures.py"),
    }


def direct_reproduction_command(profile: Profile, attempt: int) -> str:
    command = " ".join(shlex.quote(part) for part in [
        str(ROOT / ".venv-t03/bin/python"), str(DIRECT_VERIFIER),
        "run", "--profile", profile.name, "--attempt", str(attempt),
    ])
    return f"P4_KIMI_LARGE_OUTPUT_ROOT={shlex.quote(str(LARGE_ARTIFACTS))} {command}"


def latest_direct_pass(profile: Profile) -> dict:
    candidates = attempt_report_paths(profile, "direct")
    attempts = sorted(
        (read_attempt_report(path, profile) for path in candidates),
        key=lambda item: item["attempt"],
    )
    if not attempts or attempts[-1]["status"] != "PASS":
        next_attempt = attempts[-1]["attempt"] + 1 if attempts else 1
        raise AssertionError(
            "current direct native/permuted-native hidden/logits/top-k PASS is required: "
            + direct_reproduction_command(profile, next_attempt)
        )
    latest = attempts[-1]
    if latest["build_manifest_sha256"] != sha256(profile.output / "build-manifest.json"):
        raise AssertionError("latest direct PASS is bound to a different HTTP build")
    if latest["source_files_sha256"] != direct_source_evidence():
        raise AssertionError("latest direct PASS transform/runtime/verifier source bytes are stale")
    if latest.get("worker_source_files") != worker_source_evidence():
        raise AssertionError("latest direct PASS worker bytes differ from the global freeze")
    if latest.get("native_report_sha256") != NATIVE_REPORT_SHA256 or latest.get(
        "native_review_sha256"
    ) != NATIVE_REVIEW_SHA256:
        raise AssertionError("latest direct PASS cites non-final native evidence")
    run_dir = Path(latest["run_dir"])
    for mode in ("native", "mixed"):
        for field, relative in (
            (f"{mode}_log_sha256", f"{mode}.log"),
        ):
            if latest.get(field) != sha256(run_dir / relative):
                raise AssertionError(f"latest direct {mode} log hash mismatch")
        if latest["raw_sha256"][mode] != sha256(run_dir / mode / "tensors.safetensors"):
            raise AssertionError(f"latest direct {mode} raw tensor hash mismatch")
        if latest["capture_sha256"][mode] != sha256(run_dir / mode / "capture.json"):
            raise AssertionError(f"latest direct {mode} capture hash mismatch")
    if not latest["comparisons"]["top_k"] or not all(
        item["token_ids_exact"] for item in latest["comparisons"]["top_k"].values()
    ):
        raise AssertionError("latest direct PASS lacks exact full-logits top-k ID parity")
    report_path = run_dir / "report.json"
    return {
        "attempt": latest["attempt"], "status": "PASS", "report": str(report_path),
        "report_sha256": sha256(report_path),
        "build_manifest_sha256": latest["build_manifest_sha256"],
        "source_files_sha256": latest["source_files_sha256"],
        "raw_sha256": latest["raw_sha256"], "capture_sha256": latest["capture_sha256"],
        "reproduction_command": direct_reproduction_command(profile, latest["attempt"]),
    }


def run_pair(profile: Profile, backend: str, attempt: int) -> dict:
    build = verify_build(profile)
    direct = latest_direct_pass(profile)
    run_dir = large_profile_output(profile) / "runs" / f"{backend}-attempt{attempt}"
    if run_dir.exists():
        raise FileExistsError(f"attempt is immutable: {run_dir}")
    run_dir.mkdir(parents=True)
    report_path = run_dir / "report.json"
    worker_sources = worker_source_evidence()
    report = {
        "schema_version": 1, "profile": profile.name, "backend": backend, "attempt": attempt,
        "run_dir": str(run_dir), "status": "RUNNING",
        "build_manifest_sha256": sha256(profile.output / "build-manifest.json"),
        "native_report": str(NATIVE_REPORT), "native_report_sha256": sha256(NATIVE_REPORT),
        "native_review": str(NATIVE_REVIEW), "native_review_sha256": sha256(NATIVE_REVIEW),
        "native_weights_sha256": build["weight_transform"]["source_model_sha256"],
        "mixed_weights_sha256": build["weight_transform"]["mixed_model_sha256"],
        "offline": True, "encoded_video_decoding_claimed": False,
        "lock": LOCK, "lock_covers_complete_native_then_mixed_driver": True,
        "worker_source_files": worker_sources,
        "direct_weight_parity": direct,
    }

    def write():
        report_path.write_bytes(canonical_json(report))

    write()
    try:
        if not all(item["matches_global_freeze"] for item in worker_sources):
            raise AssertionError("worker source bytes differ from the global freeze")
        runtime = MixedTokenizer.from_file(build["artifact"])
        factory = TrustedGrammarFactory(
            source_dir=reference_source(profile), artifact=Path(build["artifact"]),
            trusted_map=Path(build["trusted_map"]),
            profile=profile.output / "mixed-deployment/tokenizer/grammar_profile.json",
            output_dir=run_dir / "grammars", backend=backend, model_profile=profile.name,
        )
        compiled = factory.response_format(RESPONSE_FORMAT)
        grammar_handle = compiled["handle"]
        expected_prefix = "mgram_" if backend == "xgrammar" else "lgram_"
        if not grammar_handle.startswith(expected_prefix):
            raise AssertionError(f"wrong grammar backend artifact: {grammar_handle}")
        report["grammar"] = compiled
        mapping = load_trusted_mapping(
            Path(build["trusted_map"]), profile_id=runtime.profile_id,
            artifact_digest=runtime.artifact_digest,
            permutation_commitment=runtime.permutation_commitment,
        )
        media_cases = make_media_cases(profile, build)
        reference_tokenizer = native_tokenizer(profile, profile.output / "native-model")
        report["media"] = {
            modality: {
                "media_sha256": values["media_sha256"],
                "native_prompt_token_ids": values["native_prompt_token_ids"],
                "mixed_prompt_token_ids": values["mixed_prompt_token_ids"],
                "predecoded_video_chunks": values["predecoded_video_chunks"],
                "encoded_video_decoding_claimed": False,
            }
            for modality, values in media_cases.items()
        }
        report["native"] = execute_matrix(
            profile, build, "native", backend, run_dir / "native.log",
            media_cases, None, None, reference_tokenizer,
        )
        report["mixed"] = execute_matrix(
            profile, build, "mixed", backend, run_dir / "mixed.log",
            media_cases, grammar_handle, mapping, reference_tokenizer,
        )
        comparisons = {}
        for key, native in report["native"]["cases"].items():
            mixed = report["mixed"]["cases"][key]
            if key.endswith("/plain"):
                stream_key = key[:-5] + "stream"
                for mode, case in (("native", native), ("mixed", mixed)):
                    stream_case = report[mode]["cases"][stream_key]
                    if case["output_ids"] != stream_case["output_ids"]:
                        raise AssertionError(f"plain/stream IDs differ: {mode}/{key}")
                    if case["restored_text"] != stream_case["restored_text"] or case["response_text"] != stream_case["response_text"]:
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
        for modality, native in report["native"]["cache"].items():
            mixed = report["mixed"]["cache"][modality]
            if any(native[name] != mixed[name] for name in (
                "processed_prompt_token_ids", "output_ids", "restored_text"
            )):
                raise AssertionError("native/mixed cache repeat mismatch")
        expected_bad = {"image", "video"} if profile.name == "kimi-k26" else {"image"}
        for mode in ("native", "mixed"):
            if set(report[mode]["bad_media"]) != expected_bad:
                raise AssertionError("missing malformed-media evidence")
        report["comparisons"] = comparisons
        report["parser_binding_evidence"] = {
            "build_manifest_sha256": sha256(profile.output / "build-manifest.json"),
            "native_parser": build["parser_evidence"]["native_parser"],
            "legacy_k3_bindings_constructed_and_transcript_checked": profile.name == "kimi-k3",
            "http_tool_call_parser_coverage_claimed": False,
        }
        report["assertions"] = {
            "native_and_mixed_required_modalities": True,
            "unconstrained_and_response_format_json": True,
            "xgrammar_and_guidance_independent": backend in {"xgrammar", "guidance"},
            "plain_stream_ids_and_text_equal": True,
            "original_token_ids_and_text_restored": True,
            "processor_cache_hits": True,
            "repeat_processor_vision_projector_counts_zero": True,
            "bad_media_fail_closed_http_400_before_processor_vision": True,
            "real_processor_vision_projector_execution": True,
            "native_mixed_prompt_and_output_parity": True,
            "new_http_route_added": False, "quality_or_performance_claimed": False,
        }
        report["status"] = "PASS"
    except Exception as error:
        report["status"] = "FAIL"
        for mode in ("native", "mixed"):
            partial_path = run_dir / f"{mode}-partial.json"
            if partial_path.exists():
                report[f"{mode}_partial"] = json.loads(partial_path.read_text())
        report["error"] = {
            "type": f"{type(error).__module__}.{type(error).__name__}",
            "message": str(error), "traceback": traceback.format_exc(),
        }
    finally:
        report["logs_sha256"] = {
            path.name: sha256(path) for path in sorted(run_dir.glob("*.log"))
        }
        write()
    return report


def reproduction_command(profile: Profile, backend: str, attempt: int) -> str:
    inner = " ".join([
        "HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1",
        f"P4_KIMI_LARGE_OUTPUT_ROOT={shlex.quote(str(LARGE_ARTIFACTS))}",
        "VLLM_TARGET_DEVICE=cpu VLLM_NO_USAGE_STATS=1",
        shlex.quote(sys.executable), shlex.quote(str(Path(__file__).resolve())),
        "run", "--profile", shlex.quote(profile.name), "--backend", backend,
        "--attempt", str(attempt),
    ])
    return (
        f"cd {shlex.quote(str(ROOT))} && "
        f"flock -x {LOCK} -c {shlex.quote(inner)}"
    )


def aggregate(selected: list[Profile]) -> dict:
    worker_sources = worker_source_evidence()
    profiles = []
    failed = False
    for profile in selected:
        build_path = profile.output / "build-manifest.json"
        build = json.loads(build_path.read_text())
        transform = build["weight_transform"]
        if build["native_report_sha256"] != NATIVE_REPORT_SHA256 or sha256(NATIVE_REPORT) != NATIVE_REPORT_SHA256:
            raise AssertionError("HTTP aggregate is not bound to final frozen native v7")
        if build["native_review_sha256"] != NATIVE_REVIEW_SHA256 or sha256(NATIVE_REVIEW) != NATIVE_REVIEW_SHA256:
            raise AssertionError("HTTP aggregate is not bound to final native review v2")
        direct = latest_direct_pass(profile)
        direct_history = []
        for path in attempt_report_paths(profile, "direct"):
            item = read_attempt_report(path, profile)
            direct_history.append({
                "attempt": item["attempt"], "status": item["status"],
                "report": str(path), "report_sha256": sha256(path),
                "error_type": (item.get("error") or {}).get("type"),
            })
        runs = {}
        for backend in ("xgrammar", "guidance"):
            candidates = attempt_report_paths(profile, "runs", backend)
            attempts = sorted(
                (read_attempt_report(path, profile, backend) for path in candidates),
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
                "attempt_count": len(attempts), "attempts": history,
                "all_failed_attempts_preserved": [
                    str(Path(item["run_dir"]) / "report.json") for item in attempts if item["status"] != "PASS"
                ],
                "latest": latest,
            }
            if latest is None or latest["status"] != "PASS":
                failed = True
            else:
                if latest.get("worker_source_files") != worker_sources:
                    raise AssertionError("latest HTTP PASS worker bytes differ from current global freeze")
                if latest["build_manifest_sha256"] != sha256(build_path):
                    raise AssertionError("latest build manifest hash mismatch")
                if latest["native_report_sha256"] != NATIVE_REPORT_SHA256:
                    raise AssertionError("latest HTTP PASS cites a non-final native report")
                if latest["native_review_sha256"] != NATIVE_REVIEW_SHA256:
                    raise AssertionError("latest HTTP PASS cites a non-final native review")
                if latest["native_weights_sha256"] != transform["source_model_sha256"]:
                    raise AssertionError("latest native weights hash mismatch")
                if latest["mixed_weights_sha256"] != transform["mixed_model_sha256"]:
                    raise AssertionError("latest mixed weights hash mismatch")
                if latest.get("direct_weight_parity", {}).get("report_sha256") != direct["report_sha256"]:
                    raise AssertionError("latest HTTP PASS is not bound to current direct weight parity")
                run_record["direct_weight_parity"] = direct
                run_record["current_exact_reproduction_command"] = reproduction_command(
                    profile, backend, latest["attempt"]
                )
                for filename, expected in latest.get("logs_sha256", {}).items():
                    path = Path(latest["run_dir"]) / filename
                    if sha256(path) != expected:
                        raise AssertionError("latest log hash mismatch")
                    text = path.read_text(errors="replace")
                    for marker in (
                        "data:image/png;base64,", "data:application/x-kimi-predecoded;base64,",
                        '"data_b64"', "mixed-input-v2:",
                    ):
                        if marker in text:
                            raise AssertionError(f"raw media/envelope marker leaked into latest log: {filename}")
                run_record["raw_media_or_envelope_markers_absent_from_latest_logs"] = True
                native = latest["native"]
                mixed = latest["mixed"]
                if len(native["cases"]) != 4 or len(mixed["cases"]) != 4:
                    raise AssertionError("latest PASS must contain four matrix cases per side")
                expected_bad = 2 if profile.name == "kimi-k26" else 1
                if len(native["cache"]) != 1 or len(mixed["cache"]) != 1:
                    raise AssertionError("latest PASS must contain one cache repeat per side")
                if len(native["bad_media"]) != expected_bad or len(mixed["bad_media"]) != expected_bad:
                    raise AssertionError("latest PASS lacks required malformed-media evidence")
                per_side = len(native["cases"]) + len(native["cache"]) + len(native["bad_media"])
                run_record["evidence_counts"] = {
                    "native_matrix_cases": 4, "mixed_matrix_cases": 4,
                    "native_cache_repeats": 1, "mixed_cache_repeats": 1,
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
            "profile": profile.name, "source_model": build["source_model"],
            "source_revision": build["source_revision"],
            "native_report": str(NATIVE_REPORT), "native_report_sha256": NATIVE_REPORT_SHA256,
        "native_review": str(NATIVE_REVIEW), "native_review_sha256": NATIVE_REVIEW_SHA256,
            "build_manifest": str(build_path), "build_manifest_sha256": sha256(build_path),
            "build_reproduction_command": build_reproduction_command(profile),
            "artifact": build["artifact"], "artifact_sha256": sha256(Path(build["artifact"])),
            "trusted_map": build["trusted_map"], "trusted_map_sha256": sha256(Path(build["trusted_map"])),
            "weight_transform": {
                key: transform[key] for key in (
                    "kind", "tensor_count", "parameter_count", "changed_tensor_count",
                    "byte_changed_tensor_count", "value_invariant_transform_targets",
                    "source_model_sha256", "mixed_model_sha256", "token_rows_permuted",
                    "latent_or_vision_internal_bases_permuted",
                )
            },
            "weight_verification": build["verification"],
            "direct_weight_parity": {"latest": direct, "attempts": direct_history},
            "parser_evidence": build["parser_evidence"],
            "media_scope": build["media_scope"],
            "preserved_failed_build_directories": failed_builds,
            "failure_chain_inventories": [
                {"path": str(path), "sha256": sha256(path)}
                for path in sorted(ARTIFACTS.glob(profile.tag + "-*-inventory.json"))
            ],
            "runs": runs,
        })
    latest_records = [
        profile["runs"][backend] for profile in profiles for backend in ("xgrammar", "guidance")
        if "evidence_counts" in profile["runs"][backend]
    ]
    summary = {
        "profiles_with_latest_pass": sum(
            all("evidence_counts" in item["runs"][backend] for backend in ("xgrammar", "guidance"))
            for item in profiles
        ),
        "backend_pairs_with_latest_pass": len(latest_records),
        "native_mixed_comparison_pairs": sum(
            item["evidence_counts"]["native_mixed_comparison_pairs"] for item in latest_records
        ),
        "matrix_requests_native_and_mixed": sum(
            item["evidence_counts"]["native_matrix_cases"] + item["evidence_counts"]["mixed_matrix_cases"]
            for item in latest_records
        ),
        "cache_repeat_requests": sum(
            item["evidence_counts"]["native_cache_repeats"] + item["evidence_counts"]["mixed_cache_repeats"]
            for item in latest_records
        ),
        "fail_closed_rejections": sum(
            item["evidence_counts"]["native_fail_closed_rejections"]
            + item["evidence_counts"]["mixed_fail_closed_rejections"] for item in latest_records
        ),
        "latest_http_requests_total": sum(
            item["evidence_counts"]["http_requests_including_cache_and_rejections"] for item in latest_records
        ),
    }
    verification_path = ARTIFACTS / "verification-status.json"
    verification = json.loads(verification_path.read_text()) if verification_path.exists() else {"status": "MISSING"}
    if verification.get("status") != "PASS":
        failed = True
    summary["focused_tests_run"] = sum(
        command.get("tests_run") or 0 for command in verification.get("commands", [])
    )
    return {
        "format": "nine-model-p4-kimi-http-v1", "status": "FAIL" if failed else "PASS",
        "scope": "real native/mixed Kimi multimodal HTTP on random tiny FP32 fixtures; no quality/performance claim",
        "native_report": str(NATIVE_REPORT), "native_report_sha256": NATIVE_REPORT_SHA256,
        "native_review": str(NATIVE_REVIEW), "native_review_sha256": NATIVE_REVIEW_SHA256,
        "worker_source_files": worker_sources,
        "summary": summary, "profiles": profiles, "verification": verification,
        "report_reproduction_command": " ".join([
            f"cd {shlex.quote(str(ROOT))} &&", shlex.quote(sys.executable),
            shlex.quote(str(Path(__file__).resolve())), "report", "--profile", "all",
        ]),
        "source_files_sha256": {
            "scripts/run_p4_kimi_http.py": sha256(ROOT / "scripts/run_p4_kimi_http.py"),
            "scripts/p4_kimi_http_runtime.py": sha256(ROOT / "scripts/p4_kimi_http_runtime.py"),
            "scripts/verify_p4_kimi_http_weights.py": sha256(DIRECT_VERIFIER),
            "tests/test_p4_kimi_http.py": sha256(ROOT / "tests/test_p4_kimi_http.py"),
        },
        "resource_coordination": {
            "large_output_root": str(LARGE_ARTIFACTS),
            "lock": LOCK, "latest_http_runs_executed_under_lock": True,
            "lock_covers_complete_native_then_mixed_driver_lifetime": True,
            "build_unit_test_and_report_commands_require_lock": False,
            "all_server_lifecycles_serialized": True,
        },
        "constraints": {
            "network_used": False, "full_weights_downloaded": False,
            "shared_source_or_existing_driver_modified_by_http_task": False,
            "processor_artifacts_modified": False, "model_materials_modified": False,
            "new_http_route_added": False, "mocked_model_outputs": False,
            "sampler_or_weights_replaced_at_runtime": False,
            "encoded_video_decoder_used_or_claimed": False,
        },
        "limitations": [
            "Random tiny FP32 weights establish architecture-preserving execution and native/mixed equivalence only; no pretrained quality, production performance, or quantization claim.",
            "Offline eager CPU vLLM, temperature 0, seed 20261203, at most 6 unconstrained or 24 constrained output tokens, max model length 256.",
            "K3 is image-only with one 28x28 RGB image. K2.6 uses one image plus two pre-decoded chunks of four 28x28 RGB frames; encoded-video decoding is not tested or claimed.",
            "The scoped K2.6 connector accepts only the canonical pre-decoded RGB fixture envelope; this is not a general video-URL codec implementation.",
            "K3's artifact-local narrow chat template mirrors pinned XTML role markers for the tested non-thinking text/image request; it is not a general chat-template compatibility claim.",
            "K3 legacy parser bindings and transcript are built and checked, but these HTTP cases do not claim tool-call/reasoning-parser output coverage.",
            "Native constrained requests use response_format/json_schema; mixed requests use the existing trusted serialized grammar handle for the identical schema.",
            "Full parity retains all output IDs/text. The mixed emitted-carrier oracle excludes only trailing generation EOS 163586; JSON syntax validation separately excludes trailing tokenizer grammar stops 163585/163586.",
            "Requests use the existing include_stop_str_in_output field so stop-token text is retained for full plain/stream parity. Independent restored text is decoded from original output IDs; native OpenAI detokenizer prefix-space behavior is recorded separately and is not used as the mixed byte oracle.",
            "Mixed artifacts retain their original bytes; an exact model/tokenizer-path runtime adapter verifies the on-disk generation EOS against artifact controls and exposes the validated role/generation EOS union to both mixed grammar backends.",
            "HTTP-only adapters preserve packed conv/expert values, bind explicit native/carrier processor dummy spellings, and alias single engine-owned KDA/K3-MLA cache slots without replacing computation. K3 uses one 128-token MLA block; tiny MLA 16/128-block equivalence is independently tested.",
            "Every HTTP PASS is gated by direct real native/permuted-native image/video embedding, prefill and two fixed-input cache-decode hidden/logits comparisons (rtol=2e-4, atol=2e-5) plus exact top-8 token-ID parity; HTTP autoregressive full-ID/restored-text gates remain separate and exact.",
            "The earlier HTTP builds incorrectly permuted attention o_proj input bases and were quarantined byte-for-byte with inventories; current artifacts permute only residual output dimensions for those tensors.",
            "Earlier failed attempts and failed build directories are retained as failure evidence, not rewritten as passes.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "verify", "run", "report"))
    parser.add_argument("--profile", choices=(*PROFILES, "all"), default="kimi-k3")
    parser.add_argument("--backend", choices=("xgrammar", "guidance", "all"), default="xgrammar")
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args(argv)
    selected = list(PROFILES.values()) if args.profile == "all" else [PROFILES[args.profile]]
    failed = False
    for profile in selected:
        if args.command == "build":
            try:
                manifest = build_fixture(profile)
                result = {
                    "profile": profile.name, "status": "PASS",
                    "build": str(profile.output / "build-manifest.json"),
                    "changed_tensors": manifest["weight_transform"]["changed_tensor_count"],
                }
            except Exception:
                traceback.print_exc()
                if profile.output.exists() and not (profile.output / "build-manifest.json").exists():
                    target = ARTIFACTS / f"{profile.tag}.build-failed-{time.time_ns()}"
                    os.rename(profile.output, target)
                elif profile.output.exists():
                    target = ARTIFACTS / f"{profile.tag}.build-failed-{time.time_ns()}"
                    os.rename(profile.output, target)
                failed = True
                continue
        elif args.command == "verify":
            manifest = verify_build(profile)
            result = {"profile": profile.name, "status": "PASS", "verification": manifest["verification"]}
        elif args.command == "run":
            backends = ("xgrammar", "guidance") if args.backend == "all" else (args.backend,)
            for backend in backends:
                result = run_pair(profile, backend, args.attempt)
                failed |= result["status"] != "PASS"
                print(json.dumps({
                    "profile": profile.name, "backend": backend, "status": result["status"],
                    "report": str(Path(result["run_dir"]) / "report.json"),
                }), flush=True)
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
