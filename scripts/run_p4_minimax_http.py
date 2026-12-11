#!/usr/bin/env python3
"""Scoped native/mixed MiniMax-M3 P4 HTTP acceptance.

Uses existing chat-completions and completions routes. The mixed checkpoint is
an exact token-row and hidden-basis permutation of the tiny native tensors,
bound to the profile's reviewed runtime artifact and trusted byte permutation.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.request

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from build_p4_minimax_fixture import command_evidence, process_deterministic_media
from mixed_tokenizer.build import construct_payload, load_trusted_mapping
from mixed_tokenizer.codec import canonical_json, load_json
from mixed_tokenizer.deployment import build_tokenizer_deployment, verify_deployment
from mixed_tokenizer.frontend import TrustedOutputDecoder, serialize_envelope
from mixed_tokenizer.grammar_build import build_profile
from mixed_tokenizer.grammar_options import frontend_options_from_vllm
from mixed_tokenizer.legacy_bindings import build_legacy_parser_bindings
from mixed_tokenizer.parser_bindings import build_parser_terminal_bindings
from mixed_tokenizer.profiles import PROFILES as MODEL_PROFILES
from mixed_tokenizer.reference import load_reference
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.service import service_environment
from mixed_tokenizer.transport import carrier_to_bytes, encode_envelope
from p4_native_output import replay_native_openai
from mixed_tokenizer.trusted_constraints import GrammarSpec, TrustedGrammarFactory

NATIVE = ROOT / "artifacts/p4-tiny/minimax3"
BUNDLE = ROOT / "artifacts/presearch-nine-v2/minimax-m3/bundle"
ARTIFACTS = ROOT / "artifacts/p4-minimax-http"
GATE_DECISION = ARTIFACTS / "xgrammar-gate-decision-v1.json"
GATE_DECISION_SHA256 = "698bcfd7e410142e35a8e2e9f02c45f15dea03ec0f89377c3d40cba699dd9ff6"
GATE_REVIEW_REQUEST_SHA256 = "adde78c7d6756a773cbc5927a6bb6159ee6196fe7e00c359ecb3b31c4ff661ae"
FINAL_REPORT = ROOT / "verification/reports/nine-model-p4/minimax-http-v1.json"
RUNTIME_SOURCE = ROOT / "scripts/p4_minimax_http_runtime.py"
LOCK = "/tmp/scheme3-p4-http.lock"
PROFILE = MODEL_PROFILES["minimax-m3"]
SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string", "enum": ["Paris"]}},
    "required": ["city"],
    "additionalProperties": False,
}
RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "p4_minimax_city", "strict": True, "schema": SCHEMA},
}
STOP_IDS = [200020]
IMAGE_ID = 200025
VIDEO_ID = 200026
EXPECTED_TEXT = '{"city":"Paris"}'


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_gate_decision() -> dict:
    """Require the exact parent-reviewed, additive gate correction."""
    record = json.loads(GATE_DECISION.read_text())
    assert sha256(GATE_DECISION) == GATE_DECISION_SHA256
    assert record["schema"] == "minimax-http-xgrammar-gate-decision-v1"
    assert record["status"] == "APPROVED_SCOPED_GATE_CORRECTION"
    assert record["not_a_final_http_cell"] is True
    request = record["request"]
    request_path = Path(request["path"])
    assert request_path == ARTIFACTS / "xgrammar-gate-review-request-v1.json"
    assert request["sha256"] == GATE_REVIEW_REQUEST_SHA256
    assert sha256(request_path) == request["sha256"]
    reviewed = record["reviewed_evidence"]
    historical = (
        ("xgrammar_attempt21", "attempt21/xgrammar", "FAIL"),
        ("guidance_attempt22", "attempt22/guidance", "PASS"),
    )
    for key, relative, status in historical:
        evidence = reviewed[key]
        path = Path(evidence["path"])
        assert path == ARTIFACTS / relative / "report.json"
        assert sha256(path) == evidence["sha256"]
        assert json.loads(path.read_text())["status"] == status
    decision = record["decision"]
    assert decision["eos_token_id"] == STOP_IDS[0]
    assert decision["required_exact_text"] == EXPECTED_TEXT
    assert set(decision["approved_backend_specific_expected_emitted_ids"]) == {
        "xgrammar", "guidance"
    }
    return record


def reviewed_expected_ids(native, backend: str) -> tuple[list[int], list[int]]:
    decision = load_gate_decision()["decision"]
    expected = list(decision["approved_backend_specific_expected_emitted_ids"][backend])
    canonical = native.encode(EXPECTED_TEXT, add_special_tokens=False)
    guidance = decision["approved_backend_specific_expected_emitted_ids"]["guidance"]
    assert canonical == guidance
    if backend == "guidance":
        assert expected == canonical
    assert native.decode(expected, skip_special_tokens=False).encode("utf-8") == EXPECTED_TEXT.encode("utf-8")
    return expected, canonical


def tensor_sha(value) -> str:
    import torch

    tensor = value.detach().cpu().contiguous()
    try:
        raw = tensor.view(torch.uint8).numpy().tobytes()
    except RuntimeError:
        raw = tensor.numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def exception_record(exc: BaseException, stage: str) -> dict:
    return {
        "status": "FAIL",
        "stage": stage,
        "error_type": f"{type(exc).__module__}.{type(exc).__qualname__}",
        "error": str(exc),
        "traceback": traceback.format_exc(),
    }


def reference_source() -> Path:
    return ROOT.parent / "model-materials" / PROFILE.material_dir


def prepare_media():
    """Use the canonical native processor inputs: one image and twelve frames."""
    processed = process_deterministic_media(NATIVE)
    # Recreate the exact deterministic source pixels rather than deriving media
    # from processed tensors. This is the same pinned fixture construction.
    image_array = (
        np.arange(56 * 56 * 3, dtype=np.int32).reshape(56, 56, 3) % 251
    ).astype(np.uint8)
    frame = np.arange(12, dtype=np.int32).reshape(12, 1, 1, 1)
    frames = ((image_array.astype(np.int32)[None] + 7 * frame) % 251).astype(np.uint8)
    # Keep the builder's processor result as the authoritative grid/token check.
    assert processed["image_grid_thw"].tolist() == [[1, 4, 4]]
    assert processed["video_grid_thw"].tolist() == [[6, 4, 4]]
    assert len(processed["input_ids"][0]) == 50
    image = Image.fromarray(image_array, mode="RGB")
    video = frames.copy()
    metadata = {
        "total_num_frames": 12,
        "fps": 1.0,
        "duration": 12.0,
        "frames_indices": list(range(12)),
        "height": 56,
        "width": 56,
    }
    return image, video, metadata


def trusted_native_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        NATIVE, local_files_only=True, trust_remote_code=True
    )


def prepare_trusted_text(text, native, runtime, permutation, reference) -> dict:
    """Canonical per-original-token segments for MiniMax's None postprocessor.

    The shared TrustedFrontend accepts only Qwen/Smol postprocessors. This
    scoped client preserves the exact native IDs without relaxing that module.
    """
    from mixed_tokenizer.codec import encode_bytes

    ids = native.encode(text, add_special_tokens=False)
    original_by_id = dict(reference.vocab)
    for entry in reference.tokenizer["added_tokens"]:
        original_by_id[entry["id"]] = entry["content"].encode("utf-8")
    segments = []
    for token_id in ids:
        if token_id in runtime.added_ids:
            runtime.accept_added_id(token_id)
            segments.append({"kind": "added", "id": token_id})
            continue
        mixed = permutation.apply(original_by_id[token_id])
        if runtime.encode_segment(mixed) != [token_id]:
            raise ValueError(f"native token {token_id} lacks exact mixed one-token span")
        segments.append({"kind": "ordinary", "bytes_b64": encode_bytes(mixed)})
    return {
        "format": "mixed-input-v1",
        "profile_id": runtime.profile_id,
        "artifact_sha256": runtime.artifact_digest,
        "segments": segments,
    }


def timestamp_bindings(native) -> dict[str, list[int]]:
    result = {}
    for second in range(60):
        text = f"]<]{second:.1f} seconds[>["
        ids = native.encode(text, add_special_tokens=False)
        if not ids:
            raise ValueError(f"native timestamp has no token IDs: {text}")
        result[text] = ids
    return result


def render_chat(native) -> str:
    # The pinned MiniMax template consumes internal image/video content types;
    # vLLM's chat parser produces these from native image_url/video_url parts.
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "video"},
                {"type": "text", "text": "Inspect the image and 12-frame video; city Paris."},
            ],
        }
    ]
    text = native.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        thinking_mode="disabled",
    )
    assert text.count("]<]image[>[") == 1
    assert text.count("]<]video[>[") == 1
    return text


def prepare_bundle():
    runtime_path = BUNDLE / "runtime/mixed_tokenizer.json"
    trusted_map = BUNDLE / "trusted/byte_permutation.json"
    runtime = MixedTokenizer.from_file(
        runtime_path,
        expected_digest="49b09cbf4b2d8bf7374e5a49cb6fb62538464a27764a627cf03cadaa7dfdf635",
    )
    permutation = load_trusted_mapping(
        trusted_map,
        profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )
    reconstructed = construct_payload(
        reference_source(), permutation, runtime.profile_id, model_profile=PROFILE
    )
    if canonical_json(reconstructed) != canonical_json(load_json(runtime_path)["payload"]):
        raise ValueError("existing runtime artifact does not match its pinned reference")
    assert runtime.profile_id == "c6cd761f-4bb4-42e6-be4d-e0805eb8cec7"
    assert runtime.model_vocab_size == 200064
    return runtime_path, trusted_map, runtime, permutation


def mixed_reference_id(
    runtime, permutation, native, reference_id: int, reference=None
) -> int:
    """Audit the original-ID binding; mixed model IDs are deliberately unchanged."""
    try:
        mixed_raw = runtime.token_bytes(reference_id)
    except ValueError:
        if reference_id < 200061:
            raise
        return reference_id
    if reference is None:
        reference = load_reference(reference_source(), PROFILE)
    original_by_id = dict(reference.vocab)
    for entry in reference.tokenizer["added_tokens"]:
        token_id = entry["id"]
        raw = entry["content"].encode("utf-8")
        if token_id in original_by_id and original_by_id[token_id] != raw:
            raise ValueError("native ordinary/added token bytes disagree")
        original_by_id[token_id] = raw
    original_raw = original_by_id[reference_id]
    if permutation.apply(original_raw) != mixed_raw:
        raise ValueError(f"token {reference_id} violates the trusted byte binding")
    return reference_id


def permute(weight, basis, *, rows: bool, cols: bool):
    if weight.dim() == 2:
        result = weight
        if rows:
            result = result[basis, :]
        if cols:
            result = result[:, basis]
        return result.clone()
    if weight.dim() == 3:
        result = weight
        if rows:
            result = result[:, basis, :]
        if cols:
            result = result[:, :, basis]
        return result.clone()
    raise ValueError(f"unsupported matrix rank: {weight.shape}")


def merged_basis_columns(basis: list[int], groups: int) -> list[int]:
    """Permute channels independently inside every concatenated patch group."""
    hidden_size = len(basis)
    if sorted(basis) != list(range(hidden_size)) or groups <= 0:
        raise ValueError("invalid hidden basis or patch group count")
    columns = [
        group * hidden_size + channel
        for group in range(groups)
        for channel in basis
    ]
    assert sorted(columns) == list(range(hidden_size * groups))
    return columns


def convert_mixed(
    native: Path, output: Path, runtime, permutation, native_tokenizer, reference=None
):
    """Exact original-ID/hidden-basis transform; internal attention order is fixed."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    hidden_size = 32
    # Derive a deterministic nonidentity channel order from the trusted byte
    # permutation itself. This does not rely on arbitrary strings being atomic
    # under a model-specific BPE (unlike the Qwen reference helper).
    basis = sorted(
        range(hidden_size), key=lambda channel: permutation.apply(bytes([channel]))[0]
    )
    if basis == list(range(hidden_size)):
        basis = basis[1:] + basis[:1]
    if sorted(basis) != list(range(hidden_size)):
        raise ValueError("hidden basis is not a 32-channel permutation")

    with safe_open(native / "model.safetensors", framework="pt", device="cpu") as handle:
        source = {name: handle.get_tensor(name) for name in handle.keys()}
    converted = {name: value.clone() for name, value in source.items()}
    tensor_count = sum(value.numel() for value in source.values())
    if reference is None:
        reference = load_reference(reference_source(), PROFILE)
    original_by_id = dict(reference.vocab)
    for entry in reference.tokenizer["added_tokens"]:
        token_id = entry["id"]
        raw = entry["content"].encode("utf-8")
        if token_id in original_by_id and original_by_id[token_id] != raw:
            raise ValueError("native ordinary/added token bytes disagree")
        original_by_id[token_id] = raw
    reference_ids = []
    for token_id in range(200064):
        if token_id < 200061:
            if permutation.apply(original_by_id[token_id]) != runtime.token_bytes(token_id):
                raise ValueError(f"token {token_id} violates the trusted byte binding")
        reference_ids.append(token_id)
    if len(set(reference_ids)) != 200064:
        raise ValueError("mixed token-row binding is not bijective")

    def matrix(name, *, rows: bool, cols: bool):
        converted[name] = permute(source[name], basis, rows=rows, cols=cols)

    def vector(name):
        converted[name] = source[name][basis].clone()

    def bias(name):
        if name in source:
            vector(name)

    for name in (
        "language_model.lm_head.weight",
        "language_model.model.embed_tokens.weight",
    ):
        converted[name] = source[name][reference_ids, :][:, basis].clone()
    vector("language_model.model.norm.weight")
    for layer in range(4):
        prefix = f"language_model.model.layers.{layer}"
        vector(f"{prefix}.input_layernorm.weight")
        vector(f"{prefix}.post_attention_layernorm.weight")
        # Q/K/V and sparse index Q/K rows remain in native internal order. The
        # input hidden basis and residual output basis are still both permuted.
        matrix(f"{prefix}.self_attn.qkv_proj.weight", rows=False, cols=True)
        matrix(f"{prefix}.self_attn.o_proj.weight", rows=True, cols=False)
        bias(f"{prefix}.self_attn.o_proj.bias")
        if layer < 3:
            matrix(f"{prefix}.mlp.gate_up_proj.weight", rows=False, cols=True)
            matrix(f"{prefix}.mlp.down_proj.weight", rows=True, cols=False)
        else:
            matrix(
                f"{prefix}.block_sparse_moe.gate.weight", rows=False, cols=True
            )
            matrix(
                f"{prefix}.block_sparse_moe.experts.routed_experts.w13_weight",
                rows=False,
                cols=True,
            )
            matrix(
                f"{prefix}.block_sparse_moe.experts.routed_experts.w2_weight",
                rows=True,
                cols=False,
            )
            matrix(
                f"{prefix}.block_sparse_moe.shared_experts.gate_up_proj.weight",
                rows=False,
                cols=True,
            )
            matrix(
                f"{prefix}.block_sparse_moe.shared_experts.down_proj.weight",
                rows=True,
                cols=False,
            )
            for suffix in ("bias", "bias_sharded"):
                for base in (
                    f"{prefix}.block_sparse_moe.shared_experts.gate_up_proj.{suffix}",
                    f"{prefix}.block_sparse_moe.experts.routed_experts.w13_{suffix}",
                ):
                    if base in source:
                        converted[base] = source[base].clone()

    # Vision hidden states use the same residual basis as language embeddings.
    vector("vision_tower.vision_model.pre_layrnorm.weight")
    vector("vision_tower.vision_model.pre_layrnorm.bias")
    patch = "vision_tower.vision_model.embeddings.patch_embedding.weight"
    converted[patch] = source[patch][basis].clone()
    for layer in range(2):
        prefix = f"vision_tower.vision_model.encoder.layers.{layer}"
        for norm in ("layer_norm1", "layer_norm2"):
            vector(f"{prefix}.{norm}.weight")
            vector(f"{prefix}.{norm}.bias")
        matrix(f"{prefix}.self_attn.qkv_proj.weight", rows=False, cols=True)
        matrix(f"{prefix}.self_attn.out_proj.weight", rows=True, cols=False)
        bias(f"{prefix}.self_attn.out_proj.bias")
        matrix(f"{prefix}.fc1.weight", rows=False, cols=True)
        matrix(f"{prefix}.fc2.weight", rows=True, cols=False)
        bias(f"{prefix}.fc2.bias")
    for name in (
        "vision_tower.multi_modal_projector.linear_1.weight",
        "vision_tower.multi_modal_projector.linear_2.weight",
        "vision_tower.patch_merge_mlp.linear_2.weight",
    ):
        matrix(name, rows=True, cols=True)
        bias(name[: -len("weight")] + "bias")
    merge = "vision_tower.patch_merge_mlp.linear_1.weight"
    merge_columns = merged_basis_columns(
        basis, source[merge].shape[1] // hidden_size
    )
    converted[merge] = source[merge][basis, :][:, merge_columns].clone()
    bias("vision_tower.patch_merge_mlp.linear_1.bias")

    assert set(converted) == set(source)
    for name in source:
        assert converted[name].shape == source[name].shape
        assert converted[name].dtype == source[name].dtype == torch.float32
        assert bool(torch.isfinite(converted[name]).all())
    assert sum(value.numel() for value in converted.values()) == tensor_count
    assert tensor_count == 12911748
    output.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        converted,
        str(output),
        metadata={
            "format": "p4-minimax-permuted-float32-v1",
            "source_sha256": sha256(native / "model.safetensors"),
            "runtime_artifact_sha256": runtime.artifact_digest,
            "permutation_commitment": runtime.permutation_commitment,
            "hidden_basis": "trusted-byte-permutation-derived; internal Q/K/V/index order unchanged",
        },
    )
    tensor_entries = len(converted)
    del source, converted
    return {
        "tensor_count": tensor_entries,
        "parameter_count": tensor_count,
        "hidden_basis": basis,
        "hidden_basis_nonidentity": basis != list(range(32)),
        "token_rows_nonidentity": sum(i != value for i, value in enumerate(reference_ids)),
        "token_row_binding": "200061 original IDs preserved and audited against trusted byte permutation",
        "token_row_binding_audit_count": 200061,
        "padding_rows_identity": list(range(200061, 200064)),
        "mixed_weights_sha256": sha256(output),
        "internal_attention_order": "native Q/K/V/index rows and norms unchanged",
    }


def build_model(run_dir: Path):
    if run_dir.exists():
        raise FileExistsError(f"refusing to overwrite HTTP attempt: {run_dir}")
    run_dir.mkdir(parents=True)
    native_model = run_dir / "native"
    mixed_model = run_dir / "mixed"
    shutil.copytree(NATIVE, native_model)
    shutil.copytree(NATIVE, mixed_model)
    runtime_path, trusted_map, runtime, permutation = prepare_bundle()
    native_tokenizer = trusted_native_tokenizer()
    reference = load_reference(reference_source(), PROFILE)
    conversion = convert_mixed(
        native_model, mixed_model / "model.safetensors", runtime, permutation, native_tokenizer, reference
    )
    manifest_path = mixed_model / "sha256-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for entry in manifest["files"]:
        if entry["path"] == "model.safetensors":
            entry["sha256"] = conversion["mixed_weights_sha256"]
            entry["bytes"] = (mixed_model / "model.safetensors").stat().st_size
    manifest_path.write_bytes(canonical_json(manifest))
    legacy = build_legacy_parser_bindings(
        runtime,
        permutation,
        "minimax_m3",
        {"think_start": "<mm:think>", "think_end": "</mm:think>"},
        lambda text: native_tokenizer.encode(text, add_special_tokens=False),
        lambda ids: native_tokenizer.decode(ids, skip_special_tokens=False),
    )
    parser = build_parser_terminal_bindings(
        reference, runtime, permutation, "minimax_m3"
    )
    deployment = build_tokenizer_deployment(
        runtime_path,
        run_dir / "tokenizer",
        parser_terminal_bindings=parser,
        legacy_parser_bindings=legacy,
    )
    verify_deployment(deployment)
    grammar_profile = build_profile(
        reference_source(),
        runtime_path,
        trusted_map,
        deployment,
        model_profile=PROFILE,
    )
    factory = TrustedGrammarFactory(
        source_dir=reference_source(),
        artifact=runtime_path,
        trusted_map=trusted_map,
        profile=Path(grammar_profile["profile_path"]),
        output_dir=run_dir / "grammars",
        model_profile=PROFILE,
    )
    frontend_options = frontend_options_from_vllm(True)
    handles = {}
    for backend in ("xgrammar", "guidance"):
        factory.backend = backend
        factory.output_dir = run_dir / "grammars" / backend
        handle = factory.compile(
            GrammarSpec("json_schema", SCHEMA, frontend_options=frontend_options)
        )
        handle["path"] = str(Path(handle["path"]).resolve())
        handles[backend] = handle
    adapters = run_dir / "adapters"
    adapters.mkdir()
    shutil.copyfile(RUNTIME_SOURCE, adapters / RUNTIME_SOURCE.name)
    (adapters / "sitecustomize.py").write_text(
        "from p4_minimax_http_runtime import install_runtime_adapters\n"
        "install_runtime_adapters()\n",
        encoding="utf-8",
    )
    build = {
        "status": "PASS",
        "native_weights_sha256": sha256(native_model / "model.safetensors"),
        **conversion,
        "runtime_artifact_sha256": runtime.artifact_digest,
        "permutation_commitment": runtime.permutation_commitment,
        "profile_id": runtime.profile_id,
        "processor_files_sha256": {
            name: sha256(native_model / name)
            for name in (
                "preprocessor_config.json",
                "image_processor.py",
                "video_processor.py",
                "processing_minimax.py",
            )
        },
        "deployment": verify_deployment(deployment),
        "grammar_handles": handles,
        "timestamp_bindings_sha256": hashlib.sha256(
            canonical_json(timestamp_bindings(native_tokenizer))
        ).hexdigest(),
    }
    (run_dir / "build.json").write_bytes(canonical_json(build))
    return build


def _matcher_sequence(context, token_ids: list[int], vocab_size: int, xgr) -> dict:
    """Accept one real XGrammar branch, checking its mask before every token."""
    matcher = xgr.GrammarMatcher(
        context, override_stop_tokens=list(STOP_IDS), max_rollback_tokens=0
    )
    steps = []
    for position, token_id in enumerate(list(token_ids) + list(STOP_IDS)):
        bitmask = xgr.allocate_token_bitmask(1, vocab_size)
        matcher.fill_next_token_bitmask(bitmask, 0)
        word = int(bitmask[0, token_id // 32].item()) & 0xFFFFFFFF
        allowed = bool(word & (1 << (token_id % 32)))
        mask_sha256 = hashlib.sha256(bitmask.numpy().tobytes()).hexdigest()
        accepted = matcher.accept_token(token_id)
        steps.append(
            {
                "position": position,
                "token_id": token_id,
                "allowed_before_accept": allowed,
                "accepted": accepted,
                "mask_sha256": mask_sha256,
                "terminated": matcher.is_terminated(),
            }
        )
        assert allowed and accepted
    assert matcher.is_terminated()
    return {"accepted_all_including_eos": True, "steps": steps}


def xgrammar_tokenization_regression(run_dir: Path, build: dict, runtime, native) -> dict:
    """Real native/mixed matcher proof for both parent-reviewed encodings."""
    import xgrammar as xgr
    from mixed_tokenizer.grammar_runtime import MixedGrammarCompiler
    from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer

    decision = load_gate_decision()
    expected = decision["decision"]["approved_backend_specific_expected_emitted_ids"]
    branches = {"split_eight_id": expected["xgrammar"], "merged_five_id": expected["guidance"]}
    vocab_size = runtime.model_vocab_size
    tokenizer_info = xgr.TokenizerInfo.from_huggingface(native, vocab_size=vocab_size)
    native_compiler = xgr.GrammarCompiler(
        tokenizer_info, max_threads=1, cache_enabled=False
    )
    native_context = native_compiler.compile_json_schema(
        json.dumps(SCHEMA), any_whitespace=False, separators=(",", ":")
    )
    keys = (
        "MIXED_GRAMMAR_DIRECTORY",
        "MIXED_GRAMMAR_REFERENCE",
        "MIXED_GRAMMAR_MAX_THREADS",
        "MIXED_GRAMMAR_RULE_CACHE",
        "MIXED_GRAMMAR_DEBUG_VALIDATION",
    )
    previous = {key: os.environ.get(key) for key in keys}
    os.environ.update(
        {
            "MIXED_GRAMMAR_DIRECTORY": str(run_dir / "grammars/xgrammar"),
            "MIXED_GRAMMAR_REFERENCE": "1",
            "MIXED_GRAMMAR_MAX_THREADS": "1",
            "MIXED_GRAMMAR_RULE_CACHE": "0",
            "MIXED_GRAMMAR_DEBUG_VALIDATION": "0",
        }
    )
    try:
        mixed_tokenizer = MixedVllmTokenizer(run_dir / "tokenizer")
        mixed_compiler = MixedGrammarCompiler(mixed_tokenizer, vocab_size)
        handle = Path(build["grammar_handles"]["xgrammar"]["path"])
        mixed_context = mixed_compiler.compile_handle(handle.stem)
        results = {}
        decoded_digests = []
        for name, token_ids in branches.items():
            decoded = native.decode(token_ids, skip_special_tokens=False).encode("utf-8")
            assert decoded == EXPECTED_TEXT.encode("utf-8")
            decoded_digests.append(hashlib.sha256(decoded).hexdigest())
            native_result = _matcher_sequence(native_context, token_ids, vocab_size, xgr)
            mixed_result = _matcher_sequence(mixed_context, token_ids, vocab_size, xgr)
            assert len(native_result["steps"]) == len(mixed_result["steps"])
            masks_equal = all(
                a["mask_sha256"] == b["mask_sha256"]
                for a, b in zip(native_result["steps"], mixed_result["steps"])
            )
            assert masks_equal
            results[name] = {
                "original_token_ids": token_ids,
                "decoded_text": decoded.decode("utf-8"),
                "decoded_bytes_sha256": decoded_digests[-1],
                "native": native_result,
                "mixed": mixed_result,
                "native_mixed_masks_equal": masks_equal,
            }
        assert len(set(decoded_digests)) == 1
        return {
            "status": "PASS",
            "backend": "xgrammar",
            "real_native_matcher": True,
            "real_mixed_matcher": True,
            "vocab_size": vocab_size,
            "mixed_handle": handle.stem,
            "mixed_handle_sha256": sha256(handle),
            "decision_sha256": GATE_DECISION_SHA256,
            "branches": results,
            "both_decode_to_same_exact_json_bytes": True,
            "actually_emitted_xgrammar_branch": "split_eight_id",
            "canonical_or_shortest_tokenization_claimed": False,
            "allowed_token_ids_or_logit_bias_used": False,
        }
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def mixed_request(
    build, backend: str, image, video, metadata, reference, runtime, permutation, native
):
    from mixed_tokenizer.codec import encode_bytes

    text = render_chat(native)
    envelope = prepare_trusted_text(text, native, runtime, permutation, reference)
    items = []
    for modality, array in (("image", np.asarray(image)), ("video", video)):
        contiguous = np.ascontiguousarray(array)
        data = contiguous.tobytes()
        item = {
            "modality": modality,
            "shape": list(contiguous.shape),
            "data_b64": encode_bytes(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        if modality == "video":
            item["metadata"] = metadata
        items.append(item)
    media = {"format": "mixed-input-v2", "media": items}
    handle = Path(build["grammar_handles"][backend]["path"]).stem
    structured_outputs = {"serialized_grammar_handle": handle}
    return {
        "model": "mixed-tiny",
        "prompt": serialize_envelope(envelope | media),
        "max_tokens": 24,
        "temperature": 0,
        "seed": 77,
        "return_token_ids": True,
        "structured_outputs": structured_outputs,
    }


def native_request(image, video):
    image_buffer = io.BytesIO()
    image.save(image_buffer, format="PNG")
    from mixed_tokenizer.codec import encode_bytes

    encoded_frames = []
    for frame in video:
        frame_buffer = io.BytesIO()
        Image.fromarray(frame, mode="RGB").save(
            frame_buffer, format="PNG", optimize=False
        )
        encoded_frames.append(encode_bytes(frame_buffer.getvalue()))
    return {
        "model": "native-tiny",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,"
                            + encode_bytes(image_buffer.getvalue())
                        },
                    },
                    {
                        "type": "video_url",
                        "video_url": {
                            "url": "data:video/jpeg;base64,"
                            + ",".join(encoded_frames)
                        },
                    },
                    {
                        "type": "text",
                        "text": "Inspect the image and 12-frame video; city Paris.",
                    },
                ],
            }
        ],
        "max_tokens": 24,
        "temperature": 0,
        "seed": 77,
        "chat_template_kwargs": {"thinking_mode": "disabled"},
        "stop_token_ids": STOP_IDS,
        "return_token_ids": True,
        "response_format": RESPONSE_FORMAT,
        "structured_outputs": {
            "json": SCHEMA,
            "disable_any_whitespace": True,
        },
    }


def server_command(build, run_dir: Path, mode: str, backend: str, port: int):
    model_name = "native-tiny" if mode == "native" else "mixed-tiny"
    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        str(run_dir / mode),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--served-model-name",
        model_name,
        "--max-model-len",
        "256",
        "--max-num-batched-tokens",
        "256",
        "--max-num-seqs",
        "1",
        "--dtype",
        "float32",
        "--enforce-eager",
        "--generation-config",
        "vllm",
        "--no-enable-log-requests",
        "--no-enable-prefix-caching",
        "--mm-encoder-tp-mode",
        "data",
    ]
    if mode == "mixed":
        command += [
            "--tokenizer",
            str(run_dir / "tokenizer"),
            "--tokenizer-mode",
            "mixed_bytes",
        ]
    command += [
        "--structured-outputs-config",
        json.dumps(
            {"backend": backend, "disable_any_whitespace": True},
            separators=(",", ":"),
        ),
    ]
    return command


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextlib.contextmanager
def locked_server(command, environment, logfile, port):
    """Hold the shared HTTP lock for the complete server lifetime."""
    wrapped = ["flock", "-x", LOCK, "-c", shlex.join(command)]
    with open(logfile, "w") as log:
        process = subprocess.Popen(
            wrapped,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            base = f"http://127.0.0.1:{port}"
            deadline = time.monotonic() + 600
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"server exited with {process.returncode}")
                try:
                    with urllib.request.urlopen(base + "/health", timeout=2) as response:
                        if response.status == 200:
                            break
                except Exception:
                    time.sleep(0.5)
            else:
                raise TimeoutError("server startup timeout")
            yield base
        finally:
            # The flock leader can exit before vLLM's engine-core descendants
            # finish their shutdown writes. Terminate and reap the complete new
            # process group before any caller hashes the request log.
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=10)
            deadline = time.monotonic() + 30
            while True:
                try:
                    os.killpg(process.pid, 0)
                except ProcessLookupError:
                    break
                if time.monotonic() >= deadline:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                    raise RuntimeError("server process group did not exit")
                time.sleep(0.1)
            previous = None
            stable_reads = 0
            deadline = time.monotonic() + 10
            while stable_reads < 2:
                stat = logfile.stat()
                current = (stat.st_size, stat.st_mtime_ns)
                stable_reads = stable_reads + 1 if current == previous else 0
                previous = current
                if stable_reads < 2:
                    if time.monotonic() >= deadline:
                        raise RuntimeError("server log did not stabilize")
                    time.sleep(0.1)


def post(base, path, payload):
    request = urllib.request.Request(
        base + path,
        data=canonical_json(payload),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raw = error.read(8192).decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = raw
        return {"http_status": error.code, "body": body}


def stream(base, path, payload):
    payload = dict(payload) | {
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    request = urllib.request.Request(
        base + path,
        data=canonical_json(payload),
        headers={"Content-Type": "application/json"},
    )
    chunks = []
    done = False
    with urllib.request.urlopen(request, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            text = line[6:].strip().decode("utf-8")
            if text == "[DONE]":
                done = True
                continue
            chunks.append(json.loads(text))
    return {"chunks": chunks, "done": done, "error": None}


def without_trailing_stop(token_ids: list[int]) -> list[int]:
    if token_ids and token_ids[-1] in STOP_IDS:
        return token_ids[:-1]
    return token_ids


def _legacy_inverse_text(permutation, frames: list[str], *, stream: bool) -> str:
    """Independent old-path audit; never used as the restored user display."""
    if not stream:
        return permutation.restore(carrier_to_bytes(frames[0])).decode("utf-8")
    decoder = TrustedOutputDecoder(permutation)
    return "".join(
        decoder.feed_bytes(carrier_to_bytes(frame)) for frame in frames
    ) + decoder.finish()


def _restore_response(result, permutation, native, mode, request, *, stream: bool):
    if stream and not result.get("done"):
        raise AssertionError("P4 MiniMax stream is missing [DONE]")
    # post()/stream() intentionally keep the caller's request immutable. Give
    # replay the actual transport flag instead of an absent ``stream`` key.
    replay_request = dict(request) | {"stream": stream}
    replay = replay_native_openai(
        native, replay_request, mode=mode, stream=stream,
        response=None if stream else result,
        events=result.get("chunks") if stream else None,
        request_id=f"p4-minimax-{mode}",
    )
    original = native.decode(replay["output_ids"], skip_special_tokens=False)
    legacy_inverse = None
    if mode == "mixed":
        legacy_inverse = _legacy_inverse_text(
            permutation, [record["text"] for record in replay["events"]], stream=stream
        )
    replay["legacy_inverse_text"] = legacy_inverse
    replay["parsed_content_equals_native_display"] = (
        replay["response_text"] == replay["native_text"] if mode == "native" else None
    )
    # Do not overwrite parsed native chat content with raw detokenized markup.
    text = replay["response_text"] if mode == "native" else replay["native_text"]
    return text, replay["output_ids"], original, replay


def join_stream(result, runtime, permutation, native, mode, request):
    return _restore_response(
        result, permutation, native, mode, request, stream=True
    )


def restore_plain(response, runtime, permutation, native, mode, request):
    return _restore_response(
        response, permutation, native, mode, request, stream=False
    )

def events(logfile: Path, offset: int = 0):
    prefix = "P4_MINIMAX_EVIDENCE "
    result = []
    with logfile.open("rb") as stream:
        stream.seek(offset)
        text = stream.read().decode("utf-8", errors="replace")
    for line in text.splitlines():
        if prefix in line:
            try:
                result.append(json.loads(line.split(prefix, 1)[1]))
            except json.JSONDecodeError:
                pass
    return result


def event_counts(items):
    counts = {}
    for item in items:
        counts[item["kind"]] = counts.get(item["kind"], 0) + 1
    return counts


def offline_verification() -> dict:
    env = os.environ.copy() | {
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPYCACHEPREFIX": "/tmp/minimax-p4-http-pycache",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "VLLM_TARGET_DEVICE": "cpu",
        "VLLM_NO_USAGE_STATS": "1",
        "OMP_NUM_THREADS": "1",
    }
    source_files = _http_source_hashes()
    compiled = command_evidence(
        [
            sys.executable,
            "-m",
            "py_compile",
            "scripts/run_p4_minimax_http.py",
            "scripts/p4_minimax_http_runtime.py",
            "tests/test_p4_minimax_http.py",
        ],
        env,
    )
    tested = command_evidence(
        [sys.executable, "-m", "unittest", "-v", "tests.test_p4_minimax_http"],
        env,
    )
    passed = (
        compiled["status"] == "PASS"
        and tested["status"] == "PASS"
        and tested["tests_run"] == 8
    )
    return {
        "status": "PASS" if passed else "FAIL",
        "commands": [compiled, tested],
        "tests_run": tested["tests_run"],
        "source_files_sha256": source_files,
    }


def run_server(build, run_dir: Path, mode: str, backend: str):
    image, video, metadata = prepare_media()
    runtime_path = BUNDLE / "runtime/mixed_tokenizer.json"
    trusted_map = BUNDLE / "trusted/byte_permutation.json"
    runtime = MixedTokenizer.from_file(runtime_path)
    permutation = load_trusted_mapping(
        trusted_map,
        profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )
    native = trusted_native_tokenizer()
    reference = load_reference(reference_source(), PROFILE)
    if mode == "native":
        request = native_request(image, video)
        route = "/v1/chat/completions"
    else:
        request = mixed_request(
            build, backend, image, video, metadata, reference, runtime, permutation, native
        )
        route = "/v1/completions"
    port = free_port()
    logfile = run_dir / f"{mode}.log"
    environment = service_environment() | {
        "P4_MINIMAX_HTTP": mode,
        "P4_MINIMAX_TIMESTAMP_IDS": json.dumps(timestamp_bindings(native)),
        "P4_MINIMAX_LOGIT_EVIDENCE": "1",
        "PYTHONPATH": str(run_dir / "adapters")
        + os.pathsep
        + service_environment().get("PYTHONPATH", ""),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "VLLM_NO_USAGE_STATS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPYCACHEPREFIX": "/tmp/minimax-p4-http-pycache",
        "OMP_NUM_THREADS": "1",
    }
    if mode == "mixed":
        environment["MIXED_GRAMMAR_DIRECTORY"] = str(
            run_dir / "grammars" / backend
        )
    command = server_command(build, run_dir, mode, backend, port)
    responses = {}
    request_events = {}
    bad_media = {}
    try:
        with locked_server(command, environment, logfile, port) as base:
            for name in ("plain", "repeat", "stream"):
                offset = logfile.stat().st_size if logfile.exists() else 0
                responses[name] = (
                    stream(base, route, request)
                    if name == "stream"
                    else post(base, route, request)
                )
                request_events[name] = events(logfile, offset)
            for modality in ("image", "video"):
                bad_request = copy.deepcopy(request)
                bad_request.pop("structured_outputs")
                if mode == "native":
                    index = 0 if modality == "image" else 1
                    key = modality + "_url"
                    mime = "image/png" if modality == "image" else "video/jpeg"
                    bad_request["messages"][0]["content"][index][key]["url"] = (
                        f"data:{mime};base64,!invalid"
                    )
                else:
                    from mixed_tokenizer.codec import parse_json

                    prefix = "mixed-input-v2:"
                    payload = parse_json(
                        bad_request["prompt"][len(prefix) :].encode()
                    )
                    index = 0 if modality == "image" else 1
                    payload["media"][index]["sha256"] = "0" * 64
                    bad_request["prompt"] = prefix + canonical_json(payload).decode()
                offset = logfile.stat().st_size if logfile.exists() else 0
                response = post(base, route, bad_request)
                negative_events = events(logfile, offset)
                counts = event_counts(negative_events)
                bad_media[modality] = {
                    "response": response,
                    "http_status": response.get("http_status", 200),
                    "execution_counts": counts,
                    "fail_closed": response.get("http_status") == 400
                    and all(
                        counts.get(kind, 0) == 0
                        for kind in (
                            "processor",
                            "vision",
                            "projector",
                            "patch_merger",
                            "prompt_update",
                        )
                    ),
                }
                if not bad_media[modality]["fail_closed"]:
                    raise AssertionError(
                        f"bad {modality} did not fail before processor/vision: "
                        f"{mode}/{bad_media[modality]}"
                    )
    except BaseException as exc:
        result = exception_record(exc, f"{mode}/{backend} server requests")
        result.update(
            {
                "mode": mode,
                "backend": backend,
                "command": command,
                "lock": LOCK,
                "lock_covers_entire_server_lifecycle": True,
                "responses": responses,
                "request_events": request_events,
                "bad_media": bad_media,
                "logfile": str(logfile),
                "events": events(logfile) if logfile.exists() else [],
                "log_tail": logfile.read_text(errors="replace")[-12000:]
                if logfile.exists()
                else "",
            }
        )
        return result

    http_failures = {
        name: value
        for name, value in responses.items()
        if isinstance(value, dict) and "http_status" in value
    }
    if http_failures:
        return {
            "status": "FAIL",
            "stage": f"{mode}/{backend} HTTP status validation",
            "http_failures": http_failures,
            "mode": mode,
            "backend": backend,
            "command": command,
            "lock": LOCK,
            "responses": responses,
            "request_events": request_events,
            "events": events(logfile) if logfile.exists() else [],
            "logfile": str(logfile),
            "log_tail": logfile.read_text(errors="replace")[-12000:]
            if logfile.exists()
            else "",
        }

    parsed = {
        "plain": restore_plain(
            responses["plain"], runtime, permutation, native, mode, request
        ),
        "repeat": restore_plain(
            responses["repeat"], runtime, permutation, native, mode, request
        ),
        "stream": join_stream(
            responses["stream"], runtime, permutation, native, mode, request
        ),
    }
    expected_ids, canonical_native_ids = reviewed_expected_ids(native, backend)
    request_records = {}
    checks = {}
    for name, (text, ids, original, replay) in parsed.items():
        emitted_ids = without_trailing_stop(ids)
        emitted_original = native.decode(emitted_ids, skip_special_tokens=False)
        counts = event_counts(request_events[name])
        prompts = [
            item
            for item in request_events[name]
            if item["kind"] == "prompt_update"
        ]
        request_records[name] = {
            "text": text,
            "token_ids": ids,
            "original_token_text": original,
            "native_display_text": replay["native_text"],
            "native_display_frames": replay["native_frames"],
            "native_display_contract": replay["native_display_contract"],
            "native_events": replay["events"],
            "legacy_inverse_text": replay["legacy_inverse_text"],
            "native_prompt_token_ids": replay["prompt_token_ids"],
            "finish_reason": replay["finish_reason"],
            "stop_reason": replay["stop_reason"],
            "emitted_token_ids": emitted_ids,
            "emitted_original_token_text": emitted_original,
            "execution_counts": counts,
            "processed_prompt_token_ids": prompts[-1].get("prompt_token_ids")
            if prompts
            else None,
            "events": request_events[name],
        }
        checks[f"{name}_text"] = text == EXPECTED_TEXT
        checks[f"{name}_ids_original"] = emitted_original == EXPECTED_TEXT
        legacy_or_parsed = replay["legacy_inverse_text"] if mode == "mixed" else text
        checks[f"{name}_response_from_original_ids"] = legacy_or_parsed == emitted_original
        checks[f"{name}_native_display_from_original_ids"] = replay["native_text"] == emitted_original
        checks[f"{name}_parsed_raw_parity"] = (
            mode != "native" or replay["parsed_content_equals_native_display"]
        )
        checks[f"{name}_expected_original_ids"] = emitted_ids == expected_ids
        checks[f"{name}_nonempty_full_ids"] = bool(ids)

    plain = request_records["plain"]
    plain_counts = plain["execution_counts"]
    processors = [
        item for item in request_events["plain"] if item["kind"] == "processor"
    ]
    checks.update(
        {
            "repeat_deterministic": request_records["repeat"]["token_ids"]
            == plain["token_ids"]
            and request_records["repeat"]["original_token_text"]
            == plain["original_token_text"]
            and request_records["repeat"]["text"] == plain["text"],
            "plain_stream_ids_equal": request_records["stream"]["token_ids"]
            == plain["token_ids"],
            "plain_stream_original_text_equal": request_records["stream"][
                "original_token_text"
            ]
            == plain["original_token_text"],
            "plain_stream_response_text_equal": request_records["stream"]["text"]
            == plain["text"],
            "plain_stream_native_display_equal": request_records["stream"][
                "native_display_text"
            ] == plain["native_display_text"],
            "stream_done": responses["stream"]["done"],
            "stream_no_error": responses["stream"]["error"] is None,
            "real_processor_image_video": any(
                item.get("pixel_shape") == [16, 1176]
                and item.get("video_pixel_shape") == [96, 1176]
                and item.get("pixel_sha256")
                and item.get("video_pixel_sha256")
                for item in processors
            ),
            "native_placeholder_expansion": bool(plain["processed_prompt_token_ids"])
            and any(
                item.get("image_placeholders") == 4
                and item.get("video_placeholders") == 24
                for item in request_events["plain"]
                if item["kind"] == "prompt_update"
            ),
            "real_vision_and_projector": plain_counts.get("vision", 0) >= 2
            and plain_counts.get("projector", 0) >= 2
            and plain_counts.get("patch_merger", 0) >= 2,
            "real_attention_and_moe": plain_counts.get("dense_attention", 0) >= 3
            and plain_counts.get("sparse_attention", 0) >= 1
            and plain_counts.get("moe", 0) >= 1,
        }
    )
    repeat_counts = request_records["repeat"]["execution_counts"]
    checks["repeat_processor_vision_projector_zero"] = all(
        repeat_counts.get(kind, 0) == 0
        for kind in ("processor", "vision", "projector", "patch_merger")
    )
    chunks = responses["stream"]["chunks"]
    usage_keys = ("prompt_tokens", "completion_tokens", "total_tokens")
    plain_usage = responses["plain"].get("usage") or {}
    stream_usage = chunks[-1].get("usage") if chunks else None
    stream_usage = stream_usage or {}
    checks["plain_stream_usage_equal"] = bool(chunks) and all(
        isinstance(plain_usage.get(key), int)
        and plain_usage.get(key) == stream_usage.get(key)
        for key in usage_keys
    )
    checks["bad_media_image_video_400_before_processing"] = set(bad_media) == {
        "image",
        "video",
    } and all(item["fail_closed"] for item in bad_media.values())
    return {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "mode": mode,
        "backend": backend,
        "command": command,
        "lock": LOCK,
        "lock_covers_entire_server_lifecycle": True,
        "responses": responses,
        "plain": request_records["plain"],
        "repeat": request_records["repeat"],
        "stream": {
            **request_records["stream"],
            "chunk_count": len(chunks),
        },
        "expected_token_ids": expected_ids,
        "canonical_native_token_ids": canonical_native_ids,
        "expected_ids_decision_sha256": GATE_DECISION_SHA256,
        "xgrammar_canonical_or_shortest_tokenization_claimed": False,
        "checks": checks,
        "request_event_counts": event_counts(events(logfile)),
        "bad_media": bad_media,
        "events": events(logfile),
        "logfile": str(logfile),
        "log_sha256": sha256(logfile),
        "log_tail": logfile.read_text(errors="replace")[-12000:],
    }


def _http_source_hashes() -> dict[str, str]:
    names = (
        "scripts/run_p4_minimax_http.py",
        "scripts/p4_native_output.py",
        "scripts/p4_minimax_http_runtime.py",
        "tests/test_p4_minimax_http.py",
        "src/mixed_tokenizer/service_guard.py",
        "src/mixed_tokenizer/vllm_tokenizer.py",
        "src/mixed_tokenizer/grammar_runtime.py",
        "src/mixed_tokenizer/lgram_runtime.py",
        "../vllm/vllm/model_executor/layers/fused_moe/experts/cpu_moe.py",
        "../vllm/vllm/models/minimax_m3/nvidia/model.py",
        "../vllm/vllm/models/minimax_m3/nvidia/sparse_attention_msa.py",
        "../vllm/vllm/models/minimax_m3/nvidia/indexer_msa.py",
        "../vllm/vllm/models/minimax_m3/common/sparse_attention.py",
        "../vllm/vllm/models/minimax_m3/common/cpu_attention.py",
        "../vllm/vllm/models/minimax_m3/common/mm_preprocess.py",
        "../vllm/vllm/models/minimax_m3/common/vision_tower.py",
        "../vllm/vllm/v1/attention/backends/cpu_attn.py",
        "../vllm/vllm/sampling_params.py",
    )
    return {name: sha256(ROOT / name) for name in names}


def _first_processor(result: dict) -> dict:
    return next(
        (
            event
            for event in result.get("plain", {}).get("events", [])
            if event.get("kind") == "processor"
        ),
        {},
    )


def run_pair(backend: str, attempt: str = "attempt1"):
    run_dir = ARTIFACTS / attempt / backend
    if run_dir.exists():
        raise FileExistsError(f"refusing to overwrite HTTP attempt: {run_dir}")
    report_path = run_dir / "report.json"
    attempts = []
    verification = offline_verification()
    attempts.append({"stage": "offline_verification", "status": verification["status"]})
    build = None
    if verification["status"] == "PASS":
        try:
            build = build_model(run_dir)
            build_status = {"status": "PASS", "build": build}
        except BaseException as exc:
            build_status = exception_record(exc, f"{backend} offline build")
    else:
        build_status = {
            "status": "FAIL",
            "stage": f"{backend} offline build",
            "error": "offline verification failed; model/server not started",
        }
    attempts.append({"stage": "build", **build_status})
    matcher_regression = None
    if build is not None and backend == "xgrammar":
        try:
            _, _, runtime, _ = prepare_bundle()
            matcher_regression = xgrammar_tokenization_regression(
                run_dir, build, runtime, trusted_native_tokenizer()
            )
        except BaseException as exc:
            matcher_regression = exception_record(exc, "real XGrammar matcher regression")
        attempts.append(
            {"stage": "xgrammar_matcher_regression", "status": matcher_regression["status"]}
        )
    results = {}
    if build is not None:
        for mode in ("native", "mixed"):
            try:
                results[mode] = run_server(build, run_dir, mode, backend)
            except BaseException as exc:
                results[mode] = exception_record(
                    exc, f"{mode}/{backend} request validation"
                )
            attempts.append({"stage": mode, "status": results[mode]["status"]})
    if build is not None and all(mode in results for mode in ("native", "mixed")):
        native_processor = _first_processor(results["native"])
        mixed_processor = _first_processor(results["mixed"])
        for key in ("plain", "repeat", "stream"):
            native_case = results["native"].get(key, {})
            mixed_case = results["mixed"].get(key, {})
            comparison = {
                "token_ids_equal": native_case.get("token_ids")
                == mixed_case.get("token_ids"),
                "text_equal": native_case.get("text") == mixed_case.get("text"),
                "original_token_text_equal": native_case.get("original_token_text")
                == mixed_case.get("original_token_text"),
                "native_output_ids": native_case.get("token_ids"),
                "mixed_output_ids": mixed_case.get("token_ids"),
                "native_text": native_case.get("text"),
                "mixed_restored_text": mixed_case.get("text"),
            }
            if key == "plain":
                comparison.update(
                    {
                        "processed_prompt_ids_equal": bool(
                            native_case.get("processed_prompt_token_ids")
                        )
                        and native_case.get("processed_prompt_token_ids")
                        == mixed_case.get("processed_prompt_token_ids"),
                        "processor_image_sha256_equal": bool(
                            native_processor.get("pixel_sha256")
                        )
                        and native_processor.get("pixel_sha256")
                        == mixed_processor.get("pixel_sha256"),
                        "processor_video_sha256_equal": bool(
                            native_processor.get("video_pixel_sha256")
                        )
                        and native_processor.get("video_pixel_sha256")
                        == mixed_processor.get("video_pixel_sha256"),
                    }
                )
            results.setdefault("comparisons", {})[key] = comparison
    comparisons = results.get("comparisons", {})
    passed = (
        verification["status"] == "PASS"
        and build is not None
        and (backend != "xgrammar" or (matcher_regression or {}).get("status") == "PASS")
        and all(
            results.get(mode, {}).get("status") == "PASS"
            for mode in ("native", "mixed")
        )
        and len(comparisons) == 3
        and all(all(item[key] for key in (
            "token_ids_equal", "text_equal", "original_token_text_equal"
        )) for item in comparisons.values())
        and all(
            comparisons["plain"][key]
            for key in (
                "processed_prompt_ids_equal",
                "processor_image_sha256_equal",
                "processor_video_sha256_equal",
            )
        )
    )
    report = {
        "schema": "nine-model-p4/minimax-http-run-v1",
        "status": "PASS" if passed else "FAIL",
        "backend": backend,
        "attempt": attempt,
        "run_dir": str(run_dir),
        "source_files_sha256": _http_source_hashes(),
        "offline_verification": verification,
        "xgrammar_gate_decision_sha256": GATE_DECISION_SHA256,
        "xgrammar_tokenization_regression": matcher_regression,
        "build": build,
        "attempts": attempts,
        "results": results,
        "network_downloads": False,
        "new_http_routes": False,
        "production_performance_claimed": False,
        "quantization_compatibility_claimed": False,
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    report_path.write_bytes(canonical_json(report))
    return report


def aggregate():
    runs = {}
    latest_valid = True
    current_sources = _http_source_hashes()
    gate_decision = None
    gate_decision_error = None
    try:
        gate_decision = load_gate_decision()
    except BaseException as exc:
        gate_decision_error = f"{type(exc).__name__}: {exc}"
    for backend in ("xgrammar", "guidance"):
        candidates = sorted(
            ARTIFACTS.glob(f"attempt*/{backend}/report.json"),
            key=lambda path: (
                int(path.parent.parent.name.removeprefix("attempt"))
                if path.parent.parent.name.removeprefix("attempt").isdigit()
                else 0,
                path.stat().st_mtime_ns,
            ),
        )
        history = []
        for path in candidates:
            item = json.loads(path.read_text())
            history.append(
                {
                    "attempt": item.get("attempt"),
                    "status": item.get("status"),
                    "report": str(path),
                    "report_sha256": sha256(path),
                    "error": item.get("error"),
                }
            )
        latest = json.loads(candidates[-1].read_text()) if candidates else None
        valid = latest is not None and latest.get("status") == "PASS"
        reasons = []
        if not valid:
            reasons.append("latest pair is missing or FAIL")
        else:
            if latest.get("source_files_sha256") != current_sources:
                valid = False
                reasons.append("current source hashes differ from the executed pair")
            if latest.get("offline_verification", {}).get("status") != "PASS":
                valid = False
                reasons.append("offline verification is not PASS")
            if gate_decision is None:
                valid = False
                reasons.append("approved xgrammar gate decision is missing or invalid")
            else:
                expected = gate_decision["decision"]["approved_backend_specific_expected_emitted_ids"]
                canonical = expected["guidance"]
                for mode in ("native", "mixed"):
                    result = latest["results"].get(mode, {})
                    if result.get("expected_token_ids") != expected[backend] or result.get("canonical_native_token_ids") != canonical:
                        valid = False
                        reasons.append(f"{mode} reviewed expected-ID binding failed")
                    if result.get("expected_ids_decision_sha256") != GATE_DECISION_SHA256:
                        valid = False
                        reasons.append(f"{mode} gate decision provenance missing")
                if backend == "xgrammar":
                    regression = latest.get("xgrammar_tokenization_regression") or {}
                    if regression.get("status") != "PASS" or set(regression.get("branches", {})) != {"split_eight_id", "merged_five_id"}:
                        valid = False
                        reasons.append("real native/mixed two-encoding matcher regression missing or FAIL")
                    elif not all(
                        branch["native_mixed_masks_equal"]
                        and branch["native"]["accepted_all_including_eos"]
                        and branch["mixed"]["accepted_all_including_eos"]
                        and branch["decoded_bytes_sha256"] == regression["branches"]["split_eight_id"]["decoded_bytes_sha256"]
                        for branch in regression["branches"].values()
                    ):
                        valid = False
                        reasons.append("real matcher acceptance/mask/decode proof failed")
            run_dir = Path(latest["run_dir"])
            if latest["build"]["native_weights_sha256"] != sha256(
                NATIVE / "model.safetensors"
            ) or latest["build"]["mixed_weights_sha256"] != sha256(
                run_dir / "mixed/model.safetensors"
            ):
                valid = False
                reasons.append("native/mixed weight hash binding failed")
            grammar_path = latest["build"]["grammar_handles"][backend]["path"]
            expected_prefix = "mgram_" if backend == "xgrammar" else "lgram_"
            if not Path(grammar_path).name.startswith(expected_prefix):
                valid = False
                reasons.append("grammar handle does not bind the requested backend")
            for mode in ("native", "mixed"):
                result = latest["results"].get(mode, {})
                if result.get("lock") != LOCK or not result.get(
                    "lock_covers_entire_server_lifecycle"
                ):
                    valid = False
                    reasons.append(f"{mode} server lock evidence missing")
                if not all(result.get("checks", {}).values()):
                    valid = False
                    reasons.append(f"{mode} request checks are not all true")
                if set(result.get("bad_media", {})) != {"image", "video"}:
                    valid = False
                    reasons.append(f"{mode} bad-media coverage incomplete")
                logfile = Path(result.get("logfile", run_dir / f"{mode}.log"))
                if not logfile.is_file() or sha256(logfile) != result.get("log_sha256"):
                    valid = False
                    reasons.append(f"{mode} log hash binding failed")
                command = result.get("command", [])
                try:
                    config_index = command.index("--structured-outputs-config")
                    structured_config = json.loads(command[config_index + 1])
                except (ValueError, IndexError, json.JSONDecodeError):
                    structured_config = {}
                if structured_config != {
                    "backend": backend,
                    "disable_any_whitespace": True,
                }:
                    valid = False
                    reasons.append(f"{mode} explicit backend/whitespace binding failed")
        latest_valid &= valid
        runs[backend] = {
            "attempt_count": len(candidates),
            "all_attempts": history,
            "latest": latest,
            "latest_valid_for_current_source": valid,
            "invalidation_reasons": reasons,
        }
    native_v3 = ROOT / "verification/reports/nine-model-p4/minimax-fixture-v3.json"
    native_v4 = ROOT / "verification/reports/nine-model-p4/minimax-fixture-v4.json"
    errata_path = ROOT / "verification/reports/nine-model-p4/minimax-fixture-v4-dependency-errata.json"
    native_v4_status = "MISSING"
    native_v4_sha = None
    native_dependency_review = {"status": "MISSING"}
    errata_sha = None
    errata_valid = False
    if native_v4.is_file():
        native_v4_sha = sha256(native_v4)
        native_v4_report = json.loads(native_v4.read_text())
        native_v4_status = native_v4_report.get("status")
    if errata_path.is_file():
        errata_sha = sha256(errata_path)
        errata = json.loads(errata_path.read_text())
        native_dependency_review = errata.get(
            "dependency_review", {"status": "MISSING"}
        )
        review_path = Path(native_dependency_review.get("independent_review", ""))
        authoritative_path = Path(native_dependency_review.get("authoritative_report", ""))
        errata_valid = (
            errata.get("status") == "PASS"
            and errata.get("additive_only") is True
            and all(errata.get("gates", {}).values())
            and errata.get("base_report", {}).get("sha256") == native_v4_sha
            and native_dependency_review.get("status") == "PASS"
            and review_path.is_file()
            and sha256(review_path)
            == native_dependency_review.get("independent_review_sha256")
            and authoritative_path.is_file()
            and sha256(authoritative_path)
            == native_dependency_review.get("authoritative_sha256")
        )
    passed = latest_valid and native_v4_status == "PASS" and errata_valid and gate_decision is not None
    report = {
        "schema": "nine-model-p4/minimax-http-v1",
        "status": "PASS" if passed else "FAIL",
        "profile": "minimax-m3",
        "native_fixture": str(NATIVE),
        "runtime_artifact": str(BUNDLE / "runtime/mixed_tokenizer.json"),
        "runtime_artifact_file_sha256": sha256(
            BUNDLE / "runtime/mixed_tokenizer.json"
        ),
        "trusted_byte_permutation": str(BUNDLE / "trusted/byte_permutation.json"),
        "trusted_byte_permutation_sha256": sha256(
            BUNDLE / "trusted/byte_permutation.json"
        ),
        "native_v3_historical_report_sha256": sha256(native_v3),
        "native_v4_gate": {
            "path": str(native_v4),
            "status": native_v4_status,
            "sha256": native_v4_sha,
            "dependency_errata": str(errata_path),
            "dependency_errata_sha256": errata_sha,
            "dependency_errata_valid": errata_valid,
            "dependency_review": native_dependency_review,
        },
        "runs": runs,
        "xgrammar_gate_decision": {
            "path": str(GATE_DECISION),
            "sha256": GATE_DECISION_SHA256,
            "valid": gate_decision is not None,
            "error": gate_decision_error,
            "review_request_sha256": GATE_REVIEW_REQUEST_SHA256,
            "approved_backend_specific_expected_emitted_ids": (
                gate_decision["decision"]["approved_backend_specific_expected_emitted_ids"]
                if gate_decision is not None else None
            ),
        },
        "xgrammar_canonical_or_shortest_tokenization_claimed": False,
        "source_files_sha256": current_sources,
        "backends": ["xgrammar", "guidance"],
        "native_and_mixed": True,
        "modalities": ["image", "video"],
        "native_video_frames": 12,
        "native_video_segments": [4, 4, 4],
        "native_video_temporal_tokens": 6,
        "plain_stream_original_id_and_text_parity": True,
        "repeat_processor_vision_projector_zero": True,
        "bad_media_expected_http": 400,
        "bad_media_before_processor_vision": True,
        "real_processor_vision_projector": True,
        "real_permutation_mixed_weights": True,
        "profile_parser_bindings": True,
        "shared_server_lock": LOCK,
        "lock_covers_each_entire_server_lifecycle": True,
        "network_downloads": False,
        "new_http_routes": False,
        "native_video_encoding": "lossless PNG frames in the existing video/jpeg sequence loader",
        "mocked_model_outputs": False,
        "generic_qwen_model_used": False,
        "production_performance_or_quality_claimed": False,
        "quantization_compatibility_claimed": False,
        "limitations": [
            "Architecture-preserving random tiny FP32 CPU fixtures only.",
            "One fixed image and twelve-frame video with scoped processor timestamp bindings.",
            "Trailing stop IDs remain in full original-ID parity and are excluded only from emitted response text.",
            "XGrammar uses the parent-reviewed legal split eight-ID branch; no canonical or shortest tokenization is claimed. Guidance retains its five-ID expectation.",
            "No quality, performance, quantization, production-kernel, arbitrary-codec, or full-weight claim.",
        ],
    }
    return report


def write_aggregate_report(report: dict, attempt: str) -> Path:
    if report["status"] == "PASS":
        FINAL_REPORT.parent.mkdir(parents=True, exist_ok=True)
        FINAL_REPORT.write_bytes(canonical_json(report))
        FINAL_REPORT.with_suffix(".sha256").write_text(
            f"{sha256(FINAL_REPORT)}  {FINAL_REPORT.name}\n", encoding="utf-8"
        )
        return FINAL_REPORT
    failure_dir = ARTIFACTS / attempt
    failure_dir.mkdir(parents=True, exist_ok=True)
    path = failure_dir / f"aggregate-failure-{time.time_ns()}.json"
    path.write_bytes(canonical_json(report))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend", choices=("xgrammar", "guidance", "all"), default="all"
    )
    parser.add_argument("--attempt", default="attempt1")
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.build_only and args.report_only:
        parser.error("--build-only and --report-only are mutually exclusive")
    if args.report_only:
        result = aggregate()
        path = write_aggregate_report(result, args.attempt)
        print(json.dumps({"status": result["status"], "report": str(path)}))
        return 0 if result["status"] == "PASS" else 1
    if args.build_only:
        run_dir = ARTIFACTS / args.attempt / "build-only"
        try:
            result = build_model(run_dir)
        except BaseException as exc:
            result = exception_record(exc, "offline build")
            if not run_dir.exists():
                run_dir.mkdir(parents=True)
                (run_dir / "build-failure.json").write_bytes(
                    canonical_json(result)
                )
        print(json.dumps({"status": result["status"], "run_dir": str(run_dir)}))
        return 0 if result["status"] == "PASS" else 1
    backends = (
        ("xgrammar", "guidance")
        if args.backend == "all"
        else (args.backend,)
    )
    failed = False
    for backend in backends:
        result = run_pair(backend, args.attempt)
        failed |= result["status"] != "PASS"
        print(
            json.dumps(
                {
                    "backend": backend,
                    "status": result["status"],
                    "report": str(Path(result["run_dir"]) / "report.json"),
                }
            ),
            flush=True,
        )
    if args.backend == "all":
        result = aggregate()
        path = write_aggregate_report(result, args.attempt)
        print(json.dumps({"status": result["status"], "report": str(path)}))
        failed |= result["status"] != "PASS"
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
