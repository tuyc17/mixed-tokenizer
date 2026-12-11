#!/usr/bin/env python3
"""Offline native/mixed DeepSeek-V4.1 image-only OpenAI HTTP acceptance.

Uses existing chat/completion media APIs. Mixed model tensors are an invertible
hidden-basis permutation bound to the real byte permutation and artifact. No
new route, network download, generic model substitute, or mocked model output.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from build_p4_deepseek_fixture import OUTPUT as NATIVE_FIXTURE
from build_p4_deepseek_fixture import PROCESSOR_SOURCE, SOURCE, synthetic_processed_image
from mixed_tokenizer.build import build_bundle, load_trusted_mapping
from mixed_tokenizer.codec import canonical_json, encode_bytes
from mixed_tokenizer.deployment import build_tokenizer_deployment
from mixed_tokenizer.frontend import TrustedFrontend, TrustedOutputDecoder, serialize_envelope
from mixed_tokenizer.grammar_build import build_grammar, build_profile
from mixed_tokenizer.grammar_options import frontend_options_from_vllm
from mixed_tokenizer.media import serialize_media_envelope
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.service import service_command as native_service_command
from mixed_tokenizer.service import service_environment as native_service_environment
from mixed_tokenizer.transport import carrier_to_bytes
from run_task02_e2e import free_port, server
from p4_native_output import replay_native_openai

ARTIFACTS = ROOT / "artifacts" / "p4-deepseek-http"
BUNDLE = ARTIFACTS / "trusted-bundle"
RUNTIME = BUNDLE / "runtime" / "mixed_tokenizer.json"
TRUSTED_MAP = BUNDLE / "trusted" / "byte_permutation.json"
DEPLOYMENT = ARTIFACTS / "mixed-deployment"
MIXED_MODEL = DEPLOYMENT / "model"
RUNS = ROOT / "verification" / "evidence" / "deepseek-http-v1"
REPORT = ROOT / "verification" / "reports" / "nine-model-p4" / "deepseek-http-v1.json"
SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string", "enum": ["Paris"]}},
    "required": ["city"], "additionalProperties": False,
}
RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "p4_deepseek_city", "strict": True, "schema": SCHEMA},
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_sha(value) -> str:
    import torch
    return hashlib.sha256(value.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def _safe_reset(path: Path, parent: Path) -> None:
    resolved = path.resolve()
    assert resolved.parent == parent.resolve() and resolved.name
    if resolved.exists():
        shutil.rmtree(resolved) if resolved.is_dir() else resolved.unlink()


def permute_deepseek_weights(source: Path, order: list[int]) -> tuple[dict, dict]:
    """Apply an explicit invertible hidden-channel basis transform."""
    import torch
    from safetensors.torch import load_file
    state = load_file(str(source / "model.safetensors"), device="cpu")
    original = {name: tensor.clone() for name, tensor in state.items()}
    index = torch.tensor(order, dtype=torch.long)
    hidden = len(order)
    text = json.loads((source / "config.json").read_text())["text_config"]
    layers = text["num_hidden_layers"]
    changed = []

    def select(name: str, dim: int, custom_index=None) -> None:
        idx = index if custom_index is None else custom_index
        state[name] = state[name].index_select(dim, idx).contiguous()
        changed.append({"name": name, "dim": dim, "size": len(idx)})

    select("embed.weight", 1)
    select("head.weight", 1)
    for name in ("image_start", "image_newline", "image_end", "norm.weight"):
        select(name, 0)
    select("aligner.w1.weight", 0)
    select("aligner.w1.bias", 0)
    select("aligner.w2.weight", 0)
    select("aligner.w2.weight", 1)
    select("aligner.w2.bias", 0)
    hc_mult = text["hc_mult"]
    hc_index = (
        torch.arange(hc_mult, dtype=torch.long)[:, None] * hidden + index[None, :]
    ).flatten()
    engram_index = (
        torch.arange(hc_mult + 1, dtype=torch.long)[:, None] * hidden + index[None, :]
    ).flatten()
    for layer in range(layers):
        prefix = f"layers.{layer}."
        for name in ("attn_norm.weight", "ffn_norm.weight", "attn.wo_b.weight"):
            select(prefix + name, 0)
        select(prefix + "attn.wq_a.weight", 1)
        select(prefix + "attn.wkv.weight", 1)
        select(prefix + "ffn.gate.weight", 1)
        select(prefix + "hc_attn_fn", 1, hc_index)
        select(prefix + "hc_ffn_fn", 1, hc_index)
        for expert in range(text["n_routed_experts"]):
            expert_prefix = prefix + f"ffn.experts.{expert}."
            select(expert_prefix + "w1.weight", 1)
            select(expert_prefix + "w3.weight", 1)
            select(expert_prefix + "w2.weight", 0)
        for name in ("w1.weight", "w3.weight"):
            select(prefix + "ffn.shared_experts." + name, 1)
        select(prefix + "ffn.shared_experts.w2.weight", 0)
        if prefix + "attn.indexer.weights_proj.weight" in state:
            select(prefix + "attn.indexer.weights_proj.weight", 1)
        if prefix + "attn.compressor.wkv.weight" in state:
            select(prefix + "attn.compressor.wkv.weight", 1)
        if prefix + "attn.compressor.wgate.weight" in state:
            select(prefix + "attn.compressor.wgate.weight", 1)
        if prefix + "engram.q_weight" in state:
            select(prefix + "engram.q_weight", 1)
            select(prefix + "engram.k_weight", 1)
            select(prefix + "engram.wkv.weight", 0, engram_index)
    inverse = torch.argsort(index)
    by_name = {}
    for item in changed:
        by_name.setdefault(item["name"], []).append(item)
    for name, items in by_name.items():
        value = state[name]
        for item in reversed(items):
            if item["size"] == hidden:
                idx = inverse
            elif item["size"] == hc_mult * hidden:
                idx = (
                    torch.arange(hc_mult, dtype=torch.long)[:, None] * hidden + inverse[None, :]
                ).flatten()
            elif item["size"] == (hc_mult + 1) * hidden:
                idx = (
                    torch.arange(hc_mult + 1, dtype=torch.long)[:, None] * hidden + inverse[None, :]
                ).flatten()
            else:
                raise AssertionError(item)
            value = value.index_select(item["dim"], idx)
        assert torch.equal(value, original[name]), name
    return state, {
        "format": "p4-deepseek-hidden-basis-v1", "hidden_size": hidden,
        "hidden_order": order, "changed_tensor_operations": changed,
        "changed_tensor_count": len(by_name), "inverse_restore_exact": True,
        "source_model_sha256": sha256(source / "model.safetensors"),
    }


def build() -> dict:
    permutation = None
    if RUNTIME.is_file() and TRUSTED_MAP.is_file():
        previous = MixedTokenizer.from_file(RUNTIME)
        permutation = load_trusted_mapping(
            TRUSTED_MAP, profile_id=previous.profile_id,
            artifact_digest=previous.artifact_digest,
            permutation_commitment=previous.permutation_commitment,
        )
    native_config = json.loads((NATIVE_FIXTURE / "config.json").read_text())
    generation_controls = {
        name: native_config[name]
        for name in ("bos_token_id", "eos_token_id", "pad_token_id")
    }
    _safe_reset(ARTIFACTS, ROOT / "artifacts")
    ARTIFACTS.mkdir(parents=True)
    build_bundle(
        SOURCE, BUNDLE, permutation=permutation, model_profile="deepseek-v41-flash",
        generation_config=generation_controls,
    )
    runtime = MixedTokenizer.from_file(RUNTIME)
    assert list(runtime.control_ids["generation_eos"]) == [generation_controls["eos_token_id"]]
    mapping = load_trusted_mapping(
        TRUSTED_MAP, profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )
    byte_order = mapping.table
    assert len(set(byte_order)) == 256
    hidden_order = [value for value in byte_order if value < 64]
    assert len(set(hidden_order)) == 64
    state, permutation_manifest = permute_deepseek_weights(NATIVE_FIXTURE, hidden_order)
    _safe_reset(DEPLOYMENT, ARTIFACTS)
    DEPLOYMENT.mkdir()
    build_tokenizer_deployment(RUNTIME, DEPLOYMENT / "tokenizer")
    MIXED_MODEL.mkdir()
    config = native_config
    config["max_position_embeddings"] = config["text_config"]["max_position_embeddings"]
    (MIXED_MODEL / "config.json").write_bytes(canonical_json(config))
    generation = {
        name: config[name] for name in ("bos_token_id", "eos_token_id", "pad_token_id")
    }
    (MIXED_MODEL / "generation_config.json").write_bytes(canonical_json(generation))
    from safetensors.torch import save_file
    save_file(state, str(MIXED_MODEL / "model.safetensors"), metadata={"format": "pt"})
    launch = {
        "format": "mixed-vllm-service-v2", "model": "model", "tokenizer": "tokenizer",
        "tokenizer_mode": "mixed_bytes", "served_model_name": "mixed-tiny",
        "max_model_len": 64, "max_num_batched_tokens": 64, "dtype": "float32",
        "max_num_seqs": 1,
        "model_files_sha256": {
            name: sha256(MIXED_MODEL / name)
            for name in ("config.json", "generation_config.json", "model.safetensors")
        },
    }
    (DEPLOYMENT / "launch.json").write_bytes(canonical_json(launch))
    permutation_manifest.update({
        "byte_order_sha256": hashlib.sha256(bytes(byte_order)).hexdigest(),
        "hidden_order_sha256": hashlib.sha256(bytes(hidden_order)).hexdigest(),
        "mixed_model_sha256": sha256(MIXED_MODEL / "model.safetensors"),
        "trusted_artifact_sha256": sha256(RUNTIME),
    })
    (ARTIFACTS / "permutation.json").write_bytes(canonical_json(permutation_manifest))
    profile = build_profile(
        SOURCE, RUNTIME, TRUSTED_MAP, DEPLOYMENT / "tokenizer",
        model_profile="deepseek-v41-flash",
    )
    profiles = {}
    for backend in ("xgrammar", "guidance"):
        output = ARTIFACTS / f"grammar-{backend}"
        result = build_grammar(
            SOURCE, RUNTIME, TRUSTED_MAP, Path(profile["profile_path"]),
            "json_schema", SCHEMA, output, backend=backend,
            frontend_options=frontend_options_from_vllm(True),
            model_profile="deepseek-v41-flash",
        )
        profiles[backend] = {"directory": str(output), "handle": result["handle"]}
    return {
        "status": "PASS", "native_fixture": str(NATIVE_FIXTURE),
        "generation_control_override": {
            "source": "native fixture config.json; source generation_config.json is absent",
            "values": generation_controls,
            "runtime_generation_eos": runtime.control_ids["generation_eos"],
            "trusted_permutation_reused": permutation is not None,
        },
        "native_fixture_sha256": sha256(NATIVE_FIXTURE / "model.safetensors"),
        "trusted_bundle": str(BUNDLE), "mixed_model": str(MIXED_MODEL),
        "grammar_profiles": profiles, "permutation": permutation_manifest,
    }


def _load_direct_model(model_dir: Path):
    import torch
    from safetensors.torch import load_file
    from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
    from vllm.models.deepseek_v41 import DeepseekV41ForCausalLM
    config = ModelConfig(
        model=str(model_dir), tokenizer=str(NATIVE_FIXTURE), skip_tokenizer_init=True,
        dtype="float32", max_model_len=32, enforce_eager=True,
    )
    vllm_config = VllmConfig(model_config=config)
    vllm_config.engram_config.cpu_offload = False
    vllm_config.engram_config.dp_shared_memory = False
    with set_current_vllm_config(vllm_config):
        model = DeepseekV41ForCausalLM(vllm_config=vllm_config)
    tensors = load_file(str(model_dir / "model.safetensors"), device="cpu")
    loaded = model.load_weights(tensors.items())
    assert len(loaded) == len(dict(model.named_parameters())) == 183
    for module in model.modules():
        method = getattr(module, "quant_method", None)
        if method is not None and hasattr(method, "process_weights_after_loading"):
            method.process_weights_after_loading(module)
    for name, parameter in model.named_parameters():
        assert parameter.dtype == torch.float32 and torch.isfinite(parameter).all(), name
    return model, vllm_config


def _direct_image_forward(model, vllm_config):
    import torch
    from vllm.forward_context import set_forward_context
    ids = ((torch.arange(24, dtype=torch.long) * 17 + 3) % 251) + 1
    ids[5:9] = 129264
    positions = torch.arange(24)
    mask = ids == 129264
    patches, types = synthetic_processed_image(model.config, PROCESSOR_SOURCE)
    kwargs = {
        "patches": patches, "vit_grid": torch.tensor([[2, 2]]),
        "llm_grid": torch.tensor([[1, 1]]), "types": types,
    }
    with torch.inference_mode():
        images = model.embed_multimodal(**kwargs)
        merged = model.embed_input_ids(ids, multimodal_embeddings=images, is_multimodal=mask)
        with set_forward_context(None, vllm_config, num_tokens=24):
            hidden = model(ids, positions, inputs_embeds=merged)
            logits = model.compute_logits(hidden)
    topk = [layer.attn._cpu_last_forward["topk_indices"] for layer in model.language_model.model.layers]
    return images[0].clone(), hidden.clone(), logits.clone(), topk


def parity() -> dict:
    import torch
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment, destroy_model_parallel,
        init_distributed_environment, initialize_model_parallel,
    )
    order = json.loads((ARTIFACTS / "permutation.json").read_text())["hidden_order"]
    with tempfile.NamedTemporaryFile(prefix=".gloo-deepseek-http-", dir=ARTIFACTS, delete=False) as handle:
        init_file = Path(handle.name)
    try:
        with set_current_vllm_config(VllmConfig()):
            init_distributed_environment(
                world_size=1, rank=0, local_rank=0,
                distributed_init_method=f"file://{init_file}", backend="gloo",
            )
            initialize_model_parallel(1, 1, backend="gloo")
            native, native_config = _load_direct_model(NATIVE_FIXTURE)
            native_image, native_hidden, native_logits, native_topk = _direct_image_forward(native, native_config)
            del native
            mixed, mixed_config = _load_direct_model(MIXED_MODEL)
            mixed_image, mixed_hidden, mixed_logits, mixed_topk = _direct_image_forward(mixed, mixed_config)
            del mixed
            destroy_model_parallel()
            destroy_distributed_environment()
    finally:
        init_file.unlink(missing_ok=True)
    index = torch.tensor(order)
    image_error = float((mixed_image - native_image[:, index]).abs().max())
    hidden_error = float((mixed_hidden - native_hidden[:, index]).abs().max())
    logits_error = float((mixed_logits - native_logits).abs().max())
    assert torch.allclose(mixed_image, native_image[:, index], atol=2e-5, rtol=2e-5)
    assert torch.allclose(mixed_hidden, native_hidden[:, index], atol=2e-4, rtol=2e-4)
    assert torch.allclose(mixed_logits, native_logits, atol=2e-3, rtol=2e-3)
    topk_equal = [
        a is None and b is None or a is not None and b is not None and torch.equal(a, b)
        for a, b in zip(native_topk, mixed_topk)
    ]
    assert all(topk_equal), topk_equal
    return {
        "status": "PASS", "real_native_and_permuted_native_models": True,
        "generic_qwen_substitute": False, "image_span": [5, 9],
        "image_hidden_permutation_max_abs_error": image_error,
        "language_hidden_permutation_max_abs_error": hidden_error,
        "original_token_order_logits_max_abs_error": logits_error,
        "topk_equal_per_layer": topk_equal,
        "native_logits_sha256": tensor_sha(native_logits),
        "mixed_logits_sha256": tensor_sha(mixed_logits),
    }


def media() -> tuple[dict, dict]:
    values = np.arange(28 * 28 * 3, dtype=np.uint16).reshape(28, 28, 3)
    pixels = ((values * np.array([3, 5, 7], dtype=np.uint16) + 17) % 256).astype(np.uint8)
    image = Image.fromarray(pixels, mode="RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    import base64
    native = {"messages": [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()}},
            {"type": "text", "text": "City?"},
        ],
    }]}
    runtime = MixedTokenizer.from_file(RUNTIME)
    mapping = load_trusted_mapping(
        TRUSTED_MAP, profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )
    frontend = TrustedFrontend(
        SOURCE, mapping, profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
        model_profile="deepseek-v41-flash",
    )
    template_messages = [{
        "role": "user",
        "content": [{"type": "image"}, {"type": "text", "text": "City?"}],
    }]
    template_kwargs = {"enable_thinking": True}
    native_prompt = frontend.render_chat(
        template_messages, chat_template_kwargs=template_kwargs
    )
    text_envelope = frontend.prepare_text(native_prompt)
    rendered = serialize_envelope(text_envelope)
    from transformers import AutoTokenizer
    from mixed_tokenizer.transport import encode_envelope
    native_tokenizer = AutoTokenizer.from_pretrained(NATIVE_FIXTURE, local_files_only=True)
    native_ids = native_tokenizer.apply_chat_template(
        native["messages"], tokenize=True, add_generation_prompt=True
    )["input_ids"]
    assert native_tokenizer.encode(native_prompt, add_special_tokens=False) == native_ids
    mixed_ids = encode_envelope(rendered, runtime)
    assert mixed_ids == native_ids, (native_ids, mixed_ids)
    image_array = np.asarray(image.convert("RGB"), dtype=np.uint8)
    image_raw = image_array.tobytes(order="C")
    media_envelope = {
        **text_envelope, "format": "mixed-input-v2",
        "media": [{
            "modality": "image", "shape": list(image_array.shape),
            "data_b64": encode_bytes(image_raw),
            "sha256": hashlib.sha256(image_raw).hexdigest(),
        }],
    }
    mixed = {
        "mixed_envelope": serialize_media_envelope(media_envelope),
        "mapping": mapping,
        "prompt_binding": {
            "native_prompt": native_prompt, "native_token_ids": native_ids,
            "mixed_envelope_token_ids": mixed_ids, "exact_original_id_match": True,
        },
    }
    return native, mixed


def grammar_handle(backend: str) -> str:
    handles = [path.stem for path in (ARTIFACTS / f"grammar-{backend}").glob("*gram_*.json")]
    assert len(handles) == 1, handles
    return handles[0]


def service_command(mode: str, backend: str, port: int) -> tuple[list[str], dict, Path]:
    log_root = RUNS / "runtime"
    log_root.mkdir(parents=True, exist_ok=True)
    site = log_root / f"sitecustomize-{mode}-{backend}"
    _safe_reset(site, log_root)
    site.mkdir()
    (site / "sitecustomize.py").write_text(
        "import p4_deepseek_http_runtime\np4_deepseek_http_runtime.install()\n"
    )
    common = [
        "--served-model-name", "deepseek-native" if mode == "native" else "mixed-tiny",
        "--host", "127.0.0.1", "--port", str(port), "--dtype", "float32",
        "--max-model-len", "64", "--max-num-seqs", "1", "--max-num-batched-tokens", "64",
        "--enforce-eager", "--structured-outputs-config", json.dumps(
            {"backend": backend, "disable_any_whitespace": True}, separators=(",", ":")
        ),
        "--gpu-memory-utilization", "0.5", "--block-size", "128",
        "--kv-cache-memory-bytes", "134217728",
        "--engram-config", '{"cpu_offload":false}', "--mm-processor-cache-gb", "0.05",
    ]
    if mode == "native":
        command = [
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", str(NATIVE_FIXTURE), "--tokenizer", str(NATIVE_FIXTURE),
            "--limit-mm-per-prompt", '{"image":1}',
        ] + common
        tokenizer = NATIVE_FIXTURE
    else:
        command = native_service_command(
            DEPLOYMENT, port, max_model_len=64, max_num_seqs=1, max_num_batched_tokens=64,
        )
        command += [
            "--structured-outputs-config", json.dumps(
                {"backend": backend, "disable_any_whitespace": True}, separators=(",", ":")
            ),
            "--gpu-memory-utilization", "0.5", "--block-size", "128",
            "--kv-cache-memory-bytes", "134217728",
            "--engram-config", '{"cpu_offload":false}', "--mm-processor-cache-gb", "0.05",
        ]
        environment = native_service_environment()
        environment["MIXED_GRAMMAR_DIRECTORY"] = str(ARTIFACTS / f"grammar-{backend}")
        tokenizer = DEPLOYMENT / "tokenizer"
    environment = dict(os.environ if mode == "native" else environment)
    environment.update({
        "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "VLLM_TARGET_DEVICE": "cpu", "VLLM_PLUGINS": "global_registry,mixed_bytes",
        "PYTHONPATH": os.pathsep.join((str(site), str(ROOT / "src"), str(ROOT / "scripts"))),
        "P4_DEEPSEEK_HTTP": mode, "P4_DEEPSEEK_NATIVE_TOKENIZER": str(NATIVE_FIXTURE),
        "P4_DEEPSEEK_MIXED_TOKENIZER": str(tokenizer),
        "VLLM_WORKER_MULTIPROC_METHOD": "fork", "PYTHONDONTWRITEBYTECODE": "1",
    })
    return command, environment, site


def http_json(base: str, path: str, payload: dict) -> tuple[int, dict]:
    request = urllib.request.Request(
        base + path, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        body = error.read().decode()
        try:
            return error.code, json.loads(body)
        except json.JSONDecodeError:
            return error.code, {"raw": body}


def http_stream(base: str, path: str, payload: dict) -> list[dict]:
    request = urllib.request.Request(
        base + path, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    events = []
    with urllib.request.urlopen(request, timeout=300) as response:
        assert response.status == 200
        for raw in response:
            line = raw.decode().strip()
            if not line or line.startswith(":"):
                continue
            assert line.startswith("data: "), line
            data = line[6:]
            if data == "[DONE]":
                break
            events.append(json.loads(data))
    assert events
    return events


def _legacy_inverse_text(mapping, frames: list[str], *, stream: bool) -> str:
    """Independent old-path audit; never used as the restored user display."""
    if not stream:
        return mapping.restore(carrier_to_bytes(frames[0])).decode(
            "utf-8", errors="replace"
        )
    decoder = TrustedOutputDecoder(mapping)
    return "".join(
        decoder.feed_bytes(carrier_to_bytes(frame)) for frame in frames
    ) + decoder.finish()


def execute_request(mode: str, base: str, native_media: dict, mixed_media: dict,
                    grammar: str | None, *, stream: bool, constrained: bool,
                    reference_tokenizer) -> dict:
    if mode == "native":
        path = "/v1/chat/completions"
        payload = {
            "model": "deepseek-native", "messages": copy.deepcopy(native_media["messages"]),
            "max_tokens": 12, "temperature": 0.0, "seed": 20261203,
            "return_token_ids": True, "skip_special_tokens": False,
            "ignore_eos": True,
            "stream": stream, "stream_options": {"include_usage": False},
        }
    else:
        path = "/v1/completions"
        payload = {
            "model": "mixed-tiny", "prompt": mixed_media["mixed_envelope"],
            "max_tokens": 12, "temperature": 0.0, "seed": 20261203,
            "return_token_ids": True, "skip_special_tokens": False,
            "ignore_eos": True,
            "stream": stream, "stream_options": {"include_usage": False},
        }
    if not stream:
        payload.pop("stream_options")
    if constrained:
        payload["ignore_eos"] = False
        payload.pop("stop_token_ids", None)
        if mode == "native":
            payload["structured_outputs"] = {"json": copy.deepcopy(SCHEMA), "disable_any_whitespace": True}
        else:
            assert grammar
            payload["structured_outputs"] = {"serialized_grammar_handle": grammar}
    events = None
    response = None
    if not stream:
        status, response = http_json(base, path, payload)
        if status != 200:
            raise RuntimeError(f"HTTP {status}: {response}")
    else:
        events = http_stream(base, path, payload)
    replay = replay_native_openai(
        reference_tokenizer, payload, mode=mode, stream=stream,
        response=response, events=events, request_id=f"p4-deepseek-{mode}",
    )
    legacy_inverse = None
    if mode == "mixed":
        legacy_inverse = _legacy_inverse_text(
            mixed_media["mapping"],
            [record["text"] for record in replay["events"]],
            stream=stream,
        )
    return {
        "output_ids": replay["output_ids"],
        # Native chat retains parsed content; mixed user text comes from IDs.
        "restored_text": (
            replay["response_text"] if mode == "native" else replay["native_text"]
        ),
        "response_text": (
            replay["response_text"] if mode == "native" else replay["native_text"]
        ),
        "native_display_text": replay["native_text"],
        "native_display_frames": replay["native_frames"],
        "native_display_contract": replay["native_display_contract"],
        "native_events": replay["events"],
        "legacy_inverse_text": legacy_inverse,
        "parsed_content_equals_native_display": (
            replay["response_text"] == replay["native_text"]
            if mode == "native" else None
        ),
        "prompt_token_ids": replay["prompt_token_ids"],
        "finish_reason": replay["finish_reason"],
        "stop_reason": replay["stop_reason"],
        "original_token_ids_returned": True,
        "response_stream_chunks": len(events) if events is not None else None,
    }

def events_from_log(path: Path, *, byte_offset: int = 0) -> list[dict]:
    events = []
    if not path.exists():
        return events
    if byte_offset == 0:
        content = path.read_text(errors="replace")
    else:
        with path.open("rb") as stream:
            stream.seek(byte_offset)
            content = stream.read().decode("utf-8", errors="replace")
    for line in content.splitlines():
        if "P4_DEEPSEEK_EVIDENCE " in line:
            events.append(json.loads(line.split("P4_DEEPSEEK_EVIDENCE ", 1)[1]))
    return events


def run_mode(mode: str, backend: str, run_dir: Path, native_media: dict, mixed_media: dict) -> dict:
    command, environment, site = service_command(mode, backend, free_port())
    port = int(command[command.index("--port") + 1])
    base = f"http://127.0.0.1:{port}"
    log = run_dir / f"{mode}.log"
    started = time.time()
    from transformers import AutoTokenizer

    reference_tokenizer = AutoTokenizer.from_pretrained(
        NATIVE_FIXTURE, local_files_only=True
    )
    with server(command, environment=environment, logfile=log):
        plain = execute_request(mode, base, native_media, mixed_media, None, stream=False, constrained=False, reference_tokenizer=reference_tokenizer)
        streamed = execute_request(mode, base, native_media, mixed_media, None, stream=True, constrained=False, reference_tokenizer=reference_tokenizer)
        assert plain["output_ids"] == streamed["output_ids"]
        assert plain["restored_text"] == streamed["restored_text"]
        grammar = None if mode == "native" else grammar_handle(backend)
        guided = execute_request(mode, base, native_media, mixed_media, grammar, stream=False, constrained=True, reference_tokenizer=reference_tokenizer)
        guided_stream = execute_request(mode, base, native_media, mixed_media, grammar, stream=True, constrained=True, reference_tokenizer=reference_tokenizer)
        assert guided["output_ids"] == guided_stream["output_ids"]
        assert guided["restored_text"] == guided_stream["restored_text"]
        before_repeat_byte_offset = log.stat().st_size
        before_repeat = events_from_log(log)
        repeated = execute_request(mode, base, native_media, mixed_media, None, stream=False, constrained=False, reference_tokenizer=reference_tokenizer)
        after_repeat = events_from_log(log)
        repeat_events = events_from_log(log, byte_offset=before_repeat_byte_offset)
        assert after_repeat == before_repeat + repeat_events
        assert repeated["output_ids"] == plain["output_ids"]
        assert repeated["restored_text"] == plain["restored_text"]
        repeat_recompute = [
            event for event in repeat_events
            if event["kind"] in {"processor", "vit", "aligner_projector"}
        ]
        assert not repeat_recompute, repeat_recompute
        repeat_cache = [event for event in repeat_events if event["kind"] == "mm_processor_cache"]
        assert any(event["hit"] for event in repeat_cache), repeat_events
        if mode == "native":
            bad = copy.deepcopy(native_media)
            bad["messages"][0]["content"][0]["image_url"]["url"] = "data:image/png;base64,!!!not-an-image!!!"
            bad_payload = {"model": "deepseek-native", "messages": bad["messages"], "max_tokens": 1}
        else:
            bad = mixed_media["mixed_envelope"].replace('"sha256":"', '"sha256":"0', 1)
            bad_payload = {"model": "mixed-tiny", "prompt": bad, "max_tokens": 1}
        before_bad_byte_offset = log.stat().st_size
        before_bad = events_from_log(log)
        bad_status, bad_response = http_json(
            base, "/v1/chat/completions" if mode == "native" else "/v1/completions", bad_payload
        )
        assert bad_status == 400, (bad_status, bad_response)
        after_bad = events_from_log(log)
        new_events_after_bad = events_from_log(log, byte_offset=before_bad_byte_offset)
        assert after_bad == before_bad + new_events_after_bad
        forbidden_after_bad = [
            event for event in new_events_after_bad
            if event["kind"] in {
                "processor", "vit", "aligner_projector", "embed_multimodal",
                "language_forward", "logits",
            }
        ]
        assert not forbidden_after_bad, forbidden_after_bad
    events = events_from_log(log)
    kinds = {event["kind"] for event in events}
    required = {"adapter_installed", "processor", "vit", "aligner_projector", "embed_multimodal", "language_forward", "logits"}
    assert required <= kinds, (required - kinds, log)
    image_forwards = [event for event in events if event["kind"] == "language_forward" and event.get("image_count") == 4]
    assert image_forwards and all(event["has_inputs_embeds"] for event in image_forwards)
    assert any(event["kind"] == "logits" and event.get("output_shape", [])[-1:] == [129280] for event in events)
    cache = [event for event in events if event["kind"] == "mm_processor_cache"]
    assert any(event["hit"] for event in cache), cache
    return {
        "status": "PASS", "mode": mode, "backend": backend, "command": command,
        "log": str(log), "sitecustomize": str(site), "elapsed_seconds": time.time() - started,
        "plain": plain, "stream": streamed, "guided_plain": guided, "guided_stream": guided_stream,
        "repeat_request": repeated, "repeat_output_bitwise_equal": True,
        "repeat_event_log_byte_offset_before_request": before_repeat_byte_offset,
        "repeat_cache_events": repeat_cache,
        "repeat_processor_vit_aligner_recompute_events": repeat_recompute,
        "repeat_processing_events": repeat_events,
        "bad_media": {
            "status": bad_status, "response": bad_response,
            "event_log_offset_before_request": len(before_bad),
            "event_log_byte_offset_before_request": before_bad_byte_offset,
            "event_log_byte_offset_after_response": log.stat().st_size,
            "new_event_kinds_after_rejection": [event["kind"] for event in new_events_after_bad],
            "processing_events_after_rejection": forbidden_after_bad,
            "rejected_before_processor_vision_language_and_logits": True,
        },
        "event_kinds": sorted(kinds), "image_forward_count": len(image_forwards),
        "mm_processor_cache_events": cache, "mm_processor_cache_hit": True,
    }


def run_pair(backend: str, attempt: int) -> dict:
    run_dir = RUNS / backend / f"attempt-{attempt}"
    _safe_reset(run_dir, RUNS / backend)
    run_dir.mkdir(parents=True)
    native_media, mixed_media = media()
    result = {"status": "BLOCKED", "backend": backend, "attempt": attempt, "native": None, "mixed": None}
    try:
        result["native"] = run_mode("native", backend, run_dir, native_media, mixed_media)
        result["mixed"] = run_mode("mixed", backend, run_dir, native_media, mixed_media)
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(NATIVE_FIXTURE, local_files_only=True)
        original_prompt = mixed_media["prompt_binding"]["native_token_ids"]
        assert len(original_prompt) == 34 and original_prompt.count(129264) == 1
        expected_prompt = result["native"]["stream"]["prompt_token_ids"]
        assert len(expected_prompt) == 37 and expected_prompt.count(129264) == 4
        image_index = original_prompt.index(129264)
        assert expected_prompt[:image_index] == original_prompt[:image_index]
        assert expected_prompt[image_index:image_index + 4] == [129264] * 4
        assert expected_prompt[image_index + 4:] == original_prompt[image_index + 1:]
        for mode in ("native", "mixed"):
            streamed_prompt = result[mode]["stream"]["prompt_token_ids"]
            assert streamed_prompt == expected_prompt, (mode, streamed_prompt)
        configured_eos = json.loads((NATIVE_FIXTURE / "config.json").read_text())["eos_token_id"]
        eos_ids = {configured_eos} if isinstance(configured_eos, int) else set(configured_eos)
        for key in ("plain", "stream", "guided_plain", "guided_stream", "repeat_request"):
            native, mixed = result["native"][key], result["mixed"][key]
            assert native["output_ids"] == mixed["output_ids"], key
            # Raw native display parity and old parsed/restored parity stay separate.
            assert native["native_display_text"] == mixed["native_display_text"], key
            assert native["restored_text"] == mixed["restored_text"], key
            assert native["parsed_content_equals_native_display"] is True, key
            if key.startswith("guided_"):
                assert json.loads(native["restored_text"]) == {"city": "Paris"}
                content_ids = list(native["output_ids"])
                while content_ids and content_ids[-1] in eos_ids:
                    content_ids.pop()
                # A grammar may select a non-canonical but valid BPE segmentation
                # (e.g. separate "{" + """ versus a merged "{\"" token).
                # Bind returned IDs to text by decoding those exact IDs instead of
                # requiring canonical re-encoding to reproduce the same segmentation.
                assert tokenizer.decode(content_ids, skip_special_tokens=False) == native["restored_text"]
        result["native_mixed_plain_stream_guided_repeat_original_ids_and_text_equal"] = True
        result["status"] = "PASS"
    except Exception as error:
        result["error"] = repr(error)
        result["traceback"] = traceback.format_exc()
    (run_dir / "report.json").write_bytes(canonical_json(result))
    return result


def http_source_paths() -> dict[str, Path]:
    return {
        "scripts/run_p4_deepseek_http.py": Path(__file__).resolve(),
        "scripts/p4_native_output.py": ROOT / "scripts/p4_native_output.py",
        "scripts/p4_deepseek_http_runtime.py": ROOT / "scripts/p4_deepseek_http_runtime.py",
        "scripts/finalize_p4_deepseek_http_validation.py": ROOT / "scripts/finalize_p4_deepseek_http_validation.py",
        "src/mixed_tokenizer/build.py": ROOT / "src/mixed_tokenizer/build.py",
        "src/mixed_tokenizer/frontend.py": ROOT / "src/mixed_tokenizer/frontend.py",
        "src/mixed_tokenizer/media.py": ROOT / "src/mixed_tokenizer/media.py",
        "src/mixed_tokenizer/transport.py": ROOT / "src/mixed_tokenizer/transport.py",
        "vllm/platforms/cpu.py": ROOT.parent / "vllm/vllm/platforms/cpu.py",
        "vllm/v1/worker/gpu_model_runner.py": ROOT.parent / "vllm/vllm/v1/worker/gpu_model_runner.py",
        "vllm/v1/worker/cpu_model_runner.py": ROOT.parent / "vllm/vllm/v1/worker/cpu_model_runner.py",
    }


def http_source_hashes() -> dict[str, str]:
    return {name: sha256(path) for name, path in http_source_paths().items()}


def aggregate(build_evidence: dict, parity_evidence: dict, attempt: int) -> dict:
    runs = {}
    for backend in ("xgrammar", "guidance"):
        path = RUNS / backend / f"attempt-{attempt}" / "report.json"
        runs[backend] = json.loads(path.read_text()) if path.exists() else {"status": "BLOCKED", "error": "missing run"}
    status = "PASS" if all(item["status"] == "PASS" for item in runs.values()) else "BLOCKED"
    v5 = ROOT / "verification/reports/nine-model-p4/deepseek-fixture-v5.json"
    v5_report = json.loads(v5.read_text())
    assert v5_report["overall_status"] == "PASS"
    review = v5.parent / "deepseek-native-code-review-v1.json"
    review_report = json.loads(review.read_text())
    assert review_report["overall_status"] == "PASS"
    assert review_report["authoritative_report"]["actual_sha256"] == sha256(v5)
    exclusions = v5.parent / "evidence-exclusions-v1.json"
    exclusion_report = json.loads(exclusions.read_text())
    deepseek_exclusion = next(item for item in exclusion_report["exclusions"] if item["id"] == "DS-INTERRUPTED-V4")
    assert deepseek_exclusion["accepted_replacement"].endswith("/deepseek-fixture-v5.json")
    source_hashes = http_source_hashes()
    freeze_path = RUNS / "source-freeze.json"
    validation_path = RUNS / "final-validation.json"
    freeze = json.loads(freeze_path.read_text())
    validation = json.loads(validation_path.read_text())
    assert freeze["sources_sha256"] == source_hashes
    assert validation["source_freeze_sha256"] == sha256(freeze_path)
    assert validation["source_hashes_match_at_validation"] is True
    assert validation["overall_status"] == "PASS"
    assert validation["entries"] and all(
        entry["exit_code"] == 0 for entry in validation["entries"]
    )
    if status == "PASS":
        assert all(
            run["attempt"] == attempt and run["status"] == "PASS"
            for run in runs.values()
        )
    return {
        "schema_version": 1, "scope": "DeepSeek P4 native/mixed real image-only OpenAI HTTP",
        "status": status, "build": build_evidence, "direct_permuted_native_parity": parity_evidence,
        "runs": runs, "no_new_http_route": True, "network_download": False,
        "routes": {"native": "/v1/chat/completions", "mixed": "/v1/completions"},
        "coverage": ["xgrammar", "guidance", "plain", "stream", "original token IDs/text", "processor", "ViT", "Aligner/projector", "repeat MM cache hit", "bad-media 400"],
        "authoritative_native_fixture_report": {
            "path": str(v5), "sha256": sha256(v5), "status": v5_report["overall_status"],
        },
        "independent_native_review": {
            "path": str(review), "sha256": sha256(review),
            "status": review_report["overall_status"],
        },
        "evidence_exclusion_register": {
            "path": str(exclusions), "sha256": sha256(exclusions),
            "deepseek_exclusion_id": "DS-INTERRUPTED-V4",
            "interrupted_unbound_not_accepted": True,
        },
        "accepted_attempt": attempt,
        "all_attempts_before_accepted_attempt_are_diagnostic_not_final_acceptance": True,
        "http_harness_sources_sha256": source_hashes,
        "source_freeze": {
            "path": str(freeze_path), "sha256": sha256(freeze_path),
            "all_current_hashes_match": True,
        },
        "post_integration_regressions": validation,
        "deepseek_only_server_guards": {
            "cpu_platform": {
                "predicate": "model_config is not None and hf_config.model_type == deepseek_v41",
                "effect": "select block_size=128 only for V4.1; exclude V4.1 from generic CPU MLA block_size=16 override",
                "generic_retained": "generic CPU MLA=16; DeepSeek-V4=256; other default CPU=128; explicit non-MLA user block size retained",
            },
            "attention_metadata_and_id_dtype": {
                "predicate": "CPU and model_type=deepseek_v41 and quant_config is None and dtype=float32",
                "effects": [
                    "skip unused CUDA/Triton paged attention metadata for the contiguous functional cache path",
                    "cast scheduler input IDs/positions to new int64 tensors at the model boundary without mutating persistent scheduler buffers",
                ],
            },
            "cpu_cache_lifecycle": {
                "predicate": "CPU and model_type=deepseek_v41 and quant_config is None and dtype=float32",
                "effects": [
                    "reinitialize real contiguous functional caches after generic paged allocation",
                    "skip only the unused paged KVBlockZeroer; native reset still zeros real functional caches",
                ],
            },
        },
        "runtime_adapter_contract": {
            "numerical_mocks": False,
            "new_http_routes": False,
            "processor_and_model_hooks": "transparent wrappers record real processor/ViT/aligner/merged-image/language/logits/cache events",
            "mixed_media": "reviewed DeepSeek profile bound by MappingProxyType({image_token_id:129264}); preexisting non-DeepSeek media profiles rejected",
            "mixed_image_token_validation": "real native tokenizer validates the original image sentinel and configured ID; carrier envelope still supplies exact original IDs",
            "mixed_engram_hashing": "real native tokenizer binding used only for original-token Engram hash semantics",
        },
        "native_remaining_independent_reference_gaps": v5_report["remaining_independent_reference_gaps"],
        "limitations": [
            "Single sequence, contiguous positions, float32, max_model_len=64, max_num_seqs=1.",
            "One image per request; no generic batching, discontinuous/chunked scheduler, production performance, GPU, quantization, or model-quality claim.",
        ],
        "server_lock": "flock -x /tmp/scheme3-p4-http.lock held for the complete driver/server lifecycle",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "parity", "run", "report", "all"), nargs="?", default="all")
    parser.add_argument("--backend", choices=("all", "xgrammar", "guidance"), default="all")
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    build_evidence = None
    parity_evidence = None
    failed = False
    if args.command in ("build", "all"):
        build_evidence = build()
        RUNS.mkdir(parents=True, exist_ok=True)
        (RUNS / "build.json").write_bytes(canonical_json(build_evidence))
        print(json.dumps({"build": build_evidence["status"]}), flush=True)
    if args.command in ("parity", "all"):
        parity_evidence = parity()
        RUNS.mkdir(parents=True, exist_ok=True)
        (RUNS / "parity.json").write_bytes(canonical_json(parity_evidence))
        print(json.dumps({"parity": parity_evidence}), flush=True)
    if args.command in ("run", "all"):
        for backend in (("xgrammar", "guidance") if args.backend == "all" else (args.backend,)):
            result = run_pair(backend, args.attempt)
            failed |= result["status"] != "PASS"
            print(json.dumps({"backend": backend, "status": result["status"], "error": result.get("error")}), flush=True)
    if args.command in ("report", "all"):
        if build_evidence is None:
            build_path = RUNS / "build.json"
            build_evidence = json.loads(build_path.read_text()) if build_path.exists() else {
                "status": "REUSED", "permutation": json.loads((ARTIFACTS / "permutation.json").read_text())
            }
        if parity_evidence is None:
            parity_evidence = json.loads((RUNS / "parity.json").read_text())
        report = aggregate(build_evidence, parity_evidence, args.attempt)
        REPORT.write_bytes(canonical_json(report))
        print(json.dumps({"report": str(REPORT), "status": report["status"]}), flush=True)
        failed |= report["status"] != "PASS"
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
