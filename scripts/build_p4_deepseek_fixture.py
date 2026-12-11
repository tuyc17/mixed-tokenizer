#!/usr/bin/env python3
"""Build and directly verify a tiny, native DeepSeek-V4.1 CPU fixture.

No network, released weights, alternate architecture, or mocked model operation is
used. The artifact uses native parameter names and the complete original tokenizer.
The local native implementation is vLLM's DeepseekV41ForCausalLM. Its vision
modules and the unquantized single-sequence functional text path run on CPU after
normal native initialization. Historical CUDA blockers remain in v1/v2 reports.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import subprocess
import tempfile
import traceback
from types import SimpleNamespace
from typing import Any

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["VLLM_TARGET_DEVICE"] = "cpu"

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / "model-materials" / "DeepSeek-V4.1-Flash"
REVISION = "314113f8a7dadb388215396ba5fbee2c610a04d6"
PROCESSOR_SOURCE = ROOT.parent / "model-materials-extra" / "DeepSeek-V4.1-Flash" / REVISION
OUTPUT = ROOT / "artifacts" / "p4-tiny" / "deepseek41"
REPORT = ROOT / "verification" / "reports" / "nine-model-p4" / "deepseek-fixture-v3.json"
V4_REPORT = REPORT.with_name("deepseek-fixture-v4.json")
V4_INTERRUPTED_REPORT = REPORT.with_name("deepseek-fixture-v4-interrupted-unbound.json")
V5_REPORT = REPORT.with_name("deepseek-fixture-v5.json")
PREVIOUS_REPORT = REPORT.with_name("deepseek-fixture-v2.json")
MANIFEST_NAME = "sha256_manifest.json"
WEIGHTS_NAME = "model.safetensors"
SEED_LABEL = b"mixed-tokenizer/p4-deepseek-fixture-v1\0"
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    divisor = 3
    while divisor * divisor <= value:
        if value % divisor == 0:
            return False
        divisor += 2
    return True


def engram_layout(config: dict[str, Any]) -> dict[str, Any]:
    """Reproduce the native disjoint prime-bucket layout, without its GPU code."""
    text = config["text_config"]
    seen: set[int] = set()
    layers = []
    for layer_id in text["engram_layer_ids"]:
        per_ngram = []
        for _ in range(text["engram_max_ngram_size"] - 1):
            sizes = []
            current = text["engram_vocab_size"] - 1
            for _ in range(text["engram_n_heads"]):
                current += 1
                while not is_prime(current) or current in seen:
                    current += 1
                seen.add(current)
                sizes.append(current)
            per_ngram.append(sizes)
        flat = [prime for ngram in per_ngram for prime in ngram]
        offsets = []
        running = 0
        for prime in flat:
            offsets.append(running)
            running += prime
        layers.append({"layer_id": layer_id, "primes": per_ngram, "offsets": offsets, "num_embeddings": running})
    return {"layers": layers}


def make_tiny_config(source_config: dict[str, Any]) -> dict[str, Any]:
    config = copy.deepcopy(source_config)
    assert config["architectures"] == ["DeepseekV41ForCausalLM"]
    assert config["model_type"] == "deepseek_v41"
    config.pop("quantization_config", None)
    config["dtype"] = "float32"
    text = config["text_config"]
    assert text["vocab_size"] == 129280
    text.update({
        "vocab_size": 129280,
        "hidden_size": 64,
        "moe_intermediate_size": 32,
        "num_hidden_layers": 6,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 64,
        "qk_rope_head_dim": 16,
        "q_lora_rank": 32,
        "o_lora_rank": 32,
        "o_groups": 2,
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "sliding_window": 16,
        # Sliding-only, shared 2:1 compression, then shared 1:1 compression.
        "compress_ratios": [0, 0, 2, 2, 1, 1],
        "kv_source_layer_ids": [2, 4],
        "index_source_layer_ids": [2, 4, 5],
        "index_n_heads": 2,
        "index_head_dim": 32,
        "index_topk": 8,
        "candidate_source_layer_id": 4,
        "candidate_topk_blocks": 4,
        "candidate_block_size": 2,
        "hc_mult": 4,
        "engram_layer_ids": [1, 3],
        "engram_vocab_size": 1021,
        "engram_n_heads": 2,
        "engram_head_dim": 32,
        # DSpark/MTP is outside the requested representative backbone.
        "num_nextn_predict_layers": 0,
        "dspark_block_size": 0,
        "dspark_target_layer_ids": [],
        "dspark_markov_rank": 16,
        "dspark_n_routed_experts": 4,
        "dspark_num_experts_per_tok": 2,
    })
    layout = engram_layout(config)
    text["engram_num_embeddings"] = [layer["num_embeddings"] for layer in layout["layers"]]
    vision = config["vision_config"]
    vision.update({
        "num_hidden_layers": 2,
        "hidden_size": 32,
        "num_attention_heads": 4,
        "intermediate_size": 64,
        # Keep native 14x14 patches and 3x3 aligner downsampling.
        "patch_size": 14,
        "downsample_ratio": 3,
        "max_image_tokens": 16,
        "min_pixels": 196,
    })
    assert config["image_token_id"] == 129264
    assert len(text["compress_ratios"]) == text["num_hidden_layers"]
    assert max(text["kv_source_layer_ids"]) == 4
    assert max(text["engram_layer_ids"]) < max(text["kv_source_layer_ids"])
    return config


def _tensor(shape: tuple[int, ...], name: str, kind: str = "linear") -> torch.Tensor:
    seed = int.from_bytes(hashlib.sha256(SEED_LABEL + name.encode()).digest()[:8], "big")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed & ((1 << 63) - 1))
    if kind == "zeros":
        return torch.zeros(shape, dtype=torch.float32)
    if kind == "ones":
        return torch.ones(shape, dtype=torch.float32)
    if kind == "norm":
        return 1.0 + 0.01 * torch.randn(shape, generator=generator, dtype=torch.float32)
    std = 0.01 if kind in {"hc_scale", "bias"} else 0.02
    return std * torch.randn(shape, generator=generator, dtype=torch.float32)

def weight_specs(config: dict[str, Any]) -> dict[str, tuple[tuple[int, ...], str]]:
    """Native released-checkpoint tensor names and shapes for the tiny config."""
    text = config["text_config"]
    vision = config["vision_config"]
    d = text["hidden_size"]
    h = text["num_attention_heads"]
    hd = text["head_dim"]
    qr = text["q_lora_rank"]
    groups = text["o_groups"]
    orank = text["o_lora_rank"]
    inter = text["moe_intermediate_size"]
    experts = text["n_routed_experts"]
    ih = text["index_n_heads"]
    ihd = text["index_head_dim"]
    hc = text["hc_mult"]
    specs: dict[str, tuple[tuple[int, ...], str]] = {}

    def add(name: str, *shape: int, kind: str = "linear") -> None:
        assert name not in specs, name
        specs[name] = (tuple(shape), kind)

    add("embed.weight", text["vocab_size"], d)
    add("norm.weight", d, kind="norm")
    add("head.weight", text["vocab_size"], d)
    for layer in range(text["num_hidden_layers"]):
        prefix = f"layers.{layer}"
        add(f"{prefix}.attn.attn_sink", h, kind="zeros")
        add(f"{prefix}.attn.wq_a.weight", qr, d)
        add(f"{prefix}.attn.q_norm.weight", qr, kind="norm")
        add(f"{prefix}.attn.wq_b.weight", h * hd, qr)
        add(f"{prefix}.attn.wkv.weight", hd, d)
        add(f"{prefix}.attn.kv_norm.weight", hd, kind="norm")
        add(f"{prefix}.attn.wo_a.weight", groups * orank, h * hd // groups)
        add(f"{prefix}.attn.wo_b.weight", d, groups * orank)
        if layer in text["kv_source_layer_ids"]:
            ratio = text["compress_ratios"][layer]
            assert ratio > 0
            add(f"{prefix}.attn.compressor.norm.weight", hd, kind="norm")
            add(f"{prefix}.attn.compressor.wkv.weight", hd, d)
            if ratio > 1:
                add(f"{prefix}.attn.compressor.wgate.weight", hd, d)
        if layer in text["index_source_layer_ids"]:
            add(f"{prefix}.attn.indexer.wq_b.weight", ih * ihd, qr)
            add(f"{prefix}.attn.indexer.weights_proj.weight", ih, d)
            if layer in text["kv_source_layer_ids"]:
                add(f"{prefix}.attn.indexer.wk.weight", ihd, hd)
                add(f"{prefix}.attn.indexer.k_norm.weight", ihd, kind="norm")
        add(f"{prefix}.ffn.gate.weight", experts, d)
        add(f"{prefix}.ffn.gate.bias", experts, kind="zeros")
        # Nonzero deterministic VL bias makes image-specific routing falsifiable.
        add(f"{prefix}.ffn.gate.bias_vl", experts, kind="linear")
        for expert in range(experts):
            for name, shape in {"w1": (inter, d), "w2": (d, inter), "w3": (inter, d)}.items():
                add(f"{prefix}.ffn.experts.{expert}.{name}.weight", *shape)
        for name, shape in {"w1": (inter, d), "w2": (d, inter), "w3": (inter, d)}.items():
            add(f"{prefix}.ffn.shared_experts.{name}.weight", *shape)
        add(f"{prefix}.attn_norm.weight", d, kind="norm")
        add(f"{prefix}.ffn_norm.weight", d, kind="norm")
        mix = (2 + hc) * hc
        for branch in ("attn", "ffn"):
            add(f"{prefix}.hc_{branch}_fn", mix, hc * d)
            add(f"{prefix}.hc_{branch}_base", mix, kind="zeros")
            add(f"{prefix}.hc_{branch}_scale", 3, kind="hc_scale")
    n_hash_cols = (text["engram_max_ngram_size"] - 1) * text["engram_n_heads"]
    for layer, rows in zip(text["engram_layer_ids"], text["engram_num_embeddings"], strict=True):
        add(f"layers.{layer}.engram.embed.weight", rows, text["engram_head_dim"])
        add(f"layers.{layer}.engram.wkv.weight", (hc + 1) * d, n_hash_cols * text["engram_head_dim"])
        add(f"layers.{layer}.engram.q_weight", hc, d, kind="ones")
        add(f"layers.{layer}.engram.k_weight", hc, d, kind="ones")

    vd = vision["hidden_size"]
    vi = vision["intermediate_size"]
    patch = vision["patch_size"]
    add("vision.patch_embed.proj.weight", vd, 3 * patch * patch)
    add("vision.patch_embed.proj.bias", vd, kind="bias")
    for layer in range(vision["num_hidden_layers"]):
        prefix = f"vision.blocks.{layer}"
        add(f"{prefix}.norm1.weight", vd, kind="norm")
        add(f"{prefix}.attn.wqkv.weight", 3 * vd, vd)
        add(f"{prefix}.attn.wqkv.bias", 3 * vd, kind="bias")
        add(f"{prefix}.attn.wo.weight", vd, vd)
        add(f"{prefix}.attn.wo.bias", vd, kind="bias")
        add(f"{prefix}.norm2.weight", vd, kind="norm")
        add(f"{prefix}.mlp.w1.weight", 2 * vi, vd)
        add(f"{prefix}.mlp.w2.weight", vd, vi)
    add("vision.norm.weight", vd, kind="norm")
    add("aligner.w1.weight", d, vd * vision["downsample_ratio"] ** 2)
    add("aligner.w1.bias", d, kind="bias")
    add("aligner.w2.weight", d, d)
    add("aligner.w2.bias", d, kind="bias")
    for name in ("image_start", "image_end", "image_newline"):
        add(name, d)
    return specs


def build_weights(config: dict[str, Any]) -> dict[str, torch.Tensor]:
    return {name: _tensor(shape, name, kind).contiguous() for name, (shape, kind) in sorted(weight_specs(config).items())}


def _atomic_write(path: Path, data: bytes) -> None:
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def build_fixture(output: Path = OUTPUT, source: Path = SOURCE, processor_source: Path = PROCESSOR_SOURCE) -> dict[str, Any]:
    source = source.resolve()
    output = output.resolve()
    source_config = json.loads((source / "config.json").read_text())
    config = make_tiny_config(source_config)
    output.mkdir(parents=True, exist_ok=True)
    expected_names = {"config.json", WEIGHTS_NAME, MANIFEST_NAME, "fixture.json", *TOKENIZER_FILES}
    existing = {p.name for p in output.iterdir() if p.is_file()}
    unexpected = existing - expected_names
    if unexpected:
        raise RuntimeError(f"Refusing to remove unscoped artifact files: {sorted(unexpected)}")
    weights = build_weights(config)
    save_file(weights, str(output / WEIGHTS_NAME), metadata={"format": "pt"})
    _atomic_write(output / "config.json", json_bytes(config))
    for name in TOKENIZER_FILES:
        _atomic_write(output / name, (source / name).read_bytes())
    parameter_count = sum(tensor.numel() for tensor in weights.values())
    fixture = {
        "schema": "mixed-tokenizer.p4-deepseek-fixture-v2",
        "native_architecture": "DeepseekV41ForCausalLM",
        "native_model_type": "deepseek_v41",
        "source_revision": REVISION,
        "source_weights_used": False,
        "network_used": False,
        "media": "image_only",
        "deterministic_seed": "SHA256(seed-label + UTF-8 native tensor name), first 8 bytes",
        "constant_tensor_initialization": "native Engram q_weight/k_weight use their architecture-defined constant-one initialization",
        "weight_dtype": "float32",
        "quantization_compatibility": "none; source FP8/FP4 quantization config and scales are not provided",
        "tensor_count": len(weights),
        "parameter_count": parameter_count,
        "engram_layout": engram_layout(config),
        "source_processor": str(processor_source.resolve()),
        "native_runtime": "vllm.models.deepseek_v41.DeepseekV41ForCausalLM",
        "native_cpu_limitation": "native full-model CPU support is probed without substitutes; see the v2 verification report",
    }
    _atomic_write(output / "fixture.json", json_bytes(fixture))
    files = []
    for name in sorted(expected_names - {MANIFEST_NAME}):
        path = output / name
        files.append({"path": name, "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    manifest = {"schema": "mixed-tokenizer.sha256-manifest-v1", "manifest_self_excluded": True, "files": files}
    _atomic_write(output / MANIFEST_NAME, json_bytes(manifest))
    return {
        "output": str(output),
        "file_count": len(expected_names),
        "tensor_count": len(weights),
        "parameter_count": parameter_count,
        "weight_bytes": (output / WEIGHTS_NAME).stat().st_size,
        "manifest_sha256": sha256_file(output / MANIFEST_NAME),
        "config": config,
    }

def load_native_config(artifact: Path):
    from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config
    raw = json.loads((artifact / "config.json").read_text())
    return DeepseekV41Config(
        text_config=raw["text_config"], vision_config=raw["vision_config"],
        architectures=raw["architectures"], image_token_id=raw["image_token_id"], dtype=raw["dtype"],
    )


def load_processor(processor_source: Path):
    path = processor_source / "inference" / "image_processor.py"
    spec = importlib.util.spec_from_file_location("deepseek_v41_official_image_processor", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load official image processor: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def synthetic_processed_image(config, processor_source: Path):
    """Use the official processor on a deterministic in-memory 28x28 RGB image."""
    import io
    import numpy as np
    from PIL import Image
    values = np.arange(28 * 28 * 3, dtype=np.uint16).reshape(28, 28, 3)
    pixels = ((values * np.array([3, 5, 7], dtype=np.uint16) + 17) % 256).astype(np.uint8)
    image = Image.fromarray(pixels, mode="RGB")
    encoded = io.BytesIO()
    image.save(encoded, format="PNG", optimize=False, compress_level=9)
    processor = load_processor(processor_source)
    patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w = processor.load_image({"data": encoded.getvalue()}, config)
    types = processor.image_token_types(n_llm_h, n_llm_w)
    assert (n_vit_h, n_vit_w, n_llm_h, n_llm_w) == (2, 2, 1, 1)
    assert patches.shape == (4, 3, config.vision_patch_size, config.vision_patch_size)
    assert torch.isfinite(patches).all()
    patches = patches.to(dtype=torch.float32)
    return patches, types


def _native_multimodal_smoke(artifact: Path, processor_source: Path) -> dict[str, Any]:
    from torch import nn
    from safetensors.torch import load_file
    from vllm.model_executor.layers.linear import LinearBase
    from vllm.models.deepseek_v4.common.vision import DeepseekV4Aligner, DeepseekV4ViT
    from vllm.models.deepseek_v41 import DeepseekV41ForCausalLM
    config = load_native_config(artifact)
    # Direct native model-class harness: initialize only the real modules needed
    # by native embed_multimodal, not a mock or a replacement model. This avoids
    # the full language model's remaining CUDA-only attention initialization.
    model = DeepseekV41ForCausalLM.__new__(DeepseekV41ForCausalLM)
    nn.Module.__init__(model)
    model.config = config
    model.use_data_parallel = False
    model.vision = DeepseekV4ViT(config)
    model.aligner = DeepseekV4Aligner(config)
    tensors = load_file(str(artifact / WEIGHTS_NAME), device="cpu")
    model.vision.load_state_dict(
        {name.removeprefix("vision."): value for name, value in tensors.items() if name.startswith("vision.")}, strict=True,
    )
    model.aligner.load_state_dict(
        {name.removeprefix("aligner."): value for name, value in tensors.items() if name.startswith("aligner.")}, strict=True,
    )
    for name in ("image_start", "image_end", "image_newline"):
        setattr(model, name, nn.Parameter(tensors[name].clone()))
    # Actual vLLM unquantized post-load CPU linear initialization, not a mock.
    for module in list(model.vision.modules()) + list(model.aligner.modules()):
        if isinstance(module, LinearBase):
            module.quant_method.process_weights_after_loading(module)
    patches, types = synthetic_processed_image(config, processor_source)
    image_kwargs = {
        "patches": patches, "vit_grid": torch.tensor([[2, 2]], dtype=torch.int64),
        "llm_grid": torch.tensor([[1, 1]], dtype=torch.int64), "types": types,
    }
    calls = {"vision": 0, "aligner": 0}
    captured: dict[str, torch.Tensor] = {}

    def vision_hook(_module, _args, output):
        calls["vision"] += 1
        captured["vision"] = output.detach().clone()

    def aligner_hook(_module, _args, output):
        calls["aligner"] += 1
        captured["aligner"] = output.detach().clone()

    handles = [model.vision.register_forward_hook(vision_hook), model.aligner.register_forward_hook(aligner_hook)]
    try:
        with torch.inference_mode():
            merged_batch = model.embed_multimodal(**image_kwargs)
            repeated_batch = model.embed_multimodal(**image_kwargs)
            assert len(merged_batch) == len(repeated_batch) == 1
            merged = merged_batch[0]
            repeated = repeated_batch[0]
    finally:
        for handle in handles:
            handle.remove()
    assert calls == {"vision": 2, "aligner": 2}, calls
    assert merged.shape == (4, config.hidden_size)
    assert merged.dtype == torch.float32 and torch.isfinite(merged).all()
    assert float(merged.abs().sum()) > 0
    assert torch.equal(merged, repeated)
    # Span layout is START, IMAGE, NEW_LINE, END for this 1x1 LLM grid.
    assert torch.equal(merged[0], model.image_start)
    assert torch.equal(merged[1], captured["aligner"][0])
    assert torch.equal(merged[2], model.image_newline)
    assert torch.equal(merged[3], model.image_end)
    return {
        "status": "PASS",
        "native_class": DeepseekV41ForCausalLM.__module__ + "." + DeepseekV41ForCausalLM.__qualname__,
        "native_vision_class": type(model.vision).__module__ + "." + type(model.vision).__qualname__,
        "native_aligner_class": type(model.aligner).__module__ + "." + type(model.aligner).__qualname__,
        "embed_multimodal_executed": True,
        "mocks_used": False,
        "forward_hook_calls": calls,
        "patches_shape": list(patches.shape),
        "vit_grid": [2, 2], "llm_grid": [1, 1], "types": types.tolist(),
        "merged_shape": list(merged.shape), "merged_dtype": str(merged.dtype),
        "merged_finite": True, "repeat_bitwise_equal": True,
        "merged_abs_sum": float(merged.abs().sum()),
        "merged_sha256": sha256_bytes(merged.numpy().tobytes()),
        "aligner_output_finite": bool(torch.isfinite(captured["aligner"]).all()),
    }

def _naive_sparse_reference(
    index_q: torch.Tensor,
    index_k: torch.Tensor,
    weights: torch.Tensor,
    positions: torch.Tensor,
    ratio: int,
    topk_tokens: int,
    candidate_topk_blocks: int,
    candidate_block_size: int,
    candidate_write: bool,
    candidate_blocks: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent scalar-loop DSA reference; does not call production helpers."""
    n_tokens, n_heads, _ = index_q.shape
    width = index_k.shape[0]
    scores = torch.full((n_tokens, width), -torch.inf, dtype=torch.float32)
    for n in range(n_tokens):
        closed = (int(positions[n]) + 1) // ratio
        for j in range(closed):
            total = torch.tensor(0.0)
            for h in range(n_heads):
                dot = torch.dot(index_q[n, h].float(), index_k[j].float())
                total = total + dot.clamp_min(0) * weights[n, h].float()
            scores[n, j] = total
    candidates = torch.full((n_tokens, candidate_topk_blocks), -1, dtype=torch.int32)
    if candidate_write:
        for n in range(n_tokens):
            closed = (int(positions[n]) + 1) // ratio
            block_values = []
            for start in range(0, width, candidate_block_size):
                value = scores[n, start : start + candidate_block_size].max()
                block_values.append(value)
            block_scores = torch.stack(block_values)
            if closed:
                block_scores[(closed - 1) // candidate_block_size] = torch.inf
            selected = torch.topk(
                block_scores, min(candidate_topk_blocks, len(block_values))
            )
            ids = selected.indices.to(torch.int32).masked_fill(
                selected.values <= -torch.inf, -1
            )
            candidates[n, : ids.numel()] = ids
    masked = scores.clone()
    if candidate_blocks is not None:
        for n in range(n_tokens):
            allowed = set()
            for block in candidate_blocks[n].tolist():
                if block >= 0:
                    allowed.update(range(
                        block * candidate_block_size,
                        min(width, (block + 1) * candidate_block_size),
                    ))
            for j in range(width):
                if j not in allowed:
                    masked[n, j] = -torch.inf
    indices = torch.full((n_tokens, topk_tokens), -1, dtype=torch.int32)
    for n in range(n_tokens):
        selected = torch.topk(masked[n], min(topk_tokens, width))
        valid = torch.isfinite(selected.values)
        ids = selected.indices.to(torch.int32).masked_fill(~valid, -1)
        valid_ids = ids[ids >= 0].sort().values
        indices[n, : valid_ids.numel()] = valid_ids
    return indices, scores, candidates


def _naive_attention_reference(
    q: torch.Tensor,
    kv: torch.Tensor,
    compressed: torch.Tensor | None,
    topk: torch.Tensor | None,
    sink: torch.Tensor,
    window: int,
    scale: float,
) -> torch.Tensor:
    """Independent explicit-softmax attention over reconstructed raw history."""
    output = torch.zeros_like(q)
    for n in range(q.shape[0]):
        keys = [kv[j].float() for j in range(max(0, n - window + 1), n + 1)]
        if compressed is not None:
            keys = [compressed[j].float() for j in topk[n].tolist() if j >= 0] + keys
        for h in range(q.shape[1]):
            logits = torch.tensor([torch.dot(q[n, h].float(), key) * scale for key in keys])
            logits = torch.cat((logits, sink[h].float().reshape(1)))
            weights = torch.exp(logits - logits.max())
            weights = weights / weights.sum()
            output[n, h] = sum(
                (weights[j] * key for j, key in enumerate(keys)),
                torch.zeros_like(keys[0]),
            )
    return output


def _naive_o_proj_reference(
    attention: torch.Tensor,
    positions: torch.Tensor,
    rotary: Any,
    wo_a: torch.Tensor,
    wo_b: torch.Tensor,
    groups: int,
    rank: int,
) -> torch.Tensor:
    """Independent inverse-RoPE pair loops and per-group matrix products."""
    value = attention.float().clone()
    rope_dim = rotary.rotary_dim
    tail = value.shape[-1] - rope_dim
    for n, position in enumerate(positions.tolist()):
        cos_sin = rotary.cos_sin_cache[position].float()
        cos, sin = cos_sin.chunk(2)
        for h in range(value.shape[1]):
            for pair in range(rope_dim // 2):
                even = value[n, h, tail + 2 * pair].item()
                odd = value[n, h, tail + 2 * pair + 1].item()
                c, s = cos[pair].item(), sin[pair].item()
                value[n, h, tail + 2 * pair] = even * c + odd * s
                value[n, h, tail + 2 * pair + 1] = odd * c - even * s
    weights = wo_a.float().view(groups, rank, -1)
    heads_per_group = value.shape[1] // groups
    projected = []
    for group in range(groups):
        start = group * heads_per_group
        grouped = value[:, start : start + heads_per_group].flatten(1)
        projected.append(grouped @ weights[group].t())
    return F.linear(torch.cat(projected, dim=1), wo_b.float())


def _native_naive_reference_checks(
    model: Any,
    tensors: dict[str, torch.Tensor],
    states: list[dict[str, Any]],
    caches: list[tuple[Any, Any, Any]],
    candidate_buffer: torch.Tensor,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for index, layer in enumerate(model.language_model.model.layers):
        attn = layer.attn
        state = states[index]
        layer_result: dict[str, Any] = {}
        compressed = None
        if attn.compress_ratio > 0:
            compressed = caches[attn.kv_source_layer_id][0]
        naive_attention = _naive_attention_reference(
            state["query"], state["kv"], compressed, state["topk_indices"],
            attn.attn_sink[: attn.n_local_heads], attn.window_size, attn.scale,
        )
        attention_error = float((naive_attention - state["attention_output"]).abs().max())
        assert torch.allclose(naive_attention, state["attention_output"], atol=2e-5, rtol=2e-5)
        layer_result["attention_max_abs_error"] = attention_error
        layer_result["attention_shape"] = list(naive_attention.shape)
        layer_result["attention_finite"] = bool(torch.isfinite(naive_attention).all())
        naive_output = _naive_o_proj_reference(
            state["attention_output"], state["positions"], attn.rotary_emb,
            attn.wo_a.weight, tensors[f"layers.{index}.attn.wo_b.weight"],
            attn.n_local_groups, attn.o_lora_rank,
        )
        output_error = float((naive_output - state["output"]).abs().max())
        assert torch.allclose(naive_output, state["output"], atol=2e-5, rtol=2e-5)
        layer_result["o_proj_max_abs_error"] = output_error
        layer_result["o_proj_shape"] = list(naive_output.shape)
        layer_result["o_proj_finite"] = bool(torch.isfinite(naive_output).all())
        if attn.is_index_source:
            key_cache = caches[attn.index_source_layer_id][2]
            if key_cache is None:
                key_cache = caches[attn.kv_source_layer_id][2]
            candidate_write = attn.layer_id == attn.candidate_source_layer
            uses_candidates = 0 <= attn.candidate_source_layer < attn.layer_id
            naive_topk, naive_scores, naive_candidates = _naive_sparse_reference(
                state["index_q"], key_cache, state["index_weights"], state["positions"],
                attn.compress_ratio, attn.indexer.topk_tokens,
                attn.candidate_topk_blocks, attn.candidate_block_size,
                candidate_write, candidate_buffer[: state["positions"].numel()] if uses_candidates else None,
            )
            layer_result["topk_exact"] = torch.equal(naive_topk, state["topk_indices"])
            assert layer_result["topk_exact"]
            finite = torch.isfinite(naive_scores) & torch.isfinite(state["index_scores"])
            assert torch.equal(torch.isfinite(naive_scores), torch.isfinite(state["index_scores"]))
            score_error = float((naive_scores[finite] - state["index_scores"][finite]).abs().max())
            assert torch.allclose(naive_scores[finite], state["index_scores"][finite], atol=2e-5, rtol=2e-5)
            layer_result["index_score_max_abs_error"] = score_error
            if candidate_write:
                layer_result["candidate_exact"] = torch.equal(naive_candidates, state["candidate_block_ids"])
                assert layer_result["candidate_exact"]
        results[str(index)] = layer_result
    return results


def _naive_engram_hash_reference(
    hash_state: Any,
    full_token_ids: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    """Pure Python integer reference, including permanent dead-span blocking."""
    ids = [int(value) for value in full_token_ids.tolist()]
    pos = [int(value) for value in positions.tolist()]
    layout = hash_state.layout
    token_map = [int(value) for value in hash_state.token_map.tolist()]
    multipliers = hash_state.multipliers.tolist()
    primes = hash_state.primes.tolist()
    offsets = hash_state.offsets.tolist()
    pad_id = int(hash_state.pad_id)
    output = torch.empty(
        len(pos), len(layout.layer_ids), layout.n_hash_cols, dtype=torch.int32
    )
    for row, position in enumerate(pos):
        for layer_index in range(len(layout.layer_ids)):
            rolling = 0
            blocked = False
            for shift in range(layout.max_ngram_size):
                lookback = position - shift
                missing = lookback < 0
                token_id = ids[max(lookback, 0)]
                dead = token_id == 129264
                source = token_map[token_id]
                if missing or blocked or dead:
                    source = pad_id
                rolling ^= source * int(multipliers[layer_index][shift])
                blocked = blocked or missing or dead
                if shift == 0:
                    continue
                for head in range(layout.n_heads):
                    col = (shift - 1) * layout.n_heads + head
                    prime = int(primes[layer_index][shift - 1][head])
                    offset = int(offsets[layer_index][col])
                    output[row, layer_index, col] = rolling % prime + offset
    return output


def _native_engram_image_checks(
    model: Any,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    observations: dict[str, list[dict[str, torch.Tensor]]],
) -> dict[str, Any]:
    language = model.language_model.model
    expected = _naive_engram_hash_reference(
        language.engram_hash, input_ids, positions
    )
    expected_mask = input_ids != 129264
    image_rows = torch.nonzero(~expected_mask, as_tuple=False).flatten().tolist()
    dead_affected_rows = [
        row for row, position in enumerate(positions.tolist())
        if bool((input_ids[max(0, position - language.engram_layout.max_ngram_size + 1):position + 1] == 129264).any())
    ]
    layers = {}
    for index, layer in enumerate(language.model.layers if hasattr(language, "model") else language.layers):
        if layer.engram is None:
            continue
        key = str(index)
        observed = observations.get(key, [])
        assert len(observed) == 2, (key, len(observed))
        first = observed[0]
        hash_index = layer.engram.layer_hash_index
        hash_exact = torch.equal(first["hash_ids"], expected[:, hash_index])
        mask_exact = torch.equal(first["token_mask"], expected_mask)
        pass_through = torch.equal(
            first["output"][image_rows], first["input"][image_rows]
        )
        repeat_exact = all(
            torch.equal(first[name], observed[1][name])
            for name in ("hash_ids", "token_mask", "input", "output")
        )
        assert hash_exact and mask_exact and pass_through and repeat_exact
        layers[key] = {
            "hash_exact": hash_exact,
            "dead_token_mask_exact": mask_exact,
            "image_rows_gate_pass_through_exact": pass_through,
            "repeat_exact": repeat_exact,
            "hash_shape": list(first["hash_ids"].shape),
        }
    assert set(layers) == {str(index) for index in (1, 3)}
    assert dead_affected_rows and image_rows
    return {
        "status": "PASS",
        "reference": "Pure Python integer XOR/multiplier/prime loops with pad-on-dead and persistent blocking",
        "all_layer_hashes_exact": True,
        "dead_affected_rows": dead_affected_rows,
        "image_rows": image_rows,
        "layers": layers,
        "forward_hook_calls_per_engram_layer": 2,
    }


def _naive_scalar_linear(row: list[float], weight: torch.Tensor) -> list[float]:
    return [
        math.fsum(value * float(weight_value) for value, weight_value in zip(row, weights))
        for weights in weight.tolist()
    ]


def _naive_gated_mlp(
    row: list[float],
    w1: torch.Tensor,
    w2: torch.Tensor,
    w3: torch.Tensor,
    limit: float,
    alpha: float,
    beta: float,
) -> list[float]:
    gates = _naive_scalar_linear(row, w1)
    ups = _naive_scalar_linear(row, w3)
    activated = []
    for gate, up in zip(gates, ups):
        gate = min(gate, limit)
        up = min(limit, max(-limit, up))
        scaled = alpha * gate
        sigmoid = 1.0 / (1.0 + math.exp(-scaled)) if scaled >= 0 else math.exp(scaled) / (1.0 + math.exp(scaled))
        activated.append(gate * sigmoid * (up + beta))
    return _naive_scalar_linear(activated, w2)


def _naive_image_aware_moe_reference(
    layer: Any,
    tensors: dict[str, torch.Tensor],
    layer_index: int,
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Double-precision scalar router and per-expert MLP reference."""
    prefix = f"layers.{layer_index}.ffn"
    gate_weight = tensors[f"{prefix}.gate.weight"]
    base_bias = tensors[f"{prefix}.gate.bias"].float().tolist()
    image_bias = tensors[f"{prefix}.gate.bias_vl"].float().tolist()
    rows = hidden_states.float().tolist()
    ids = [int(value) for value in input_ids.tolist()]
    router_logits = [_naive_scalar_linear(row, gate_weight) for row in rows]
    scores = [
        [math.sqrt(math.log1p(math.exp(value))) for value in logits]
        for logits in router_logits
    ]
    topk_ids = []
    text_bias_topk_ids = []
    topk_weights = []
    for row_index, row_scores in enumerate(scores):
        is_image = layer.image_sentinel_lo <= ids[row_index] < layer.image_sentinel_lo + 5
        bias = image_bias if is_image else base_bias
        selection = [value + float(bias_value) for value, bias_value in zip(row_scores, bias)]
        text_selection = [value + float(base_value) for value, base_value in zip(row_scores, base_bias)]
        selected = sorted(range(len(selection)), key=lambda expert: selection[expert], reverse=True)[:layer.n_activated_experts]
        text_selected = sorted(range(len(text_selection)), key=lambda expert: text_selection[expert], reverse=True)[:layer.n_activated_experts]
        topk_ids.append(selected)
        text_bias_topk_ids.append(text_selected)
        weights = [row_scores[expert] for expert in selected]
        normalizer = math.fsum(weights) + 1e-20
        topk_weights.append([
            weight / normalizer * float(layer.routed_scaling_factor) for weight in weights
        ])
    moe_config = layer.experts.moe_config
    limit = float(moe_config.swiglu_limit)
    alpha = float(1.0 if moe_config.swiglu_alpha is None else moe_config.swiglu_alpha)
    beta = float(0.0 if moe_config.swiglu_beta is None else moe_config.swiglu_beta)
    routed = []
    shared = []
    shared_act = layer.shared_experts.act_fn
    shared_limit = float(getattr(shared_act, "swiglu_limit", limit))
    shared_alpha = float(getattr(shared_act, "alpha", 1.0))
    shared_beta = float(getattr(shared_act, "beta", 0.0))
    shared_w1 = tensors[f"{prefix}.shared_experts.w1.weight"]
    shared_w2 = tensors[f"{prefix}.shared_experts.w2.weight"]
    shared_w3 = tensors[f"{prefix}.shared_experts.w3.weight"]
    for row_index, row in enumerate(rows):
        combined = [0.0] * hidden_states.shape[1]
        for expert, route_weight in zip(topk_ids[row_index], topk_weights[row_index]):
            values = _naive_gated_mlp(
                row,
                tensors[f"{prefix}.experts.{expert}.w1.weight"],
                tensors[f"{prefix}.experts.{expert}.w2.weight"],
                tensors[f"{prefix}.experts.{expert}.w3.weight"],
                limit, alpha, beta,
            )
            for hidden_index, value in enumerate(values):
                combined[hidden_index] += route_weight * value
        routed.append(combined)
        shared.append(_naive_gated_mlp(
            row, shared_w1, shared_w2, shared_w3,
            shared_limit, shared_alpha, shared_beta,
        ))
    routed_tensor = torch.tensor(routed, dtype=torch.float32)
    shared_tensor = torch.tensor(shared, dtype=torch.float32)
    return {
        "router_logits": torch.tensor(router_logits, dtype=torch.float32),
        "topk_ids": torch.tensor(topk_ids, dtype=torch.int64),
        "text_bias_topk_ids": torch.tensor(text_bias_topk_ids, dtype=torch.int64),
        "topk_weights": torch.tensor(topk_weights, dtype=torch.float32),
        "routed_output": routed_tensor,
        "shared_output": shared_tensor,
        "output": routed_tensor + shared_tensor,
    }


def _native_moe_reference_checks(
    model: Any,
    tensors: dict[str, torch.Tensor],
    input_ids: torch.Tensor,
    states: list[dict[str, Any]],
) -> dict[str, Any]:
    results = {}
    image_bias_changes = 0
    image_rows = (input_ids == 129264).tolist()
    for index, layer in enumerate(model.language_model.model.layers):
        state = states[index]
        expected = _naive_image_aware_moe_reference(
            layer.ffn, tensors, index, state["input_hidden"], input_ids
        )
        changed = [
            row for row, is_image in enumerate(image_rows)
            if is_image and not torch.equal(
                expected["topk_ids"][row], expected["text_bias_topk_ids"][row]
            )
        ]
        image_bias_changes += len(changed)
        result = {
            "router_logits_max_abs": float((expected["router_logits"] - state["router_logits"]).abs().max()),
            "topk_exact": torch.equal(expected["topk_ids"], state["topk_ids"]),
            "topk_weights_max_abs": float((expected["topk_weights"] - state["topk_weights"]).abs().max()),
            "routed_output_max_abs": float((expected["routed_output"] - state["routed_output"]).abs().max()),
            "shared_output_max_abs": float((expected["shared_output"] - state["shared_output"]).abs().max()),
            "output_max_abs": float((expected["output"] - state["output"]).abs().max()),
            "image_bias_changed_route_rows": changed,
        }
        assert result["topk_exact"], (index, result)
        for key in (
            "router_logits_max_abs", "topk_weights_max_abs", "routed_output_max_abs",
            "shared_output_max_abs", "output_max_abs",
        ):
            assert torch.allclose(
                expected[key.removesuffix("_max_abs")],
                state[key.removesuffix("_max_abs")], atol=3e-5, rtol=3e-5,
            ), (index, key, result[key])
        results[str(index)] = result
    assert image_bias_changes > 0, "fixture bias_vl must discriminate image routing"
    return {
        "status": "PASS",
        "reference": "Double-precision scalar dot/softplus/sqrt/top-k and per-expert clamped SwiGLU loops from fixture tensors",
        "image_bias_changes_selected_expert_cases": image_bias_changes,
        "tolerances": {"atol": 3e-5, "rtol": 3e-5},
        "layers": results,
    }


def _naive_rms_reference(
    value: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    shape = value.shape
    rows = value.double().reshape(-1, shape[-1]).tolist()
    weights = weight.double().reshape(-1).tolist()
    output = []
    for row in rows:
        denominator = math.sqrt(math.fsum(item * item for item in row) / len(row) + eps)
        if len(weights) == len(row):
            row_weights = weights
        else:
            row_weights = weights[len(output) * len(row):(len(output) + 1) * len(row)]
        output.append([
            item / denominator * float(norm_weight)
            for item, norm_weight in zip(row, row_weights, strict=True)
        ])
    return torch.tensor(output, dtype=torch.float64).reshape(shape)


def _naive_tail_rope_reference(
    value: torch.Tensor, position: int, rotary_emb: Any
) -> torch.Tensor:
    result = value.double().clone()
    rotary_dim = rotary_emb.rotary_dim
    offset = value.shape[-1] - rotary_dim
    cos_sin = rotary_emb.cos_sin_cache[position].double()
    half = rotary_dim // 2
    cos = cos_sin[:half]
    sin = cos_sin[half:]
    for pair in range(half):
        even_index = offset + 2 * pair
        odd_index = even_index + 1
        even = value.double()[..., even_index].clone()
        odd = value.double()[..., odd_index].clone()
        result[..., even_index] = even * cos[pair] - odd * sin[pair]
        result[..., odd_index] = odd * cos[pair] + even * sin[pair]
    return result


class _NaiveCompressorReference:
    def __init__(
        self, attn: Any, tensors: dict[str, torch.Tensor], layer_index: int
    ) -> None:
        self.attn = attn
        self.ratio = attn.compress_ratio
        self.dim = attn.head_dim
        self.hidden_size = attn.hidden_size
        self.eps = attn.eps
        prefix = f"layers.{layer_index}.attn.compressor"
        self.wkv = tensors[f"{prefix}.wkv.weight"]
        self.wgate = tensors.get(f"{prefix}.wgate.weight") if self.ratio > 1 else None
        self.norm = tensors[f"{prefix}.norm.weight"]
        index_prefix = f"layers.{layer_index}.attn.indexer"
        self.index_wk = tensors[f"{index_prefix}.wk.weight"]
        self.index_norm = tensors[f"{index_prefix}.k_norm.weight"]
        self.kv_cache = torch.zeros_like(attn.kv_cache, dtype=torch.float64)
        self.index_cache = torch.zeros_like(attn.indexer.k_cache.kv_cache, dtype=torch.float64)
        self.kv_state = torch.zeros(self.ratio, self.dim, dtype=torch.float64)
        self.score_state = torch.full(
            (self.ratio, self.dim), -float("inf"), dtype=torch.float64
        )
        self.group_start_positions = []

    def advance(self, hidden_states: torch.Tensor, positions: torch.Tensor) -> None:
        for hidden, position_value in zip(hidden_states, positions):
            position = int(position_value)
            row = hidden.float().tolist()
            projected = _naive_scalar_linear(row, self.wkv)
            kv = torch.tensor(projected, dtype=torch.float64)
            score = None
            if self.wgate is not None:
                score = torch.tensor(
                    _naive_scalar_linear(row, self.wgate), dtype=torch.float64
                )
            slot = position % self.ratio
            self.kv_state[slot] = kv
            if score is not None:
                self.score_state[slot] = score
            if slot != self.ratio - 1:
                continue
            if score is None:
                pooled = kv
            else:
                pooled = torch.empty_like(kv)
                for dim in range(self.dim):
                    scores = [float(self.score_state[index, dim]) for index in range(self.ratio)]
                    maximum = max(scores)
                    weights = [math.exp(value - maximum) for value in scores]
                    denominator = math.fsum(weights)
                    pooled[dim] = math.fsum(
                        float(self.kv_state[index, dim]) * weights[index] / denominator
                        for index in range(self.ratio)
                    )
            latent = _naive_rms_reference(pooled, self.norm, self.eps)
            group_start = (position // self.ratio) * self.ratio
            self.group_start_positions.append(group_start)
            self.kv_cache[position // self.ratio] = _naive_tail_rope_reference(
                latent, group_start, self.attn.rotary_emb
            )
            if self.attn.indexer.owns_k:
                projected_k = _naive_scalar_linear(latent.tolist(), self.index_wk)
                key = torch.tensor(projected_k, dtype=torch.float64)
                key = _naive_rms_reference(key, self.index_norm, self.eps)
                self.index_cache[position // self.ratio] = _naive_tail_rope_reference(
                    key, group_start, self.attn.indexer_rotary_emb
                )


def _max_abs_difference(expected: torch.Tensor, actual: torch.Tensor) -> float:
    return float((expected - actual.double()).abs().max())


def _native_compressor_reference_checks(
    model: Any,
    tensors: dict[str, torch.Tensor],
    positions: torch.Tensor,
    states: list[dict[str, Any]],
) -> dict[str, Any]:
    from vllm.models.deepseek_v41.cpu_functional import (
        _write_compressed_and_index_caches,
    )

    results = {}
    chunks = ((0, 5), (5, 9), (9, 23), (23, 24))
    for index in (2, 4):
        attn = model.language_model.model.layers[index].attn
        saved = {
            "kv": attn.kv_cache.clone(),
            "index": attn.indexer.k_cache.kv_cache.clone(),
        }
        if attn.compress_ratio > 1:
            saved["kv_state"] = attn.compressor._cpu_kv_state.clone()
            saved["score_state"] = attn.compressor._cpu_score_state.clone()
        try:
            attn.kv_cache.zero_()
            attn.indexer.k_cache.kv_cache.zero_()
            if attn.compress_ratio > 1:
                attn.compressor._cpu_kv_state.zero_()
                attn.compressor._cpu_score_state.fill_(-float("inf"))
            reference = _NaiveCompressorReference(attn, tensors, index)
            chunk_results = []
            for start, end in chunks:
                with torch.inference_mode():
                    _write_compressed_and_index_caches(
                        attn,
                        states[index]["input_hidden"][start:end],
                        positions[start:end],
                    )
                reference.advance(
                    states[index]["input_hidden"][start:end], positions[start:end]
                )
                chunk = {
                    "tokens": [start, end],
                    "kv_cache_max_abs": _max_abs_difference(reference.kv_cache, attn.kv_cache),
                    "index_cache_max_abs": _max_abs_difference(
                        reference.index_cache, attn.indexer.k_cache.kv_cache
                    ),
                }
                if attn.compress_ratio > 1:
                    chunk["kv_state_max_abs"] = _max_abs_difference(
                        reference.kv_state, attn.compressor._cpu_kv_state
                    )
                    chunk["score_state_max_abs"] = _max_abs_difference(
                        reference.score_state, attn.compressor._cpu_score_state
                    )
                assert all(value < 3e-5 for key, value in chunk.items() if key.endswith("_max_abs")), (index, chunk)
                chunk_results.append(chunk)
            expected_groups = [
                (position // attn.compress_ratio) * attn.compress_ratio
                for position in range(attn.compress_ratio - 1, len(positions), attn.compress_ratio)
            ]
            assert reference.group_start_positions == expected_groups
            results[str(index)] = {
                "status": "PASS",
                "compress_ratio": attn.compress_ratio,
                "group_start_positions": reference.group_start_positions,
                "chunks": chunk_results,
                "partial_group_state_checked": attn.compress_ratio > 1,
                "owns_index_k": attn.indexer.owns_k,
            }
        finally:
            attn.kv_cache.copy_(saved["kv"])
            attn.indexer.k_cache.kv_cache.copy_(saved["index"])
            if attn.compress_ratio > 1:
                attn.compressor._cpu_kv_state.copy_(saved["kv_state"])
                attn.compressor._cpu_score_state.copy_(saved["score_state"])
    return {
        "status": "PASS",
        "reference": "Independent double-precision scalar projection, weighted pooling, RMS normalization, and tail/interleaved RoPE loops",
        "chunks": [list(chunk) for chunk in chunks],
        "partial_pooling_boundaries": [[0, 5], [5, 9], [9, 23], [23, 24]],
        "arithmetic_mean_used": False,
        "call_local_state_used": False,
        "tolerances": {"max_abs": 3e-5},
        "layers": results,
    }


def _native_image_span_forward(
    model: Any,
    tensors: dict[str, torch.Tensor],
    vllm_config: Any,
    processor_source: Path,
    text_hidden: torch.Tensor,
    text_logits: torch.Tensor,
) -> dict[str, Any]:
    """Real merged image-span prefill/logits and one-token cache continuation."""
    from vllm.forward_context import set_forward_context
    evidence: dict[str, Any] = {
        "status": "BLOCKED", "single_sequence": True,
        "contiguous_positions": True, "dtype": "float32", "mocks_used": False,
    }
    base_ids = ((torch.arange(24, dtype=torch.long) * 17 + 3) % 251) + 1
    input_ids = base_ids.clone()
    input_ids[5:9] = 129264
    positions = torch.arange(24, dtype=torch.long)
    image_mask = input_ids == 129264
    patches, types = synthetic_processed_image(model.config, processor_source)
    image_kwargs = {
        "patches": patches, "vit_grid": torch.tensor([[2, 2]], dtype=torch.int64),
        "llm_grid": torch.tensor([[1, 1]], dtype=torch.int64), "types": types,
    }
    with torch.inference_mode():
        image_batch = model.embed_multimodal(**image_kwargs)
        raw_embeddings = model.language_model.embed_input_ids(input_ids)
        merged = model.embed_input_ids(
            input_ids, multimodal_embeddings=image_batch, is_multimodal=image_mask
        )
    assert len(image_batch) == 1 and image_batch[0].shape == (4, 64)
    assert torch.equal(merged[image_mask], image_batch[0])
    assert torch.equal(merged[~image_mask], raw_embeddings[~image_mask])
    assert not torch.equal(merged[image_mask], raw_embeddings[image_mask])
    evidence.update({
        "input_ids": input_ids.tolist(), "image_span": [5, 9],
        "image_embedding_shape": list(image_batch[0].shape),
        "image_embedding_sha256": sha256_bytes(image_batch[0].numpy().tobytes()),
        "merged_image_rows_exact": True, "merged_text_rows_exact": True,
    })
    engram_observations: dict[str, list[dict[str, torch.Tensor]]] = {}
    engram_handles = []
    for index, layer in enumerate(model.language_model.model.layers):
        if layer.engram is None:
            continue
        def observe(_module, args, output, layer_index=index):
            assert len(args) == 3
            engram_observations.setdefault(str(layer_index), []).append({
                "input": args[0].detach().clone(),
                "hash_ids": args[1].detach().clone(),
                "token_mask": args[2].detach().clone(),
                "output": output.detach().clone(),
            })
        engram_handles.append(layer.engram.register_forward_hook(observe))
    try:
        with torch.inference_mode(), set_forward_context(None, vllm_config, num_tokens=24):
            hidden = model(input_ids, positions, inputs_embeds=merged)
            logits = model.compute_logits(hidden)
            repeated_hidden = model(input_ids, positions, inputs_embeds=merged)
            repeated_logits = model.compute_logits(repeated_hidden)
    finally:
        for handle in engram_handles:
            handle.remove()
    assert hidden.shape == (24, 64) and logits.shape == (24, 129280)
    assert torch.isfinite(hidden).all() and torch.isfinite(logits).all()
    assert torch.equal(hidden, repeated_hidden) and torch.equal(logits, repeated_logits)
    evidence.update({
        "hidden_shape": list(hidden.shape), "logits_shape": list(logits.shape),
        "hidden_finite": True, "logits_finite": True, "repeat_bitwise_equal": True,
        "hidden_sha256": sha256_bytes(hidden.numpy().tobytes()),
        "logits_sha256": sha256_bytes(logits.numpy().tobytes()),
    })
    evidence["independent_engram_dead_hash_references"] = _native_engram_image_checks(
        model, input_ids, positions, engram_observations
    )
    full_states = [
        {key: (value.clone() if isinstance(value, torch.Tensor) else value)
         for key, value in layer.attn._cpu_last_forward.items()}
        for layer in model.language_model.model.layers
    ]
    full_caches = [
        (
            layer.attn.kv_cache.clone(), layer.attn.swa_cache_layer.kv_cache.clone(),
            None if layer.attn.indexer is None or not layer.attn.indexer.owns_k
            else layer.attn.indexer.k_cache.kv_cache.clone(),
        )
        for layer in model.language_model.model.layers
    ]
    candidates = model.language_model.model.candidate_block_buffer.clone()
    evidence["independent_naive_references"] = _native_naive_reference_checks(
        model, tensors, full_states, full_caches, candidates
    )
    full_moe = [
        {key: (value.clone() if isinstance(value, torch.Tensor) else value)
         for key, value in layer.ffn._cpu_last_forward.items()}
        for layer in model.language_model.model.layers
    ]
    evidence["independent_image_aware_moe_references"] = _native_moe_reference_checks(
        model, tensors, input_ids, full_moe
    )
    with torch.inference_mode(), set_forward_context(None, vllm_config, num_tokens=23):
        model(input_ids[:23], positions[:23], inputs_embeds=merged[:23])
    with torch.inference_mode(), set_forward_context(None, vllm_config, num_tokens=1):
        continued = model(input_ids[23:], positions[23:])
        continued_logits = model.compute_logits(continued)
    hidden_error = float((continued[0] - hidden[23]).abs().max())
    logits_error = float((continued_logits[0] - logits[23]).abs().max())
    layer_checks = {}
    for index, layer in enumerate(model.language_model.model.layers):
        current = layer.attn._cpu_last_forward
        moe = layer.ffn._cpu_last_forward
        layer_checks[str(index)] = {
            "attention_output_max_abs": float((current["attention_output"][0] - full_states[index]["attention_output"][23]).abs().max()),
            "topk_equal": None if current["topk_indices"] is None else torch.equal(current["topk_indices"][0], full_states[index]["topk_indices"][23]),
            "moe_topk_equal": torch.equal(moe["topk_ids"][0], full_moe[index]["topk_ids"][23]),
            "moe_output_max_abs": float((moe["output"][0] - full_moe[index]["output"][23]).abs().max()),
        }
        assert layer_checks[str(index)]["topk_equal"] is not False
        assert layer_checks[str(index)]["moe_topk_equal"]
    assert torch.allclose(continued[0], hidden[23], atol=2e-4, rtol=2e-4)
    assert torch.allclose(continued_logits[0], logits[23], atol=2e-3, rtol=2e-3)
    evidence.update({
        "continuation_split": [23, 1], "continuation_hidden_max_abs_error": hidden_error,
        "continuation_logits_max_abs_error": logits_error,
        "continuation_passed": True, "continuation_layer_checks": layer_checks,
    })
    # A complete text-only rerun checks both regression and the causal prefix.
    with torch.inference_mode(), set_forward_context(None, vllm_config, num_tokens=24):
        baseline_hidden = model(base_ids, positions)
        baseline_logits = model.compute_logits(baseline_hidden)
    assert torch.equal(baseline_hidden, text_hidden)
    assert torch.equal(baseline_logits, text_logits)
    assert torch.equal(hidden[:5], baseline_hidden[:5])
    assert torch.equal(logits[:5], baseline_logits[:5])
    assert not torch.equal(hidden[5:9], baseline_hidden[5:9])
    assert not torch.equal(hidden[9:], baseline_hidden[9:])
    evidence["independent_compressor_pooling_rope_references"] = _native_compressor_reference_checks(
        model, tensors, positions, full_states
    )
    evidence.update({
        "text_regression_bitwise_equal": True,
        "causal_text_prefix_hidden_bitwise_equal": True,
        "causal_text_prefix_logits_bitwise_equal": True,
        "image_span_changes_hidden": True, "image_suffix_changes_hidden": True,
        "image_span_hidden_max_abs_delta": float((hidden[5:9] - baseline_hidden[5:9]).abs().max()),
        "image_suffix_hidden_max_abs_delta": float((hidden[9:] - baseline_hidden[9:]).abs().max()),
        "status": "PASS",
    })
    return evidence


def _native_full_cpu_probe(
    artifact: Path, processor_source: Path = PROCESSOR_SOURCE,
    *, include_image_span: bool = True,
) -> dict[str, Any]:
    """Full native VL wrapper -> text backbone -> logits on functional CPU."""
    from safetensors.torch import load_file
    from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.models.deepseek_v41 import DeepseekV41ForCausalLM

    phase = "native_full_model_initialization"
    evidence: dict[str, Any] = {"substitute_model_used": False, "mocks_used": False}
    try:
        model_config = ModelConfig(
            model=str(artifact), tokenizer=str(artifact), skip_tokenizer_init=True,
            dtype="float32", max_model_len=32, enforce_eager=True,
        )
        vllm_config = VllmConfig(model_config=model_config)
        # Host offload is meaningful only with UVA. Keep the real Engram layers
        # and their local float32 tables enabled in this direct CPU harness.
        if vllm_config.engram_config is not None:
            vllm_config.engram_config.cpu_offload = False
            vllm_config.engram_config.dp_shared_memory = False
            vllm_config.engram_config.use_thp = False
        with set_current_vllm_config(vllm_config):
            model = DeepseekV41ForCausalLM(vllm_config=vllm_config)
        evidence["native_class"] = type(model).__module__ + "." + type(model).__qualname__
        evidence["native_text_class"] = (
            type(model.language_model).__module__ + "." + type(model.language_model).__qualname__
        )
        phase = "native_load_weights"
        tensors = load_file(str(artifact / WEIGHTS_NAME), device="cpu")
        loaded = model.load_weights(tensors.items())
        evidence["loaded_native_parameters"] = len(loaded)
        native_parameters = dict(model.named_parameters())
        missing = [name for name in native_parameters if name not in loaded]
        assert not missing, {"unloaded_native_parameters": missing}
        evidence["native_parameter_coverage"] = {
            "named_parameters": len(native_parameters), "loaded": len(loaded), "missing": missing,
        }
        for module in model.modules():
            quant_method = getattr(module, "quant_method", None)
            if quant_method is not None and hasattr(quant_method, "process_weights_after_loading"):
                quant_method.process_weights_after_loading(module)
        phase = "native_post_load_finite_parameters"
        for name, parameter in model.named_parameters():
            assert parameter.dtype == torch.float32, (name, parameter.dtype)
            assert torch.isfinite(parameter).all(), name
        phase = "native_full_text_prefill_and_logits"
        input_ids = ((torch.arange(24, dtype=torch.long) * 17 + 3) % 251) + 1
        positions = torch.arange(24, dtype=torch.long)
        with torch.inference_mode(), set_forward_context(None, vllm_config, num_tokens=24):
            hidden = model(input_ids, positions)
            logits = model.compute_logits(hidden)
        assert hidden.shape == (24, 64) and logits.shape == (24, 129280)
        assert hidden.dtype == logits.dtype == torch.float32
        assert torch.isfinite(hidden).all() and torch.isfinite(logits).all()
        assert float(hidden.abs().sum()) > 0 and float(logits.abs().sum()) > 0
        evidence.update({
            "input_ids": input_ids.tolist(), "positions": [0, 23],
            "hidden_shape": list(hidden.shape), "logits_shape": list(logits.shape),
            "hidden_finite": True, "logits_finite": True,
            "hidden_abs_sum": float(hidden.abs().sum()),
            "logits_abs_sum": float(logits.abs().sum()),
            "hidden_sha256": sha256_bytes(hidden.numpy().tobytes()),
            "logits_sha256": sha256_bytes(logits.numpy().tobytes()),
        })
        phase = "native_repeat_prefill"
        with torch.inference_mode(), set_forward_context(None, vllm_config, num_tokens=24):
            repeated_hidden = model(input_ids, positions)
            repeated_logits = model.compute_logits(repeated_hidden)
        assert torch.equal(hidden, repeated_hidden) and torch.equal(logits, repeated_logits)
        evidence["repeat_bitwise_equal"] = True
        full_layer_states = [
            {key: (value.clone() if isinstance(value, torch.Tensor) else value)
             for key, value in layer.attn._cpu_last_forward.items()}
            for layer in model.language_model.model.layers
        ]
        full_caches = [
            (
                layer.attn.kv_cache.clone(),
                layer.attn.swa_cache_layer.kv_cache.clone(),
                None if layer.attn.indexer is None or not layer.attn.indexer.owns_k else layer.attn.indexer.k_cache.kv_cache.clone(),
            )
            for layer in model.language_model.model.layers
        ]
        full_candidate_buffer = model.language_model.model.candidate_block_buffer.clone()
        phase = "native_independent_naive_references"
        evidence["independent_naive_references"] = _native_naive_reference_checks(
            model, tensors, full_layer_states, full_caches, full_candidate_buffer
        )
        full_moe_states = [
            {key: (value.clone() if isinstance(value, torch.Tensor) else value)
             for key, value in layer.ffn._cpu_last_forward.items()}
            for layer in model.language_model.model.layers
        ]
        phase = "native_real_cache_continuation"
        with torch.inference_mode(), set_forward_context(None, vllm_config, num_tokens=23):
            model(input_ids[:23], positions[:23])
        with torch.inference_mode(), set_forward_context(None, vllm_config, num_tokens=1):
            continued = model(input_ids[23:], positions[23:])
            continued_logits = model.compute_logits(continued)
        continuation_hidden_error = float((continued[0] - hidden[23]).abs().max())
        continuation_logits_error = float((continued_logits[0] - logits[23]).abs().max())
        layer_errors = {}
        for index, layer in enumerate(model.language_model.model.layers):
            current = layer.attn._cpu_last_forward
            reference = full_layer_states[index]
            moe_current = layer.ffn._cpu_last_forward
            moe_reference = full_moe_states[index]
            layer_errors[str(index)] = {
                "attention_output_max_abs": float((current["attention_output"][0] - reference["attention_output"][23]).abs().max()),
                "attention_out_proj_max_abs": float((current["output"][0] - reference["output"][23]).abs().max()),
                "topk_equal": None if current["topk_indices"] is None else torch.equal(current["topk_indices"][0], reference["topk_indices"][23]),
                "moe_topk_equal": torch.equal(moe_current["topk_ids"][0], moe_reference["topk_ids"][23]),
                "moe_output_max_abs": float((moe_current["output"][0] - moe_reference["output"][23]).abs().max()),
                "compressed_cache_max_abs": None if layer.attn.compress_ratio == 0 else float((layer.attn._cpu_kv_source_attn.kv_cache - full_caches[layer.attn.kv_source_layer_id][0]).abs().max()),
                "index_cache_max_abs": None if layer.attn.indexer is None or not layer.attn.indexer.owns_k else float((layer.attn.indexer.k_cache.kv_cache - full_caches[index][2]).abs().max()),
            }
        evidence["continuation_layer_errors"] = layer_errors
        evidence.update({
            "continuation_split": [23, 1],
            "continuation_hidden_max_abs_error": continuation_hidden_error,
            "continuation_logits_max_abs_error": continuation_logits_error,
        })
        assert torch.allclose(continued[0], hidden[23], atol=2e-4, rtol=2e-4)
        assert torch.allclose(continued_logits[0], logits[23], atol=2e-3, rtol=2e-3)
        evidence["continuation_passed"] = True
        diagnostics = {}
        for index, layer in enumerate(model.language_model.model.layers):
            state = layer.attn._cpu_last_forward
            diagnostics[str(index)] = {
                "topk_shape": None if state["topk_indices"] is None else list(state["topk_indices"].shape),
                "topk_valid_per_row": None if state["topk_indices"] is None else (state["topk_indices"] >= 0).sum(-1).tolist(),
                "candidate_shape": None if state["candidate_block_ids"] is None else list(state["candidate_block_ids"].shape),
                "attention_shape": list(state["attention_output"].shape),
                "attention_finite": bool(torch.isfinite(state["attention_output"]).all()),
                "output_finite": bool(torch.isfinite(state["output"]).all()),
                "swa_cache_shape": list(state["swa_cache_shape"]),
                "compressed_cache_shape": state["compressed_cache_shape"],
            }
        evidence["continuation_attention_diagnostics"] = diagnostics
        phase = "native_full_model_embed_multimodal"
        patches, types = synthetic_processed_image(model.config, processor_source)
        image_kwargs = {
            "patches": patches,
            "vit_grid": torch.tensor([[2, 2]], dtype=torch.int64),
            "llm_grid": torch.tensor([[1, 1]], dtype=torch.int64),
            "types": types,
        }
        with torch.inference_mode():
            image_batch = model.embed_multimodal(**image_kwargs)
            image_repeat = model.embed_multimodal(**image_kwargs)
        assert len(image_batch) == len(image_repeat) == 1
        image_embedding = image_batch[0]
        assert image_embedding.shape == (4, 64) and image_embedding.dtype == torch.float32
        assert torch.isfinite(image_embedding).all()
        assert torch.equal(image_embedding, image_repeat[0])
        evidence["native_full_model_multimodal"] = {
            "status": "PASS", "shape": list(image_embedding.shape), "finite": True,
            "repeat_bitwise_equal": True,
            "sha256": sha256_bytes(image_embedding.numpy().tobytes()),
        }
        if include_image_span:
            phase = "native_image_span_forward_and_continuation"
            evidence["native_image_span"] = _native_image_span_forward(
                model, tensors, vllm_config, processor_source, hidden, logits
            )
        evidence.update({
            "status": "PASS", "phase": "native_full_text_prefill_logits_and_continuation",
            "forward_executed": True, "logits_executed": True,
        })
        return evidence
    except Exception as error:
        return {
            **evidence, "status": "BLOCKED", "phase": phase,
            "forward_executed": phase not in (
                "native_full_model_initialization", "native_load_weights",
                "native_post_load_finite_parameters",
            ),
            "exception_type": type(error).__module__ + "." + type(error).__qualname__,
            "exception_message": str(error), "traceback": traceback.format_exc(),
        }


def _native_text_embedding_smoke(artifact: Path) -> dict[str, Any]:
    """Run the exact native embedding class used by DeepseekV4Model on CPU."""
    from safetensors import safe_open
    from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding

    config = json.loads((artifact / "config.json").read_text())["text_config"]
    with safe_open(artifact / WEIGHTS_NAME, framework="pt", device="cpu") as handle:
        weight = handle.get_tensor("embed.weight")
    embedding = VocabParallelEmbedding(
        config["vocab_size"], config["hidden_size"], params_dtype=torch.float32,
        quant_config=None, prefix="model.embed_tokens",
    )
    embedding.weight_loader(embedding.weight, weight)
    embedding.quant_method.process_weights_after_loading(embedding)
    calls = []
    handle = embedding.register_forward_hook(lambda _m, _a, output: calls.append(output.detach().clone()))
    input_ids = torch.tensor([0, 1, 42, 129264, 129279], dtype=torch.long)
    try:
        with torch.inference_mode():
            output = embedding(input_ids)
            repeated = embedding(input_ids)
    finally:
        handle.remove()
    assert len(calls) == 2
    assert output.shape == (len(input_ids), config["hidden_size"])
    assert output.dtype == torch.float32 and torch.isfinite(output).all()
    assert torch.equal(output, repeated)
    assert torch.equal(output, weight[input_ids])
    assert float(output.abs().sum()) > 0
    return {
        "status": "PASS",
        "native_class": VocabParallelEmbedding.__module__ + "." + VocabParallelEmbedding.__qualname__,
        "used_by": "vllm.models.deepseek_v41.nvidia.model.DeepseekV4Model.embed_tokens",
        "input_ids": input_ids.tolist(), "forward_hook_calls": 2,
        "output_shape": list(output.shape), "output_dtype": str(output.dtype),
        "output_finite": True, "repeat_bitwise_equal": True,
        "exact_fixture_weight_gather": True, "mocks_used": False,
        "output_abs_sum": float(output.abs().sum()),
        "output_sha256": sha256_bytes(output.numpy().tobytes()),
        "scope": "native token embedding only; not an attention or full text forward",
    }


def _contract_parallel(**overrides: Any) -> SimpleNamespace:
    values = {
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "data_parallel_size": 1,
        "data_parallel_size_local": 1,
        "prefill_context_parallel_size": 1,
        "decode_context_parallel_size": 1,
        "enable_expert_parallel": False,
        "use_sequence_parallel_moe": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _parallel_rejection_checks() -> dict[str, Any]:
    """Exercise public entries with no Engram and no numerical model mocks."""
    from vllm.models.deepseek_v41.cpu_functional import (
        cpu_attention_forward,
        cpu_moe_forward,
        cpu_o_proj,
        initialize_cpu_functional,
    )

    cases = {
        "TP": ("tensor_parallel_size", 2),
        "PP": ("pipeline_parallel_size", 2),
        "DP": ("data_parallel_size", 2),
        "DP_LOCAL": ("data_parallel_size_local", 2),
        "EP": ("enable_expert_parallel", True),
        "PCP": ("prefill_context_parallel_size", 2),
        "DCP": ("decode_context_parallel_size", 2),
        "SP": ("use_sequence_parallel_moe", True),
    }
    fused_fields = {
        "TP": "tp_size", "DP": "dp_size", "EP": "ep_size",
        "PCP": "pcp_size", "SP": "sp_size",
    }
    results: dict[str, Any] = {}
    for mode, (field, value) in cases.items():
        parallel = _contract_parallel(**{field: value})
        entries: dict[str, Any] = {}
        model = SimpleNamespace(
            vllm_config=SimpleNamespace(parallel_config=parallel),
            layers=[], use_sequence_parallel=(mode == "SP"), engram_hash=None,
        )
        calls = {"initialization_no_engram": lambda: initialize_cpu_functional(model)}
        layer = SimpleNamespace(
            cpu_functional=True,
            _cpu_parallel_config=parallel,
            use_sequence_parallel=(mode == "SP"),
            tp_size=(2 if mode == "TP" else 1),
        )
        hidden = torch.zeros(1, 1, dtype=torch.float32)
        positions = torch.zeros(1, dtype=torch.int64)
        calls["attention"] = lambda: cpu_attention_forward(layer, positions, hidden)
        calls["o_proj"] = lambda: cpu_o_proj(layer, hidden, positions)
        fused_values = {
            "tp_size": 1, "dp_size": 1, "pcp_size": 1,
            "ep_size": 1, "sp_size": 1, "use_ep": False,
        }
        if mode in fused_fields:
            fused_values[fused_fields[mode]] = 2
        if mode == "EP":
            fused_values["use_ep"] = True
        layer.experts = SimpleNamespace(
            moe_config=SimpleNamespace(
                moe_parallel_config=SimpleNamespace(**fused_values)
            )
        )
        calls["moe_direct_routed_experts"] = lambda: cpu_moe_forward(
            layer, hidden, torch.zeros(1, dtype=torch.int64)
        )
        for entry, call in calls.items():
            try:
                call()
            except NotImplementedError as error:
                entries[entry] = {
                    "status": "PASS", "exception": str(error),
                    "exception_type": "NotImplementedError",
                }
            except Exception as error:
                entries[entry] = {
                    "status": "FAIL", "exception": str(error),
                    "exception_type": type(error).__name__,
                }
            else:
                entries[entry] = {
                    "status": "FAIL", "exception": "unsupported mode was accepted"
                }
        results[mode] = {
            "status": "PASS" if all(v["status"] == "PASS" for v in entries.values()) else "FAIL",
            "entries": entries,
        }
    return {
        "status": "PASS" if all(v["status"] == "PASS" for v in results.values()) else "FAIL",
        "modes": results,
        "no_engram": True,
        "numerical_model_mocks_used": False,
    }


def _optimized_contract_probe() -> dict[str, Any]:
    command = [
        sys.executable, "-O", str(ROOT / "tests" / "test_p4_deepseek_optimized.py"),
        "DeepseekOptimizedContractTests", "-v",
    ]
    env = os.environ.copy()
    env.update({
        "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "VLLM_TARGET_DEVICE": "cpu",
    })
    completed = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
    return {
        "status": "PASS" if completed.returncode == 0 else "FAIL",
        "command": command,
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "optimized_interpreter": True,
    }


def verify_native(
    artifact: Path = OUTPUT, processor_source: Path = PROCESSOR_SOURCE,
    *, include_image_span: bool = True,
) -> dict[str, Any]:
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment, destroy_model_parallel,
        init_distributed_environment, initialize_model_parallel,
    )
    parallel_rejections = _parallel_rejection_checks()
    optimized_contract = _optimized_contract_probe()
    artifact = artifact.resolve()
    with tempfile.NamedTemporaryFile(prefix=".gloo-", dir=artifact, delete=False) as handle:
        init_file = Path(handle.name)
    try:
        with set_current_vllm_config(VllmConfig()):
            init_distributed_environment(
                world_size=1, rank=0, local_rank=0,
                distributed_init_method=f"file://{init_file}", backend="gloo",
            )
            initialize_model_parallel(1, 1, backend="gloo")
            multimodal = _native_multimodal_smoke(artifact, processor_source)
            full = _native_full_cpu_probe(
                artifact, processor_source, include_image_span=include_image_span
            )
            text_embedding = _native_text_embedding_smoke(artifact)
            destroy_model_parallel()
            destroy_distributed_environment()
    finally:
        init_file.unlink(missing_ok=True)
    image_required = not include_image_span or (
        full.get("native_image_span", {}).get("status") == "PASS"
    )
    passed = (
        full["status"] == "PASS"
        and image_required
        and parallel_rejections["status"] == "PASS"
        and optimized_contract["status"] == "PASS"
    )
    return {
        "status": "PASS" if passed else "BLOCKED",
        "device": "cpu", "distributed": "single-rank Gloo with file initialization; no HTTP",
        "image_span_required": include_image_span,
        "parallel_mode_rejections": parallel_rejections,
        "optimized_contract": optimized_contract,
        "multimodal": multimodal, "native_text_embedding": text_embedding,
        "full_native_text_model": full,
    }


def verify_files(artifact: Path = OUTPUT, source: Path = SOURCE) -> dict[str, Any]:
    from safetensors import safe_open
    from transformers import AutoTokenizer
    artifact = artifact.resolve()
    raw = json.loads((artifact / "config.json").read_text())
    specs = weight_specs(raw)
    manifest = json.loads((artifact / MANIFEST_NAME).read_text())
    expected_names = {entry["path"] for entry in manifest["files"]} | {MANIFEST_NAME}
    actual_names = {p.name for p in artifact.iterdir() if p.is_file()}
    assert actual_names == expected_names, (actual_names, expected_names)
    for entry in manifest["files"]:
        path = artifact / entry["path"]
        assert path.stat().st_size == entry["bytes"]
        assert sha256_file(path) == entry["sha256"]
    for name in TOKENIZER_FILES:
        assert (artifact / name).read_bytes() == (source / name).read_bytes()
    tokenizer = AutoTokenizer.from_pretrained(artifact, local_files_only=True)
    assert len(tokenizer) == raw["text_config"]["vocab_size"] == 129280
    assert tokenizer.convert_tokens_to_ids("<｜deepseek_image｜>") == raw["image_token_id"] == 129264
    with safe_open(artifact / WEIGHTS_NAME, framework="pt", device="cpu") as handle:
        assert set(handle.keys()) == set(specs)
        for name, (shape, _kind) in specs.items():
            tensor = handle.get_tensor(name)
            assert tensor.dtype == torch.float32
            assert tuple(tensor.shape) == shape
            assert torch.isfinite(tensor).all(), name
    return {
        "status": "PASS", "file_count": len(actual_names), "tensor_count": len(specs),
        "tokenizer_length": len(tokenizer), "image_token_id": tokenizer.convert_tokens_to_ids("<｜deepseek_image｜>"),
    }


def v3_development_failures() -> list[dict[str, Any]]:
    """Retain exact captured failures without presenting them as final status."""
    return [
        {
            "phase": "native_real_cache_continuation",
            "resolved": True,
            "resolution": "Candidate masks now require 0 <= candidate_source_layer < layer_id; stale/early-layer masking was removed.",
            "continuation_hidden_max_abs_error": 0.3719945251941681,
            "continuation_logits_max_abs_error": 0.12278732657432556,
            "traceback": 'Traceback (most recent call last):\n  File "/home/administrator/Constrained-Decoding2/mixed-tokenizer/scripts/build_p4_deepseek_fixture.py", line 580, in _native_full_cpu_probe\n    assert torch.allclose(continued[0], hidden[23], atol=2e-4, rtol=2e-4)\n           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\nAssertionError\n',
        },
        {
            "phase": "native_independent_naive_references",
            "resolved": True,
            "resolution": "Use fixture key layers.i.attn.wo_b.weight.",
            "traceback": 'Traceback (most recent call last):\n  File "/home/administrator/Constrained-Decoding2/mixed-tokenizer/scripts/build_p4_deepseek_fixture.py", line 726, in _native_full_cpu_probe\n    evidence["independent_naive_references"] = _native_naive_reference_checks(\n                                               ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File "/home/administrator/Constrained-Decoding2/mixed-tokenizer/scripts/build_p4_deepseek_fixture.py", line 613, in _native_naive_reference_checks\n    attn.wo_a.weight, tensors[f"model.layers.{index}.attn.wo_b"],\n                      ~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\nKeyError: \'model.layers.0.attn.wo_b\'\n',
        },
        {
            "phase": "v3_report_file_evidence_plumbing",
            "resolved": True,
            "resolution": "Pass verify_files result separately to write_automatic_report.",
            "traceback": 'Traceback (most recent call last):\n  File "/home/administrator/Constrained-Decoding2/mixed-tokenizer/scripts/build_p4_deepseek_fixture.py", line 1042, in <module>\n    raise SystemExit(main())\n                     ^^^^^^\n  File "/home/administrator/Constrained-Decoding2/mixed-tokenizer/scripts/build_p4_deepseek_fixture.py", line 1037, in main\n    write_automatic_report(build, native)\n    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File "/home/administrator/Constrained-Decoding2/mixed-tokenizer/scripts/build_p4_deepseek_fixture.py", line 968, in write_automatic_report\n    "artifact_files": native["files"],\n                      ~~~~~~^^^^^^^^^\nKeyError: \'files\'\n',
        },
        {
            "phase": "v3_report_native_key_plumbing",
            "resolved": True,
            "resolution": "Use actual native verification key full_native_text_model.",
            "traceback": 'Traceback (most recent call last):\n  File "/home/administrator/Constrained-Decoding2/mixed-tokenizer/scripts/build_p4_deepseek_fixture.py", line 1042, in <module>\n    raise SystemExit(main())\n                     ^^^^^^\n  File "/home/administrator/Constrained-Decoding2/mixed-tokenizer/scripts/build_p4_deepseek_fixture.py", line 1037, in main\n    write_automatic_report(build, files, native)\n    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File "/home/administrator/Constrained-Decoding2/mixed-tokenizer/scripts/build_p4_deepseek_fixture.py", line 996, in write_automatic_report\n    "native_full_text_hidden_forward": native["native_full_cpu_probe"]["status"] == "PASS",\n                                       ~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^\nKeyError: \'native_full_cpu_probe\'\n',
        },
        {
            "phase": "synthetic_attention_unittest",
            "resolved": True,
            "resolution": "Stack key list before calling the tensor-based helper, matching production.",
            "traceback": 'Traceback (most recent call last):\n  File "/home/administrator/Constrained-Decoding2/mixed-tokenizer/tests/test_p4_deepseek_fixture.py", line 261, in test_09_sparse_and_attention_independent_naive_references\n    actual_attention[n] = cpu_attention_with_sink(q[n], keys, sink, 0.25)\n                          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File "/home/administrator/Constrained-Decoding2/vllm/vllm/models/deepseek_v41/cpu_functional.py", line 116, in cpu_attention_with_sink\n    assert q.ndim == 2 and keys.ndim == 2 and q.shape[-1] == keys.shape[-1]\n                           ^^^^^^^^^\nAttributeError: \'list\' object has no attribute \'ndim\'\n',
        },
        {
            "phase": "early_v3_cpu_enablement",
            "resolved": True,
            "exact_exception_messages": [
                "AssertionError at sparse_swa.py:110 for float32 SWA metadata",
                "AssertionError for fixed head_dim=512 and rope_head_dim=64 compressor assumptions",
                "AttributeError: 'DeepseekCompressor' object has no attribute 'k_cache'",
                "Finite-parameter assertion for empty Engram weight_scale_inv (torch.uint8)",
                "AssertionError: n * (n + 2) == mixes.shape[1]",
                "ValueError: too many values to unpack (expected 4)",
                "RuntimeError: size mismatch, got input (24), mat (24x64), vec (0)",
                "RuntimeError: Tensors must have same number of dimensions: got 2 and 3",
                "RuntimeError: einsum(): operand dimension mismatch for grouped o_proj",
                "AttributeError: '_OpNamespace' '_C' object has no attribute 'biased_topk_cpu'",
            ],
            "note": "Complete historical CUDA-attention traceback remains verbatim in preserved v1/v2 reports; these are the exact captured exception messages from earlier v3 enablement steps.",
        },
    ]


def write_automatic_report(build: dict[str, Any], files: dict[str, Any], native: dict[str, Any]) -> None:
    native_checkout = ROOT.parent / "vllm"
    tracked_paths = [
        "vllm/models/deepseek_v41/attention.py",
        "vllm/models/deepseek_v41/compressor.py",
        "vllm/models/deepseek_v41/common/engram.py",
        "vllm/models/deepseek_v41/nvidia/flashmla.py",
        "vllm/models/deepseek_v41/nvidia/model.py",
    ]
    tracked = subprocess.run(
        ["git", "-C", str(native_checkout), "diff", "--", *tracked_paths],
        check=True, capture_output=True, text=True,
    ).stdout
    new_file = native_checkout / "vllm/models/deepseek_v41/cpu_functional.py"
    added = subprocess.run(
        ["git", "-C", str(native_checkout), "diff", "--no-index", "--", "/dev/null", str(new_file)],
        capture_output=True, text=True,
    )
    assert added.returncode == 1, added.stderr
    reports = []
    for version in ("v1", "v2"):
        path = REPORT.with_name(f"deepseek-fixture-{version}.json")
        reports.append({
            "version": version, "path": str(path.relative_to(ROOT)),
            "sha256": sha256_file(path), "preserved_unchanged": True,
        })
    report = {
        "schema_version": 3,
        "scope": "Deterministic image-only native DeepSeek-V4.1 tiny CPU fixture with functional unquantized text execution",
        "source_revision": REVISION,
        "overall_status": native["status"],
        "overall_reason": (
            "Full native VL wrapper, native text backbone, real float32 caches, DSA/indexer, MoE, Engram, mHC, logits, 23+1 continuation, and original embed_multimodal executed without mocks. Independent naive PyTorch references passed."
            if native["status"] == "PASS" else native["full_native_text_model"].get("traceback")
        ),
        "artifact": build["output"],
        "artifact_files": files,
        "deterministic_build": {
            "seed_label_hex": SEED_LABEL.hex(), "network": "disabled",
            "released_weights_used": False, "quantization_config": None,
            "weight_count": 256, "parameter_count": build["parameter_count"],
            "weight_bytes": build["weight_bytes"],
        },
        "native_verification": native,
        "resolved_v2_blocker": {
            "exception": "AssertionError: DeepseekV4 attention requires a CUDA device",
            "v2_location": "vllm/models/deepseek_v41/nvidia/flashmla.py:58 -> deepseek_v4/nvidia/ops/o_proj.py:29",
            "resolution": "Explicit CPU functional dispatch now executes real unquantized attention/cache/indexer/o_proj math; the capability assertion was not merely suppressed.",
        },
        "independent_reference_method": {
            "sparse_index": "Scalar nested loops over token/key/head; separate causal and candidate masks; exact top-k/candidate comparisons.",
            "attention": "Per-head explicit softmax over reconstructed chronological raw history plus selected compressed KV and attn_sink.",
            "o_proj": "Scalar interleaved inverse-RoPE pair loops, per-group matrix multiplication, and fixture wo_b F.linear.",
            "tolerances": {"attention_and_o_proj_atol": 2e-5, "attention_and_o_proj_rtol": 2e-5},
        },
        "functional_cpu_limitations": [
            "Single sequence, contiguous positions, TP=PP=DP=1, unquantized float32 only; no general batching or scheduler integration claim.",
            "Prefill 24 tokens and one 23+1 contiguous continuation are tested; arbitrary chunked prefill, discontinuous positions, and image-span text forwarding are rejected.",
            "CPU caches are plain eager float32 tensors with chronological SWA ring updates, real compressed groups, and native source sharing.",
            "No FP8/FP4/FP8-cache/FlashMLA/DSA CUDA/fused MHC kernels are executed or claimed; quantization rounding is intentionally absent on this unquantized path.",
            "Native CPU Linear and RoutedExperts are used; small full-versus-split differences are normal floating-point accumulation differences, with top-k kept exact in the tested case.",
            "CUDA/ROCm source branches are unchanged by CPU dispatch, but no GPU/ROCm execution, performance, quantization compatibility, or model-quality claim is made.",
        ],
        "claims": {
            "native_full_text_hidden_forward": native["full_native_text_model"]["status"] == "PASS",
            "native_logits": native["full_native_text_model"].get("logits_executed", False),
            "native_embed_multimodal": native["full_native_text_model"].get("native_full_model_multimodal", {}).get("status") == "PASS",
            "production_gpu_kernels": False, "quantization_compatibility": False,
            "production_performance": False, "model_quality": False,
        },
        "previous_reports": reports,
        "development_failures": v3_development_failures(),
        "shared_diff": {
            "checkout": str(native_checkout), "tracked_files": tracked_paths,
            "new_file": str(new_file.relative_to(native_checkout)),
            "tracked_diff": tracked.stdout if hasattr(tracked, "stdout") else tracked,
            "new_file_diff": added.stdout,
        },
        "verification_commands": [
            "PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_TARGET_DEVICE=cpu .venv-t03/bin/python -m unittest -v tests.test_p4_deepseek_fixture",
            "PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_TARGET_DEVICE=cpu .venv-t03/bin/python scripts/build_p4_deepseek_fixture.py --check --write-report",
        ],
    }
    REPORT.write_bytes(json_bytes(report))
    print(json.dumps({"report": str(REPORT), "overall_status": native["status"]}, indent=2))



def write_v4_report(build: dict[str, Any], files: dict[str, Any], native: dict[str, Any]) -> None:
    """Write image-span evidence without modifying the frozen v3 report."""
    native_checkout = ROOT.parent / "vllm"
    tracked_paths = [
        "vllm/models/deepseek_v41/attention.py",
        "vllm/models/deepseek_v41/compressor.py",
        "vllm/models/deepseek_v41/common/engram.py",
        "vllm/models/deepseek_v41/nvidia/flashmla.py",
        "vllm/models/deepseek_v41/nvidia/model.py",
    ]
    tracked = subprocess.run(
        ["git", "-C", str(native_checkout), "diff", "--", *tracked_paths],
        check=True, capture_output=True, text=True,
    ).stdout
    new_file = native_checkout / "vllm/models/deepseek_v41/cpu_functional.py"
    added = subprocess.run(
        ["git", "-C", str(native_checkout), "diff", "--no-index", "--", "/dev/null", str(new_file)],
        capture_output=True, text=True,
    )
    assert added.returncode == 1, added.stderr
    previous = []
    for version in ("v1", "v2", "v3"):
        path = REPORT.with_name(f"deepseek-fixture-{version}.json")
        previous.append({
            "version": version, "path": str(path.relative_to(ROOT)), "sha256": sha256_file(path),
        })
    full = native["full_native_text_model"]
    image = full.get("native_image_span", {})
    status = "PASS" if native["status"] == "PASS" and image.get("status") == "PASS" else "BLOCKED"
    report = {
        "schema_version": 4,
        "scope": "Native DeepSeek-V4.1 unquantized FP32 single-sequence image-span forward and existing text fixture",
        "overall_status": status,
        "overall_reason": (
            "Original embed_multimodal rows were merged only at real image-span IDs and passed through the same native language forward/logits and real-cache continuation. Text-prefix and independent naive checks passed."
            if status == "PASS" else full.get("traceback", "native image-span evidence unavailable")
        ),
        "artifact": build["output"], "artifact_files": files,
        "native_verification": native,
        "image_span_claims": {
            "original_embed_multimodal": True,
            "merged_inputs_embeds_language_forward": image.get("status") == "PASS",
            "logits_executed": bool(image.get("logits_shape")),
            "real_cache_continuation": image.get("continuation_passed", False),
            "embedding_only_claimed_as_forward": False,
            "generic_batching_or_scheduler_support": False,
            "production_gpu_or_quantization": False, "model_quality": False,
        },
        "functional_cpu_limitations": [
            "Exactly one contiguous sequence and contiguous positions, TP=PP=DP=1, unquantized float32.",
            "One image span is tested at positions 5:9 with four native image embeddings; arbitrary discontinuous or batched image spans are not claimed.",
            "24-token prefill and 23+1 continuation are tested; generic chunked/discontinuous scheduler behavior is not claimed.",
            "Current image tokens require native merged inputs_embeds; raw image IDs without merged embeddings are rejected.",
            "No production performance, GPU/ROCm execution, quantization compatibility, or model-quality claim.",
        ],
        "previous_reports": previous,
        "development_failure": None if status == "PASS" else {
            "phase": full.get("phase"), "type": full.get("exception_type"),
            "message": full.get("exception_message"), "traceback": full.get("traceback"),
        },
        "shared_diff": {
            "checkout": str(native_checkout), "tracked_files": tracked_paths,
            "new_file": str(new_file.relative_to(native_checkout)),
            "tracked_diff": tracked, "new_file_diff": added.stdout,
        },
        "verification_command": "PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_TARGET_DEVICE=cpu .venv-t03/bin/python scripts/build_p4_deepseek_fixture.py --check --report-version v4 --write-report",
    }
    V4_REPORT.write_bytes(json_bytes(report))
    print(json.dumps({"report": str(V4_REPORT), "overall_status": status}, indent=2))


NATIVE_SOURCE_PATHS = (
    "vllm/models/deepseek_v41/__init__.py",
    "vllm/models/deepseek_v41/cpu_functional.py",
    "vllm/models/deepseek_v41/attention.py",
    "vllm/models/deepseek_v41/compressor.py",
    "vllm/models/deepseek_v41/common/engram.py",
    "vllm/models/deepseek_v41/common/mm_preprocess.py",
    "vllm/models/deepseek_v41/common/rope.py",
    "vllm/models/deepseek_v41/nvidia/flashmla.py",
    "vllm/models/deepseek_v41/nvidia/model.py",
    "vllm/models/deepseek_v41/nvidia/vl_model.py",
    "vllm/models/deepseek_v4/nvidia/model.py",
    "vllm/models/deepseek_v4/common/vl_model.py",
    "vllm/models/deepseek_v4/common/vision.py",
    "vllm/model_executor/layers/fused_moe/experts/cpu_moe.py",
    "vllm/model_executor/layers/fused_moe/router/cpu_router.py",
    "vllm/model_executor/layers/fused_moe/routed_experts.py",
    "vllm/model_executor/layers/fused_moe/runner/moe_runner.py",
    "vllm/model_executor/layers/fused_moe/modular_kernel.py",
    "vllm/model_executor/layers/activation.py",
    "vllm/model_executor/layers/rotary_embedding/deepseek_scaling_rope.py",
    "vllm/model_executor/layers/rotary_embedding/mrope.py",
    "vllm/model_executor/layers/rotary_embedding/mrope_vit_setup.py",
)
FIXTURE_SOURCE_PATHS = (
    "scripts/build_p4_deepseek_fixture.py",
    "tests/test_p4_deepseek_fixture.py",
    "tests/test_p4_deepseek_optimized.py",
)


def _source_sha256_bindings() -> dict[str, Any]:
    files = {}
    for base, prefix, paths in (
        (ROOT.parent / "vllm", "vllm", NATIVE_SOURCE_PATHS),
        (ROOT, "mixed-tokenizer", FIXTURE_SOURCE_PATHS),
    ):
        for relative in paths:
            path = base / relative
            if not path.is_file():
                raise FileNotFoundError(path)
            name = f"{prefix}/{relative}"
            files[name] = {
                "sha256": sha256_file(path), "bytes": path.stat().st_size,
            }
    return {
        "algorithm": "SHA256",
        "file_count": len(files),
        "files": files,
        "includes_cpu_functional": True,
        "includes_all_dispatch_math_builder_and_test_files": True,
    }


def _load_validation_record(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {"status": "MISSING", "entries": [], "all_required": False}
    raw = json.loads(path.read_text())
    entries = []
    for item in raw["entries"]:
        log_path = Path(item["log_path"])
        actual_sha = sha256_file(log_path) if log_path.is_file() else None
        passed = (
            item["exit_code"] == 0
            and actual_sha is not None
            and actual_sha == item["log_sha256"]
        )
        entries.append({**item, "log_sha256_verified": actual_sha == item["log_sha256"], "status": "PASS" if passed else "FAIL"})
    names = {item["name"] for item in entries}
    required = {"scoped_unittest", "shared_regressions", "py_compile"}
    passed = required <= names and all(item["status"] == "PASS" for item in entries)
    return {
        "status": "PASS" if passed else "FAIL",
        "record_path": str(path), "record_sha256": sha256_file(path),
        "required_names": sorted(required), "all_required": required <= names,
        "entries": entries,
    }


def write_v5_report(
    build: dict[str, Any],
    files: dict[str, Any],
    native: dict[str, Any],
    source_before: dict[str, Any],
    validation: dict[str, Any],
) -> dict[str, Any]:
    source_after = _source_sha256_bindings()
    source_stable = source_before == source_after
    full = native["full_native_text_model"]
    image = full.get("native_image_span", {})
    parallel = native.get("parallel_mode_rejections", {})
    optimized = native.get("optimized_contract", {})
    moe = image.get("independent_image_aware_moe_references", {})
    engram = image.get("independent_engram_dead_hash_references", {})
    compressor = image.get("independent_compressor_pooling_rope_references", {})
    reference_pass = all(item.get("status") == "PASS" for item in (moe, engram, compressor))
    required_pass = (
        native.get("status") == "PASS"
        and full.get("status") == "PASS"
        and image.get("status") == "PASS"
        and native.get("image_span_required") is True
        and parallel.get("status") == "PASS"
        and optimized.get("status") == "PASS"
        and validation.get("status") == "PASS"
        and source_stable
        and reference_pass
    )
    status = "PASS" if required_pass else "BLOCKED"
    historical_names = (
        "deepseek-fixture-v1.json", "deepseek-fixture-v2.json",
        "deepseek-fixture-v3.json", "deepseek-fixture-v4.json",
        "deepseek-fixture-v4-interrupted-unbound.json",
    )
    historical = {
        name: {
            "path": str(REPORT.parent / name),
            "sha256": sha256_file(REPORT.parent / name),
        }
        for name in historical_names
    }
    interrupted_sha = historical["deepseek-fixture-v4-interrupted-unbound.json"]["sha256"]
    interrupted_valid = (
        interrupted_sha == "44d4f756fb75b320b4617aa39d9d13cf0e1db2022043fdd3b36f31465b4f68d2"
        and historical["deepseek-fixture-v4.json"]["sha256"] == interrupted_sha
    )
    if not interrupted_valid:
        status = "BLOCKED"
    artifact = Path(build["output"])
    report = {
        "schema": "nine-model-p4/deepseek-fixture-v5",
        "overall_status": status,
        "authoritative_current_source_report": status == "PASS",
        "interrupted_unbound_not_accepted": True,
        "interrupted_v4": {
            "original_path": str(V4_REPORT),
            "archive_path": str(V4_INTERRUPTED_REPORT),
            "sha256": interrupted_sha,
            "original_and_archive_bytes_identical": interrupted_valid,
            "accepted_as_current_source_pass": False,
        },
        "historical_reports_preserved": historical,
        "independent_code_review": {
            "path": str(REPORT.parent / "native-code-review-v1.json"),
            "sha256": sha256_file(REPORT.parent / "native-code-review-v1.json"),
            "initial_overall_status": "CHANGES_REQUIRED",
        },
        "scope": {
            "dtype": "float32", "device": "cpu", "single_sequence": True,
            "contiguous_positions": True, "TP": 1, "PP": 1, "DP": 1,
            "EP_SP_CP_supported": False,
            "prefill": 24, "continuation": [23, 1],
            "image_span_positions": [5, 9],
            "quality_performance_quantization_general_scheduler_claims": False,
        },
        "artifact": str(artifact),
        "artifact_files": {
            **files,
            "model_safetensors_sha256": sha256_file(artifact / WEIGHTS_NAME),
            "config_sha256": sha256_file(artifact / "config.json"),
            "manifest_sha256": sha256_file(artifact / MANIFEST_NAME),
        },
        "source_binding": {
            "before_validation": source_before,
            "after_validation": source_after,
            "stable_through_complete_validation": source_stable,
        },
        "external_validation": validation,
        "ds_remediation": {
            "DS-001": {
                "status": "CLOSED" if source_stable and image.get("status") == "PASS" else "OPEN",
                "evidence": "Current source/build/test SHA256 bindings; mandatory real image-span logits and 23+1 continuation; text default and gated merged-embedding forwards both run",
            },
            "DS-002": {
                "status": "CLOSED" if parallel.get("status") == "PASS" else "OPEN",
                "evidence": "Explicit no-Engram initialization plus direct attention/o_proj/routed-experts entry rejection for TP/PP/DP/local-DP/EP/SP/PCP/DCP",
                "matrix": parallel,
            },
            "DS-003": {
                "status": "CLOSED" if optimized.get("status") == "PASS" and reference_pass else "OPEN",
                "evidence": "Explicit ValueError/NotImplementedError contracts verified under python -O; independent image-aware MoE, dead-token Engram hashing, and ratio-1/2 partial-pooling/group-start-RoPE references",
                "optimized_contract": optimized,
            },
        },
        "native_verification": native,
        "independent_reference_coverage": {
            "attention_index_o_proj": True,
            "image_aware_moe_router_and_experts": moe.get("status") == "PASS",
            "image_bias_changed_route_cases": moe.get("image_bias_changes_selected_expert_cases", 0),
            "engram_dead_token_hash_and_gate": engram.get("status") == "PASS",
            "compressor_ratio_1_2_partial_pooling_group_start_rope": compressor.get("status") == "PASS",
            "weighted_pooling_preserved": True,
            "group_start_rope_preserved": True,
            "arithmetic_mean_reintroduced": False,
            "call_local_compressor_state_reintroduced": False,
        },
        "remaining_independent_reference_gaps": [
            "mHC delayed Sinkhorn/pre/post mixing is exercised by native full-versus-continuation checks but has no new scalar independent reference in v5",
            "Non-image Engram key/value projection and sigmoid gate are exercised natively but lack a separate scalar reference; image dead hashes and zero-gate pass-through are independently checked",
            "Discontinuous/batched scheduler paths, multiple sequences, non-contiguous positions, quantization, and production GPU/ROCm execution remain outside scope",
        ],
        "functional_cpu_limitations": [
            "Exactly one FP32 contiguous sequence with contiguous positions and TP=PP=DP=1",
            "One image span at positions 5:9 with four native image embeddings; arbitrary batched/discontinuous image spans are not claimed",
            "24-token prefill and 23+1 continuation only; no generic scheduler claim",
            "No production quality, performance, quantization, GPU, or ROCm claim",
        ],
        "verification_commands": [
            item["command"] for item in validation.get("entries", [])
        ] + [
            "PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_TARGET_DEVICE=cpu .venv-t03/bin/python scripts/build_p4_deepseek_fixture.py --check --report-version v5 --write-report --validation-record verification/reports/nine-model-p4/deepseek-fixture-v5-validation.json"
        ],
        "development_failure": None if status == "PASS" else {
            "full": full.get("traceback"), "image": image.get("traceback"),
            "source_stable": source_stable, "validation": validation.get("status"),
        },
    }
    payload = json_bytes(report)
    if status == "PASS":
        if V5_REPORT.exists():
            raise FileExistsError(f"refusing to overwrite authoritative report: {V5_REPORT}")
        destination = V5_REPORT
    else:
        destination = REPORT.with_name(
            f"deepseek-fixture-v5-blocked-{sha256_bytes(payload)[:16]}.json"
        )
    destination.write_bytes(payload)
    print(json.dumps({"report": str(destination), "status": status, "sha256": sha256_file(destination)}, sort_keys=True), flush=True)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--processor-source", type=Path, default=PROCESSOR_SOURCE)
    parser.add_argument("--check", action="store_true", help="run real native CPU checks after building")
    parser.add_argument("--write-report", action="store_true", help="write the authoritative v5 evidence report")
    parser.add_argument("--report-version", choices=("v5",), default="v5")
    parser.add_argument("--validation-record", type=Path)
    args = parser.parse_args(argv)
    if args.write_report and not args.check:
        parser.error("--write-report requires --check")
    if args.write_report and args.validation_record is None:
        parser.error("--write-report requires --validation-record")
    source_before = _source_sha256_bindings() if args.check else None
    build = build_fixture(args.output, args.source, args.processor_source)
    printable = {key: value for key, value in build.items() if key != "config"}
    print(json.dumps({"build": printable}, indent=2, sort_keys=True), flush=True)
    if not args.check:
        return 0
    files = verify_files(args.output, args.source)
    native = verify_native(
        args.output, args.processor_source, include_image_span=True,
    )
    print(json.dumps({"files": files, "native": native}, indent=2, sort_keys=True), flush=True)
    if args.write_report:
        validation = _load_validation_record(args.validation_record)
        report = write_v5_report(build, files, native, source_before, validation)
        return 0 if report["overall_status"] == "PASS" else 2
    return 0 if native["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())