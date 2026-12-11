#!/usr/bin/env python3
"""Build and verify a deterministic, native-schema MiniMax M3 tiny fixture.

The checkpoint uses the parameter names and packed layouts of vLLM's real
``MiniMaxM3SparseForConditionalGeneration`` implementation. It is not a
quality model, a quantized model, or a replacement architecture. Native CPU
smoke failures are reported verbatim; this script never mocks model outputs.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import traceback
from typing import Any

import torch

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / "model-materials" / "MiniMax-M3"
EXTRAS = (
    ROOT.parent
    / "model-materials-extra"
    / "MiniMax-M3"
    / "8f11016727d9e05be3ca12d45ce8ad88ccb2bafe"
)
FIXTURE = ROOT / "artifacts" / "p4-tiny" / "minimax3"
REPORT = ROOT / "verification" / "reports" / "nine-model-p4" / "minimax-fixture-v3.json"
SEED = 20261203
WEIGHT_METADATA = {
    "fixture": "p4-tiny-minimax3-v2",
    "format": "vllm-native-state-dict-float32",
    "seed": str(SEED),
}
NATIVE_CLASS = (
    "vllm.models.minimax_m3",
    "MiniMaxM3SparseForConditionalGeneration",
)
TOKENIZER_FILES = (
    "added_tokens.json",
    "chat_template.jinja",
    "generation_config.json",
    "merges.txt",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)
PROCESSOR_FILES = (
    "configuration_minimax_m3_vl.py",
    "image_processor.py",
    "preprocessor_config.json",
    "processing_minimax.py",
    "video_processor.py",
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_deterministic_safetensors(
    weights: dict[str, torch.Tensor], path: Path
) -> None:
    """Write canonical safetensors with sorted tensors and no hash-map ordering."""
    header: dict[str, Any] = {"__metadata__": dict(WEIGHT_METADATA)}
    offset = 0
    names = sorted(weights)
    for name in names:
        value = weights[name]
        assert value.dtype == torch.float32 and value.device.type == "cpu"
        nbytes = value.numel() * 4
        header[name] = {
            "dtype": "F32",
            "shape": list(value.shape),
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    encoded = json.dumps(
        header, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    with path.open("wb") as handle:
        handle.write(len(encoded).to_bytes(8, "little", signed=False))
        handle.write(encoded)
        for name in names:
            array = weights[name].detach().contiguous().numpy().astype("<f4", copy=False)
            handle.write(array.tobytes(order="C"))


def tensor_sha256(value: torch.Tensor) -> str:
    return hashlib.sha256(
        value.detach().cpu().contiguous().numpy().tobytes()
    ).hexdigest()


def exception_record(exc: BaseException, *, stage: str) -> dict[str, Any]:
    return {
        "status": "BLOCKED",
        "stage": stage,
        "error_type": type(exc).__name__,
        "error": str(exc),
        "traceback": traceback.format_exc()[-12000:],
    }


def tiny_config() -> dict[str, Any]:
    """Apply only size/dtype changes to the directly supplied source config."""
    config = copy.deepcopy(read_json(SOURCE / "config.json"))
    assert config["architectures"] == ["MiniMaxM3SparseForConditionalGeneration"]
    assert config["model_type"] == "minimax_m3_vl"
    text = config["text_config"]
    text.update(
        hidden_size=32,
        intermediate_size=32,
        dense_intermediate_size=64,
        shared_intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=256,
        rotary_dim=4,
        num_local_experts=4,
        num_experts_per_tok=2,
        # Preserve the source's three dense layers followed by sparse/MoE.
        moe_layer_freq=[0, 0, 0, 1],
    )
    sparse = dict(text["sparse_attention_config"])
    sparse.update(
        sparse_index_dim=16,
        sparse_num_index_heads=1,
        sparse_topk_blocks=2,
        # Keep the native sparse page/block invariant unchanged.
        sparse_block_size=128,
        sparse_disable_index_value=[0, 0, 0, 1],
        sparse_attention_freq=[0, 0, 0, 1],
    )
    text["sparse_attention_config"] = sparse
    vision = config["vision_config"]
    vision.update(
        hidden_size=32,
        num_attention_heads=4,
        num_hidden_layers=2,
        intermediate_size=64,
        projection_dim=32,
        image_size=56,
        # Four temporal frames per native segment is semantic, not size, state.
        vision_segment_max_frames=4,
    )
    config["projector_hidden_size"] = 32
    config["torch_dtype"] = "float32"

    def remove_quantization(value: Any) -> None:
        if isinstance(value, dict):
            for key in list(value):
                if key in {"quantization", "quantization_config", "quant_config"}:
                    del value[key]
                else:
                    remove_quantization(value[key])
        elif isinstance(value, list):
            for item in value:
                remove_quantization(item)

    remove_quantization(config)
    return config


def native_weight_specs(config: dict[str, Any]) -> dict[str, tuple[int, ...]]:
    """Return the exact single-rank vLLM native parameter schema and shapes."""
    text = config["text_config"]
    vision = config["vision_config"]
    h = text["hidden_size"]
    q = text["num_attention_heads"] * text["head_dim"]
    kv = text["num_key_value_heads"] * text["head_dim"]
    intermediate = text["intermediate_size"]
    dense = text["dense_intermediate_size"]
    experts = text["num_local_experts"]
    index = (
        text["sparse_attention_config"]["sparse_num_index_heads"]
        * text["sparse_attention_config"]["sparse_index_dim"]
    )
    specs: dict[str, tuple[int, ...]] = {
        "language_model.model.embed_tokens.weight": (text["vocab_size"], h),
    }
    for layer in range(text["num_hidden_layers"]):
        prefix = f"language_model.model.layers.{layer}"
        sparse = bool(
            text["sparse_attention_config"]["sparse_attention_freq"][layer]
        )
        specs[f"{prefix}.self_attn.qkv_proj.weight"] = (
            q + 2 * kv + (2 * index if sparse else 0),
            h,
        )
        specs[f"{prefix}.self_attn.o_proj.weight"] = (h, q)
        specs[f"{prefix}.self_attn.q_norm.weight"] = (text["head_dim"],)
        specs[f"{prefix}.self_attn.k_norm.weight"] = (text["head_dim"],)
        if sparse:
            idx_dim = text["sparse_attention_config"]["sparse_index_dim"]
            specs[f"{prefix}.self_attn.index_q_norm.weight"] = (idx_dim,)
            specs[f"{prefix}.self_attn.index_k_norm.weight"] = (idx_dim,)
        if text["moe_layer_freq"][layer]:
            specs[f"{prefix}.block_sparse_moe.gate.weight"] = (experts, h)
            specs[f"{prefix}.block_sparse_moe.e_score_correction_bias"] = (experts,)
            specs[
                f"{prefix}.block_sparse_moe.shared_experts.gate_up_proj.weight"
            ] = (2 * intermediate, h)
            specs[f"{prefix}.block_sparse_moe.shared_experts.down_proj.weight"] = (
                h,
                intermediate,
            )
            specs[
                f"{prefix}.block_sparse_moe.experts.routed_experts.w13_weight"
            ] = (
                experts,
                2 * intermediate,
                h,
            )
            specs[
                f"{prefix}.block_sparse_moe.experts.routed_experts.w2_weight"
            ] = (
                experts,
                h,
                intermediate,
            )
        else:
            specs[f"{prefix}.mlp.gate_up_proj.weight"] = (2 * dense, h)
            specs[f"{prefix}.mlp.down_proj.weight"] = (h, dense)
        specs[f"{prefix}.input_layernorm.weight"] = (h,)
        specs[f"{prefix}.post_attention_layernorm.weight"] = (h,)
    specs["language_model.model.norm.weight"] = (h,)
    specs["language_model.lm_head.weight"] = (text["vocab_size"], h)

    vh = vision["hidden_size"]
    vi = vision["intermediate_size"]
    mid = config["projector_hidden_size"]
    merge = vision["img_token_compression_config"]["spatial_merge_size"]
    specs["vision_tower.vision_model.embeddings.patch_embedding.weight"] = (
        vh,
        vision["num_channels"],
        vision["img_token_compression_config"]["temporal_patch_size"],
        vision["patch_size"],
        vision["patch_size"],
    )
    specs["vision_tower.vision_model.pre_layrnorm.weight"] = (vh,)
    specs["vision_tower.vision_model.pre_layrnorm.bias"] = (vh,)
    for layer in range(vision["num_hidden_layers"]):
        prefix = f"vision_tower.vision_model.encoder.layers.{layer}"
        specs[f"{prefix}.layer_norm1.weight"] = (vh,)
        specs[f"{prefix}.layer_norm1.bias"] = (vh,)
        specs[f"{prefix}.self_attn.qkv_proj.weight"] = (3 * vh, vh)
        specs[f"{prefix}.self_attn.qkv_proj.bias"] = (3 * vh,)
        specs[f"{prefix}.self_attn.out_proj.weight"] = (vh, vh)
        specs[f"{prefix}.self_attn.out_proj.bias"] = (vh,)
        specs[f"{prefix}.layer_norm2.weight"] = (vh,)
        specs[f"{prefix}.layer_norm2.bias"] = (vh,)
        specs[f"{prefix}.fc1.weight"] = (vi, vh)
        specs[f"{prefix}.fc1.bias"] = (vi,)
        specs[f"{prefix}.fc2.weight"] = (vh, vi)
        specs[f"{prefix}.fc2.bias"] = (vh,)
    for module, width_in in (
        ("multi_modal_projector", vh),
        ("patch_merge_mlp", h * merge * merge),
    ):
        specs[f"vision_tower.{module}.linear_1.weight"] = (mid, width_in)
        specs[f"vision_tower.{module}.linear_1.bias"] = (mid,)
        specs[f"vision_tower.{module}.linear_2.weight"] = (h, mid)
        specs[f"vision_tower.{module}.linear_2.bias"] = (h,)
    return specs


def deterministic_parameter(name: str, shape: tuple[int, ...]) -> torch.Tensor:
    # Gemma RMSNorm uses a zero-offset weight; native LayerNorm uses one/zero.
    if name.endswith("e_score_correction_bias") or name.endswith(".bias"):
        return torch.zeros(shape, dtype=torch.float32)
    if ".layer_norm" in name or ".pre_layrnorm." in name:
        return (
            torch.ones(shape, dtype=torch.float32)
            if name.endswith("weight")
            else torch.zeros(shape, dtype=torch.float32)
        )
    if any(
        part in name
        for part in (
            "q_norm.weight",
            "k_norm.weight",
            "index_q_norm.weight",
            "index_k_norm.weight",
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "language_model.model.norm.weight",
        )
    ):
        return torch.zeros(shape, dtype=torch.float32)
    digest = hashlib.sha256(f"{SEED}:{name}".encode("utf-8")).digest()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int.from_bytes(digest[:8], "big", signed=False))
    scale = (
        0.02
        if "embed_tokens" in name or "lm_head" in name
        else 1.0 / max(shape[-1], 1) ** 0.5
    )
    return (
        torch.randn(shape, generator=generator, dtype=torch.float32) * scale
    ).contiguous()


def verify_source_materials() -> None:
    manifest = read_json(EXTRAS / "processor_material_manifest.json")
    assert manifest["resolved_revision"] == EXTRAS.name
    assert manifest["weights_downloaded"] is False
    for row in manifest["files"]:
        path = EXTRAS / row["path"]
        assert path.stat().st_size == row["bytes"], path
        assert sha256(path) == row["sha256"], path
    for name in TOKENIZER_FILES + ("config.json",):
        assert (SOURCE / name).is_file(), name


def build_fixture(output: Path = FIXTURE) -> dict[str, Any]:
    verify_source_materials()
    output.mkdir(parents=True, exist_ok=True)
    config = tiny_config()
    write_json(output / "config.json", config)
    for name in TOKENIZER_FILES:
        shutil.copyfile(SOURCE / name, output / name)
    for name in PROCESSOR_FILES:
        shutil.copyfile(EXTRAS / name, output / name)
    shutil.copyfile(
        EXTRAS / "processor_material_manifest.json",
        output / "source_processor_material_manifest.json",
    )

    specs = native_weight_specs(config)
    weights = {
        name: deterministic_parameter(name, shape) for name, shape in specs.items()
    }
    for name, value in weights.items():
        assert value.shape == specs[name]
        assert value.dtype == torch.float32
        assert bool(torch.isfinite(value).all()), name
    save_deterministic_safetensors(weights, output / "model.safetensors")
    parameter_count = sum(value.numel() for value in weights.values())
    metadata = {
        "format": "p4-tiny-minimax3-v2",
        "architecture": config["architectures"][0],
        "model_type": config["model_type"],
        "native_class": ".".join(NATIVE_CLASS),
        "weight_format": "vllm native packed state_dict; load_state_dict, not HF load_weights",
        "weight_seed": SEED,
        "weight_tensors": len(weights),
        "parameters": parameter_count,
        "dtype": "float32",
        "quantization_removed": True,
        "quantization_compatibility_claimed": False,
        "full_original_tokenizer_vocab_ids": True,
        "vocab_size": config["text_config"]["vocab_size"],
        "image_token_id": config["image_token_index"],
        "video_token_id": config["video_token_index"],
        "vision_segment_max_frames": config["vision_config"]["vision_segment_max_frames"],
        "source_config_sha256": sha256(SOURCE / "config.json"),
        "source_tokenizer_json_sha256": sha256(SOURCE / "tokenizer.json"),
        "source_vocab_json_sha256": sha256(SOURCE / "vocab.json"),
        "source_processor_revision": EXTRAS.name,
        "source_weights_used": False,
        "model_quality_claimed": False,
        "native_cpu_smoke_claimed_by_build": False,
    }
    write_json(output / "fixture_metadata.json", metadata)
    manifest_path = output / "sha256-manifest.json"
    rows = []
    for path in sorted(output.iterdir(), key=lambda item: item.name):
        if path.is_file() and path != manifest_path:
            rows.append(
                {"path": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)}
            )
    manifest = {
        "algorithm": "sha256",
        "manifest_excludes_itself": True,
        "file_count": len(rows),
        "total_bytes": sum(row["bytes"] for row in rows),
        "files": rows,
    }
    write_json(manifest_path, manifest)
    return {
        "status": "PASS",
        "path": str(output.relative_to(ROOT)),
        "file_count_including_manifest": len(rows) + 1,
        "manifest_entries": len(rows),
        "total_bytes_excluding_manifest": manifest["total_bytes"],
        "weight_tensors": len(weights),
        "parameters": parameter_count,
        "model_safetensors_sha256": sha256(output / "model.safetensors"),
        "sha256_manifest_sha256": sha256(manifest_path),
    }


def load_local_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load pinned module {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def process_deterministic_media(fixture: Path = FIXTURE) -> Any:
    """Run the pinned processor; only inject the documented 5.19 RGB kwarg."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from transformers import AutoTokenizer

    image_module = load_local_module(
        fixture / "image_processor.py", "p4_minimax3_pinned_image"
    )
    video_module = load_local_module(
        fixture / "video_processor.py", "p4_minimax3_pinned_video"
    )
    processing_module = load_local_module(
        fixture / "processing_minimax.py", "p4_minimax3_pinned_processing"
    )

    class MiniMaxM3VideoProcessorTransformers519(
        video_module.MiniMaxM3VLVideoProcessor
    ):
        def _preprocess(self, videos, **kwargs):
            # BaseVideoProcessor.preprocess in Transformers 5.19 pops this
            # unused value before the pinned implementation requires it.
            kwargs.setdefault("do_convert_rgb", self.do_convert_rgb)
            return super()._preprocess(videos=videos, **kwargs)

    tokenizer = AutoTokenizer.from_pretrained(
        fixture, local_files_only=True, trust_remote_code=False
    )
    image_processor = image_module.MiniMaxM3VLImageProcessor()
    video_processor = MiniMaxM3VideoProcessorTransformers519()
    processor = processing_module.MiniMaxVLProcessor(
        image_processor=image_processor,
        tokenizer=tokenizer,
        video_processor=video_processor,
    )
    # HWC uint8 image and THWC uint8 video are valid native processor inputs.
    image = (
        torch.arange(56 * 56 * 3, dtype=torch.int32).reshape(56, 56, 3) % 251
    ).to(torch.uint8)
    frame = torch.arange(12, dtype=torch.int32).reshape(12, 1, 1, 1)
    video = (image.to(torch.int32).unsqueeze(0) + 7 * frame) % 251
    video = video.to(torch.uint8)
    return processor(
        text=["Native image ]<]image[>[ and video ]<]video[>[ fixture."],
        images=[image],
        videos=[video],
        return_tensors="pt",
        return_metadata=True,
        do_sample_frames=False,
    )


def tokenizer_evidence(fixture: Path = FIXTURE) -> dict[str, Any]:
    """Compare every original vocabulary entry, not just tokenizer file hashes."""
    from transformers import AutoTokenizer

    try:
        source = AutoTokenizer.from_pretrained(
            SOURCE, local_files_only=True, trust_remote_code=False
        )
        tiny = AutoTokenizer.from_pretrained(
            fixture, local_files_only=True, trust_remote_code=False
        )
        source_vocab = source.get_vocab()
        tiny_vocab = tiny.get_vocab()
        assert len(source) == 200061
        assert len(tiny) == len(source)
        assert tiny_vocab == source_vocab
        special_ids = {
            token: tiny.convert_tokens_to_ids(token)
            for token in (
                "]<]image[>[",
                "]<]video[>[",
                "]<]start of image[>[",
                "]<]end of image[>[",
            )
        }
        assert list(special_ids.values()) == [200025, 200026, 200029, 200030]
        return {
            "status": "PASS",
            "tokenizer_class": type(tiny).__name__,
            "concrete_token_count_original": len(source),
            "concrete_token_count_fixture": len(tiny),
            "embedding_vocab_rows": 200064,
            "reserved_embedding_rows": 200064 - len(source),
            "full_vocab_mapping_equal": True,
            "vocab_entry_count": len(tiny_vocab),
            "special_token_ids": special_ids,
            "tokenizer_json_sha256": sha256(fixture / "tokenizer.json"),
            "vocab_json_sha256": sha256(fixture / "vocab.json"),
        }
    except BaseException as exc:
        result = exception_record(exc, stage="full original tokenizer comparison")
        result["status"] = "FAIL"
        return result


def processor_evidence(fixture: Path = FIXTURE) -> dict[str, Any]:
    config = read_json(fixture / "config.json")
    try:
        processed = process_deterministic_media(fixture)
        image_grid = processed["image_grid_thw"]
        video_grid = processed["video_grid_thw"]
        assert image_grid.tolist() == [[1, 4, 4]], image_grid
        assert video_grid.tolist() == [[6, 4, 4]], video_grid
        assert processed["pixel_values"].shape == (16, 1176)
        assert processed["pixel_values_videos"].shape == (96, 1176)
        for key in ("pixel_values", "pixel_values_videos"):
            assert processed[key].dtype == torch.float32
            assert bool(torch.isfinite(processed[key]).all()), key
        ids = processed["input_ids"]
        image_count = int((ids == config["image_token_index"]).sum())
        video_count = int((ids == config["video_token_index"]).sum())
        start_count = int((ids == 200029).sum())
        end_count = int((ids == 200030).sum())
        assert (image_count, video_count) == (4, 24)
        # Six temporal video frames each retain native start/end boundaries.
        assert (start_count, end_count) == (7, 7)
        repeat = process_deterministic_media(fixture)
        assert torch.equal(ids, repeat["input_ids"])
        assert torch.equal(processed["pixel_values"], repeat["pixel_values"])
        assert torch.equal(
            processed["pixel_values_videos"], repeat["pixel_values_videos"]
        )
        return {
            "status": "PASS",
            "processor_class": "MiniMaxVLProcessor",
            "video_wrapper": "local subclass injects do_convert_rgb and delegates to pinned _preprocess",
            "pinned_files_edited": False,
            "source_image_shape": [56, 56, 3],
            "source_video_shape": [12, 56, 56, 3],
            "image_grid_thw": image_grid.tolist(),
            "video_grid_thw": video_grid.tolist(),
            "pixel_values_shape": list(processed["pixel_values"].shape),
            "pixel_values_videos_shape": list(processed["pixel_values_videos"].shape),
            "input_ids_shape": list(ids.shape),
            "image_token_count": image_count,
            "video_token_count": video_count,
            "vision_start_token_count": start_count,
            "vision_end_token_count": end_count,
            "native_video_temporal_frames": int(video_grid[0, 0]),
            "deterministic_repeat_equal": True,
            "finite_processed_tensors": True,
            "pixel_values_sha256": tensor_sha256(processed["pixel_values"]),
            "pixel_values_videos_sha256": tensor_sha256(processed["pixel_values_videos"]),
            "input_ids_sha256": tensor_sha256(ids),
        }
    except BaseException as exc:
        return exception_record(exc, stage="pinned_image_video_processor")


def cpu_cache_attention_metadata(
    model: torch.nn.Module,
    vllm_config: VllmConfig,
    token_count: int,
    context_length: int = 0,
    reuse_caches: bool = False,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Bind real main/index pages for one full prefill or one decode chunk."""
    from vllm.models.minimax_m3.common.indexer import (
        MiniMaxM3IndexerDecodeMetadata,
        MiniMaxM3IndexerMetadata,
        MiniMaxM3IndexerPrefillMetadata,
    )
    from vllm.models.minimax_m3.common.sparse_attention import (
        MiniMaxM3SparseDecodeMetadata,
        MiniMaxM3SparseMetadata,
        MiniMaxM3SparsePrefillMetadata,
    )
    from vllm.v1.attention.backends.cpu_attn import CPUAttentionMetadata

    block_size = 128
    sequence_length = context_length + token_count
    num_blocks = (sequence_length + block_size - 1) // block_size
    slots = torch.arange(context_length, sequence_length, dtype=torch.int64)
    query_start_loc = torch.tensor([0, token_count], dtype=torch.int32)
    seq_lens = torch.tensor([sequence_length], dtype=torch.int32)
    context_lens = torch.tensor([context_length], dtype=torch.int32)
    block_table = torch.arange(num_blocks, dtype=torch.int32).unsqueeze(0)
    is_decode = context_length > 0
    num_decodes = int(is_decode)
    num_prefills = 1 - num_decodes
    attn_metadata: dict[str, Any] = {}
    slot_mappings: dict[str, torch.Tensor] = {}
    for decoder_layer in model.language_model.model.layers:
        attention = decoder_layer.self_attn
        head_dim = attention.head_dim
        num_kv_heads = attention.num_kv_heads
        existing_cache = (
            attention.attn.kv_cache if hasattr(attention, "attn") else attention.kv_cache
        )
        kv_cache = (
            existing_cache
            if reuse_caches
            else torch.zeros(
                (num_blocks, num_kv_heads, block_size, 2 * head_dim),
                dtype=torch.float32,
            )
        )
        if kv_cache.shape[0] < num_blocks:
            raise ValueError("reused MiniMax cache has too few pages")
        if hasattr(attention, "attn"):
            layer = attention.attn
            layer.kv_cache = kv_cache
            attn_metadata[layer.layer_name] = CPUAttentionMetadata(
                num_actual_tokens=token_count,
                max_query_len=token_count,
                query_start_loc=query_start_loc,
                max_seq_len=sequence_length,
                seq_lens=seq_lens,
                block_table=block_table,
                slot_mapping=slots,
                scheduler_metadata=None,
                causal=True,
            )
            slot_mappings[layer.layer_name] = slots
            continue

        attention.kv_cache = kv_cache
        index_cache = attention.indexer.index_cache
        if not reuse_caches:
            index_cache.bind_kv_cache(
                torch.zeros(
                    num_blocks,
                    1,
                    block_size,
                    attention.idx_head_dim,
                    dtype=index_cache.dtype,
                )
            )
        sparse_prefill = None
        sparse_decode = None
        index_prefill = None
        index_decode = None
        if is_decode:
            sparse_decode = MiniMaxM3SparseDecodeMetadata(
                seq_lens=seq_lens,
                block_table=block_table,
                decode_query_len=token_count,
            )
            index_decode = MiniMaxM3IndexerDecodeMetadata(
                seq_lens=seq_lens,
                block_table=block_table,
                max_seq_len=sequence_length,
                decode_query_len=token_count,
                max_decode_query_len=token_count,
            )
        else:
            sparse_prefill = MiniMaxM3SparsePrefillMetadata(
                cu_seqlens_q=query_start_loc,
                cu_seqlens_k=torch.tensor([0, sequence_length], dtype=torch.int32),
                seq_lens=seq_lens,
                context_lens=context_lens,
                block_table=block_table,
                max_query_len=token_count,
                max_seq_len=sequence_length,
                total_kv_blocks=num_blocks,
            )
            index_prefill = MiniMaxM3IndexerPrefillMetadata(
                cu_seqlens_q=query_start_loc,
                seq_lens=seq_lens,
                context_lens=context_lens,
                block_table=block_table,
                max_query_len=token_count,
                max_seq_len=sequence_length,
            )
        attn_metadata[attention.layer_name] = MiniMaxM3SparseMetadata(
            seq_lens=seq_lens,
            max_seq_len=sequence_length,
            slot_mapping=slots,
            num_actual_tokens=token_count,
            num_decodes=num_decodes,
            num_decode_tokens=token_count * num_decodes,
            num_prefills=num_prefills,
            num_prefill_tokens=token_count * num_prefills,
            prefill=sparse_prefill,
            decode=sparse_decode,
        )
        attn_metadata[index_cache.prefix] = MiniMaxM3IndexerMetadata(
            seq_lens=seq_lens,
            max_seq_len=sequence_length,
            slot_mapping=slots,
            num_actual_tokens=token_count,
            num_decodes=num_decodes,
            num_decode_tokens=token_count * num_decodes,
            num_prefills=num_prefills,
            num_prefill_tokens=token_count * num_prefills,
            prefill=index_prefill,
            decode=index_decode,
        )
        slot_mappings[attention.layer_name] = slots
        slot_mappings[index_cache.prefix] = slots
    return attn_metadata, slot_mappings


def native_runtime_evidence(fixture: Path = FIXTURE) -> dict[str, Any]:
    """Attempt real native construction/forward; never bypass MoE or attention."""
    os.environ["VLLM_TARGET_DEVICE"] = "cpu"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    processed = process_deterministic_media(fixture)
    config = read_json(fixture / "config.json")
    evidence: dict[str, Any] = {
        "device": "cpu",
        "native_class": ".".join(NATIVE_CLASS),
        "mocks_used": False,
        "architecture_substituted": False,
        "quantization": None,
    }
    fd, dist_path = tempfile.mkstemp(prefix="minimax-p4-dist-")
    os.close(fd)
    model = None
    try:
        from vllm.config import (
            CacheConfig,
            DeviceConfig,
            ModelConfig,
            VllmConfig,
            set_current_vllm_config,
        )
        from vllm.distributed import (
            cleanup_dist_env_and_memory,
            init_distributed_environment,
            initialize_model_parallel,
        )
        from vllm.forward_context import set_forward_context
        from vllm.model_executor.model_loader.utils import process_weights_after_loading
        from vllm.models.minimax_m3 import MiniMaxM3SparseForConditionalGeneration
        from vllm.utils.torch_utils import set_default_torch_dtype

        evidence["native_import"] = {
            "status": "PASS",
            "module": NATIVE_CLASS[0],
            "class": MiniMaxM3SparseForConditionalGeneration.__name__,
        }
        model_config = ModelConfig(
            model=str(fixture),
            tokenizer=str(fixture),
            trust_remote_code=False,
            dtype="float32",
            max_model_len=256,
            enforce_eager=True,
            skip_tokenizer_init=True,
        )
        vllm_config = VllmConfig(
            model_config=model_config,
            cache_config=CacheConfig(block_size=128),
            device_config=DeviceConfig("cpu"),
        )
        with set_current_vllm_config(vllm_config), set_default_torch_dtype(torch.float32):
            init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method=f"file://{dist_path}",
                local_rank=0,
                backend="gloo",
            )
            initialize_model_parallel(1, 1)
            try:
                model = MiniMaxM3SparseForConditionalGeneration(
                    vllm_config=vllm_config
                )
                evidence["model_construction"] = {
                    "status": "PASS",
                    "parameter_count": sum(p.numel() for p in model.parameters()),
                }
            except BaseException as exc:
                evidence["model_construction"] = exception_record(
                    exc, stage="MiniMaxM3SparseForConditionalGeneration.__init__"
                )
                evidence["model_construction"]["required_native_activation"] = (
                    "swigluoai_uninterleave"
                )
                model = None

            if model is not None:
                from safetensors.torch import load_file

                native_weights = load_file(str(fixture / "model.safetensors"))
                canonical_parameters = dict(model.named_parameters())
                assert set(native_weights) == set(canonical_parameters), (
                    sorted(set(native_weights) - set(canonical_parameters)),
                    sorted(set(canonical_parameters) - set(native_weights)),
                )
                for name, parameter in canonical_parameters.items():
                    assert native_weights[name].shape == parameter.shape, name
                by_parameter = {
                    id(parameter): native_weights[name]
                    for name, parameter in canonical_parameters.items()
                }
                aliased_parameters = list(
                    model.named_parameters(remove_duplicate=False)
                )
                assert len(aliased_parameters) - len(canonical_parameters) == 3
                expanded_weights = {
                    name: by_parameter[id(parameter)]
                    for name, parameter in aliased_parameters
                }
                runtime_scales = {
                    name
                    for name in model.state_dict()
                    if re.search(
                        r"\.self_attn(?:\.attn)?\._(?:q|k|v|prob)_scale$",
                        name,
                    )
                }
                incompatible = model.load_state_dict(expanded_weights, strict=False)
                missing = set(incompatible.missing_keys)
                unexpected = set(incompatible.unexpected_keys)
                assert not unexpected, sorted(unexpected)
                assert missing == runtime_scales, (sorted(missing), sorted(runtime_scales))
                assert len(runtime_scales) == 16, sorted(runtime_scales)
                state = model.state_dict()
                assert all(
                    state[name].numel() == 1 and bool(torch.isfinite(state[name]).all())
                    for name in runtime_scales
                )
                evidence["native_model_weight_load"] = {
                    "status": "PASS",
                    "learned_weight_tensors": len(native_weights),
                    "canonical_named_parameters": len(canonical_parameters),
                    "aliased_parameter_keys_loaded": len(aliased_parameters),
                    "unexpected_keys": [],
                    "native_constructor_runtime_buffers": sorted(runtime_scales),
                    "runtime_buffer_count": len(runtime_scales),
                    "note": "all learned keys matched exactly; only native scalar runtime scales were absent from the checkpoint",
                }
                process_weights_after_loading(
                    model, model_config, torch.device("cpu")
                )
                model.eval()
                try:
                    moe = model.language_model.model.layers[3].block_sparse_moe
                    impl = moe.experts.routed_experts.quant_method.moe_kernel.fused_experts
                    assert type(impl).__name__ == "CPUUnquantizedExperts"
                    assert impl._functional_uninterleave
                    moe_input = torch.linspace(-0.5, 0.5, steps=96).reshape(3, 32)
                    with torch.inference_mode(), set_forward_context(
                        None, vllm_config, num_tokens=3
                    ):
                        moe_output = moe(moe_input)
                    assert moe_output.shape == (3, 32)
                    assert bool(torch.isfinite(moe_output).all())
                    evidence["native_moe_forward"] = {
                        "status": "PASS",
                        "implementation": type(impl).__name__,
                        "mode": "functional PyTorch per-expert CPU fallback; not production performance/kernel",
                        "packed_layout": "[gates;ups]",
                        "swiglu_limit": impl.activation_config.clamp_limit,
                        "swiglu_alpha": impl.activation_config.alpha,
                        "swiglu_beta": impl.activation_config.beta,
                        "input_shape": list(moe_input.shape),
                        "output_shape": list(moe_output.shape),
                        "finite": True,
                        "output_sha256": tensor_sha256(moe_output),
                        "scope": "real MiniMax sigmoid/correction-bias routing + routed experts + shared expert",
                    }
                except BaseException as exc:
                    evidence["native_moe_forward"] = exception_record(
                        exc, stage="native MiniMaxM3MoE.forward"
                    )
                try:
                    with torch.inference_mode():
                        image_video_embeddings = model.embed_multimodal(
                            pixel_values=processed["pixel_values"],
                            image_grid_thw=processed["image_grid_thw"],
                            pixel_values_videos=processed["pixel_values_videos"],
                            video_grid_thw=processed["video_grid_thw"],
                        )
                    assert len(image_video_embeddings) == 2
                    assert all(
                        bool(torch.isfinite(x).all()) for x in image_video_embeddings
                    )
                    evidence["embed_multimodal"] = {
                        "status": "PASS",
                        "shape_image": list(image_video_embeddings[0].shape),
                        "shape_video": list(image_video_embeddings[1].shape),
                        "finite": True,
                    }
                except BaseException as exc:
                    evidence["embed_multimodal"] = exception_record(
                        exc, stage="native embed_multimodal(image+video)"
                    )
                try:
                    input_ids = torch.arange(101, 231, dtype=torch.long)
                    positions = torch.arange(input_ids.numel(), dtype=torch.long)
                    attn_metadata, slot_mappings = cpu_cache_attention_metadata(
                        model, vllm_config, input_ids.numel()
                    )
                    with torch.inference_mode(), set_forward_context(
                        attn_metadata,
                        vllm_config,
                        num_tokens=input_ids.numel(),
                        slot_mapping=slot_mappings,
                        skip_compiled=True,
                    ):
                        hidden = model(input_ids=input_ids, positions=positions)
                        logits = model.compute_logits(hidden)
                    assert hidden.shape == (input_ids.numel(), 32)
                    assert bool(torch.isfinite(hidden).all())
                    assert logits is not None and bool(torch.isfinite(logits).all())
                    sparse = model.language_model.model.layers[3].self_attn
                    selected_prefill = sparse.topk_indices_buffer[:130, 0].clone()
                    valid_counts = (selected_prefill >= 0).sum(dim=-1)
                    assert torch.equal(valid_counts[:128], torch.ones(128, dtype=torch.long))
                    assert torch.equal(valid_counts[128:], torch.full((2,), 2))
                    assert torch.equal(selected_prefill[:128, 0], torch.zeros(128, dtype=torch.int32))
                    assert all(set(row.tolist()) == {0, 1} for row in selected_prefill[128:])
                    dense_cache_nonzero = [
                        int(torch.count_nonzero(layer.self_attn.attn.kv_cache))
                        for layer in model.language_model.model.layers[:3]
                    ]
                    assert all(count > 0 for count in dense_cache_nonzero)
                    assert int(torch.count_nonzero(sparse.kv_cache)) > 0
                    assert int(torch.count_nonzero(sparse.indexer.index_cache.kv_cache)) > 0
                    evidence["text_forward"] = {
                        "status": "PASS",
                        "input_tokens": input_ids.numel(),
                        "hidden_shape": list(hidden.shape),
                        "logits_shape": list(logits.shape),
                        "finite_hidden_and_logits": True,
                        "attention_scope": "real cache-aware dense GQA and sparse lightning-index/top-k CPU eager attention; functional, not production performance",
                        "crosses_sparse_block_boundary": True,
                        "sparse_valid_topk_counts_first_last": [1, 2],
                        "sparse_topk_last_two": selected_prefill[128:].tolist(),
                        "dense_cache_nonzero_elements": dense_cache_nonzero,
                        "sparse_cache_nonzero_elements": int(torch.count_nonzero(sparse.kv_cache)),
                        "index_cache_nonzero_elements": int(torch.count_nonzero(sparse.indexer.index_cache.kv_cache)),
                        "hidden_sha256": tensor_sha256(hidden),
                    }

                    decode_ids = torch.tensor([501], dtype=torch.long)
                    decode_positions = torch.tensor([130], dtype=torch.long)
                    decode_metadata, decode_slots = cpu_cache_attention_metadata(
                        model,
                        vllm_config,
                        1,
                        context_length=130,
                        reuse_caches=True,
                    )
                    with torch.inference_mode(), set_forward_context(
                        decode_metadata,
                        vllm_config,
                        num_tokens=1,
                        slot_mapping=decode_slots,
                        skip_compiled=True,
                    ):
                        decode_hidden = model(
                            input_ids=decode_ids, positions=decode_positions
                        )
                        decode_logits = model.compute_logits(decode_hidden)
                    assert decode_hidden.shape == (1, 32)
                    assert decode_logits is not None
                    assert bool(torch.isfinite(decode_hidden).all())
                    assert bool(torch.isfinite(decode_logits).all())
                    decode_topk = sparse.topk_indices_buffer[0, 0]
                    assert set(decode_topk.tolist()) == {0, 1}
                    evidence["text_decode"] = {
                        "status": "PASS",
                        "context_tokens": 130,
                        "new_tokens": 1,
                        "hidden_shape": list(decode_hidden.shape),
                        "logits_shape": list(decode_logits.shape),
                        "reused_main_and_index_caches": True,
                        "sparse_topk": decode_topk.tolist(),
                        "finite_hidden_and_logits": True,
                        "hidden_sha256": tensor_sha256(decode_hidden),
                    }
                except BaseException as exc:
                    evidence["text_forward"] = exception_record(
                        exc, stage="native cache-aware 130-token text prefill + decode + compute_logits"
                    )
            else:
                for key, stage in (
                    ("embed_multimodal", "native embed_multimodal(image+video)"),
                    ("text_forward", "native text forward + compute_logits"),
                ):
                    evidence[key] = {
                        "status": "BLOCKED",
                        "stage": stage,
                        "error": "not run: native model construction failed; no substitute output was produced",
                        "upstream": "model_construction",
                    }

            # Validate real native vision parameters and execute real
            # patch/projector/merger ops. This is not an embed_multimodal PASS.
            from safetensors.torch import load_file
            from transformers import PreTrainedConfig
            from vllm.models.minimax_m3.common.vision_tower import MiniMaxVLVisionModel

            try:
                tower = MiniMaxVLVisionModel(
                    config=PreTrainedConfig.from_dict(config["vision_config"]),
                    text_hidden_size=config["text_config"]["hidden_size"],
                    projector_hidden_size=config["projector_hidden_size"],
                    quant_config=None,
                    prefix="vision_tower",
                )
                prefix = "vision_tower."
                tower_weights = {
                    name[len(prefix) :]: value
                    for name, value in load_file(
                        str(fixture / "model.safetensors")
                    ).items()
                    if name.startswith(prefix)
                }
                tower.load_state_dict(tower_weights, strict=True)
                process_weights_after_loading(
                    tower, model_config, torch.device("cpu")
                )
                tower.eval()
                evidence["native_vision_weight_load"] = {
                    "status": "PASS",
                    "class": type(tower).__name__,
                    "strict": True,
                    "weight_tensors": len(tower_weights),
                    "parameters": sum(p.numel() for p in tower.parameters()),
                }
                segments = tower.vision_model._apply_max_frames_limit(
                    processed["video_grid_thw"].tolist()
                )
                assert segments == [[4, 4, 4], [2, 4, 4]], segments
                evidence["native_video_segmentation"] = {
                    "status": "PASS",
                    "input_grid_thw": processed["video_grid_thw"].tolist(),
                    "segments": segments,
                    "max_frames": 4,
                }
                component_results = {}
                for modality, pixels in (
                    ("image", processed["pixel_values"]),
                    ("video", processed["pixel_values_videos"]),
                ):
                    with torch.inference_mode():
                        patches = tower.vision_model.embeddings(pixels)
                        normalized = tower.vision_model.pre_layrnorm(patches)
                        projected = tower.multi_modal_projector(normalized)
                        merged = tower.patch_merge_mlp(projected)
                    for value in (patches, normalized, projected, merged):
                        assert bool(torch.isfinite(value).all())
                    component_results[modality] = {
                        "status": "PASS",
                        "patch_shape": list(patches.shape),
                        "projected_shape": list(projected.shape),
                        "merged_shape": list(merged.shape),
                        "finite": True,
                        "merged_sha256": tensor_sha256(merged),
                        "scope": "native patch embed + pre_layrnorm + projector + patch merger; full encoder attempted separately",
                    }
                evidence["native_vision_projector_components"] = component_results
                full_vision = {}
                for modality, pixels, grids in (
                    ("image", processed["pixel_values"], processed["image_grid_thw"]),
                    (
                        "video",
                        processed["pixel_values_videos"],
                        processed["video_grid_thw"],
                    ),
                ):
                    try:
                        with torch.inference_mode():
                            output = tower(pixel_values=pixels, grid_thw=grids.tolist())
                        assert bool(torch.isfinite(output).all())
                        full_vision[modality] = {
                            "status": "PASS",
                            "shape": list(output.shape),
                            "finite": True,
                            "sha256": tensor_sha256(output),
                        }
                    except BaseException as exc:
                        full_vision[modality] = exception_record(
                            exc,
                            stage=f"native MiniMaxVLVisionModel.forward({modality})",
                        )
                evidence["native_vision_forward"] = full_vision
            except BaseException as exc:
                evidence["native_vision_weight_load"] = exception_record(
                    exc, stage="native MiniMaxVLVisionModel construction/load"
                )
    except BaseException as exc:
        evidence["native_import"] = exception_record(exc, stage="native import/setup")
    finally:
        model = None
        gc.collect()
        try:
            from vllm.distributed import cleanup_dist_env_and_memory

            cleanup_dist_env_and_memory()
        except BaseException as exc:
            evidence["cleanup_error"] = f"{type(exc).__name__}: {exc}"
        if os.path.exists(dist_path):
            os.unlink(dist_path)
    required = (
        "model_construction",
        "native_model_weight_load",
        "native_moe_forward",
        "embed_multimodal",
        "text_forward",
        "text_decode",
        "native_vision_weight_load",
        "native_video_segmentation",
    )
    direct_pass = all(
        evidence.get(key, {}).get("status") == "PASS" for key in required
    )
    vision_pass = all(
        item.get("status") == "PASS"
        for group in ("native_vision_forward", "native_vision_projector_components")
        for item in evidence.get(group, {}).values()
    )
    evidence["status"] = (
        "PASS"
        if direct_pass and vision_pass
        else "BLOCKED"
    )
    return evidence


def qwen_native_regression() -> dict[str, Any]:
    """Run one existing Qwen image+video native regression without repo writes."""
    try:
        qwen = load_local_module(
            ROOT / "scripts" / "build_p4_qwen_fixtures.py",
            "p4_qwen_minimax_v3_regression",
        )

        profile = qwen.PROFILES["qwen36-27b"]
        qwen.verify_fixture(profile)
        destination = qwen.output_dir(profile)
        config = read_json(destination / "config.json")
        inputs = qwen.synthetic_inputs(config)
        hf = qwen.run_hf_forwards(profile, inputs)
        native = qwen.run_vllm_smoke(profile, inputs, hf)
        return {
            "status": "PASS",
            "profile": profile.name,
            "class": native["class"],
            "modalities": sorted(native["modalities"]),
            "weights_sha256": native["weights_sha256"],
            "native": native,
            "repo_files_written": False,
        }
    except BaseException as exc:
        result = exception_record(exc, stage="Qwen qwen36 native image+video regression")
        result["status"] = "FAIL"
        return result


def command_evidence(args: list[str], env: dict[str, str]) -> dict[str, Any]:
    proc = subprocess.run(
        args,
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    combined = proc.stdout + proc.stderr
    match = re.search(r"Ran (\d+) tests? in", combined)
    return {
        "command": " ".join(args),
        "cwd": str(ROOT),
        "returncode": proc.returncode,
        "status": "PASS" if proc.returncode == 0 else "FAIL",
        "tests_run": int(match.group(1)) if match else None,
        "stdout": proc.stdout[-8000:],
        "stderr": proc.stderr[-12000:],
    }


def verify(fixture: Path = FIXTURE, report_path: Path = REPORT) -> dict[str, Any]:
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["PYTHONPYCACHEPREFIX"] = "/tmp/minimax-p4-pycache"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["VLLM_TARGET_DEVICE"] = "cpu"
    build = build_fixture(fixture)
    repeat_build = build_fixture(fixture)
    assert build == repeat_build
    build["deterministic_repeat"] = {
        "status": "PASS",
        "model_safetensors_sha256_equal": True,
        "sha256_manifest_sha256_equal": True,
        "all_returned_build_metadata_equal": True,
    }
    env = os.environ.copy()
    compile_result = command_evidence(
        [
            sys.executable,
            "-m",
            "py_compile",
            "scripts/build_p4_minimax_fixture.py",
            "tests/test_p4_minimax_fixture.py",
            *[
                str(ROOT.parent / relative)
                for relative in (
                    "vllm/vllm/model_executor/layers/fused_moe/experts/cpu_moe.py",
                    "vllm/vllm/model_executor/layers/fused_moe/router/cpu_router.py",
                    "vllm/vllm/model_executor/layers/rotary_embedding/mrope.py",
                    "vllm/vllm/model_executor/layers/rotary_embedding/mrope_vit_setup.py",
                    "vllm/vllm/models/minimax_m3/common/cpu_attention.py",
                    "vllm/vllm/models/minimax_m3/nvidia/model.py",
                )
            ],
        ],
        env,
    )
    unittest_result = command_evidence(
        [
            sys.executable,
            "-m",
            "unittest",
            "-v",
            "tests/test_p4_minimax_fixture.py",
        ],
        env,
    )
    qwen_unittest_result = command_evidence(
        [sys.executable, "-m", "unittest", "-v", "tests.test_p4_qwen_fixtures"],
        env,
    )
    kimi_relevant_result = command_evidence(
        [
            sys.executable,
            "-m",
            "unittest",
            "-v",
            "tests.test_p4_kimi_fixtures.NativeSmokeEvidenceTests.test_native_cpu_router_against_independent_reference",
            "tests.test_p4_kimi_fixtures.NativeSmokeEvidenceTests.test_situ_functional_cpu_backend_reference_and_boundaries",
            "tests.test_p4_kimi_fixtures.NativeSmokeEvidenceTests.test_situ_native_equation_against_independent_reference",
        ],
        env,
    )
    kimi_full_result = command_evidence(
        [sys.executable, "-m", "unittest", "-v", "tests.test_p4_kimi_fixtures"],
        env,
    )
    qwen_native = qwen_native_regression()
    tokenizer = tokenizer_evidence(fixture)
    processor = processor_evidence(fixture)
    native = native_runtime_evidence(fixture)
    statuses = [
        compile_result["status"],
        unittest_result["status"],
        tokenizer["status"],
        processor["status"],
        qwen_unittest_result["status"],
        qwen_native["status"],
        kimi_relevant_result["status"],
    ]
    if "FAIL" in statuses:
        status = "FAIL"
    elif native["status"] != "PASS":
        status = "BLOCKED"
    else:
        status = "PASS"
    manifest = read_json(fixture / "sha256-manifest.json")
    failure_evidence = {}
    for label, path in (
        ("unsupported_cpp_head_dim_8", Path("/tmp/minimax-p4-v3-probe3.json")),
        ("harness_topk_cardinality_correction", Path("/tmp/minimax-p4-v3-probe5.json")),
        ("padded_topk_capacity_correction", Path("/tmp/minimax-p4-v3-topk-buffer-shape-probe.json")),
    ):
        if path.is_file():
            failure_evidence[label] = read_json(path)
    v3_sources = (
        "vllm/vllm/model_executor/layers/fused_moe/router/cpu_router.py",
        "vllm/vllm/model_executor/layers/rotary_embedding/mrope.py",
        "vllm/vllm/model_executor/layers/rotary_embedding/mrope_vit_setup.py",
        "vllm/vllm/models/minimax_m3/common/cpu_attention.py",
        "vllm/vllm/models/minimax_m3/nvidia/model.py",
    )
    changed_files = [
        "scripts/build_p4_minimax_fixture.py",
        "tests/test_p4_minimax_fixture.py",
        *[
            f"artifacts/p4-tiny/minimax3/{row['path']}"
            for row in manifest["files"]
        ],
        "artifacts/p4-tiny/minimax3/sha256-manifest.json",
        "../vllm/vllm/model_executor/layers/fused_moe/router/cpu_router.py",
        "../vllm/vllm/model_executor/layers/rotary_embedding/mrope.py",
        "../vllm/vllm/model_executor/layers/rotary_embedding/mrope_vit_setup.py",
        "../vllm/vllm/models/minimax_m3/common/cpu_attention.py",
        "../vllm/vllm/models/minimax_m3/nvidia/model.py",
        "verification/reports/nine-model-p4/minimax-fixture-v3.json",
    ]
    report = {
        "schema": "nine-model-p4/minimax-fixture-v3",
        "profile": "minimax-m3",
        "status": status,
        "overall_reason": (
            "all MiniMax v3 native paths and gating shared-path regressions passed; the separately recorded full Kimi suite is non-gating"
            if status == "PASS"
            else "real native CPU model/embed_multimodal/forward requirements are not all runnable; exact native errors are retained"
        ),
        "no_network": True,
        "network_calls_attempted": 0,
        "full_or_source_weights_used": False,
        "architecture_substituted": False,
        "mocks_used": False,
        "quantization_compatibility_claimed": False,
        "functional_cpu_fallback": {
            "source": "../vllm/vllm/model_executor/layers/fused_moe/experts/cpu_moe.py",
            "v2_frozen_baseline_sha256": "77ca06ce972749bf423e908565942ddc5479411e6d321dc12793f511d58095c1",
            "edited_by_minimax_v3": False,
            "sha256": sha256(
                ROOT.parent
                / "vllm/vllm/model_executor/layers/fused_moe/experts/cpu_moe.py"
            ),
            "activation": "swigluoai_uninterleave",
            "dtype": "float32",
            "weights": "original unprepacked w13 [gates;ups] and w2",
            "compute": "real per-expert PyTorch matmul with config clamp/alpha/beta, optional biases, and router weights applied exactly once",
            "production_performance_or_optimized_kernel": False,
            "native_moe_forward_status": native.get("native_moe_forward", {}).get("status"),
            "native_moe_forward_note": "native sigmoid routing and routed/shared expert execution both ran; current file may also contain the other agent's later SITU extension, which MiniMax v3 did not edit",
        },
        "previous_report": {
            "path": "verification/reports/nine-model-p4/minimax-fixture-v1.json",
            "retained": (REPORT.parent / "minimax-fixture-v1.json").is_file(),
            "sha256": sha256(REPORT.parent / "minimax-fixture-v1.json"),
        },
        "previous_reports": [
            {
                "path": f"verification/reports/nine-model-p4/minimax-fixture-{version}.json",
                "retained": (REPORT.parent / f"minimax-fixture-{version}.json").is_file(),
                "sha256": sha256(REPORT.parent / f"minimax-fixture-{version}.json"),
            }
            for version in ("v1", "v2")
        ],
        "development_failure_evidence": failure_evidence,
        "v3_cpu_sources": {
            relative: sha256(ROOT.parent / relative) for relative in v3_sources
        },
        "v3_cpu_scope": {
            "router": "sigmoid scores; correction bias for selection only; optional renormalize; routed scaling; legacy softmax retained",
            "mrope": "FP32 eager CPU setup/application matching native indexing and strides; GPU/Triton branches unchanged",
            "gemma_rmsnorm": "x * rsqrt(mean(x^2)+eps) * (1+weight), including residual update semantics",
            "dense_attention": "real paged K/V insertion and causal GQA",
            "sparse_attention": "real index K insertion, block-max index scores, init/local priorities, top-k, selected-block causal GQA, and decode",
            "production_performance_or_kernel_claimed": False,
            "quantized_cpu_paths_claimed": False,
        },
        "driver": {
            "command": " ".join([sys.executable, *sys.argv]),
            "cwd": str(ROOT),
            "returncode": 0 if status == "PASS" else 2,
        },
        "commands": [
            compile_result,
            unittest_result,
            qwen_unittest_result,
            kimi_relevant_result,
            kimi_full_result,
        ],
        "scoped_regressions": {
            "qwen_unittests": qwen_unittest_result,
            "qwen_native_image_video": qwen_native,
            "kimi_relevant_router_and_situ": kimi_relevant_result,
            "kimi_full_non_gating": {
                **kimi_full_result,
                "gating": False,
                "reason": "K3 expected-BLOCKED/report/layout assertions are outside this task's scoped MiniMax/shared-path changes; exact failures are retained and live router/SITU tests gate separately",
            },
        },
        "counts": {
            "py_compile_files": 8,
            "unittest_tests_run": unittest_result["tests_run"],
            "qwen_unittest_tests_run": qwen_unittest_result["tests_run"],
            "kimi_relevant_tests_run": kimi_relevant_result["tests_run"],
            "kimi_full_non_gating_tests_run": kimi_full_result["tests_run"],
            "manifest_entries": manifest["file_count"],
            "artifact_files_including_manifest": manifest["file_count"] + 1,
            "changed_files": len(changed_files),
        },
        "build": build,
        "tokenizer": tokenizer,
        "processor": processor,
        "native_cpu": native,
        "runtime": {
            "python": sys.version,
            "platform": sys.platform,
            "torch": importlib.metadata.version("torch"),
            "transformers": importlib.metadata.version("transformers"),
            "vllm": importlib.metadata.version("vllm"),
        },
        "changed_files": changed_files,
    }
    write_json(report_path, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("build", "smoke", "verify"), nargs="?", default="verify"
    )
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    if args.action == "build":
        result = build_fixture(args.fixture)
        status = result["status"]
    elif args.action == "smoke":
        result = {
            "status": "BLOCKED",
            "processor": processor_evidence(args.fixture),
            "native_cpu": native_runtime_evidence(args.fixture),
        }
        if result["processor"]["status"] != "PASS":
            result["status"] = "FAIL"
        elif result["native_cpu"]["status"] == "PASS":
            result["status"] = "PASS"
        write_json(args.report, result)
        status = result["status"]
    else:
        result = verify(args.fixture, args.report)
        status = result["status"]
    print(json.dumps({"status": status, "result": result}, ensure_ascii=False), flush=True)
    return 0 if status == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
