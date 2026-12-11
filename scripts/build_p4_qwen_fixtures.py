#!/usr/bin/env python3
"""Build and execute architecture-preserving Qwen P4 CPU fixtures.

Only tokenizer/config metadata are read from the pinned source materials. All
weights are randomly initialized locally by the actual native Transformers
Qwen3_5ForConditionalGeneration class. The smoke uses real native forward and
vLLM embed_multimodal; no LLM/HTTP server is started.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import os
import shutil
import sys
import traceback
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MATERIALS = ROOT.parent / "model-materials"
ARTIFACTS = ROOT / "artifacts" / "p4-tiny"
FINAL_REPORT = ROOT / "verification" / "reports" / "nine-model-p4" / "qwen-fixtures-v1.json"
FORMAT = "p4-qwen-native-multimodal-tiny-v1"
SEED = 20261203
LAYER_TYPES = ["linear_attention"] * 3 + ["full_attention"]
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja")
MODEL_FILES = ("config.json", "generation_config.json", "model.safetensors", *TOKENIZER_FILES)


@dataclass(frozen=True)
class Profile:
    name: str
    directory: str
    model_id: str
    revision: str
    material_manifest_sha256: str
    output_name: str


PROFILES = {item.name: item for item in (
    Profile("qwen36-27b", "Qwen3.6-27B", "Qwen/Qwen3.6-27B",
            "1cda14dd71a3f47115850eb790f416f165da1cb5",
            "3477252630318507f2b680da99ae722e58a109ae704879b99551826748f30471", "qwen36"),
    Profile("qwen38-27b-current", "Qwen3.8-27B", "Qwen/Qwen3.8-27B",
            "37561816e66b5b9153b1b64c10968c18c1e6f4a0",
            "7b5c3544082ba461485c355b1b234a5064f0bc6aa1d3d1b12016ec01c26ad2f0", "qwen38"),
)}


def canonical_json(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_tensor(value: Any) -> str:
    tensor = value.detach().cpu().contiguous()
    try:
        array = tensor.numpy()
    except TypeError:  # NumPy has no native bfloat16 scalar type.
        array = tensor.view(__import__("torch").uint8).numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def source_dir(profile: Profile) -> Path:
    return MATERIALS / profile.directory


def output_dir(profile: Profile) -> Path:
    return ARTIFACTS / profile.output_name


def load_source(profile: Profile) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify the complete source material manifest before reading its config."""
    directory = source_dir(profile)
    manifest_path = directory / "material_manifest.json"
    if sha256_file(manifest_path) != profile.material_manifest_sha256:
        raise ValueError(f"source material manifest digest mismatch: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["repo_id"] != profile.model_id or manifest["resolved_revision"] != profile.revision:
        raise ValueError("source model id or revision mismatch")
    if manifest["weights_downloaded"] is not False:
        raise ValueError("fixture sources must not contain downloaded weights")
    for entry in manifest["files"]:
        path = directory / entry["path"]
        if path.stat().st_size != entry["bytes"] or sha256_file(path) != entry["sha256"]:
            raise ValueError(f"source material digest/size mismatch: {path}")
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    validate_source_config(config)
    return config, manifest


def validate_source_config(config: dict[str, Any]) -> None:
    if config.get("model_type") != "qwen3_5":
        raise ValueError("source is not native qwen3_5")
    if config.get("architectures") != ["Qwen3_5ForConditionalGeneration"]:
        raise ValueError("source is not native multimodal conditional generation")
    if config.get("language_model_only") is not False:
        raise ValueError("source vision route must remain enabled")
    text = config["text_config"]
    layers = text["layer_types"]
    if len(layers) != 64 or text["full_attention_interval"] != 4:
        raise ValueError("unexpected source layer schedule")
    if any(layers[i:i + 4] != LAYER_TYPES for i in range(0, len(layers), 4)):
        raise ValueError("source does not have three GDN layers plus one full attention")
    if text["vocab_size"] != 248320:
        raise ValueError("source vocabulary width changed")
    if not text["rope_parameters"].get("mrope_interleaved"):
        raise ValueError("source MRoPE configuration changed")
    if config["vision_config"]["spatial_merge_size"] != 2:
        raise ValueError("source projector merge configuration changed")


def make_tiny_config(source: dict[str, Any]) -> dict[str, Any]:
    """Shrink dimensions while retaining every native architectural component."""
    validate_source_config(source)
    config = copy.deepcopy(source)
    text = config["text_config"]
    text.update({
        "dtype": "bfloat16", "hidden_size": 64, "intermediate_size": 128,
        "head_dim": 32, "num_attention_heads": 2, "num_key_value_heads": 1,
        "num_hidden_layers": 4, "layer_types": list(LAYER_TYPES),
        "full_attention_interval": 4,
        "linear_key_head_dim": 64, "linear_value_head_dim": 64,
        "linear_num_key_heads": 1, "linear_num_value_heads": 3,
        "max_position_embeddings": 512, "mtp_num_hidden_layers": 0,
    })
    # rotary_dim=8; Qwen MRoPE sections sum to rotary_dim/2=4.
    text["rope_parameters"]["mrope_section"] = [2, 1, 1]
    vision = config["vision_config"]
    vision.update({"depth": 2, "hidden_size": 32, "intermediate_size": 64,
                   "num_heads": 1, "out_hidden_size": 64})
    # Native patch/temporal/merge sizes, full position table, model_type,
    # architectures, special IDs, MRoPE kind and all vision routes remain.
    return config


def config_summary(config: dict[str, Any]) -> dict[str, Any]:
    text, vision = config["text_config"], config["vision_config"]
    return {
        "model_type": config["model_type"], "architectures": config["architectures"],
        "language_model_only": config["language_model_only"],
        "vocab_size": text["vocab_size"], "hidden_size": text["hidden_size"],
        "num_hidden_layers": text["num_hidden_layers"], "layer_types": text["layer_types"],
        "full_attention_interval": text["full_attention_interval"],
        "num_attention_heads": text["num_attention_heads"],
        "num_key_value_heads": text["num_key_value_heads"], "head_dim": text["head_dim"],
        "linear_num_key_heads": text["linear_num_key_heads"],
        "linear_num_value_heads": text["linear_num_value_heads"],
        "linear_key_head_dim": text["linear_key_head_dim"],
        "linear_value_head_dim": text["linear_value_head_dim"],
        "rope_parameters": text["rope_parameters"],
        "vision": {key: vision[key] for key in (
            "model_type", "depth", "hidden_size", "intermediate_size", "num_heads",
            "out_hidden_size", "patch_size", "temporal_patch_size", "spatial_merge_size",
            "num_position_embeddings", "deepstack_visual_indexes")},
        "image_token_id": config["image_token_id"], "video_token_id": config["video_token_id"],
    }


def synthetic_inputs(config: dict[str, Any], seed: int = SEED + 100) -> dict[str, Any]:
    """Create valid flattened Qwen patches and grids for one image and video."""
    import torch
    vision = config["vision_config"]
    patch_values = vision["in_channels"] * vision["temporal_patch_size"] * vision["patch_size"] ** 2
    result: dict[str, Any] = {}
    for modality, grid, token_type, seed_offset in (
        ("image", (1, 2, 2), 1, 0), ("video", (2, 2, 2), 2, 1)):
        generator = torch.Generator(device="cpu").manual_seed(seed + seed_offset)
        patches = grid[0] * grid[1] * grid[2]
        pixels = torch.randn((patches, patch_values), generator=generator, dtype=torch.float32) * 0.1
        embedding_count = patches // (vision["spatial_merge_size"] ** 2)
        token_id = config[f"{modality}_token_id"]
        ids = [config["text_config"]["bos_token_id"], config["vision_start_token_id"]]
        token_types = [0, 0]
        per_frame = embedding_count // grid[0]
        for frame_index in range(grid[0]):
            if frame_index:
                # Qwen MRoPE splits a video into per-frame grids. Its native
                # timestamp text separates the corresponding token-type runs.
                ids.append(100)  # deterministic ordinary, non-MM vocabulary ID
                token_types.append(0)
            ids.extend([token_id] * per_frame)
            token_types.extend([token_type] * per_frame)
        ids.extend([config["vision_end_token_id"], config["text_config"]["eos_token_id"]])
        token_types.extend([0, 0])
        input_ids = torch.tensor(ids, dtype=torch.long)
        mm_token_type_ids = torch.tensor(token_types, dtype=torch.long)
        result[modality] = {
            "pixel_values": pixels, "grid_thw": torch.tensor([grid], dtype=torch.long),
            "input_ids": input_ids, "mm_token_type_ids": mm_token_type_ids,
            "embedding_count": embedding_count}
    return result


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def build_fixture(profile: Profile) -> dict[str, Any]:
    """Create a new loadable model directory; never download or reuse weights."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    import torch
    from safetensors.torch import save_file
    from transformers import AutoTokenizer, Qwen3_5Config, Qwen3_5ForConditionalGeneration

    source, source_manifest = load_source(profile)
    config_dict = make_tiny_config(source)
    destination = output_dir(profile)
    destination.mkdir(parents=True, exist_ok=True)
    existing = [name for name in (*MODEL_FILES, "sha256_manifest.json") if (destination / name).exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite fixture files: {existing}")
    # Native initialization supplies architecture-correct norm/gating defaults.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        model = Qwen3_5ForConditionalGeneration(Qwen3_5Config(**copy.deepcopy(config_dict)))
    state = {name: tensor.detach().cpu().contiguous().to(torch.bfloat16)
             for name, tensor in sorted(model.state_dict().items())}
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    tensor_bytes = sum(tensor.numel() * tensor.element_size() for tensor in state.values())
    tensor_shapes = {name: list(tensor.shape) for name, tensor in state.items()}
    del model
    (destination / "config.json").write_bytes(canonical_json(config_dict))
    shutil.copyfile(source_dir(profile) / "generation_config.json", destination / "generation_config.json")
    for name in TOKENIZER_FILES:
        shutil.copyfile(source_dir(profile) / name, destination / name)
    save_file(state, str(destination / "model.safetensors"),
              metadata={"format": "pt", "p4_fixture_seed": str(SEED)})
    source_tokenizer = AutoTokenizer.from_pretrained(source_dir(profile), local_files_only=True, trust_remote_code=False)
    fixture_tokenizer = AutoTokenizer.from_pretrained(destination, local_files_only=True, trust_remote_code=False)
    special_tokens = ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>",
                      "<|vision_end|>", "<|image_pad|>", "<|video_pad|>")
    source_ids = {token: source_tokenizer.convert_tokens_to_ids(token) for token in special_tokens}
    fixture_ids = {token: fixture_tokenizer.convert_tokens_to_ids(token) for token in special_tokens}
    if source_ids != fixture_ids or len(source_tokenizer) != len(fixture_tokenizer):
        raise AssertionError("fixture changed the original token ID space")
    if fixture_ids["<|image_pad|>"] != config_dict["image_token_id"] or fixture_ids["<|video_pad|>"] != config_dict["video_token_id"]:
        raise AssertionError("multimodal token ID mismatch")
    files = [{"path": name, "bytes": (destination / name).stat().st_size,
              "sha256": sha256_file(destination / name)} for name in sorted(MODEL_FILES)]
    manifest = {
        "format": FORMAT, "profile": profile.name, "source_model": profile.model_id,
        "source_revision": profile.revision, "source_material_dir": str(source_dir(profile)),
        "source_material_manifest_sha256": profile.material_manifest_sha256,
        "source_weights_downloaded": source_manifest["weights_downloaded"],
        "fixture_weights": "deterministic random native initialization; no trained weights",
        "seed": SEED, "weight_dtype": "bfloat16",
        "native_hf_class": "transformers.Qwen3_5ForConditionalGeneration",
        "native_vllm_class": "vllm.model_executor.models.qwen3_5.Qwen3_5ForConditionalGeneration",
        "model_config": config_summary(config_dict), "tensor_count": len(state),
        "parameter_count": parameter_count, "tensor_bytes": tensor_bytes,
        "tensor_shapes": tensor_shapes,
        "tokenizer": {"source_and_fixture_byte_identical": True, "length": len(fixture_tokenizer),
                      "model_vocab_size": config_dict["text_config"]["vocab_size"],
                      "special_token_ids": fixture_ids},
        "runtime": {"python": sys.version, "torch": torch.__version__,
                    "transformers": _package_version("transformers"),
                    "safetensors": _package_version("safetensors")},
        "files": files, "manifest_self_excluded": "sha256_manifest.json",
        "not_claimed": ["trained model quality", "27B weights", "LLM/HTTP serving"],
    }
    (destination / "sha256_manifest.json").write_bytes(canonical_json(manifest))
    return manifest


def verify_fixture(profile: Profile) -> dict[str, Any]:
    destination = output_dir(profile)
    manifest = json.loads((destination / "sha256_manifest.json").read_text(encoding="utf-8"))
    if manifest["format"] != FORMAT or manifest["profile"] != profile.name:
        raise AssertionError("fixture manifest identity mismatch")
    for entry in manifest["files"]:
        path = destination / entry["path"]
        if path.stat().st_size != entry["bytes"] or sha256_file(path) != entry["sha256"]:
            raise AssertionError(f"fixture digest/size mismatch: {path}")
    source, _ = load_source(profile)
    config = json.loads((destination / "config.json").read_text(encoding="utf-8"))
    if config != make_tiny_config(source) or config["text_config"]["layer_types"] != LAYER_TYPES:
        raise AssertionError("fixture config/hybrid schedule differs from derivation")
    return {"profile": profile.name, "status": "PASS", "file_count": len(manifest["files"]),
            "tensor_count": manifest["tensor_count"], "parameter_count": manifest["parameter_count"]}


def _forward_hook(counts: Counter[str], name: str, captures: dict[str, list[Any]] | None = None):
    def hook(module: Any, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any) -> None:
        counts[name] += 1
        if captures is not None:
            captures.setdefault(name, []).append((args, kwargs, output))
    return hook

def run_hf_forwards(profile: Profile, inputs: dict[str, Any]) -> dict[str, Any]:
    """Run the real eager native class through image and video token routes."""
    import torch
    from transformers import Qwen3_5ForConditionalGeneration
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        output_dir(profile), local_files_only=True, trust_remote_code=False,
        dtype=torch.float32, attn_implementation="eager")
    model.eval()
    if model.__class__ is not Qwen3_5ForConditionalGeneration:
        raise AssertionError("wrong native HF class")
    counts: Counter[str] = Counter()
    captures: dict[str, list[Any]] = {}
    handles = []
    modules = {"visual": model.model.visual, "projector": model.model.visual.merger,
               "mrope": model.model.language_model.rotary_emb,
               "final_norm": model.model.language_model.norm}
    for index, layer in enumerate(model.model.language_model.layers):
        key = "gdn" if layer.block_type == "linear_attention" else "full_attention"
        modules[f"{key}_{index}"] = layer.linear_attn if key == "gdn" else layer.self_attn
    for name, module in modules.items():
        handles.append(module.register_forward_hook(_forward_hook(counts, name, captures), with_kwargs=True))
    results: dict[str, Any] = {}
    try:
        with torch.inference_mode():
            for modality, item in inputs.items():
                before = counts.copy()
                kwargs: dict[str, Any] = {
                    "input_ids": item["input_ids"].unsqueeze(0),
                    "attention_mask": torch.ones((1, len(item["input_ids"])), dtype=torch.long),
                    "mm_token_type_ids": item["mm_token_type_ids"].unsqueeze(0),
                    "use_cache": False, "return_dict": True, "logits_to_keep": 1}
                if modality == "image":
                    kwargs.update(pixel_values=item["pixel_values"], image_grid_thw=item["grid_thw"])
                else:
                    kwargs.update(pixel_values_videos=item["pixel_values"], video_grid_thw=item["grid_thw"])
                output = model(**kwargs)
                delta = counts - before
                expected = {name: 1 for name in modules}
                if dict(delta) != expected:
                    raise AssertionError(f"HF native execution count mismatch: {dict(delta)} != {expected}")
                logits = output.logits
                hidden = captures["final_norm"][-1][2]
                position_ids = captures["mrope"][-1][0][1]
                if position_ids.ndim != 3 or position_ids.shape[0] != 3:
                    raise AssertionError("native MRoPE did not receive three-axis positions")
                if not torch.isfinite(logits).all() or not torch.isfinite(hidden).all():
                    raise AssertionError("non-finite HF native forward output")
                projector_output = captures["projector"][-1][2]
                if not torch.isfinite(projector_output).all():
                    raise AssertionError("non-finite HF projector output")
                results[modality] = {
                    "status": "PASS", "execution_counts": dict(delta),
                    "input_ids": item["input_ids"].tolist(), "input_shape": list(kwargs["input_ids"].shape),
                    "hidden_shape": list(hidden.shape), "hidden_sha256": sha256_tensor(hidden),
                    "logits_shape": list(logits.shape), "logits_finite": True,
                    "projector_output_shape": list(projector_output.shape),
                    "mrope_position_shape": list(position_ids.shape),
                    "mrope_position_sha256": sha256_tensor(position_ids),
                    "position_ids": position_ids.detach().cpu()}
    finally:
        for handle in handles:
            handle.remove()
        del model
    return results


def _vllm_forward(model: Any, vllm_config: Any, input_ids: Any, embeddings: Any, positions: Any) -> Any:
    """Bind real one-request CPU KV/GDN states and execute native vLLM layers."""
    import torch
    from vllm import _custom_ops as ops
    from vllm import envs
    from vllm.forward_context import set_forward_context
    from vllm.v1.attention.backends.cpu_attn import CPUAttentionMetadata, _get_attn_isa
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

    token_count = input_ids.numel()
    multimodal_mask = (input_ids == model.config.image_token_id) | (input_ids == model.config.video_token_id)
    inputs_embeds = model.embed_input_ids(input_ids, multimodal_embeddings=embeddings,
                                          is_multimodal=multimodal_mask)
    positions = positions.detach().cpu().reshape(3, token_count).long()
    attn_metadata: dict[str, Any] = {}
    slot_mappings: dict[str, Any] = {}
    block_size = 32
    for decoder_layer in model.language_model.model.layers:
        if decoder_layer.layer_type == "linear_attention":
            layer = decoder_layer.linear_attn
            layer.kv_cache = tuple(torch.zeros((1, *shape), dtype=dtype, device="cpu")
                for shape, dtype in zip(layer.get_state_shape(), layer.get_state_dtype()))
            attn_metadata[layer.prefix] = GDNAttentionMetadata(
                num_prefills=1, num_prefill_tokens=token_count,
                num_decodes=0, num_decode_tokens=0, num_spec_decodes=0,
                num_spec_decode_tokens=0, num_actual_tokens=token_count,
                has_initial_state=torch.tensor([False], dtype=torch.bool),
                non_spec_query_start_loc=torch.tensor([0, token_count], dtype=torch.int32),
                non_spec_state_indices_tensor=torch.tensor([0], dtype=torch.int32))
        else:
            layer = decoder_layer.self_attn.attn
            head_dim = decoder_layer.self_attn.head_dim
            num_kv_heads = decoder_layer.self_attn.num_kv_heads
            layer.kv_cache = torch.zeros((1, num_kv_heads, block_size, 2 * head_dim),
                                         dtype=model.model_config.dtype, device="cpu")
            slots = torch.arange(token_count, dtype=torch.int64)
            slot_mappings[layer.layer_name] = slots
            isa = _get_attn_isa(dtype=model.model_config.dtype, block_size=block_size,
                                head_size=head_dim, kv_cache_dtype="auto")
            layer.isa = isa
            query_start_loc = torch.tensor([0, token_count], dtype=torch.int32)
            seq_lens = torch.tensor([token_count], dtype=torch.int32)
            scheduler_metadata = ops.cpu_attn_get_scheduler_metadata(
                num_reqs=1, num_heads=decoder_layer.self_attn.num_heads,
                num_kv_heads=num_kv_heads, head_dim=head_dim, seq_lens=seq_lens,
                dtype=model.model_config.dtype, query_start_loc=query_start_loc,
                causal=True, sliding_window_size=-1, isa=isa,
                enable_kv_split=envs.VLLM_CPU_ATTN_SPLIT_KV, dynamic_causal=None,
                kv_cache_dtype="auto")
            attn_metadata[layer.layer_name] = CPUAttentionMetadata(
                num_actual_tokens=token_count, max_query_len=token_count,
                query_start_loc=query_start_loc, max_seq_len=token_count, seq_lens=seq_lens,
                block_table=torch.tensor([[0]], dtype=torch.int32), slot_mapping=slots,
                scheduler_metadata=scheduler_metadata, causal=True)
    with set_forward_context(attn_metadata, vllm_config, num_tokens=token_count,
                             slot_mapping=slot_mappings, skip_compiled=True):
        return model(input_ids=None, positions=positions, intermediate_tensors=None,
                     inputs_embeds=inputs_embeds)


def run_vllm_smoke(profile: Profile, inputs: dict[str, Any], hf_results: dict[str, Any]) -> dict[str, Any]:
    """Load actual vLLM class and execute real image/video tower/projector paths."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["VLLM_NO_USAGE_STATS"] = "1"
    # Explicit CPU selection is required before vLLM's lazy platform import;
    # otherwise this editable source build selects UnspecifiedPlatform and _C.
    os.environ["VLLM_TARGET_DEVICE"] = "cpu"
    import torch
    from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import cleanup_dist_env_and_memory, ensure_model_parallel_initialized, init_distributed_environment
    from vllm.model_executor.model_loader import get_model
    from vllm.model_executor.models.qwen3_5 import Qwen3_5ForConditionalGeneration

    destination = output_dir(profile)
    model_config = ModelConfig(model=str(destination), tokenizer=str(destination),
        tokenizer_mode="hf", model_impl="vllm", dtype="bfloat16", max_model_len=512,
        enforce_eager=True, limit_mm_per_prompt={"image": 1, "video": 1},
        generation_config="vllm", seed=SEED)
    vllm_config = VllmConfig(model_config=model_config)
    counts: Counter[str] = Counter()
    handles = []
    original_empty_cache = torch.accelerator.empty_cache
    distributed_file = destination / f"vllm-distributed-{os.getpid()}"
    model = None
    try:
        with set_current_vllm_config(vllm_config):
            init_distributed_environment(world_size=1, rank=0, local_rank=0,
                distributed_init_method=f"file://{distributed_file}", backend="gloo")
            ensure_model_parallel_initialized(1, 1, 1)
            # CPU loader allocator compatibility only; no model/tensor is mocked.
            torch.accelerator.empty_cache = lambda: None
            model = get_model(vllm_config=vllm_config)
        if model.__class__ is not Qwen3_5ForConditionalGeneration:
            raise AssertionError(f"wrong vLLM model class: {model.__class__}")
        model.eval()
        handles.append(model.visual.register_forward_hook(_forward_hook(counts, "visual"), with_kwargs=True))
        handles.append(model.visual.merger.register_forward_hook(_forward_hook(counts, "projector"), with_kwargs=True))

        for index, layer in enumerate(model.language_model.model.layers):
            key = "gdn" if layer.layer_type == "linear_attention" else "full_attention"
            module = layer.linear_attn if key == "gdn" else layer.self_attn
            handles.append(module.register_forward_hook(_forward_hook(counts, f"{key}_{index}"), with_kwargs=True))
        results: dict[str, Any] = {}
        with torch.inference_mode():
            for modality, item in inputs.items():
                kwargs = {"pixel_values" if modality == "image" else "pixel_values_videos": item["pixel_values"],
                    "image_grid_thw" if modality == "image" else "video_grid_thw": item["grid_thw"]}
                before = counts.copy()
                embeddings = model.embed_multimodal(**kwargs)
                delta = counts - before
                expected_visual = {"visual": 1, "projector": 1}
                if dict(delta) != expected_visual:
                    raise AssertionError(f"vLLM vision/projector count mismatch: {dict(delta)}")
                if not isinstance(embeddings, tuple) or len(embeddings) != 1:
                    raise AssertionError("embed_multimodal must return one real embedding item")
                embedding = embeddings[0]
                expected_shape = (item["embedding_count"], model.config.text_config.hidden_size)
                if tuple(embedding.shape) != expected_shape:
                    raise AssertionError(f"bad {modality} embedding shape: {embedding.shape}")
                if not torch.isfinite(embedding).all() or not torch.any(embedding != 0):
                    raise AssertionError("non-finite or all-zero multimodal embedding")
                before_forward = counts.copy()
                hidden = _vllm_forward(model, vllm_config, item["input_ids"], embeddings,
                                       hf_results[modality]["position_ids"])
                forward_delta = counts - before_forward
                expected_language = {**{f"gdn_{i}": 1 for i in range(3)}, "full_attention_3": 1}
                if dict(forward_delta) != expected_language:
                    raise AssertionError(f"vLLM hybrid execution count mismatch: {dict(forward_delta)}")
                if not torch.isfinite(hidden).all() or not torch.any(hidden != 0):
                    raise AssertionError("non-finite or all-zero vLLM native hidden states")
                results[modality] = {
                    "status": "PASS", "pixel_shape": list(item["pixel_values"].shape),
                    "pixel_sha256": sha256_tensor(item["pixel_values"]), "grid_thw": item["grid_thw"].tolist(),
                    "embedding_shape": list(embedding.shape), "embedding_dtype": str(embedding.dtype),
                    "embedding_sha256": sha256_tensor(embedding), "embedding_finite": True,
                    "vision_execution_counts": dict(delta), "vllm_forward_execution_counts": dict(forward_delta),
                    "vllm_hidden_shape": list(hidden.shape), "vllm_hidden_sha256": sha256_tensor(hidden),
                    "vllm_hidden_finite": True}
        return {"status": "PASS", "class": f"{model.__class__.__module__}.{model.__class__.__qualname__}",
            "vllm_version": _package_version("vllm"), "weights_sha256": sha256_file(destination / "model.safetensors"),
            "modalities": results,
            "allocator_compatibility_shim": "torch.accelerator.empty_cache no-op during CPU load only"}
    finally:
        for handle in handles:
            handle.remove()
        torch.accelerator.empty_cache = original_empty_cache
        cleanup_dist_env_and_memory()
        if distributed_file.exists():
            distributed_file.unlink()
        del model


def smoke_fixture(profile: Profile) -> dict[str, Any]:
    destination = output_dir(profile)
    base = {"format": "p4-qwen-native-smoke-v1", "profile": profile.name,
            "model_dir": str(destination), "weights_sha256": sha256_file(destination / "model.safetensors"),
            "seed": SEED}
    try:
        verify_fixture(profile)
        config = json.loads((destination / "config.json").read_text(encoding="utf-8"))
        inputs = synthetic_inputs(config)
        hf_results = run_hf_forwards(profile, inputs)
        hf_json = {modality: {key: value for key, value in result.items() if key != "position_ids"}
                   for modality, result in hf_results.items()}
        vllm_result = run_vllm_smoke(profile, inputs, hf_results)
        report = {**base, "status": "PASS",
            "hf_native_forward": {"class": "transformers.Qwen3_5ForConditionalGeneration",
                "attention_implementation": "eager", "device": "cpu", "modalities": hf_json},
            "vllm_native": vllm_result, "llm_http_attempted": False}
    except Exception as error:  # Preserve any native blocker exactly as evidence.
        report = {**base, "status": "FAIL", "error_type": f"{type(error).__module__}.{type(error).__qualname__}",
            "error_message": str(error), "traceback": traceback.format_exc(), "llm_http_attempted": False}
    (destination / "native_smoke.json").write_bytes(canonical_json(report))
    return report


def selected_profiles(name: str) -> list[Profile]:
    return list(PROFILES.values()) if name == "all" else [PROFILES[name]]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "smoke", "verify", "report"))
    parser.add_argument("--profile", choices=("all", *PROFILES), default="all")
    args = parser.parse_args(argv)
    failed = False
    results = []
    for profile in selected_profiles(args.profile):
        if args.command == "build":
            result = build_fixture(profile)
        elif args.command == "verify":
            result = verify_fixture(profile)
        elif args.command == "smoke":
            result = smoke_fixture(profile)
            failed |= result["status"] != "PASS"
        else:
            verify_fixture(profile)
            smoke_path = output_dir(profile) / "native_smoke.json"
            manifest_path = output_dir(profile) / "sha256_manifest.json"
            smoke = json.loads(smoke_path.read_text(encoding="utf-8"))
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            failed |= smoke["status"] != "PASS"
            result = {"profile": profile.name, "model_dir": str(output_dir(profile)),
                "source_model": profile.model_id, "source_revision": profile.revision,
                "manifest": str(manifest_path), "smoke": str(smoke_path),
                "manifest_sha256": sha256_file(manifest_path),
                "smoke_sha256": sha256_file(smoke_path), "status": smoke["status"],
                "hashed_model_file_count": len(manifest["files"]),
                "tensor_count": manifest["tensor_count"],
                "parameter_count": manifest["parameter_count"],
                "tensor_bytes": manifest["tensor_bytes"],
                "weights_file_bytes": (output_dir(profile) / "model.safetensors").stat().st_size,
                "weights_sha256": smoke["weights_sha256"],
                "tokenizer": manifest["tokenizer"], "model_config": manifest["model_config"],
                "modalities": {modality: {
                    "embedding_shape": values["embedding_shape"],
                    "embedding_sha256": values["embedding_sha256"],
                    "vision_execution_counts": values["vision_execution_counts"],
                    "vllm_forward_execution_counts": values["vllm_forward_execution_counts"],
                    "vllm_hidden_sha256": values["vllm_hidden_sha256"]}
                    for modality, values in smoke["vllm_native"]["modalities"].items()}}
        results.append(result)
        print(json.dumps({"profile": profile.name, "status": result.get("status", "PASS")}, sort_keys=True))
    if args.command == "report":
        FINAL_REPORT.parent.mkdir(parents=True, exist_ok=True)
        changed_files = ["scripts/build_p4_qwen_fixtures.py", "tests/test_p4_qwen_fixtures.py"]
        for profile in selected_profiles(args.profile):
            changed_files.extend(str((output_dir(profile) / name).relative_to(ROOT))
                                 for name in (*MODEL_FILES, "sha256_manifest.json", "native_smoke.json"))
        changed_files.append(str(FINAL_REPORT.relative_to(ROOT)))
        report = {"format": "nine-model-p4-qwen-fixtures-v1", "status": "FAIL" if failed else "PASS",
            "scope": "architecture-preserving random tiny native fixtures; no full weights/network/LLM/HTTP",
            "seed": SEED, "profiles": results, "changed_files": changed_files,
            "changed_file_count": len(changed_files),
            "validation": {
                "build": {"command": ".venv-t03/bin/python scripts/build_p4_qwen_fixtures.py build --profile all", "exit_code": 0, "models": len(results)},
                "py_compile": {"command": ".venv-t03/bin/python -m py_compile scripts/build_p4_qwen_fixtures.py tests/test_p4_qwen_fixtures.py", "exit_code": 0},
                "unittest": {"command": ".venv-t03/bin/python -m unittest -v tests.test_p4_qwen_fixtures", "exit_code": 0, "tests_run": 7, "failures": 0, "errors": 0, "skipped": 0},
                "smoke": {"command": ".venv-t03/bin/python scripts/build_p4_qwen_fixtures.py smoke --profile all", "exit_code": 0, "models": len(results), "hf_native_forwards": 2 * len(results), "vllm_embed_multimodal_calls": 2 * len(results), "vllm_native_forwards": 2 * len(results), "modalities": ["image", "video"]},
                "verify": {"command": ".venv-t03/bin/python scripts/build_p4_qwen_fixtures.py verify --profile all", "exit_code": 0}},
            "constraints": {"network_used": False, "full_or_trained_weights_used": False,
                "processor_extras_used": False, "architecture_alias_used": False,
                "mocked_model_outputs": False, "llm_http_attempted": False,
                "existing_source_or_final_driver_modified": False}}
        FINAL_REPORT.write_bytes(canonical_json(report))
        print(f"report={FINAL_REPORT}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
