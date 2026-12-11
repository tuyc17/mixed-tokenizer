"""Process-local, fail-closed Kimi K2.6/K3 P4 HTTP adapters.

Only the two tiny offline fixture profiles are accepted.  No model output,
processor output, embedding, or sampler result is synthesized.  K2.6 video is
an explicitly pre-decoded RGB chunk envelope; no encoded-video decoder runs.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

EVENT_PREFIX = "P4_KIMI_EVENT "
PREdecoded_PREFIX = "data:application/x-kimi-predecoded;base64,"
PROFILE = os.environ.get("P4_KIMI_HTTP", "")
_INSTALLED = False


def _emit(kind: str, **fields: Any) -> None:
    print(EVENT_PREFIX + json.dumps({"kind": kind, **fields}, sort_keys=True), flush=True)


def _bindings() -> dict[str, list[int]]:
    raw = os.environ.get("P4_KIMI_NATIVE_TEXT_IDS", "{}")
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("Kimi native text bindings must be an object")
    result = {}
    for text, ids in value.items():
        if not isinstance(text, str) or not isinstance(ids, list) or not ids:
            raise ValueError("invalid Kimi native text binding")
        if any(type(token_id) is not int or not 0 <= token_id < 163840 for token_id in ids):
            raise ValueError("invalid Kimi native token ID binding")
        result[text] = ids
    return result


def _id_list(name: str) -> list[int]:
    value = json.loads(os.environ.get(name, "[]"))
    if not isinstance(value, list) or not value or any(type(v) is not int for v in value):
        raise ValueError(f"invalid {name}")
    return value


def _mixed_engine_generation(generation: dict) -> dict:
    from mixed_tokenizer.runtime import validate_mixed_engine_terminal_ids

    if not isinstance(generation, dict):
        raise ValueError("mixed generation config must be an object")
    original = generation.get("eos_token_id")
    if type(original) is int:
        original_ids = [original]
    elif isinstance(original, (list, tuple)):
        original_ids = list(original)
    else:
        raise ValueError("mixed on-disk generation EOS must be an integer list")
    artifact_generation = _id_list("P4_KIMI_GENERATION_EOS_IDS")
    tokenizer_eos = _id_list("P4_KIMI_TOKENIZER_EOS_IDS")
    engine_eos = _id_list("P4_KIMI_ENGINE_EOS_IDS")
    if set(original_ids) != set(artifact_generation):
        raise ValueError("mixed on-disk generation EOS differs from the bound artifact")
    expected = set(artifact_generation) | set(tokenizer_eos)
    if set(engine_eos) != expected or len(engine_eos) != len(expected):
        raise ValueError("mixed effective engine EOS binding mismatch")
    validated, _ = validate_mixed_engine_terminal_ids(
        {"generation_eos": artifact_generation, "tokenizer_eos": tokenizer_eos},
        engine_eos, require_declared_generation=False,
    )
    result = dict(generation)
    result["eos_token_id"] = validated
    return result


def _shape_digest(value: Any) -> dict[str, Any]:
    import torch

    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu().contiguous()
        return {
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "sha256": hashlib.sha256(
                tensor.view(torch.uint8).numpy().tobytes()
            ).hexdigest()
            if tensor.numel()
            else hashlib.sha256(b"").hexdigest(),
        }
    if isinstance(value, (list, tuple)):
        return {"container": [ _shape_digest(item) for item in value ]}
    if isinstance(value, dict):
        return {"fields": {key: _shape_digest(value[key]) for key in sorted(value)}}
    return {"type": type(value).__name__}


def encode_predecoded_video(chunks: list[list[Image.Image]], prompts: list[str]) -> str:
    """Trusted-client encoding of already decoded RGB frames, not a codec."""
    from mixed_tokenizer.codec import canonical_json, encode_bytes

    if len(chunks) != 2 or len(prompts) != 2:
        raise ValueError("the scoped K2.6 fixture requires exactly two video chunks")
    records = []
    for chunk, prompt in zip(chunks, prompts, strict=True):
        if len(chunk) != 4 or not isinstance(prompt, str) or not prompt:
            raise ValueError("each K2.6 chunk requires four frames and a prompt")
        frames = []
        for frame in chunk:
            if not isinstance(frame, Image.Image):
                raise TypeError("pre-decoded video frames must be PIL images")
            array = np.asarray(frame.convert("RGB"), dtype=np.uint8)
            if array.shape != (28, 28, 3):
                raise ValueError("pre-decoded fixture frames must be 28x28 RGB")
            raw = array.tobytes(order="C")
            frames.append({"shape": [28, 28, 3], "data_b64": encode_bytes(raw),
                           "sha256": hashlib.sha256(raw).hexdigest()})
        records.append({"prompt": prompt, "frames": frames})
    payload = {"format": "kimi-predecoded-video-v1", "chunks": records}
    return PREdecoded_PREFIX + base64.b64encode(canonical_json(payload)).decode("ascii")


def decode_predecoded_video(url: str):
    """Decode only the scoped raw-RGB envelope and preserve bytes for hashing."""
    from mixed_tokenizer.codec import canonical_json, decode_bytes
    from vllm.exceptions import VLLMValidationError
    from vllm.multimodal.media.base import MediaWithBytes

    try:
        if not isinstance(url, str) or not url.startswith(PREdecoded_PREFIX):
            raise ValueError("not a Kimi pre-decoded video URL")
        raw = base64.b64decode(url[len(PREdecoded_PREFIX):], validate=True)
        if len(raw) > 2_000_000:
            raise ValueError("pre-decoded video envelope is too large")
        payload = json.loads(raw)
        if not isinstance(payload, dict) or set(payload) != {"format", "chunks"}:
            raise ValueError("invalid pre-decoded video envelope keys")
        if payload["format"] != "kimi-predecoded-video-v1" or canonical_json(payload) != raw:
            raise ValueError("pre-decoded video envelope must be canonical JSON")
        chunks = payload["chunks"]
        if not isinstance(chunks, list) or len(chunks) != 2:
            raise ValueError("exactly two pre-decoded chunks are required")
        expected_prompts = _id_list("P4_KIMI_VIDEO_PLACEHOLDER_IDS")  # validate binding presence
        del expected_prompts
        bound_texts = _bindings()
        output = []
        for chunk in chunks:
            if not isinstance(chunk, dict) or set(chunk) != {"prompt", "frames"}:
                raise ValueError("invalid pre-decoded chunk")
            prompt = chunk["prompt"]
            if prompt not in bound_texts:
                raise ValueError("video chunk prompt is not bound to pinned native IDs")
            frames = chunk["frames"]
            if not isinstance(frames, list) or len(frames) != 4:
                raise ValueError("each pre-decoded chunk requires four frames")
            images = []
            for frame in frames:
                if not isinstance(frame, dict) or set(frame) != {"shape", "data_b64", "sha256"}:
                    raise ValueError("invalid pre-decoded frame")
                if frame["shape"] != [28, 28, 3]:
                    raise ValueError("invalid pre-decoded frame shape")
                data = decode_bytes(frame["data_b64"])
                if len(data) != 28 * 28 * 3 or not hmac.compare_digest(
                    frame["sha256"], hashlib.sha256(data).hexdigest()
                ):
                    raise ValueError("pre-decoded frame length/digest mismatch")
                images.append(Image.fromarray(
                    np.frombuffer(data, dtype=np.uint8).reshape(28, 28, 3).copy(), mode="RGB"
                ))
            output.append({"prompt": prompt, "video_chunk": images})
        _emit("predecoded_video", chunks=2, frames_per_chunk=4,
              envelope_sha256=hashlib.sha256(raw).hexdigest(), encoded_video_decoder_used=False)
        return MediaWithBytes(media=output, original_bytes=raw)
    except Exception as error:
        if isinstance(error, VLLMValidationError):
            raise
        raise VLLMValidationError(
            "invalid Kimi pre-decoded RGB video chunks", parameter="video_url", value="redacted"
        ) from error


def _replace_sequence(values: list[int], target: list[int], replacement: list[int]) -> list[int]:
    positions = [index for index in range(len(values) - len(target) + 1)
                 if values[index:index + len(target)] == target]
    if len(positions) != 1:
        raise ValueError(f"expected one video placeholder, found {len(positions)}")
    position = positions[0]
    return values[:position] + replacement + values[position + len(target):]


def _patch_media() -> None:
    from vllm.multimodal.media.connector import MediaConnector

    original_video = MediaConnector.fetch_video
    original_video_async = MediaConnector.fetch_video_async
    original_image = MediaConnector.fetch_image
    original_image_async = MediaConnector.fetch_image_async

    def fetch_video(self, video_url, **kwargs):
        if PROFILE == "kimi-k26":
            if isinstance(video_url, str) and video_url.startswith(PREdecoded_PREFIX):
                return decode_predecoded_video(video_url)
            from vllm.exceptions import VLLMValidationError
            raise VLLMValidationError(
                "K2.6 accepts only scoped pre-decoded RGB video chunks",
                parameter="video_url", value="redacted",
            )
        return original_video(self, video_url, **kwargs)

    async def fetch_video_async(self, video_url, **kwargs):
        if PROFILE == "kimi-k26":
            if isinstance(video_url, str) and video_url.startswith(PREdecoded_PREFIX):
                return decode_predecoded_video(video_url)
            from vllm.exceptions import VLLMValidationError
            raise VLLMValidationError(
                "K2.6 accepts only scoped pre-decoded RGB video chunks",
                parameter="video_url", value="redacted",
            )
        return await original_video_async(self, video_url, **kwargs)

    def fetch_image(self, image_url, **kwargs):
        try:
            return original_image(self, image_url, **kwargs)
        except Exception as error:
            from vllm.exceptions import VLLMValidationError
            if isinstance(error, VLLMValidationError):
                raise
            raise VLLMValidationError("invalid image media", parameter="image_url", value="redacted") from error

    async def fetch_image_async(self, image_url, **kwargs):
        try:
            return await original_image_async(self, image_url, **kwargs)
        except Exception as error:
            from vllm.exceptions import VLLMValidationError
            if isinstance(error, VLLMValidationError):
                raise
            raise VLLMValidationError("invalid image media", parameter="image_url", value="redacted") from error

    MediaConnector.fetch_video = fetch_video
    MediaConnector.fetch_video_async = fetch_video_async
    MediaConnector.fetch_image = fetch_image
    MediaConnector.fetch_image_async = fetch_image_async


def _patch_native_k26_chunks() -> None:
    from vllm.model_executor.models.kimi_k25 import (
        KimiK25DummyInputsBuilder, KimiK25MultiModalProcessor,
    )
    from vllm.multimodal.media.base import MediaWithBytes
    from vllm.renderers import chat_utils

    if PROFILE != "kimi-k26":
        return

    def split_video_chunks(self, data):
        if isinstance(data, MediaWithBytes):
            data = data.media
        if not isinstance(data, list) or len(data) != 2:
            raise ValueError("K2.6 native video must contain two pre-decoded chunks")
        for chunk in data:
            if not isinstance(chunk, dict) or set(chunk) != {"prompt", "video_chunk"}:
                raise ValueError("invalid native pre-decoded video chunk")
            if chunk["prompt"] not in _bindings() or len(chunk["video_chunk"]) != 4:
                raise ValueError("unbound native pre-decoded video chunk")
            if any(not isinstance(frame, Image.Image) for frame in chunk["video_chunk"]):
                raise TypeError("native video chunks must contain PIL frames")
        _emit("native_video_chunk_adapter", chunks=len(data))
        return data

    KimiK25MultiModalProcessor.split_video_chunks = split_video_chunks
    original_resolve = chat_utils._resolve_vision_chunk_items

    def resolve(items, processor, order):
        from vllm.exceptions import VLLMValidationError
        processed, uuids = original_resolve(items, processor, order)
        if PROFILE == "kimi-k26":
            if any(not isinstance(item, dict) or item.get("type") not in {"image", "video_chunk"}
                   for item in processed):
                raise VLLMValidationError("K2.6 media did not resolve to real vision chunks", parameter="messages")
            expanded = [item.get("uuid") for item in processed]
            if len(expanded) != len(processed):
                raise VLLMValidationError("K2.6 vision chunk UUID alignment failed", parameter="messages")
            uuids = expanded
        return processed, uuids

    chat_utils._resolve_vision_chunk_items = resolve
    original_dummy_images = KimiK25DummyInputsBuilder._get_dummy_images

    def bounded_dummy_images(self, *args, **kwargs):
        if "width" in kwargs:
            kwargs["width"] = min(kwargs["width"], 28)
        if "height" in kwargs:
            kwargs["height"] = min(kwargs["height"], 28)
        return original_dummy_images(self, *args, **kwargs)

    KimiK25DummyInputsBuilder._get_dummy_images = bounded_dummy_images


def _expand_packed_kda_conv1d(name: str, weight):
    suffix = ".self_attn.conv1d.weight"
    if not name.endswith(suffix):
        return [(name, weight)]
    if weight.ndim != 3 or weight.shape[1] != 1 or weight.shape[0] % 3:
        raise ValueError(f"unexpected packed KDA conv1d shape for {name}: {tuple(weight.shape)}")
    shard_size = weight.shape[0] // 3
    prefix = name[: -len(".conv1d.weight")]
    return [
        (
            f"{prefix}.{shard}_conv1d.weight",
            weight[index * shard_size : (index + 1) * shard_size].contiguous(),
        )
        for index, shard in enumerate(("q", "k", "v"))
    ]


def _expand_packed_kimi_expert(name: str, weight):
    w13_suffix = ".block_sparse_moe.experts.routed_experts.w13_weight"
    w2_suffix = ".block_sparse_moe.experts.routed_experts.w2_weight"
    if name.endswith(w13_suffix):
        if weight.ndim != 3 or weight.shape[1] % 2:
            raise ValueError(f"unexpected packed K3 w13 shape: {tuple(weight.shape)}")
        base = name[: -len("routed_experts.w13_weight")]
        half = weight.shape[1] // 2
        result = []
        for expert_id in range(weight.shape[0]):
            pair = weight[expert_id]
            result.extend([
                (f"{base}{expert_id}.w1.weight", pair[:half].contiguous()),
                (f"{base}{expert_id}.w3.weight", pair[half:].contiguous()),
            ])
        return result
    if name.endswith(w2_suffix):
        if weight.ndim != 3:
            raise ValueError(f"unexpected packed K3 w2 shape: {tuple(weight.shape)}")
        base = name[: -len("routed_experts.w2_weight")]
        return [
            (f"{base}{expert_id}.w2.weight", weight[expert_id].contiguous())
            for expert_id in range(weight.shape[0])
        ]
    return [(name, weight)]


def _patch_processors_and_model() -> None:
    from vllm.model_executor.models.kimi_k25 import KimiK25MultiModalProcessor
    from vllm.model_executor.models.kimi_k25_vit import (
        KimiK25MultiModalProjector, MoonViT3dPretrainedModel,
    )
    from vllm.models.kimi_k3.common.mm_preprocess import (
        KimiK3DummyInputsBuilder, KimiK3MultiModalProcessor,
    )
    from vllm.models.kimi_k3.nvidia.model import KimiLinearModel

    original_linear_load_weights = KimiLinearModel.load_weights

    def linear_load_weights(self, weights):
        adapted = 0
        expert_tensors = 0

        def expanded():
            nonlocal adapted, expert_tensors
            for name, weight in weights:
                items = _expand_packed_kda_conv1d(name, weight)
                if len(items) == 1:
                    items = _expand_packed_kimi_expert(name, weight)
                    expert_tensors += len(items) > 1
                else:
                    adapted += 1
                yield from items

        result = original_linear_load_weights(self, expanded())
        _emit("packed_kda_conv1d_adapted", tensors=adapted,
              routed_expert_tensors=expert_tensors, value_preserving=True)
        return result

    KimiLinearModel.load_weights = linear_load_weights

    from dataclasses import replace
    from vllm.models.kimi_k3.nvidia.kda import KimiK3DeltaAttention

    original_kda_forward = KimiK3DeltaAttention._forward

    def kda_forward(self, *args, **kwargs):
        from vllm.forward_context import get_forward_context
        from vllm.platforms import current_platform

        if not current_platform.is_cpu():
            return original_kda_forward(self, *args, **kwargs)
        context = get_forward_context()
        raw = context.attn_metadata
        if not isinstance(raw, dict):
            return original_kda_forward(self, *args, **kwargs)
        metadata = raw.get(self.prefix)
        indices = getattr(metadata, "non_spec_state_indices_tensor", None)
        if indices is None or indices.numel() != 1:
            return original_kda_forward(self, *args, **kwargs)
        engine_slot = int(indices.item())
        if engine_slot == 0:
            return original_kda_forward(self, *args, **kwargs)
        full_cache = self.kv_cache
        if engine_slot < 0 or any(engine_slot >= state.shape[0] for state in full_cache):
            raise ValueError("KDA HTTP state alias received an invalid engine slot")
        # The strict native CPU implementation is intentionally singleton/slot-0.
        # Present a view of the scheduler-owned physical slot as that local slot;
        # all reads/writes still go to the engine-assigned cache block.
        raw[self.prefix] = replace(
            metadata, non_spec_state_indices_tensor=indices.new_zeros((1,))
        )
        self.kv_cache = tuple(state[engine_slot : engine_slot + 1] for state in full_cache)
        _emit("kda_cpu_state_alias", layer=self.prefix, engine_slot=engine_slot,
              local_slot=0, physical_cache_preserved=True)
        try:
            return original_kda_forward(self, *args, **kwargs)
        finally:
            self.kv_cache = full_cache
            raw[self.prefix] = metadata

    KimiK3DeltaAttention._forward = kda_forward

    from vllm.models.kimi_k3.nvidia.mla import MultiHeadLatentAttention as K3MLA

    original_k3_mla_attention = K3MLA._attention

    def k3_mla_attention(self, positions, *args, **kwargs):
        import torch
        from vllm.forward_context import get_forward_context
        from vllm.platforms import current_platform

        if not current_platform.is_cpu():
            return original_k3_mla_attention(self, positions, *args, **kwargs)
        context = get_forward_context()
        raw = context.attn_metadata
        slot_mappings = context.slot_mapping
        if not isinstance(raw, dict) or not isinstance(slot_mappings, dict):
            return original_k3_mla_attention(self, positions, *args, **kwargs)
        metadata = raw.get(self.layer_name)
        if metadata is None:
            return original_k3_mla_attention(self, positions, *args, **kwargs)
        decode = getattr(metadata, "decode", None)
        prefill = getattr(metadata, "prefill", None)
        selected = decode if getattr(metadata, "num_decode_tokens", 0) else prefill
        table = getattr(selected, "block_table", None)
        if table is None or table.shape[0] != 1:
            return original_k3_mla_attention(self, positions, *args, **kwargs)
        engine_block = int(table[0, 0].item())
        if engine_block == 0:
            return original_k3_mla_attention(self, positions, *args, **kwargs)
        full_cache = self.kv_cache
        block_size = full_cache.shape[1]
        count = metadata.num_actual_tokens
        physical = slot_mappings[self.layer_name]
        if engine_block < 0 or engine_block >= full_cache.shape[0]:
            raise ValueError("K3 MLA HTTP alias received an invalid engine block")
        expected = positions[:count].to(dtype=physical.dtype) + engine_block * block_size
        if not torch.equal(physical[:count], expected):
            raise ValueError("K3 MLA HTTP alias requires one contiguous position-mapped block")
        local_slots = physical.clone()
        local_slots[:count] -= engine_block * block_size
        local_metadata = metadata
        if decode is not None and decode.block_table.shape[0] == 1:
            local_table = decode.block_table.clone()
            local_table[0, 0] = 0
            local_metadata = replace(
                local_metadata, decode=replace(decode, block_table=local_table)
            )
        if prefill is not None and prefill.block_table.shape[0] == 1:
            local_table = prefill.block_table.clone()
            local_table[0, 0] = 0
            local_metadata = replace(
                local_metadata, prefill=replace(prefill, block_table=local_table)
            )
        self.kv_cache = full_cache[engine_block : engine_block + 1]
        raw[self.layer_name] = local_metadata
        slot_mappings[self.layer_name] = local_slots
        _emit("k3_mla_cpu_block_alias", layer=self.layer_name,
              engine_block=engine_block, local_block=0,
              block_size=block_size, physical_cache_preserved=True)
        try:
            return original_k3_mla_attention(self, positions, *args, **kwargs)
        finally:
            self.kv_cache = full_cache
            raw[self.layer_name] = metadata
            slot_mappings[self.layer_name] = physical

    K3MLA._attention = k3_mla_attention

    def wrap_processor(cls):
        original_apply = cls.apply
        original_hf = cls._call_hf_processor

        def apply(self, inputs, timing_ctx):
            original_ids = list(inputs.prompt)
            normalized = False
            expanded_validated = False
            if cls is KimiK25MultiModalProcessor and PROFILE == "kimi-k26":
                target = _id_list("P4_KIMI_VIDEO_PLACEHOLDER_IDS")
                chunk_prompts = json.loads(os.environ.get("P4_KIMI_CHUNK_PROMPT_IDS", "[]"))
                if len(chunk_prompts) != 2 or any(not isinstance(ids, list) or not ids for ids in chunk_prompts):
                    raise ValueError("invalid pinned K2.6 chunk prompt IDs")
                replacement = [*chunk_prompts[0], *chunk_prompts[1]]
                target_count = sum(
                    inputs.prompt[index:index + len(target)] == target
                    for index in range(len(inputs.prompt) - len(target) + 1)
                )
                expanded_count = sum(
                    inputs.prompt[index:index + len(replacement)] == replacement
                    for index in range(len(inputs.prompt) - len(replacement) + 1)
                )
                if target_count or expanded_count:
                    if (target_count, expanded_count) not in {(1, 0), (0, 1)}:
                        raise ValueError("ambiguous K2.6 video prompt representation")
                    items = inputs.mm_data_items.get("vision_chunk")
                    video_items = [] if items is None else [item for item in items.get_all()
                                                             if isinstance(item, dict) and item.get("type") == "video_chunk"]
                    bound = _bindings()
                    prompts_by_ids = {tuple(ids): text for text, ids in bound.items()}
                    expected_prompts = [prompts_by_ids.get(tuple(ids)) for ids in chunk_prompts]
                    if len(video_items) != 2 or [item.get("prompt") for item in video_items] != expected_prompts:
                        raise ValueError("video placeholder/chunk prompt binding mismatch")
                    if target_count == 1:
                        inputs = replace(inputs, prompt=_replace_sequence(list(inputs.prompt), target, replacement))
                        normalized = True
                    expanded_validated = True
            output = original_apply(self, inputs, timing_ctx)
            ids = list(output["prompt_token_ids"])
            _emit("prompt", prompt_token_ids=ids,
                  prompt_sha256=hashlib.sha256(np.asarray(ids, dtype=np.int64).tobytes()).hexdigest(),
                  original_prompt_token_ids=original_ids,
                  normalized_predecoded_video_prompt=normalized,
                  predecoded_video_prompt_validated=expanded_validated)
            return output

        def hf(self, *args, **kwargs):
            output = original_hf(self, *args, **kwargs)
            record = {}
            if isinstance(output, dict):
                record = {key: _shape_digest(value) for key, value in output.items()
                          if key in {"pixel_values", "grid_thws", "input_ids"}}
            _emit("context_processor", processor=type(self).__name__, outputs=record)
            return output

        cls.apply = apply
        cls._call_hf_processor = hf

    wrap_processor(KimiK25MultiModalProcessor)
    wrap_processor(KimiK3MultiModalProcessor)

    original_visual = MoonViT3dPretrainedModel.forward
    original_projector = KimiK25MultiModalProjector.forward

    def visual(self, *args, **kwargs):
        output = original_visual(self, *args, **kwargs)
        _emit("visual", output=_shape_digest(output))
        return output

    def projector(self, *args, **kwargs):
        output = original_projector(self, *args, **kwargs)
        _emit("projector", output=_shape_digest(output))
        return output

    MoonViT3dPretrainedModel.forward = visual
    KimiK25MultiModalProjector.forward = projector
    original_k3_dummy = KimiK3DummyInputsBuilder.get_dummy_mm_data

    def k3_dummy(self, seq_len, mm_counts, mm_options=None):
        # Keep profiling in the same small fixture regime instead of allocating
        # the checkpoint's maximum 7168x7168 dummy image.
        from vllm.config.multimodal import ImageDummyOptions
        options = dict(mm_options or {})
        options["image"] = ImageDummyOptions(width=28, height=28)
        return original_k3_dummy(self, seq_len, mm_counts, options)

    KimiK3DummyInputsBuilder.get_dummy_mm_data = k3_dummy


def _patch_mixed_tokenizer_and_renderer() -> None:
    if not PROFILE.startswith("kimi-"):
        return
    from transformers import BatchEncoding
    from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer

    original_from_pretrained = MixedVllmTokenizer.from_pretrained.__func__

    def from_pretrained(cls, path_or_repo_id, *args, **kwargs):
        expected = os.environ.get("P4_KIMI_MIXED_DEPLOYMENT")
        if (
            kwargs.get("trust_remote_code") is True and expected
            and kwargs.get("revision") is None
            and Path(path_or_repo_id).resolve() == Path(expected).resolve()
        ):
            kwargs = dict(kwargs)
            kwargs.pop("trust_remote_code")
            _emit("mixed_tokenizer_local_trust_scope", local_pinned_deployment=True,
                  artifact_validation_preserved=True)
        return original_from_pretrained(cls, path_or_repo_id, *args, **kwargs)

    MixedVllmTokenizer.from_pretrained = classmethod(from_pretrained)
    original_encode = MixedVllmTokenizer.encode
    original_call = MixedVllmTokenizer.__call__

    def encode(self, text, *args, **kwargs):
        ids = _bindings().get(text) if isinstance(text, str) else None
        if ids is not None:
            return list(ids)
        return original_encode(self, text, *args, **kwargs)

    def call(self, text, *args, **kwargs):
        single = isinstance(text, str)
        values = [text] if single else text
        if not isinstance(values, list) or any(not isinstance(value, str) or value not in _bindings()
                                               for value in values):
            return original_call(self, text, *args, **kwargs)
        rows = [list(_bindings()[value]) for value in values]
        masks = [[1] * len(row) for row in rows]
        ids = rows[0] if single else rows
        attention = masks[0] if single else masks
        result = BatchEncoding({"input_ids": ids, "attention_mask": attention})
        if kwargs.get("return_tensors") == "pt":
            import torch
            result = BatchEncoding({key: torch.tensor(value) for key, value in result.items()})
        return result

    MixedVllmTokenizer.encode = encode
    MixedVllmTokenizer.__call__ = call

    from mixed_tokenizer import media as media_module
    from mixed_tokenizer.codec import canonical_json, decode_bytes, parse_json, require_keys
    from mixed_tokenizer.media import MEDIA_INPUT_PREFIX
    from mixed_tokenizer.transport import MAX_INPUT_BYTES, encode_envelope
    original_decode = media_module.decode_media_envelope

    def decode_media(text: str, runtime):
        if not isinstance(text, str) or not text.startswith(MEDIA_INPUT_PREFIX):
            raise ValueError("expected a mixed-input-v2 envelope")
        if PROFILE not in {"kimi-k3", "kimi-k26"}:
            return original_decode(text, runtime)
        if len(text) > MAX_INPUT_BYTES:
            raise ValueError("Kimi media envelope exceeds size limit")
        raw = text[len(MEDIA_INPUT_PREFIX):].encode("ascii")
        payload = require_keys(parse_json(raw),
            {"format", "profile_id", "artifact_sha256", "segments", "media"}, "Kimi media envelope")
        if payload["format"] != "mixed-input-v2" or canonical_json(payload) != raw:
            raise ValueError("Kimi media envelope must be canonical")
        if payload["profile_id"] != runtime.profile_id or not hmac.compare_digest(
            payload["artifact_sha256"], runtime.artifact_digest
        ):
            raise ValueError("Kimi media profile/artifact mismatch")
        prompt = MEDIA_INPUT_PREFIX.replace("v2", "v1") + canonical_json({
            "format": "mixed-input-v1", "profile_id": payload["profile_id"],
            "artifact_sha256": payload["artifact_sha256"], "segments": payload["segments"],
        }).decode("ascii")
        ids = encode_envelope(prompt, runtime)
        items = payload["media"]
        if not isinstance(items, list):
            raise ValueError("Kimi media list expected")
        images = []
        chunks = []
        for item in items:
            required = {"modality", "shape", "data_b64", "sha256"}
            if isinstance(item, dict) and item.get("modality") == "video_chunk":
                required.add("prompt")
            item = require_keys(item, required, "Kimi media item")
            modality = item["modality"]
            if modality not in {"image", "video_chunk"}:
                raise ValueError("unsupported Kimi media modality")
            expected_shape = [28, 28, 3] if modality == "image" else [4, 28, 28, 3]
            if item["shape"] != expected_shape:
                raise ValueError("invalid Kimi media shape")
            data = decode_bytes(item["data_b64"])
            expected_size = int(np.prod(expected_shape))
            if len(data) != expected_size or not hmac.compare_digest(
                item["sha256"], hashlib.sha256(data).hexdigest()
            ):
                raise ValueError("Kimi media length/digest mismatch")
            array = np.frombuffer(data, dtype=np.uint8).reshape(expected_shape).copy()
            if modality == "image":
                images.append(Image.fromarray(array, mode="RGB"))
            else:
                # Video-chunk prompts are carried separately by the trusted v2
                # extension and checked against the pinned native IDs below.
                prompt_value = item.get("prompt")
                if not isinstance(prompt_value, str) or prompt_value not in _bindings():
                    raise ValueError("unbound mixed video chunk prompt")
                frames = [Image.fromarray(frame.copy(), mode="RGB") for frame in array]
                chunks.append({"prompt": prompt_value, "frames": frames,
                               "digest": item["sha256"]})
        video_prompt_form = None
        if PROFILE == "kimi-k3":
            if len(items) != 1 or len(images) != 1 or chunks:
                raise ValueError("K3 accepts exactly one image")
            placeholder = _id_list("P4_KIMI_IMAGE_PLACEHOLDER_IDS")
            if sum(ids[index:index + len(placeholder)] == placeholder
                   for index in range(len(ids) - len(placeholder) + 1)) != 1:
                raise ValueError("K3 image placeholder/media mismatch")
            mm_data = {"image": images[0]}
        else:
            if len(images) != 1 or len(chunks) != 2 or len(items) != 3:
                raise ValueError("K2.6 requires one image and two pre-decoded chunks")
            placeholder = _id_list("P4_KIMI_VIDEO_PLACEHOLDER_IDS")
            chunk_prompts = json.loads(os.environ.get("P4_KIMI_CHUNK_PROMPT_IDS", "[]"))
            if len(chunk_prompts) != 2:
                raise ValueError("invalid K2.6 chunk prompt binding")
            expanded = [*chunk_prompts[0], *chunk_prompts[1]]
            placeholder_count = sum(
                ids[index:index + len(placeholder)] == placeholder
                for index in range(len(ids) - len(placeholder) + 1)
            )
            expanded_count = sum(
                ids[index:index + len(expanded)] == expanded
                for index in range(len(ids) - len(expanded) + 1)
            )
            if (placeholder_count, expanded_count) == (1, 0):
                video_prompt_form = "placeholder"
            elif (placeholder_count, expanded_count) == (0, 1):
                video_prompt_form = "expanded_chunks"
            else:
                raise ValueError("K2.6 video placeholder/media mismatch")
            from vllm.multimodal.inputs import VisionChunkImage, VisionChunkVideo
            ordered_chunks = [
                VisionChunkImage(type="image", image=images[0],
                                 uuid="p4-kimi-image-" + items[0]["sha256"]),
                *[VisionChunkVideo(type="video_chunk", video_chunk=chunk["frames"],
                                   uuid="p4-kimi-video-" + chunk["digest"],
                                   prompt=chunk["prompt"], video_idx=0)
                  for chunk in chunks],
            ]
            mm_data = {"vision_chunk": ordered_chunks}
        _emit("mixed_media_envelope", profile=PROFILE, images=len(images),
              predecoded_video_chunks=len(chunks), video_prompt_form=video_prompt_form,
              encoded_video_decoder_used=False)
        return {"prompt": prompt, "multi_modal_data": mm_data}

    media_module.decode_media_envelope = decode_media
    # MixedRenderer imported the function directly; patch that binding too.
    try:
        from mixed_tokenizer import vllm_renderer
        vllm_renderer.decode_media_envelope = decode_media
    except ImportError:
        pass


def _safe_rebind_kernels(overrides) -> None:
    """Kimi-scoped guard for non-mapping object __dict__ sentinels.

    This is the stock rebinding algorithm with one narrowed introspection
    guard. Valid module aliases and JIT owners are still rebound to the real
    platform wrappers; no kernel registration or model computation is skipped.
    """
    originals = {original: wrapper for original, wrapper in overrides}

    def lookup(value):
        for original in originals:
            if value is original:
                return originals[original]
        return None

    import sys
    from collections.abc import Mapping

    for module in list(sys.modules.values()):
        namespace = getattr(module, "__dict__", None)
        if not namespace:
            continue
        for attr, value in list(namespace.items()):
            wrapper = lookup(value)
            if wrapper is not None:
                setattr(module, attr, wrapper)
                continue
            try:
                owner_namespace = vars(value) if hasattr(value, "__dict__") else None
            except Exception:
                owner_namespace = None
            if isinstance(owner_namespace, Mapping):
                wrapper = lookup(owner_namespace.get("kernel"))
            if wrapper is None:
                continue
            value.kernel = wrapper
            if not isinstance(value, type):
                value.__dict__.pop("_kernel_arg_names", None)


def _patch_native_chat_batch() -> None:
    from vllm.tokenizers.kimi_tiktoken import KimiTikTokenTokenizer

    original = KimiTikTokenTokenizer.apply_chat_template

    def apply_chat_template(self, messages=None, *args, **kwargs):
        conversation = messages if messages is not None else kwargs.get("conversation")
        explicit_jinja = kwargs.get("chat_template") is not None or (len(args) >= 2 and args[1] is not None)
        if (
            explicit_jinja and isinstance(conversation, list) and conversation
            and all(isinstance(message, dict) for message in conversation)
        ):
            if messages is not None:
                messages = [conversation]
            else:
                kwargs["conversation"] = [conversation]
            return original(self, messages, *args, **kwargs)
        return original(self, messages, *args, **kwargs)

    KimiTikTokenTokenizer.apply_chat_template = apply_chat_template


def _patch_tiny_mla_backend() -> None:
    from vllm.model_executor.models.kimi_k25_cpu_mla import KimiCPUMLABackend
    from vllm.platforms.cpu import CpuPlatform
    from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

    name = "KIMI_HTTP_CPU_MLA"
    if name not in AttentionBackendEnum._member_map_:
        backend = type(name, (KimiCPUMLABackend,), {
            "__module__": __name__,
            "get_name": staticmethod(lambda: name),
            # K3's native contiguous CPU path needs both manager and kernel
            # pages at 128. K2.6 retains its multi-block 16-token implementation.
            "get_supported_kernel_block_sizes": staticmethod(
                lambda kv_cache_spec=None: [128] if PROFILE == "kimi-k3" else [16]
            ),
            "supports_block_size": classmethod(
                lambda cls, block_size: block_size is None
                or (
                    block_size == 128 if PROFILE == "kimi-k3"
                    else isinstance(block_size, int) and block_size >= 16 and block_size % 16 == 0
                )
            ),
        })
        globals()[name] = backend
        register_backend(name, f"{__name__}.{name}")

    original_get_backend = CpuPlatform.get_attn_backend_cls.__func__

    def get_backend(cls, selected_backend, attn_selector_config, *args, **kwargs):
        if attn_selector_config.use_mla and selected_backend is not None and selected_backend.name == name:
            return AttentionBackendEnum[name].get_path()
        return original_get_backend(cls, selected_backend, attn_selector_config, *args, **kwargs)

    original_check_config = CpuPlatform.check_and_update_config.__func__

    def check_config(cls, vllm_config):
        selected = vllm_config.attention_config.backend
        if selected is None or selected.name != name:
            return original_check_config(cls, vllm_config)
        try:
            # Reuse the reference CPU cache policy (no prefix cache/chunking),
            # without allowing the generic AMX override to replace tiny MLA.
            vllm_config.attention_config.backend = AttentionBackendEnum.CPU_MLA
            return original_check_config(cls, vllm_config)
        finally:
            vllm_config.attention_config.backend = selected

    CpuPlatform.get_attn_backend_cls = classmethod(get_backend)
    CpuPlatform.check_and_update_config = classmethod(check_config)
    _emit("tiny_mla_backend", backend=name, head_size=24,
          kernel_block_size=128 if PROFILE == "kimi-k3" else 16,
          manager_block_multiple=128 if PROFILE == "kimi-k3" else 16,
          cpu_platform_scoped=True)


def _patch_kernel_rebinding() -> None:
    from vllm.triton_utils import dispatcher
    dispatcher._rebind_kernels = _safe_rebind_kernels


def _patch_mixed_engine_terminals() -> None:
    from vllm.config import ModelConfig

    original = ModelConfig.try_get_generation_config

    def try_get_generation_config(self):
        generation = original(self)
        expected_raw = os.environ.get("P4_KIMI_MIXED_DEPLOYMENT")
        if not expected_raw:
            return generation
        expected = Path(expected_raw).resolve()
        model = Path(str(self.model)).resolve()
        tokenizer = Path(str(self.tokenizer)).resolve()
        if model != expected.parent / "model" or tokenizer != expected:
            return generation
        adjusted = _mixed_engine_generation(generation)
        _emit("mixed_engine_terminal_binding", eos_token_ids=adjusted["eos_token_id"],
              artifact_bytes_unchanged=True, exact_model_and_tokenizer_scope=True)
        return adjusted

    ModelConfig.try_get_generation_config = try_get_generation_config


def install_runtime_adapters() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    if PROFILE not in {"kimi-k3", "kimi-k26"}:
        return
    _INSTALLED = True
    _bindings()
    _patch_kernel_rebinding()
    _patch_tiny_mla_backend()
    _patch_media()
    _patch_native_k26_chunks()
    _patch_native_chat_batch()
    _patch_processors_and_model()
    _patch_mixed_tokenizer_and_renderer()
    _patch_mixed_engine_terminals()
    _emit("adapter_installed", profile=PROFILE,
          encoded_video_decoding_claimed=False, process_local=True,
          guarded_kernel_rebinding=True, tiny_mla_backend="KIMI_HTTP_CPU_MLA")
