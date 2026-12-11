"""Process-local MiniMax-M3 adapters for scoped P4 HTTP acceptance.

Loaded only by this fixture's generated sitecustomize. No sampler result,
model tensor, processor output, or HTTP route is replaced.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import traceback

import torch

EVENT_PREFIX = "P4_MINIMAX_EVIDENCE "
IMAGE_ID = 200025
VIDEO_ID = 200026
VISION_START_ID = 200029
VISION_END_ID = 200030
MEDIA_PREFIX = "mixed-input-v2:"
_LITERAL_IDS = {
    "]<]image[>[": IMAGE_ID,
    "]<]video[>[": VIDEO_ID,
    "]<]start of image[>[": VISION_START_ID,
    "]<]end of image[>[": VISION_END_ID,
}
_COUNTER = 0
_INSTALLED = False


def _json_default(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().tolist()
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"unsupported evidence field type: {type(value).__name__}")


def _emit(kind: str, **fields) -> None:
    global _COUNTER
    _COUNTER += 1
    line = EVENT_PREFIX + json.dumps(
        {"sequence": _COUNTER, "kind": kind, "pid": os.getpid(), **fields},
        sort_keys=True,
        separators=(",", ":"),
        default=_json_default,
    ) + "\n"
    os.write(2, line.encode("utf-8"))


def _shape(value) -> list[int] | None:
    try:
        return list(value.shape)
    except (AttributeError, TypeError):
        return None


def _ids(value):
    return value.detach().cpu().tolist() if hasattr(value, "detach") else value


def _tensor_sha(value) -> str | None:
    try:
        import torch

        tensor = value.detach().cpu().contiguous()
        return hashlib.sha256(tensor.view(torch.uint8).numpy().tobytes()).hexdigest()
    except (AttributeError, TypeError, RuntimeError):
        return None


def _timestamp_ids(text: str) -> list[int]:
    raw = os.environ.get("P4_MINIMAX_TIMESTAMP_IDS")
    bindings = json.loads(raw) if raw else None
    ids = bindings.get(text) if isinstance(bindings, dict) else None
    if not isinstance(ids, list) or not ids or any(type(item) is not int for item in ids):
        raise ValueError("reviewed fixed video timestamp IDs are unavailable")
    if any(item < 0 or item >= 200064 for item in ids):
        raise ValueError("timestamp binding is outside the native vocabulary")
    return list(ids)


def _native_processor_ids(text: str) -> list[int] | None:
    """Bind only processor-owned dummy text or one reviewed timestamp string."""
    if not isinstance(text, str):
        return None
    if text.startswith("]<]") and text.endswith(" seconds[>["):
        return _timestamp_ids(text)
    ids: list[int] = []
    position = 0
    ordered = sorted(_LITERAL_IDS, key=len, reverse=True)
    while position < len(text):
        marker = next(
            (item for item in ordered if text.startswith(item, position)), None
        )
        if marker is None:
            return None
        ids.append(_LITERAL_IDS[marker])
        position += len(marker)
    return ids or None


def decode_minimax_media_envelope(text: str, runtime):
    """Strict scoped image+6-frame-video envelope to real TokensPrompt/media."""
    import numpy as np
    from PIL import Image
    from mixed_tokenizer.codec import canonical_json, decode_bytes, parse_json, require_keys
    from mixed_tokenizer.transport import bytes_to_carrier, encode_envelope
    from vllm.inputs import TokensPrompt

    if not isinstance(text, str) or not text.startswith(MEDIA_PREFIX):
        raise ValueError("expected a MiniMax mixed-input-v2 media envelope")
    if len(text) > 4 * 1024 * 1024:
        raise ValueError("input envelope exceeds the size limit")
    try:
        raw = text[len(MEDIA_PREFIX) :].encode("ascii")
    except UnicodeEncodeError:
        raise ValueError("input envelope must use canonical ASCII JSON") from None
    payload = require_keys(
        parse_json(raw),
        {"format", "profile_id", "artifact_sha256", "segments", "media"},
        "MiniMax media envelope",
    )
    if payload["format"] != "mixed-input-v2":
        raise ValueError("unsupported MiniMax media envelope")
    text_payload = {
        key: payload[key]
        for key in ("format", "profile_id", "artifact_sha256", "segments")
    }
    text_payload["format"] = "mixed-input-v1"
    ids = encode_envelope(
        "mixed-input-v1:" + canonical_json(text_payload).decode("ascii"), runtime
    )
    if ids.count(IMAGE_ID) != 1 or ids.count(VIDEO_ID) != 1:
        raise ValueError("MiniMax envelope requires one image and one video placeholder")
    media = payload["media"]
    if not isinstance(media, list) or len(media) != 2:
        raise ValueError("MiniMax media must contain exactly one image and one video")
    by_modality = {}
    for item in media:
        if not isinstance(item, dict):
            raise ValueError("MiniMax media item must be an object")
        modality = item.get("modality")
        keys = {"modality", "shape", "data_b64", "sha256"}
        if modality == "video":
            keys.add("metadata")
        item = require_keys(item, keys, "MiniMax media item")
        if modality not in {"image", "video"} or modality in by_modality:
            raise ValueError("invalid or duplicate MiniMax modality")
        shape = item["shape"]
        expected_shape = [56, 56, 3] if modality == "image" else [12, 56, 56, 3]
        if shape != expected_shape:
            raise ValueError("MiniMax media shape does not match the pinned processor fixture")
        data = decode_bytes(item["data_b64"])
        expected_size = math.prod(shape)
        if len(data) != expected_size:
            raise ValueError("MiniMax media payload length mismatch")
        if not isinstance(item["sha256"], str) or not hmac.compare_digest(
            item["sha256"], hashlib.sha256(data).hexdigest()
        ):
            raise ValueError("MiniMax media payload digest mismatch")
        array = np.frombuffer(data, dtype=np.uint8).reshape(shape).copy()
        if modality == "image":
            by_modality[modality] = Image.fromarray(array, mode="RGB")
        else:
            metadata = require_keys(
                item.get("metadata"),
                {
                    "total_num_frames",
                    "fps",
                    "duration",
                    "frames_indices",
                    "height",
                    "width",
                },
                "MiniMax video metadata",
            )
            expected_metadata = {
                "total_num_frames": 12,
                "fps": 1.0,
                "duration": 12.0,
                "frames_indices": list(range(12)),
                "height": 56,
                "width": 56,
            }
            for key, expected in expected_metadata.items():
                value = metadata[key]
                if isinstance(expected, float):
                    if type(value) not in {int, float} or not math.isclose(
                        float(value), expected, rel_tol=0, abs_tol=1e-6
                    ):
                        raise ValueError("MiniMax video timing metadata mismatch")
                elif value != expected or type(value) is not type(expected):
                    raise ValueError("MiniMax video metadata mismatch")
            by_modality[modality] = (array, dict(metadata))
    if set(by_modality) != {"image", "video"}:
        raise ValueError("MiniMax envelope must contain image and video")
    return TokensPrompt(
        prompt_token_ids=ids,
        prompt=bytes_to_carrier(b"".join(runtime.token_bytes(item) for item in ids)),
        multi_modal_data=by_modality,
    )


def _patch_media() -> None:
    from mixed_tokenizer.vllm_renderer import MixedRenderer

    original = MixedRenderer.render_prompt

    def render_prompt(self, prompt):
        text = prompt.get("prompt") if isinstance(prompt, dict) else None
        if (
            os.environ.get("P4_MINIMAX_HTTP") == "mixed"
            and isinstance(text, str)
            and text.startswith(MEDIA_PREFIX)
        ):
            try:
                parsed = decode_minimax_media_envelope(text, self.tokenizer.mixed)
                _emit(
                    "mixed_input",
                    prompt_token_ids=parsed["prompt_token_ids"],
                    modalities=sorted(parsed["multi_modal_data"]),
                )
                return parsed
            except BaseException as exc:
                _emit(
                    "media_error",
                    error_type=type(exc).__name__,
                    error=str(exc),
                    traceback=traceback.format_exc(),
                )
                raise
        return original(self, prompt)

    MixedRenderer.render_prompt = render_prompt


def _patch_tokenizer() -> None:
    from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer

    original_vocab = MixedVllmTokenizer.get_vocab
    original_encode = MixedVllmTokenizer.encode

    def get_vocab(self):
        result = original_vocab(self)
        for text, token_id in _LITERAL_IDS.items():
            existing = result.get(text)
            if existing is not None and existing != token_id:
                raise ValueError("native MiniMax marker alias conflicts with mixed vocab")
            result[text] = token_id
        return result

    def encode(self, text, *args, **kwargs):
        ids = _native_processor_ids(text)
        if ids is not None:
            return ids
        return original_encode(self, text, *args, **kwargs)

    MixedVllmTokenizer.get_vocab = get_vocab
    MixedVllmTokenizer.encode = encode
    _emit("tokenizer_bridge_installed", marker_ids=_LITERAL_IDS)


def _patch_grammar_evidence() -> None:
    """Observe original per-prefix masks/logits; never alter the sampling path."""
    import numpy as np
    from vllm.v1.structured_output import utils

    original_apply = utils.apply_grammar_bitmask
    candidate_ids = (
        34, 116, 117, 121, 123, 125, 417, 2803, 15368, 16673,
        44044, 44890, 22089, 200020,
    )

    def apply_grammar_bitmask(scheduler_output, grammar_output, input_batch, logits):
        if os.environ.get("P4_MINIMAX_LOGIT_EVIDENCE") == "1":
            bitmask = grammar_output.grammar_bitmask
            for grammar_index, request_id in enumerate(
                grammar_output.structured_output_request_ids
            ):
                batch_index = input_batch.req_id_to_index.get(request_id)
                if batch_index is None:
                    continue
                if scheduler_output.scheduled_spec_decode_tokens.get(request_id):
                    raise RuntimeError("tiny grammar evidence does not permit speculation")
                raw = logits[batch_index].detach().cpu().contiguous()
                packed = np.ascontiguousarray(bitmask[grammar_index])
                bits = np.unpackbits(packed.view(np.uint8), bitorder="little")
                allowed = np.flatnonzero(bits[: raw.numel()]).tolist()
                values = {index: float(raw[index]) for index in allowed}
                top_allowed = sorted(
                    values, key=lambda index: (-values[index], index)
                )
                history = list(input_batch.req_output_token_ids[batch_index] or [])
                _emit(
                    "grammar_logits",
                    request_id=request_id,
                    history=history,
                    prompt_token_count=int(input_batch.num_prompt_tokens[batch_index]),
                    num_computed_tokens=int(
                        input_batch.num_computed_tokens_cpu[batch_index]
                    ),
                    logits_shape=list(logits.shape),
                    logits_dtype=str(logits.dtype),
                    raw_logits_sha256=hashlib.sha256(
                        raw.view(torch.uint8).numpy().tobytes()
                    ).hexdigest(),
                    mask_sha256=hashlib.sha256(packed.tobytes()).hexdigest(),
                    allowed_ids=allowed,
                    allowed_logits=values,
                    top_allowed_ids=top_allowed,
                    candidate_logits={
                        index: float(raw[index]) for index in candidate_ids
                    },
                )
        return original_apply(scheduler_output, grammar_output, input_batch, logits)

    utils.apply_grammar_bitmask = apply_grammar_bitmask
    import sys
    runner = sys.modules.get("vllm.v1.worker.gpu_model_runner")
    if runner is not None:
        runner.apply_grammar_bitmask = apply_grammar_bitmask


def _patch_processors_and_model() -> None:
    from vllm.models.minimax_m3.common.mm_preprocess import (
        MiniMaxM3VLMultiModalProcessor,
    )
    from vllm.models.minimax_m3.common.vision_tower import (
        MiniMaxVLMultiModalProjector,
        MiniMaxVLPatchMerger,
        MiniMaxVLVisionModel,
    )
    from vllm.models.minimax_m3.nvidia.model import (
        MiniMaxM3Attention,
        MiniMaxM3MoE,
        MiniMaxM3SparseAttention,
        MiniMaxM3SparseForConditionalGeneration,
    )
    from vllm.transformers_utils.processors.minimax_m3 import MiniMaxVLProcessor
    from vllm.v1.attention.backends import cpu_attn

    original_cpu_scheduler_metadata = cpu_attn.ops.cpu_attn_get_scheduler_metadata

    def cpu_scheduler_metadata(*args, **kwargs):
        # dense_attention_cpu consumes the common paged metadata, not this
        # optional C++ scheduler scratchpad. The native C++ helper rejects the
        # tiny fixture's head_dim=8 before that functional path can run.
        tiny_functional_dense = (
            kwargs.get("head_dim") == 8
            and kwargs.get("num_heads") == 4
            and kwargs.get("num_kv_heads") == 1
            and kwargs.get("dtype") == torch.float32
            and kwargs.get("kv_cache_dtype") == "auto"
        )
        if tiny_functional_dense:
            _emit("functional_cpu_attention_metadata", scheduler_metadata=None)
            return None
        return original_cpu_scheduler_metadata(*args, **kwargs)

    cpu_attn.ops.cpu_attn_get_scheduler_metadata = cpu_scheduler_metadata
    original_conditional_load = (
        MiniMaxM3SparseForConditionalGeneration.load_weights
    )

    def conditional_load_weights(self, weights):
        # This scoped fixture is already serialized with exact vLLM canonical
        # parameter names (including fused QKV/gate-up/expert tensors). Use the
        # same alias-aware state_dict loading proven by native v3 instead of
        # sending complete fused tensors through per-shard weight loaders.
        original_weights = list(weights)
        mapped_weights = list(self.hf_to_vllm_mapper.apply(iter(original_weights)))
        parameters = dict(self.named_parameters())
        mapped = dict(mapped_weights)
        exact_fixture_layout = (
            self.quant_config is None
            and len(mapped) == len(mapped_weights)
            and set(mapped) == set(parameters)
            and all(
                value.dtype == torch.float32
                and value.shape == parameters[name].shape
                for name, value in mapped.items()
            )
        )
        if not exact_fixture_layout:
            return original_conditional_load(self, iter(original_weights))
        by_parameter = {
            id(parameter): mapped[name]
            for name, parameter in parameters.items()
        }
        expanded_weights = {
            name: by_parameter[id(parameter)]
            for name, parameter in self.named_parameters(remove_duplicate=False)
        }
        incompatible = self.load_state_dict(expanded_weights, strict=False)
        if incompatible.unexpected_keys:
            raise RuntimeError(
                f"unexpected fixture keys: {sorted(incompatible.unexpected_keys)}"
            )
        missing_parameters = set(incompatible.missing_keys) & set(parameters)
        if missing_parameters:
            raise RuntimeError(
                f"missing fixture parameters: {sorted(missing_parameters)}"
            )
        _emit(
            "fixture_weight_load",
            learned_tensors=len(mapped),
            canonical_parameters=len(parameters),
            aliased_parameter_keys=len(expanded_weights),
            runtime_only_missing_keys=sorted(incompatible.missing_keys),
            layout="exact_canonical_fp32_state_dict",
        )
        return set(mapped)

    MiniMaxM3SparseForConditionalGeneration.load_weights = conditional_load_weights

    original_processor = MiniMaxVLProcessor.__call__

    def processor_call(self, *args, **kwargs):
        output = original_processor(self, *args, **kwargs)
        _emit(
            "processor",
            input_ids_shape=_shape(output.get("input_ids")),
            image_grid_thw=_ids(output.get("image_grid_thw")),
            video_grid_thw=_ids(output.get("video_grid_thw")),
            pixel_shape=_shape(output.get("pixel_values")),
            pixel_sha256=_tensor_sha(output.get("pixel_values")),
            video_pixel_shape=_shape(output.get("pixel_values_videos")),
            video_pixel_sha256=_tensor_sha(output.get("pixel_values_videos")),
        )
        return output

    MiniMaxVLProcessor.__call__ = processor_call
    original_apply = MiniMaxM3VLMultiModalProcessor.apply

    def apply_prompt_updates(self, inputs, timing_ctx=None):
        output = original_apply(self, inputs, timing_ctx)
        prompt_ids = output.get("prompt_token_ids") if hasattr(output, "get") else None
        _emit(
            "prompt_update",
            prompt_token_ids=_ids(prompt_ids),
            prompt_token_count=len(prompt_ids) if prompt_ids is not None else None,
            image_placeholders=prompt_ids.count(IMAGE_ID) if prompt_ids is not None else None,
            video_placeholders=prompt_ids.count(VIDEO_ID) if prompt_ids is not None else None,
        )
        return output

    MiniMaxM3VLMultiModalProcessor.apply = apply_prompt_updates
    original_embed = MiniMaxM3SparseForConditionalGeneration.embed_multimodal

    def embed_multimodal(self, *args, **kwargs):
        output = original_embed(self, *args, **kwargs)
        _emit(
            "embed_multimodal",
            output_shapes=[_shape(value) for value in output],
            output_sha256=[_tensor_sha(value) for value in output],
        )
        return output

    MiniMaxM3SparseForConditionalGeneration.embed_multimodal = embed_multimodal
    original_vision = MiniMaxVLVisionModel.forward

    def vision_forward(self, *args, **kwargs):
        output = original_vision(self, *args, **kwargs)
        _emit("vision", output_shape=_shape(output), output_sha256=_tensor_sha(output))
        return output

    MiniMaxVLVisionModel.forward = vision_forward
    original_projector = MiniMaxVLMultiModalProjector.forward

    def projector_forward(self, *args, **kwargs):
        output = original_projector(self, *args, **kwargs)
        _emit(
            "projector", output_shape=_shape(output), output_sha256=_tensor_sha(output)
        )
        return output

    MiniMaxVLMultiModalProjector.forward = projector_forward
    original_merger = MiniMaxVLPatchMerger.forward

    def merger_forward(self, *args, **kwargs):
        output = original_merger(self, *args, **kwargs)
        _emit("patch_merger", output_shape=_shape(output), output_sha256=_tensor_sha(output))
        return output

    MiniMaxVLPatchMerger.forward = merger_forward

    for cls, kind in (
        (MiniMaxM3MoE, "moe"),
        (MiniMaxM3Attention, "dense_attention"),
        (MiniMaxM3SparseAttention, "sparse_attention"),
    ):
        original_forward = cls.forward

        def forward(self, *args, _original=original_forward, _kind=kind, **kwargs):
            output = _original(self, *args, **kwargs)
            _emit(_kind, output_shape=_shape(output))
            return output

        cls.forward = forward


def _forward_tensor_event(component: str, value, *, layer: int | None = None) -> None:
    if os.environ.get("P4_MINIMAX_FORWARD_EVIDENCE") != "1" or not hasattr(value, "detach"):
        return
    raw = value.detach().cpu().contiguous()
    canonical = raw
    if os.environ.get("P4_MINIMAX_HTTP") == "mixed":
        basis = json.loads(os.environ["P4_MINIMAX_HIDDEN_BASIS"])
        inverse = sorted(range(len(basis)), key=lambda index: basis[index])
        canonical = raw.index_select(
            -1, torch.tensor(inverse, dtype=torch.long, device=raw.device)
        ).contiguous()
    fields = {
        "component": component,
        "layer": layer,
        "shape": list(raw.shape),
        "raw_sha256": _tensor_sha(raw),
        "canonical_sha256": _tensor_sha(canonical),
    }
    if canonical.numel() <= 10000:
        fields["canonical_values"] = canonical.tolist()
    else:
        fields["canonical_last_values"] = canonical.reshape(-1, canonical.shape[-1])[-1].tolist()
    _emit("forward_tensor", **fields)


def _patch_forward_evidence() -> None:
    from vllm.models.minimax_m3.nvidia.model import (
        MiniMaxM3Attention,
        MiniMaxM3DecoderLayer,
        MiniMaxM3MLP,
        MiniMaxM3Model,
        MiniMaxM3MoE,
        MiniMaxM3SparseAttention,
        MiniMaxM3SparseForConditionalGeneration,
    )

    original_model = MiniMaxM3Model.forward

    def model_forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs):
        for index, layer in enumerate(self.layers):
            layer._p4_layer_index = index
            layer.self_attn._p4_layer_index = index
            ffn = layer.block_sparse_moe if layer.is_moe_layer else layer.mlp
            ffn._p4_layer_index = index
        if inputs_embeds is not None:
            _forward_tensor_event("language_input", inputs_embeds)
        output = original_model(
            self, input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs
        )
        hidden = output[0] if isinstance(output, tuple) else output
        _forward_tensor_event("language_output", hidden)
        return output

    MiniMaxM3Model.forward = model_forward
    original_layer = MiniMaxM3DecoderLayer.forward

    def layer_forward(self, *args, **kwargs):
        output = original_layer(self, *args, **kwargs)
        index = getattr(self, "_p4_layer_index", None)
        _forward_tensor_event("decoder_hidden", output[0], layer=index)
        _forward_tensor_event("decoder_residual", output[1], layer=index)
        return output

    MiniMaxM3DecoderLayer.forward = layer_forward
    for cls, component in (
        (MiniMaxM3Attention, "attention"),
        (MiniMaxM3SparseAttention, "attention"),
        (MiniMaxM3MLP, "ffn"),
        (MiniMaxM3MoE, "ffn"),
    ):
        original = cls.forward

        def component_forward(self, *args, _original=original, _component=component, **kwargs):
            output = _original(self, *args, **kwargs)
            _forward_tensor_event(
                _component, output, layer=getattr(self, "_p4_layer_index", None)
            )
            return output

        cls.forward = component_forward

    from vllm.models.minimax_m3.common.vision_tower import (
        MiniMaxVLAttention,
        MiniMaxVLEncoder,
        MiniMaxVLEncoderLayer,
        MiniMaxVLMultiModalProjector,
        MiniMaxVLPatchEmbed,
        MiniMaxVLPatchMerger,
        MiniMaxVLVisionModel,
        MiniMaxVLVisionTransformer,
    )

    original_encoder = MiniMaxVLEncoder.forward

    def encoder_forward(self, *args, **kwargs):
        for index, layer in enumerate(self.layers):
            layer._p4_layer_index = index
            layer.self_attn._p4_layer_index = index
        return original_encoder(self, *args, **kwargs)

    MiniMaxVLEncoder.forward = encoder_forward
    for cls, component in (
        (MiniMaxVLPatchEmbed, "vision_patch_embedding"),
        (MiniMaxVLAttention, "vision_attention"),
        (MiniMaxVLEncoderLayer, "vision_encoder_layer"),
        (MiniMaxVLVisionTransformer, "vision_transformer"),
        (MiniMaxVLMultiModalProjector, "vision_projector"),
        (MiniMaxVLPatchMerger, "vision_patch_merger"),
        (MiniMaxVLVisionModel, "vision_model"),
    ):
        original = cls.forward

        def vision_forward(self, *args, _original=original, _component=component, **kwargs):
            output = _original(self, *args, **kwargs)
            _forward_tensor_event(
                _component, output, layer=getattr(self, "_p4_layer_index", None)
            )
            return output

        cls.forward = vision_forward

    original_embed = MiniMaxM3SparseForConditionalGeneration.embed_multimodal

    def embed_forward(self, *args, **kwargs):
        output = original_embed(self, *args, **kwargs)
        for index, value in enumerate(output):
            _forward_tensor_event(f"multimodal_embedding_{index}", value)
        return output

    MiniMaxM3SparseForConditionalGeneration.embed_multimodal = embed_forward


def install_runtime_adapters() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True
    _patch_media()
    _patch_tokenizer()
    _patch_grammar_evidence()
    _patch_processors_and_model()
    _patch_forward_evidence()
    _emit("adapter_installed", mode=os.environ.get("P4_MINIMAX_HTTP"))
