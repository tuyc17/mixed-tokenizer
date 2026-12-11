"""Process-local Qwen adapters for the isolated P4 native/mixed HTTP fixture.

Loaded by a generated sitecustomize only in this fixture's server processes.
No model tensor, sampler result, processor output, or HTTP route is replaced.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import traceback

QWEN_PROFILES = {"qwen36-27b", "qwen38-27b-current"}
IMAGE_ID = 248056
VIDEO_ID = 248057
VISION_START_ID = 248053
VISION_END_ID = 248054
TIMESTAMP_TEXT = "<0.0 seconds>"
TIMESTAMP_TEXTS = ("<0.0 seconds>", "<0.5 seconds>", "<1.0 seconds>")
EVENT_PREFIX = "P4_QWEN_EVIDENCE "
_INSTALLED = False
_COUNTER = 0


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
        sort_keys=True, separators=(",", ":"), default=_json_default,
    ) + "\n"
    os.write(2, line.encode("utf-8"))


def _tensor_sha(value) -> str | None:
    try:
        import torch
        tensor = value.detach().cpu().contiguous()
        return hashlib.sha256(tensor.view(torch.uint8).numpy().tobytes()).hexdigest()
    except (AttributeError, TypeError, RuntimeError):
        return None


def _shape(value) -> list[int] | None:
    try:
        return list(value.shape)
    except (AttributeError, TypeError):
        return None


def _ids(value):
    return value.detach().cpu().tolist() if hasattr(value, "detach") else value


def _source_freeze_reference() -> dict | None:
    """Return the launcher's exact freeze identity for startup log binding."""
    raw = os.environ.get("P4_QWEN_SOURCE_FREEZE_JSON")
    if raw is None:
        return None
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError("invalid P4_QWEN_SOURCE_FREEZE_JSON") from error
    if not isinstance(value, dict) or set(value) != {"id", "path", "sha256"}:
        raise ValueError("Qwen source freeze requires exactly id/path/sha256")
    if (
        not isinstance(value["id"], str)
        or not value["id"]
        or not isinstance(value["path"], str)
        or not value["path"]
        or not isinstance(value["sha256"], str)
        or len(value["sha256"]) != 64
        or not set(value["sha256"]).issubset(frozenset("0123456789abcdef"))
    ):
        raise ValueError("invalid Qwen source freeze identity")
    return {name: value[name] for name in ("id", "path", "sha256")}


def _is_qwen(runtime) -> bool:
    return (
        os.environ.get("P4_QWEN_HTTP") in QWEN_PROFILES
        and getattr(runtime, "model_vocab_size", None) == 248320
        and getattr(runtime, "smolvlm_media", None) is None
    )


def _timestamp_ids(text: str) -> list[int]:
    raw = os.environ.get("P4_QWEN_TIMESTAMP_IDS")
    bindings = json.loads(raw) if raw else None
    ids = bindings.get(text) if isinstance(bindings, dict) else None
    if text not in TIMESTAMP_TEXTS or not isinstance(ids, list) or not ids or any(type(item) is not int for item in ids):
        raise ValueError("reviewed fixed video timestamp IDs are unavailable")
    return list(ids)



def _special_literals(tokenizer) -> dict[str, int]:
    from mixed_tokenizer.transport import bytes_to_carrier
    literals = {
        "<|vision_start|>": VISION_START_ID,
        "<|vision_end|>": VISION_END_ID,
        "<|image_pad|>": IMAGE_ID,
        "<|video_pad|>": VIDEO_ID,
    }
    for text, token_id in tuple(literals.items()):
        literals[bytes_to_carrier(tokenizer.mixed.token_bytes(token_id))] = token_id
    return literals


def _special_ids(tokenizer, text: object, *, allow_empty: bool = False) -> list[int] | None:
    if not isinstance(text, str) or (not text and not allow_empty):
        return None
    literals = _special_literals(tokenizer)
    ordered = sorted([*literals, *TIMESTAMP_TEXTS], key=len, reverse=True)
    ids: list[int] = []
    position = 0
    while position < len(text):
        match = next((item for item in ordered if text.startswith(item, position)), None)
        if match is None:
            return None
        ids.extend(_timestamp_ids(match) if match in TIMESTAMP_TEXTS else [literals[match]])
        position += len(match)
    return ids


def _carrier_special_text(tokenizer, text):
    if isinstance(text, str):
        values = [text]
        single = True
    elif isinstance(text, list) and all(isinstance(item, str) for item in text):
        values = text
        single = False
    else:
        return text
    converted = []
    for value in values:
        if _special_ids(tokenizer, value, allow_empty=True) is None:
            return text
        for native, token_id in (
            ("<|vision_start|>", VISION_START_ID), ("<|vision_end|>", VISION_END_ID),
            ("<|image_pad|>", IMAGE_ID), ("<|video_pad|>", VIDEO_ID),
        ):
            value = value.replace(native, getattr(tokenizer, {
                VISION_START_ID: "vision_start_token", VISION_END_ID: "vision_end_token",
                IMAGE_ID: "image_token", VIDEO_ID: "video_token",
            }[token_id]))
        converted.append(value)
    return converted[0] if single else converted


def _patch_tokenizer() -> None:
    from transformers import BatchEncoding
    from mixed_tokenizer.transport import bytes_to_carrier
    from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer
    if getattr(MixedVllmTokenizer, "_p4_qwen_patched", False):
        return
    original_init = MixedVllmTokenizer.__init__
    original_encode = MixedVllmTokenizer.encode
    original_call = MixedVllmTokenizer.__call__

    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        if not _is_qwen(self.mixed):
            return
        for name, token_id in (
            ("image", IMAGE_ID), ("video", VIDEO_ID),
            ("vision_start", VISION_START_ID), ("vision_end", VISION_END_ID),
        ):
            setattr(self, name + "_token", bytes_to_carrier(self.mixed.token_bytes(token_id)))
            setattr(self, name + "_token_id", token_id)

    def encode(self, text, *args, **kwargs):
        if getattr(self, "mixed", None) is not None and _is_qwen(self.mixed):
            if text in TIMESTAMP_TEXTS and kwargs.get("add_special_tokens") is False:
                return _timestamp_ids(text)
            ids = _special_ids(self, text)
            if ids is not None:
                return ids
        return original_encode(self, text, *args, **kwargs)

    def __call__(self, text, *args, **kwargs):
        if getattr(self, "mixed", None) is None or not _is_qwen(self.mixed):
            return original_call(self, text, *args, **kwargs)
        single = isinstance(text, str)
        values = [text] if single else text
        if not isinstance(values, list):
            return original_call(self, text, *args, **kwargs)
        parsed = [_special_ids(self, value, allow_empty=True) for value in values]
        if any(value is None for value in parsed):
            return original_call(self, text, *args, **kwargs)
        return_tensors = kwargs.pop("return_tensors", None)
        kwargs.pop("padding", None)
        kwargs.pop("return_token_type_ids", None)
        kwargs.pop("add_special_tokens", None)
        truncation = kwargs.pop("truncation", False)
        if truncation is not False:
            raise ValueError("special-only processor text cannot be truncated")
        if kwargs not in ({}, {"return_attention_mask": True}):
            raise ValueError(f"unsupported special-only processor kwargs: {sorted(kwargs)}")
        rows = list(parsed)
        ids = rows[0] if single else rows
        masks = ([1] * len(rows[0]) if single else [[1] * len(row) for row in rows])
        return BatchEncoding(
            {"input_ids": ids, "attention_mask": masks}, tensor_type=return_tensors
        )

    MixedVllmTokenizer.__init__ = __init__
    MixedVllmTokenizer.encode = encode
    MixedVllmTokenizer.__call__ = __call__
    MixedVllmTokenizer._p4_qwen_patched = True


class _QwenMediaRuntime:
    """Delegate the strict Smol-era media validator with Qwen control IDs."""
    def __init__(self, runtime):
        self._runtime = runtime
        self.smolvlm_media = {"image_token_id": IMAGE_ID}
        self.smolvlm_video = {"target_ids": [VISION_START_ID, VIDEO_ID, VISION_END_ID]}

    def __getattr__(self, name):
        return getattr(self._runtime, name)


def _patch_media() -> None:
    import mixed_tokenizer.media as media
    if getattr(media, "_p4_qwen_patched", False):
        return
    original = media.decode_media_envelope

    def decode(text, runtime):
        if _is_qwen(runtime):
            runtime = _QwenMediaRuntime(runtime)
        return original(text, runtime)

    media.decode_media_envelope = decode
    media._p4_qwen_patched = True


def _patch_processors_and_model() -> None:
    from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
    from vllm.model_executor.models.qwen3_vl import (
        Qwen3_VisionPatchMerger, Qwen3_VisionTransformer, Qwen3VLMultiModalProcessor,
    )
    from vllm.multimodal.processing.processor import BaseMultiModalProcessor
    from vllm.multimodal.processing.context import InputProcessingContext
    if getattr(Qwen3VLProcessor, "_p4_qwen_patched", False):
        return
    original_context_call = InputProcessingContext.call_hf_processor
    def context_call(self, processor, *args, **kwargs):
        try:
            output = original_context_call(self, processor, *args, **kwargs)
        except Exception as error:
            _emit("processor_error", error_type=f"{type(error).__module__}.{type(error).__name__}",
                  error_message=str(error), traceback=traceback.format_exc())
            raise
        runtime = getattr(self.get_tokenizer(), "mixed", None)
        _emit(
            "context_processor", mode="mixed" if runtime is not None else "native",
            processor_class=f"{type(processor).__module__}.{type(processor).__qualname__}",
            keys=sorted(output.keys()),
            image_grid=_shape(output.get("image_grid_thw")),
            video_grid=_shape(output.get("video_grid_thw")),
            pixel_sha256=_tensor_sha(output.get("pixel_values")),
            video_pixel_sha256=_tensor_sha(output.get("pixel_values_videos")),
        )
        return output
    InputProcessingContext.call_hf_processor = context_call
    original_hf_call = BaseMultiModalProcessor._call_hf_processor
    def hf_call(self, *args, **kwargs):
        output = original_hf_call(self, *args, **kwargs)
        runtime = getattr(self.info.get_tokenizer(), "mixed", None)
        _emit(
            "hf_processor", mode="mixed" if runtime is not None else "native",
            keys=sorted(output.keys()),
            image_grid=_shape(output.get("image_grid_thw")),
            video_grid=_shape(output.get("video_grid_thw")),
            pixel_sha256=_tensor_sha(output.get("pixel_values")),
            video_pixel_sha256=_tensor_sha(output.get("pixel_values_videos")),
        )
        return output
    BaseMultiModalProcessor._call_hf_processor = hf_call
    original_call = Qwen3VLProcessor.__call__

    def processor_call(self, *args, **kwargs):
        tokenizer = getattr(self, "tokenizer", None)
        is_mixed = getattr(tokenizer, "mixed", None) is not None
        if is_mixed and _is_qwen(tokenizer.mixed):
            if "text" in kwargs:
                kwargs["text"] = _carrier_special_text(tokenizer, kwargs["text"])
            elif len(args) >= 2:
                args = (args[0], _carrier_special_text(tokenizer, args[1]), *args[2:])
        output = original_call(self, *args, **kwargs)
        _emit(
            "processor", mode="mixed" if is_mixed else "native",
            input_ids=_ids(output.get("input_ids", [])),
            image_grid=_shape(output.get("image_grid_thw")),
            video_grid=_shape(output.get("video_grid_thw")),
            pixel_sha256=_tensor_sha(output.get("pixel_values")),
            video_pixel_sha256=_tensor_sha(output.get("pixel_values_videos")),
        )
        return output

    Qwen3VLProcessor.__call__ = processor_call
    Qwen3VLProcessor._p4_qwen_patched = True
    original_apply = Qwen3VLMultiModalProcessor.apply

    def apply(self, *args, **kwargs):
        output = original_apply(self, *args, **kwargs)
        runtime = getattr(self.info.get_tokenizer(), "mixed", None)
        _emit(
            "prompt", mode="mixed" if runtime is not None else "native",
            prompt_token_ids=list(output.get("prompt_token_ids", [])),
            placeholders={key: [vars(item) for item in value]
                          for key, value in output.get("mm_placeholders", {}).items()},
        )
        return output

    Qwen3VLMultiModalProcessor.apply = apply
    original_visual = Qwen3_VisionTransformer.forward

    def visual_forward(self, *args, **kwargs):
        output = original_visual(self, *args, **kwargs)
        _emit("visual", input_shape=_shape(args[0]) if args else None,
              input_sha256=_tensor_sha(args[0]) if args else None,
              grid_thw=_ids(args[1]) if len(args) > 1 else _ids(kwargs.get("grid_thw")),
              output_shape=_shape(output), output_sha256=_tensor_sha(output))
        return output

    Qwen3_VisionTransformer.forward = visual_forward
    original_merger = Qwen3_VisionPatchMerger.forward

    def merger_forward(self, *args, **kwargs):
        output = original_merger(self, *args, **kwargs)
        _emit("projector", output_shape=_shape(output), output_sha256=_tensor_sha(output))
        return output

    Qwen3_VisionPatchMerger.forward = merger_forward


def install_runtime_adapters() -> None:
    global _INSTALLED
    source_freeze = _source_freeze_reference()
    if _INSTALLED:
        return
    _INSTALLED = True
    _patch_media()
    _patch_tokenizer()
    _patch_processors_and_model()
    fields = {"timestamp_bridge": TIMESTAMP_TEXT}
    if source_freeze is not None:
        fields["source_freeze"] = source_freeze
    _emit("adapter_installed", **fields)
