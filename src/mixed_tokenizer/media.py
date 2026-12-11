"""Strict SmolVLM media framing over the existing completion prompt field.

RGB pixels/frames are native multimodal inputs, not encrypted data. Digests bind
shape and payload for integrity; they are not caller authentication.
"""
from __future__ import annotations

import hashlib
import hmac
from collections.abc import Mapping

from .codec import canonical_json, decode_bytes, encode_bytes, parse_json, require_keys

MEDIA_INPUT_FORMAT = "mixed-input-v2"
MEDIA_INPUT_PREFIX = MEDIA_INPUT_FORMAT + ":"
MAX_MEDIA_ITEMS = 2
MAX_MEDIA_EDGE = 512
MAX_MEDIA_BYTES = 4 * 512 * 512 * 3


def envelope_from_ids(runtime, ids: list[int]) -> str:
    """Build an internal envelope for reviewed image replacement IDs."""
    controls = getattr(runtime, "smolvlm_media", None)
    if not isinstance(controls, Mapping):
        raise ValueError("loaded artifact has no SmolVLM media controls")
    newline = controls["newline_token_id"]
    segments = []
    newline_run = 0

    def flush_newlines():
        nonlocal newline_run
        if newline_run:
            segments.append({
                "kind": "ordinary",
                "bytes_b64": encode_bytes(runtime.token_bytes(newline) * newline_run),
            })
            newline_run = 0

    for token_id in ids:
        if token_id == newline:
            newline_run += 1
            continue
        flush_newlines()
        if token_id in runtime.added_ids:
            segments.append({"kind": "added", "id": token_id})
        else:
            raise ValueError("replacement contains an unreviewed ordinary token")
    flush_newlines()
    payload = {
        "format": "mixed-input-v1",
        "profile_id": runtime.profile_id,
        "artifact_sha256": runtime.artifact_digest,
        "segments": segments,
    }
    return "mixed-input-v1:" + canonical_json(payload).decode("ascii")


def validate_video_metadata(metadata: object, shape: list[int]) -> dict:
    """Bind a presampled 1--4 frame clip to its native HF metadata."""
    import math

    frames, height, width, channels = shape
    metadata = require_keys(
        metadata,
        {"total_num_frames", "fps", "duration", "frames_indices", "height", "width"},
        "video metadata",
    )
    for name in ("total_num_frames", "height", "width"):
        if type(metadata[name]) is not int:
            raise ValueError(f"video metadata {name} must be an integer")
    if not isinstance(metadata["frames_indices"], list) or any(
        type(index) is not int for index in metadata["frames_indices"]
    ):
        raise ValueError("video frames_indices must be an integer list")
    fps = metadata["fps"]
    duration = metadata["duration"]
    if (
        type(fps) not in {int, float}
        or type(duration) not in {int, float}
        or not math.isfinite(fps)
        or not math.isfinite(duration)
        or not 0 < fps <= 24
        or not 0 <= duration < 60
        or not math.isclose(duration, frames / fps, rel_tol=0, abs_tol=1e-6)
    ):
        raise ValueError("unsupported video fps or duration")
    if (
        metadata["total_num_frames"] != frames
        or metadata["height"] != height
        or metadata["width"] != width
        or metadata["frames_indices"] != list(range(frames))
        or channels != 3
        or any(int(index / fps) >= 60 for index in range(frames))
    ):
        raise ValueError("video metadata does not match the bounded frames")
    return {
        "total_num_frames": frames,
        "fps": float(fps),
        "duration": float(duration),
        "frames_indices": list(range(frames)),
        "height": height,
        "width": width,
    }


def video_target_envelope(runtime) -> str:
    if runtime.smolvlm_video is None or runtime.video_target_bytes is None:
        raise ValueError("loaded artifact has no SmolVLM video controls")
    payload = {
        "format": "mixed-input-v1",
        "profile_id": runtime.profile_id,
        "artifact_sha256": runtime.artifact_digest,
        "segments": [{
            "kind": "ordinary",
            "bytes_b64": encode_bytes(runtime.video_target_bytes),
        }],
    }
    return "mixed-input-v1:" + canonical_json(payload).decode("ascii")


def serialize_media_envelope(envelope: dict) -> str:
    require_keys(
        envelope,
        {"format", "profile_id", "artifact_sha256", "segments", "media"},
        "media input envelope",
    )
    if envelope["format"] != MEDIA_INPUT_FORMAT:
        raise ValueError("unsupported media input envelope")
    return MEDIA_INPUT_PREFIX + canonical_json(envelope).decode("ascii")


def _text_v1(payload: dict) -> str:
    return "mixed-input-v1:" + canonical_json({
        "format": "mixed-input-v1",
        "profile_id": payload["profile_id"],
        "artifact_sha256": payload["artifact_sha256"],
        "segments": payload["segments"],
    }).decode("ascii")


def decode_media_envelope(text: str, runtime):
    """Validate v2 and return a text-only v1 prompt plus native media items."""
    from .transport import MAX_INPUT_BYTES, encode_envelope

    if not isinstance(text, str) or not text.startswith(MEDIA_INPUT_PREFIX):
        raise ValueError("expected a mixed-input-v2 envelope")
    if len(text) > MAX_INPUT_BYTES:
        raise ValueError("media envelope exceeds the size limit")
    try:
        raw = text[len(MEDIA_INPUT_PREFIX):].encode("ascii")
    except UnicodeEncodeError:
        raise ValueError("media envelope must use canonical ASCII JSON") from None
    payload = require_keys(
        parse_json(raw),
        {"format", "profile_id", "artifact_sha256", "segments", "media"},
        "media input envelope",
    )
    if payload["format"] != MEDIA_INPUT_FORMAT or canonical_json(payload) != raw:
        raise ValueError("media envelope must be canonical mixed-input-v2 JSON")
    if payload["profile_id"] != runtime.profile_id:
        raise ValueError("media profile does not match loaded tokenizer")
    if not hmac.compare_digest(payload["artifact_sha256"], runtime.artifact_digest):
        raise ValueError("media artifact does not match loaded tokenizer")
    prompt = _text_v1(payload)
    ids = encode_envelope(prompt, runtime)
    controls = getattr(runtime, "smolvlm_media", None)
    if not isinstance(controls, Mapping):
        raise ValueError("media requires a reviewed SmolVLM artifact")
    media = payload["media"]
    if not isinstance(media, list) or not 1 <= len(media) <= MAX_MEDIA_ITEMS:
        raise ValueError("unsupported media item count")
    if any(not isinstance(item, dict) for item in media):
        raise ValueError("media items must be objects")
    modalities = {item.get("modality") for item in media}
    is_video = modalities == {"video"}
    if is_video:
        if len(media) != 1 or runtime.smolvlm_video is None:
            raise ValueError("this profile accepts exactly one reviewed video")
        target = list(runtime.smolvlm_video["target_ids"])
        target_count = sum(
            ids[index:index + len(target)] == target
            for index in range(len(ids) - len(target) + 1)
        )
        if target_count != 1:
            raise ValueError("video placeholder and media item are not aligned")
    elif modalities == {"image"}:
        if ids.count(controls["image_token_id"]) != len(media):
            raise ValueError("image placeholders and media items are not aligned")
    else:
        raise ValueError("video/image items cannot be mixed in this profile")

    import numpy as np
    from PIL import Image

    images = []
    videos = []
    total_bytes = 0
    for item in media:
        modality = item["modality"]
        required = {"modality", "shape", "data_b64", "sha256"}
        if modality == "video":
            required.add("metadata")
        item = require_keys(item, required, "media item")
        shape = item["shape"]
        expected_rank = 4 if modality == "video" else 3
        if (
            not isinstance(shape, list)
            or len(shape) != expected_rank
            or any(type(value) is not int for value in shape)
            or shape[-1] != 3
            or any(not 1 <= value <= MAX_MEDIA_EDGE for value in shape[-3:-1])
            or (modality == "video" and not 1 <= shape[0] <= 4)
        ):
            raise ValueError("invalid RGB media shape")
        data = decode_bytes(item["data_b64"])
        expected_size = 1
        for extent in shape:
            expected_size *= extent
        total_bytes += len(data)
        if len(data) != expected_size or total_bytes > MAX_MEDIA_BYTES:
            raise ValueError("media payload length or work limit mismatch")
        if not isinstance(item["sha256"], str) or not hmac.compare_digest(
            item["sha256"], hashlib.sha256(data).hexdigest()
        ):
            raise ValueError("media payload digest mismatch")
        array = np.frombuffer(data, dtype=np.uint8).reshape(shape).copy()
        if modality == "image":
            images.append(Image.fromarray(array, mode="RGB"))
        else:
            metadata = validate_video_metadata(item["metadata"], shape)
            videos.append((array, metadata))
    mm_data = (
        {"video": videos[0]}
        if videos
        else {"image": images[0] if len(images) == 1 else images}
    )
    return {"prompt": prompt, "multi_modal_data": mm_data}