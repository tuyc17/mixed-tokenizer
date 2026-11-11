"""Lossless transport between a trusted frontend and the vLLM adapter.

The JSON envelope preserves pre-tokenizer boundaries.  Output uses one private
use Unicode character per mixed byte because vLLM's text APIs require ``str``.
This carrier is public framing, not another secret permutation or UTF-8 decode.
"""

from __future__ import annotations

import hmac

from .codec import decode_bytes, parse_json, require_keys
from .runtime import MixedTokenizer

INPUT_PREFIX = "mixed-input-v1:"
CARRIER_BASE = 0xE000
MAX_INPUT_BYTES = 4 * 1024 * 1024


def bytes_to_carrier(data: bytes) -> str:
    """Represent arbitrary mixed bytes without replacement or normalization."""
    if not isinstance(data, bytes):
        raise TypeError("output carrier requires bytes")
    return "".join(chr(CARRIER_BASE + byte) for byte in data)


def carrier_to_bytes(text: str) -> bytes:
    """Reject ordinary text, padding sentinels and damaged output framing."""
    if not isinstance(text, str):
        raise TypeError("carrier must be a string")
    values = [ord(char) - CARRIER_BASE for char in text]
    if any(value < 0 or value >= 256 for value in values):
        raise ValueError("invalid mixed byte carrier")
    return bytes(values)


def encode_envelope(text: str, tokenizer: MixedTokenizer) -> list[int]:
    """Tokenize ordinary mixed segments; only explicit added events carry IDs.

    No plaintext decoding or Unicode pre-tokenization occurs in the service.
    Profile binding prevents silently tokenizing an envelope with another map.
    """
    if not isinstance(text, str) or not text.startswith(INPUT_PREFIX):
        raise ValueError("expected a mixed-input-v1 envelope")
    if len(text) > MAX_INPUT_BYTES:
        raise ValueError("input envelope exceeds the size limit")
    try:
        raw = text[len(INPUT_PREFIX) :].encode("ascii")
    except UnicodeEncodeError:
        raise ValueError("input envelope must use canonical ASCII JSON") from None
    payload = require_keys(
        parse_json(raw),
        {"format", "profile_id", "artifact_sha256", "segments"},
        "input envelope",
    )
    if payload["format"] != "mixed-input-v1":
        raise ValueError("unsupported input envelope version")
    if payload["profile_id"] != tokenizer.profile_id:
        raise ValueError("input profile does not match loaded tokenizer")
    digest = payload["artifact_sha256"]
    if (
        not isinstance(digest, str)
        or not digest.isascii()
        or not hmac.compare_digest(digest, tokenizer.artifact_digest)
    ):
        raise ValueError("input artifact does not match loaded tokenizer")
    segments = payload["segments"]
    if not isinstance(segments, list):
        raise ValueError("segments must be a list")  # noqa: TRY004 -- JSON protocol validation
    ids: list[int] = []
    for segment in segments:
        if not isinstance(segment, dict):
            raise ValueError("invalid segment")  # noqa: TRY004 -- JSON protocol validation
        if segment.get("kind") == "ordinary":
            segment = require_keys(segment, {"kind", "bytes_b64"}, "ordinary segment")
            data = decode_bytes(segment["bytes_b64"])
            if not data:
                raise ValueError("ordinary segment must not be empty")
            ids.extend(tokenizer.encode_segment(data))
        elif segment.get("kind") == "added":
            segment = require_keys(segment, {"kind", "id"}, "added segment")
            ids.append(tokenizer.accept_added_id(segment["id"]))
        else:
            raise ValueError("unsupported segment kind")
    return ids
