"""Small, strict JSON/base64 codec shared by offline export and runtime import.

The SHA-256 envelope detects accidental corruption and binds an expected
artifact when its digest is supplied out of band. It is not a signature and
does not authenticate an attacker who can replace both payload and digest.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
from pathlib import Path

MAX_JSON_BYTES = 64 * 1024 * 1024


def canonical_json(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def digest_json(value: object) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def encode_bytes(value: bytes) -> str:
    return base64.b64encode(value).decode("ascii")


def decode_bytes(value: object) -> bytes:
    if not isinstance(value, str):
        raise ValueError("byte field must use a base64 string")
    try:
        result = base64.b64decode(value, validate=True)
    except (ValueError, binascii.Error):
        raise ValueError("invalid base64 byte field") from None
    if encode_bytes(result) != value:
        raise ValueError("byte field must use canonical base64")
    return result


def require_int(value: object, label: str, upper: int | None = None) -> int:
    if type(value) is not int or value < 0 or (upper is not None and value >= upper):
        raise ValueError(f"invalid {label}")
    return value


def require_sha256(value: object, label: str) -> str:
    """Normalize invalid digest errors before constant-time string comparison."""
    if not isinstance(value, str) or len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise ValueError(f"invalid {label}")
    return value


def require_keys(value: object, keys: set[str], label: str) -> dict:
    if not isinstance(value, dict) or value.keys() != keys:
        raise ValueError(f"unexpected fields in {label}")
    return value


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result: dict = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


def read_bounded_bytes(path: Path) -> bytes:
    """Read once so a caller can hash and parse the exact same snapshot."""
    with Path(path).open("rb") as stream:
        raw = stream.read(MAX_JSON_BYTES + 1)
    if len(raw) > MAX_JSON_BYTES:
        raise ValueError("JSON artifact exceeds the size limit")
    return raw


def parse_json(raw: bytes) -> object:
    """Reject duplicate keys and nonstandard constants in an already read buffer."""
    if len(raw) > MAX_JSON_BYTES:
        raise ValueError("JSON artifact exceeds the size limit")
    def invalid_constant(_: str) -> None:
        raise ValueError("nonstandard JSON number")
    try:
        return json.loads(raw, object_pairs_hook=_unique_object, parse_constant=invalid_constant)
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ValueError("invalid JSON artifact") from None


def load_json(path: Path) -> object:
    return parse_json(read_bounded_bytes(path))
