"""Authenticated, versioned distribution manifests for mixed-only releases.

Ed25519 authenticates the canonical manifest, while the existing SHA-256 values
continue to bind exact artifact bytes. Trusted public keys and rollback state
always live outside the release. This module deliberately does not implement
network transport or relax any functional/distribution gate.
"""

# Authentication/protocol type errors are invalid untrusted values.
# ruff: noqa: TRY004

from __future__ import annotations

import hashlib
import hmac
import os
import re
import stat
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from .codec import (
    MAX_JSON_BYTES,
    canonical_json,
    decode_bytes,
    encode_bytes,
    parse_json,
    require_int,
    require_keys,
    require_sha256,
)

MANIFEST_FORMAT = "scheme3-stage4-deployment-v2"
TRUST_STORE_FORMAT = "scheme3-stage4-trust-store-v1"
STATE_FORMAT = "scheme3-stage4-state-v1"
SIGNATURE_DOMAIN = b"scheme3-stage4-deployment-v2\0"
KEY_ID_DOMAIN = b"scheme3-ed25519-public-key-v1\0"
SHA256_ROLE = "integrity-and-binding-not-provenance"

_PAYLOAD_KEYS = {
    "format",
    "key_id",
    "version",
    "issued_at",
    "expires_at",
    "sha256_role",
    "selected",
    "files",
}
_OPTIONAL_PAYLOAD_KEYS = {"functional_source_sha256"}
_MAX_FILES = 4096
_TIMESTAMP = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")


@dataclass(frozen=True)
class ReleaseState:
    """Last committed release; version zero is the absent-state bootstrap value."""

    version: int = 0
    manifest_sha256: str | None = None

    def __post_init__(self) -> None:
        require_int(self.version, "release state version", 1 << 63)
        if self.version == 0:
            if self.manifest_sha256 is not None:
                raise ValueError("bootstrap release state cannot bind a manifest")
        else:
            require_sha256(self.manifest_sha256, "committed manifest digest")


@dataclass(frozen=True)
class VerifiedRelease:
    """A complete verification result suitable for a later atomic state commit."""

    root: Path
    manifest: dict[str, Any]
    manifest_sha256: str
    version: int
    key_id: str
    _trusted_keys: Mapping[str, bytes] = field(repr=False, compare=False)
    _state_path: Path | None = field(repr=False, compare=False, default=None)


def _read_regular(path: Path, label: str) -> bytes:
    path = Path(path)
    if path.is_symlink():
        raise ValueError(f"{label} must not be a symlink")
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError(f"{label} must be a regular file")
        raw = stream.read(MAX_JSON_BYTES + 1)
    if len(raw) > MAX_JSON_BYTES:
        raise ValueError(f"{label} exceeds the size limit")
    return raw


def _atomic_write(path: Path, raw: bytes, mode: int) -> None:
    """Write and fsync a same-directory temporary, then atomically replace path."""

    path = Path(path)
    if not path.parent.is_dir():
        raise ValueError("atomic-write parent must be an existing directory")
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    temporary = Path(temporary_name)
    try:
        os.fchmod(descriptor, mode)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def _resolved_root(root: Path) -> Path:
    root = Path(root)
    if root.is_symlink():
        raise ValueError("release root must not be a symlink")
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("release root must be a directory")
    return root


def _external_path(path: Path, root: Path, label: str) -> Path:
    path = Path(path)
    if path.is_symlink():
        raise ValueError(f"{label} must not be a symlink")
    resolved = path.resolve(strict=False)
    if resolved.is_relative_to(root):
        raise ValueError(f"{label} must be outside the release")
    return resolved


def _key_id(raw_public_key: bytes) -> str:
    if len(raw_public_key) != 32:
        raise ValueError("Ed25519 public keys must contain 32 bytes")
    return hashlib.sha256(KEY_ID_DOMAIN + raw_public_key).hexdigest()


def _raw_public_key(public_key: Ed25519PublicKey) -> bytes:
    return public_key.public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )


def public_key_id(public_key: Ed25519PublicKey) -> str:
    """Return the stable trust-store identifier for an Ed25519 public key."""

    if not isinstance(public_key, Ed25519PublicKey):
        raise ValueError("trust stores require Ed25519 public keys")
    return _key_id(_raw_public_key(public_key))


def _validate_key_mapping(keys: Mapping[str, object]) -> dict[str, bytes]:
    if not isinstance(keys, Mapping) or not keys:
        raise ValueError("trusted public-key set must not be empty")
    validated = {}
    for identifier, encoded in keys.items():
        require_sha256(identifier, "trusted key identifier")
        raw = encoded if isinstance(encoded, bytes) else decode_bytes(encoded)
        if len(raw) != 32 or not hmac.compare_digest(_key_id(raw), identifier):
            raise ValueError("trusted public key does not match its identifier")
        validated[identifier] = raw
    return validated


def load_trust_store(path: Path) -> dict[str, bytes]:
    """Load canonical-base64 raw Ed25519 public keys from trusted local storage."""

    document = require_keys(
        parse_json(_read_regular(Path(path), "trusted public-key store")),
        {"format", "keys"},
        "trusted public-key store",
    )
    if document["format"] != TRUST_STORE_FORMAT:
        raise ValueError("unsupported trusted public-key store format")
    return _validate_key_mapping(document["keys"])


def _timestamp(value: object, label: str) -> datetime:
    if not isinstance(value, str) or _TIMESTAMP.fullmatch(value) is None:
        raise ValueError(f"{label} must be canonical UTC second-resolution ISO-8601")
    try:
        parsed = datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
    except ValueError:
        raise ValueError(f"invalid {label}") from None
    if parsed.isoformat().replace("+00:00", "Z") != value:
        raise ValueError(f"noncanonical {label}")
    return parsed


def _utc_now(now: datetime) -> datetime:
    if not isinstance(now, datetime) or now.utcoffset() is None:
        raise ValueError("verification time must be timezone-aware")
    return now.astimezone(UTC)


def _relative_path(value: object) -> str:
    if (
        not isinstance(value, str)
        or not value
        or "\\" in value
        or "\0" in value
        or value == "manifest.json"
    ):
        raise ValueError("invalid signed file path")
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or path.as_posix() != value
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise ValueError("signed file path must be normalized and release-relative")
    return value


def _validate_payload(document: dict[str, Any]) -> dict[str, tuple[int, str]]:
    if document["format"] != MANIFEST_FORMAT:
        raise ValueError("unsupported signed distribution manifest format")
    require_sha256(document["key_id"], "manifest key identifier")
    require_int(document["version"], "release version", 1 << 63)
    if document["version"] < 1:
        raise ValueError("release version must be positive")
    issued = _timestamp(document["issued_at"], "manifest issuance time")
    expires = _timestamp(document["expires_at"], "manifest expiry time")
    if expires <= issued:
        raise ValueError("manifest expiry must follow issuance")
    if document["sha256_role"] != SHA256_ROLE:
        raise ValueError("unexpected SHA-256 role")
    if not isinstance(document["selected"], dict):
        raise ValueError("selected artifacts must remain a JSON object")
    if "functional_source_sha256" in document:
        require_sha256(
            document["functional_source_sha256"], "functional evidence digest"
        )
    files = document["files"]
    if not isinstance(files, list) or len(files) > _MAX_FILES:
        raise ValueError("invalid signed file list")
    expected = {}
    for entry in files:
        entry = require_keys(entry, {"path", "bytes", "sha256"}, "signed file entry")
        path = _relative_path(entry["path"])
        size = require_int(entry["bytes"], "signed file size", MAX_JSON_BYTES + 1)
        checksum = require_sha256(entry["sha256"], "signed file digest")
        if path in expected:
            raise ValueError("duplicate signed file path")
        expected[path] = (size, checksum)
    return expected


def _validate_top_level(document: object, *, signed: bool) -> dict[str, Any]:
    required = _PAYLOAD_KEYS | ({"authentication"} if signed else set())
    optional = _OPTIONAL_PAYLOAD_KEYS
    label = "signed" if signed else "unsigned"
    if not isinstance(document, dict) or not required <= document.keys():
        raise ValueError(f"unexpected fields in {label} distribution manifest")
    if document.keys() - (required | optional):
        raise ValueError(f"unexpected fields in {label} distribution manifest")
    return document


def _signed_manifest(
    document: object,
) -> tuple[dict[str, Any], dict[str, tuple[int, str]], bytes]:
    document = _validate_top_level(document, signed=True)
    expected = _validate_payload(document)
    authentication = require_keys(
        document["authentication"],
        {"algorithm", "signature"},
        "manifest authentication",
    )
    if authentication["algorithm"] != "Ed25519":
        raise ValueError("unsupported manifest signature algorithm")
    signature = decode_bytes(authentication["signature"])
    if len(signature) != 64:
        raise ValueError("Ed25519 manifest signatures must contain 64 bytes")
    payload = {key: value for key, value in document.items() if key != "authentication"}
    return document, expected, canonical_json(payload)


def sign_manifest(manifest_path: Path, private_key_path: Path) -> str:
    """Sign an unsigned v2 manifest with an external unencrypted PKCS8 PEM key."""

    manifest_path = Path(manifest_path)
    release = _resolved_root(manifest_path.parent)
    private_key_path = _external_path(private_key_path, release, "signing private key")
    document = _validate_top_level(
        parse_json(_read_regular(manifest_path, "unsigned distribution manifest")),
        signed=False,
    )
    _validate_payload(document)
    private_key = serialization.load_pem_private_key(
        _read_regular(private_key_path, "signing private key"), password=None
    )
    if not isinstance(private_key, Ed25519PrivateKey):
        raise ValueError("distribution signing requires an Ed25519 private key")
    raw_public_key = _raw_public_key(private_key.public_key())
    identifier = _key_id(raw_public_key)
    if not hmac.compare_digest(identifier, document["key_id"]):
        raise ValueError("manifest key identifier differs from the signing key")
    signed = dict(document)
    signed["authentication"] = {
        "algorithm": "Ed25519",
        "signature": encode_bytes(
            private_key.sign(SIGNATURE_DOMAIN + canonical_json(document))
        ),
    }
    _signed_manifest(signed)
    _atomic_write(manifest_path, canonical_json(signed) + b"\n", 0o644)
    return identifier


def _actual_files(root: Path) -> dict[str, tuple[int, str]]:
    actual = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            raise ValueError(f"release contains a symlink: {relative}")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError(f"release contains a non-regular file: {relative}")
        if relative == "manifest.json":
            continue
        _relative_path(relative)
        raw = _read_regular(path, "signed artifact")
        actual[relative] = (len(raw), hashlib.sha256(raw).hexdigest())
    return actual


def load_state(path: Path) -> ReleaseState:
    """Load rollback state; a missing file is the version-zero bootstrap state."""

    path = Path(path)
    if path.is_symlink():
        raise ValueError("release state must not be a symlink")
    try:
        raw = _read_regular(path, "release state")
    except FileNotFoundError:
        return ReleaseState()
    document = require_keys(
        parse_json(raw),
        {"format", "version", "manifest_sha256"},
        "release state",
    )
    if document["format"] != STATE_FORMAT:
        raise ValueError("unsupported release state format")
    return ReleaseState(document["version"], document["manifest_sha256"])


def _check_state(manifest: dict[str, Any], digest: str, state: ReleaseState) -> None:
    if not isinstance(state, ReleaseState):
        raise ValueError("invalid release rollback state")
    version = manifest["version"]
    if version < state.version:
        raise ValueError("release rollback rejected")
    if (
        version == state.version
        and state.manifest_sha256 is not None
        and not hmac.compare_digest(digest, state.manifest_sha256)
    ):
        raise ValueError("same-version release substitution rejected")


def verify_release(
    root: Path,
    *,
    trust_store: Path | Mapping[str, object],
    state: ReleaseState | Path | None,
    now: datetime,
) -> VerifiedRelease:
    """Authenticate a manifest and verify every release file before deployment."""

    root = _resolved_root(root)
    if isinstance(trust_store, (str, Path)):
        trust_path = _external_path(Path(trust_store), root, "trusted public-key store")
        trusted_keys = load_trust_store(trust_path)
    elif isinstance(trust_store, Mapping):
        trusted_keys = _validate_key_mapping(trust_store)
    else:
        raise ValueError("invalid trusted public-key store")
    state_path = None
    if isinstance(state, (str, Path)):
        state_path = _external_path(Path(state), root, "release state")
        current_state = load_state(state_path)
    elif state is None:
        current_state = ReleaseState()
    else:
        current_state = state

    raw_manifest = _read_regular(root / "manifest.json", "distribution manifest")
    document, expected, signed_payload = _signed_manifest(parse_json(raw_manifest))
    identifier = document["key_id"]
    try:
        raw_public_key = trusted_keys[identifier]
    except KeyError:
        raise ValueError("manifest signing key is not trusted") from None
    public_key = Ed25519PublicKey.from_public_bytes(raw_public_key)
    signature = decode_bytes(document["authentication"]["signature"])
    try:
        public_key.verify(signature, SIGNATURE_DOMAIN + signed_payload)
    except InvalidSignature:
        raise ValueError("manifest signature verification failed") from None

    instant = _utc_now(now)
    issued = _timestamp(document["issued_at"], "manifest issuance time")
    expires = _timestamp(document["expires_at"], "manifest expiry time")
    if instant < issued:
        raise ValueError("manifest is not yet valid")
    if instant >= expires:
        raise ValueError("manifest has expired")
    digest = hashlib.sha256(canonical_json(document)).hexdigest()
    _check_state(document, digest, current_state)

    actual = _actual_files(root)
    if actual.keys() != expected.keys():
        raise ValueError("signed release file coverage mismatch")
    for path, (size, checksum) in expected.items():
        actual_size, actual_checksum = actual[path]
        if actual_size != size or not hmac.compare_digest(actual_checksum, checksum):
            raise ValueError(f"signed artifact mismatch: {path}")
    return VerifiedRelease(
        root=root,
        manifest=document,
        manifest_sha256=digest,
        version=document["version"],
        key_id=identifier,
        _trusted_keys=MappingProxyType(trusted_keys),
        _state_path=state_path,
    )


def commit_release(
    verified: VerifiedRelease,
    state_path: Path | None = None,
    *,
    now: datetime | None = None,
) -> ReleaseState:
    """Re-verify under a state lock, then atomically persist monotonic state."""

    if not isinstance(verified, VerifiedRelease):
        raise ValueError("commit requires a verified release")
    state_path = Path(state_path) if state_path is not None else verified._state_path
    if state_path is None:
        raise ValueError("commit requires an external release state path")
    state_path = _external_path(state_path, verified.root, "release state")
    if not state_path.parent.is_dir():
        raise ValueError("release state parent must be an existing directory")
    instant = datetime.now(UTC) if now is None else now

    import fcntl

    lock_path = state_path.with_name(f"{state_path.name}.lock")
    descriptor = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        current = load_state(state_path)
        checked = verify_release(
            verified.root,
            trust_store=verified._trusted_keys,
            state=current,
            now=instant,
        )
        if not hmac.compare_digest(checked.manifest_sha256, verified.manifest_sha256):
            raise ValueError("release changed between verification and commit")
        committed = ReleaseState(checked.version, checked.manifest_sha256)
        document = {
            "format": STATE_FORMAT,
            "version": committed.version,
            "manifest_sha256": committed.manifest_sha256,
        }
        _atomic_write(state_path, canonical_json(document) + b"\n", 0o600)
        return committed


__all__ = [
    "KEY_ID_DOMAIN",
    "MANIFEST_FORMAT",
    "SHA256_ROLE",
    "SIGNATURE_DOMAIN",
    "STATE_FORMAT",
    "TRUST_STORE_FORMAT",
    "ReleaseState",
    "VerifiedRelease",
    "commit_release",
    "load_state",
    "load_trust_store",
    "public_key_id",
    "sign_manifest",
    "verify_release",
]
