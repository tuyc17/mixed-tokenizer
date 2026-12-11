"""Gate and sign an existing unsigned Stage-4 distribution without activation."""

# Evidence and protocol type errors are invalid untrusted values.
# ruff: noqa: TRY004

from __future__ import annotations

import argparse
import copy
import hashlib
import hmac
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from cryptography.hazmat.primitives import serialization

from mixed_tokenizer.codec import (
    MAX_JSON_BYTES,
    canonical_json,
    parse_json,
    require_int,
    require_keys,
    require_sha256,
)
from mixed_tokenizer.distribution_auth import (
    MANIFEST_FORMAT,
    SHA256_ROLE,
    public_key_id,
    sign_manifest,
    verify_release,
)

V1_MANIFEST_FORMAT = "scheme3-stage4-deployment-v1"
V1_AUTHENTICATION = "requires-authenticated-distribution-channel"
_MAX_RESULTS_BYTES = 1024 * 1024


def _read_json(
    path: Path, label: str, limit: int = MAX_JSON_BYTES
) -> tuple[dict, bytes]:
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{label} must be a regular non-symlink file")
    raw = path.read_bytes()
    if len(raw) > limit:
        raise ValueError(f"{label} exceeds the size limit")
    document = parse_json(raw)
    if not isinstance(document, dict):
        raise ValueError(f"{label} must be a JSON object")
    return document, raw


def _require_functional_pass(path: Path) -> tuple[dict, str]:
    document, raw = _read_json(path, "functional results", _MAX_RESULTS_BYTES)
    if not (
        document.get("status") == "PASS"
        and document.get("validation_scope") == "all"
        and document.get("matrix_scope") == "non-destructive-functional"
        and document.get("complete_non_destructive_matrix") is True
        and document.get("destructive_enginecore_included") is False
        and document.get("resource_cleanup_gate_open") is False
    ):
        raise ValueError(
            "signing requires a complete Stage-4 all-matrix PASS with clean "
            "resource cleanup"
        )
    return document, hashlib.sha256(raw).hexdigest()


def _relative_path(value: object) -> str:
    if (
        not isinstance(value, str)
        or not value
        or "\\" in value
        or "\0" in value
        or value == "manifest.json"
    ):
        raise ValueError("invalid distribution file path")
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or path.as_posix() != value
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise ValueError("distribution paths must be normalized and relative")
    return value


def _v1_manifest(root: Path, reserved_names: set[str]) -> tuple[dict, dict]:
    document, _ = _read_json(root / "manifest.json", "v1 distribution manifest")
    require_keys(
        document,
        {"format", "authentication", "sha256_role", "selected", "files"},
        "v1 distribution manifest",
    )
    if (
        document["format"] != V1_MANIFEST_FORMAT
        or document["authentication"] != V1_AUTHENTICATION
        or document["sha256_role"] != SHA256_ROLE
        or not isinstance(document["selected"], dict)
        or not isinstance(document["files"], list)
    ):
        raise ValueError("unsupported unsigned Stage-4 distribution manifest")
    expected = {}
    for entry in document["files"]:
        entry = require_keys(
            entry, {"path", "bytes", "sha256"}, "v1 distribution file entry"
        )
        name = _relative_path(entry["path"])
        size = require_int(entry["bytes"], "v1 file size", MAX_JSON_BYTES + 1)
        checksum = require_sha256(entry["sha256"], "v1 file digest")
        if name in expected:
            raise ValueError("duplicate v1 distribution file path")
        expected[name] = (size, checksum)

    actual = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            raise ValueError(f"unsigned release contains a symlink: {relative}")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError(
                f"unsigned release contains a non-regular file: {relative}"
            )
        if relative == "manifest.json":
            continue
        _relative_path(relative)
        if path.name in reserved_names:
            raise ValueError("external key/trust/state files must not enter a release")
        raw = path.read_bytes()
        if len(raw) > MAX_JSON_BYTES:
            raise ValueError("unsigned release file exceeds the size limit")
        if b"-----BEGIN" in raw and b"PRIVATE KEY-----" in raw:
            raise ValueError("private-key material must not enter a release")
        actual[relative] = (len(raw), hashlib.sha256(raw).hexdigest())
    if actual != expected:
        raise ValueError("unsigned v1 distribution manifest mismatch")
    return document, expected


def _external(path: Path, roots: tuple[Path, ...], label: str) -> Path:
    path = Path(path)
    if path.is_symlink():
        raise ValueError(f"{label} must not be a symlink")
    resolved = path.resolve(strict=False)
    if any(resolved.is_relative_to(root) for root in roots):
        raise ValueError(f"{label} must be outside source and output releases")
    return resolved


def sign_stage4_distribution(
    *,
    functional_results: Path,
    unsigned_results: Path,
    output: Path,
    private_key: Path,
    trust_store: Path,
    version: int,
    issued_at: str,
    expires_at: str,
    now: datetime | None = None,
) -> dict:
    """Copy, transform, sign, and verify a release; never activate or deploy it."""

    functional_results = Path(functional_results).resolve(strict=True)
    unsigned_results = Path(unsigned_results).resolve(strict=True)
    output = Path(output).resolve(strict=False)
    if output.exists():
        raise FileExistsError("signed distribution output must not exist")
    if not output.parent.is_dir():
        raise ValueError("signed distribution output parent must exist")
    require_int(version, "release version", 1 << 63)
    if version < 1:
        raise ValueError("release version must be positive")
    instant = datetime.now(UTC) if now is None else now

    _, functional_digest = _require_functional_pass(functional_results)
    unsigned, unsigned_raw = _read_json(
        unsigned_results, "unsigned distribution results", _MAX_RESULTS_BYTES
    )
    if unsigned.get("status") != "PASS":
        raise ValueError("unsigned distribution evidence must be PASS")
    recorded_digest = require_sha256(
        unsigned.get("functional_source_sha256"), "unsigned functional evidence digest"
    )
    if not hmac.compare_digest(recorded_digest, functional_digest):
        raise ValueError(
            "unsigned distribution is bound to different functional evidence"
        )
    release_value = unsigned.get("release")
    if not isinstance(release_value, str) or not release_value:
        raise ValueError("unsigned distribution results must identify its release")
    source_release = Path(release_value)
    if not source_release.is_absolute():
        source_release = unsigned_results.parent / source_release
    if source_release.is_symlink():
        raise ValueError("unsigned distribution release must not be a symlink")
    source_release = source_release.resolve(strict=True)
    if source_release != (unsigned_results.parent / "release").resolve(strict=True):
        raise ValueError(
            "unsigned distribution release must be its release subdirectory"
        )
    if not source_release.is_dir():
        raise ValueError("unsigned distribution release must be a real directory")

    output_release = output / "release"
    roots = (source_release, output_release)
    private_key = _external(private_key, roots, "signing private key")
    trust_store = _external(trust_store, roots, "trusted public-key store")
    if not private_key.is_file() or not trust_store.is_file():
        raise ValueError("signing key and trust store must be existing regular files")
    reserved_names = {
        private_key.name,
        trust_store.name,
        "release-state.json",
        "release-state.json.lock",
    }
    v1, _ = _v1_manifest(source_release, reserved_names)

    created = False
    try:
        output.mkdir()
        created = True
        shutil.copytree(source_release, output_release, symlinks=True)
        public_key = serialization.load_pem_private_key(
            private_key.read_bytes(), password=None
        )
        document = {
            "format": MANIFEST_FORMAT,
            "key_id": public_key_id(public_key.public_key()),
            "version": version,
            "issued_at": issued_at,
            "expires_at": expires_at,
            "sha256_role": SHA256_ROLE,
            "selected": copy.deepcopy(v1["selected"]),
            "files": copy.deepcopy(v1["files"]),
            "functional_source_sha256": functional_digest,
        }
        (output_release / "manifest.json").write_bytes(canonical_json(document) + b"\n")
        sign_manifest(output_release / "manifest.json", private_key)
        verified = verify_release(
            output_release, trust_store=trust_store, state=None, now=instant
        )
        report = {
            "task": "SCHEME3_STAGE4_SIGNED_DISTRIBUTION",
            "status": "SIGNED",
            "functional_source": str(functional_results),
            "functional_source_sha256": functional_digest,
            "unsigned_distribution_source": str(unsigned_results),
            "unsigned_distribution_source_sha256": hashlib.sha256(
                unsigned_raw
            ).hexdigest(),
            "release": str(output_release),
            "manifest_sha256": verified.manifest_sha256,
            "key_id": verified.key_id,
            "version": version,
            "issued_at": issued_at,
            "expires_at": expires_at,
            "signature_verified": True,
            "authenticated_channel_established_by_test": False,
            "production_activation": False,
            "production_rollout_approval": False,
        }
        (output / "results.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        return report
    except Exception:
        if created:
            shutil.rmtree(output)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--functional", required=True, type=Path)
    parser.add_argument("--unsigned-results", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--private-key", required=True, type=Path)
    parser.add_argument("--trust-store", required=True, type=Path)
    parser.add_argument("--version", required=True, type=int)
    parser.add_argument("--issued-at", required=True)
    parser.add_argument("--expires-at", required=True)
    args = parser.parse_args()
    report = sign_stage4_distribution(
        functional_results=args.functional,
        unsigned_results=args.unsigned_results,
        output=args.output,
        private_key=args.private_key,
        trust_store=args.trust_store,
        version=args.version,
        issued_at=args.issued_at,
        expires_at=args.expires_at,
    )
    print(json.dumps({"status": report["status"], "release": report["release"]}))


if __name__ == "__main__":
    main()
