"""Fetch and verify a signed Stage-4 release into new staging storage only."""

from __future__ import annotations

import argparse
import json
import shutil
import ssl
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from urllib.parse import quote, urlsplit, urlunsplit

import urllib3
from urllib3.exceptions import HTTPError

from mixed_tokenizer.codec import (
    MAX_JSON_BYTES,
    parse_json,
    require_int,
    require_keys,
    require_sha256,
)
from mixed_tokenizer.distribution_auth import (
    MANIFEST_FORMAT,
    VerifiedRelease,
    commit_release,
    verify_release,
)

_DEFAULT_MANIFEST_BYTES = 1024 * 1024
_DEFAULT_TOTAL_BYTES = 256 * 1024 * 1024
_MAX_FILES = 4096


class ChannelError(ValueError):
    """A bounded HTTPS transport or channel-contract failure."""


@dataclass(frozen=True)
class FetchLimits:
    manifest_bytes: int = _DEFAULT_MANIFEST_BYTES
    file_bytes: int = MAX_JSON_BYTES
    total_bytes: int = _DEFAULT_TOTAL_BYTES
    files: int = _MAX_FILES

    def __post_init__(self) -> None:
        for name in ("manifest_bytes", "file_bytes", "total_bytes", "files"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"fetch limit {name} must be positive")
        if self.manifest_bytes > MAX_JSON_BYTES or self.file_bytes > MAX_JSON_BYTES:
            raise ValueError("per-file fetch limits exceed the authentication core")
        if self.files > _MAX_FILES:
            raise ValueError("fetch file count exceeds the authentication core")


def _regular_input(path: Path, label: str, *, must_exist: bool = True) -> Path:
    path = Path(path)
    if path.is_symlink():
        raise ValueError(f"{label} must not be a symlink")
    if must_exist and not path.is_file():
        raise ValueError(f"{label} must be an existing regular file")
    if not must_exist and path.exists() and not path.is_file():
        raise ValueError(f"{label} must be a regular file")
    return path.resolve(strict=False)


def _https_base(value: str) -> str:
    parts = urlsplit(value)
    if (
        parts.scheme != "https"
        or not parts.hostname
        or parts.username is not None
        or parts.password is not None
        or parts.query
        or parts.fragment
        or "\\" in parts.path
        or "%" in parts.path
        or any(segment in {".", ".."} for segment in parts.path.split("/"))
    ):
        raise ChannelError("distribution URL must be a normalized HTTPS base URL")
    try:
        _ = parts.port
    except ValueError:
        raise ChannelError("invalid HTTPS distribution port") from None
    path = parts.path or "/"
    if not path.endswith("/"):
        path += "/"
    return urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def _relative_path(value: object) -> str:
    if (
        not isinstance(value, str)
        or not value
        or "\\" in value
        or "\0" in value
        or value == "manifest.json"
    ):
        raise ChannelError("invalid distribution file path")
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or path.as_posix() != value
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise ChannelError("distribution paths must be normalized and relative")
    return value


def _private_key_present(raw: bytes) -> bool:
    return b"-----BEGIN" in raw and b"PRIVATE KEY-----" in raw


def _fetch_bytes(http: urllib3.PoolManager, url: str, limit: int) -> bytes:
    try:
        response = http.request(
            "GET",
            url,
            headers={"Accept-Encoding": "identity"},
            preload_content=False,
            redirect=False,
            retries=False,
            timeout=urllib3.Timeout(connect=5.0, read=10.0),
        )
    except (HTTPError, OSError) as exc:
        raise ChannelError(f"HTTPS fetch failed: {type(exc).__name__}") from None
    try:
        if 300 <= response.status < 400:
            raise ChannelError("distribution redirects are refused")
        if response.status != 200:
            raise ChannelError(f"distribution server returned HTTP {response.status}")
        length = response.headers.get("Content-Length")
        if length is not None:
            if (
                not length.isascii()
                or not length.isdecimal()
                or str(int(length)) != length
            ):
                raise ChannelError("invalid distribution Content-Length")
            if int(length) > limit:
                raise ChannelError("distribution response exceeds its byte bound")
        data = bytearray()
        while True:
            chunk = response.read(
                amt=min(65536, limit + 1 - len(data)), decode_content=False
            )
            if not chunk:
                break
            data.extend(chunk)
            if len(data) > limit:
                raise ChannelError("distribution response exceeds its byte bound")
        return bytes(data)
    except (HTTPError, OSError) as exc:
        raise ChannelError(f"HTTPS response failed: {type(exc).__name__}") from None
    finally:
        response.close()


def _manifest_plan(
    raw: bytes, limits: FetchLimits, reserved_names: set[str]
) -> list[tuple[str, int]]:
    try:
        document = parse_json(raw)
    except ValueError as exc:
        raise ChannelError(f"invalid distribution manifest: {exc}") from None
    if not isinstance(document, dict) or document.get("format") != MANIFEST_FORMAT:
        raise ChannelError("distribution requires a v2 signed manifest")
    files = document.get("files")
    if not isinstance(files, list) or len(files) > limits.files:
        raise ChannelError("distribution file count exceeds its bound")
    plan = []
    seen = set()
    total = len(raw)
    for entry in files:
        try:
            entry = require_keys(
                entry, {"path", "bytes", "sha256"}, "distribution file entry"
            )
            name = _relative_path(entry["path"])
            size = require_int(
                entry["bytes"], "distribution file size", MAX_JSON_BYTES + 1
            )
            require_sha256(entry["sha256"], "distribution file digest")
        except ValueError as exc:
            raise ChannelError(f"invalid distribution file entry: {exc}") from None
        if name in seen:
            raise ChannelError("duplicate distribution file path")
        if PurePosixPath(name).name in reserved_names:
            raise ChannelError("external CA/trust/state files must not enter a release")
        if size > limits.file_bytes:
            raise ChannelError("distribution file exceeds its byte bound")
        seen.add(name)
        total += size
        if total > limits.total_bytes:
            raise ChannelError("distribution exceeds its total byte bound")
        plan.append((name, size))
    return plan


def fetch_release_https(
    base_url: str,
    *,
    ca_file: Path,
    trust_store: Path,
    state_path: Path,
    output: Path,
    now: datetime | None = None,
    limits: FetchLimits | None = None,
) -> VerifiedRelease:
    """Materialize and commit a fully verified staging release, without activation."""

    limits = FetchLimits() if limits is None else limits
    if not isinstance(limits, FetchLimits):
        raise TypeError("invalid distribution fetch limits")
    base_url = _https_base(base_url)
    output = Path(output).resolve(strict=False)
    if output.exists():
        raise FileExistsError("staging output must not exist")
    if not output.parent.is_dir():
        raise ValueError("staging output parent must exist")
    ca_file = _regular_input(ca_file, "distribution CA")
    trust_store = _regular_input(trust_store, "trusted public-key store")
    state_path = _regular_input(state_path, "release state", must_exist=False)
    for external, label in (
        (ca_file, "distribution CA"),
        (trust_store, "trusted public-key store"),
        (state_path, "release state"),
    ):
        if external.is_relative_to(output):
            raise ValueError(f"{label} must be outside the staging release")
    instant = datetime.now(UTC) if now is None else now
    reserved_names = {
        ca_file.name,
        trust_store.name,
        state_path.name,
        f"{state_path.name}.lock",
    }

    context = ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cafile=str(ca_file))
    context.check_hostname = True
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    http = urllib3.PoolManager(ssl_context=context, maxsize=1, retries=False)
    workspace = Path(
        tempfile.mkdtemp(prefix=".stage4-https-staging-", dir=output.parent)
    )
    staging = workspace / "release"
    staging.mkdir()
    output_created = False
    try:
        manifest_raw = _fetch_bytes(
            http, f"{base_url}manifest.json", limits.manifest_bytes
        )
        if _private_key_present(manifest_raw):
            raise ChannelError("private-key material must not enter a release")
        (staging / "manifest.json").write_bytes(manifest_raw)
        plan = _manifest_plan(manifest_raw, limits, reserved_names)
        for name, size in plan:
            raw = _fetch_bytes(http, f"{base_url}{quote(name, safe='/')}", size)
            if _private_key_present(raw):
                raise ChannelError("private-key material must not enter a release")
            destination = staging.joinpath(*PurePosixPath(name).parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(raw)

        verify_release(staging, trust_store=trust_store, state=state_path, now=instant)
        staging.rename(output)
        output_created = True
        verified = verify_release(
            output, trust_store=trust_store, state=state_path, now=instant
        )
        commit_release(verified, state_path, now=instant)
        return verified
    except Exception:
        if output_created:
            shutil.rmtree(output)
        raise
    finally:
        http.clear()
        shutil.rmtree(workspace, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--ca-file", required=True, type=Path)
    parser.add_argument("--trust-store", required=True, type=Path)
    parser.add_argument("--state", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--max-manifest-bytes", type=int, default=_DEFAULT_MANIFEST_BYTES
    )
    parser.add_argument("--max-file-bytes", type=int, default=MAX_JSON_BYTES)
    parser.add_argument("--max-total-bytes", type=int, default=_DEFAULT_TOTAL_BYTES)
    parser.add_argument("--max-files", type=int, default=_MAX_FILES)
    args = parser.parse_args()
    verified = fetch_release_https(
        args.url,
        ca_file=args.ca_file,
        trust_store=args.trust_store,
        state_path=args.state,
        output=args.output,
        limits=FetchLimits(
            manifest_bytes=args.max_manifest_bytes,
            file_bytes=args.max_file_bytes,
            total_bytes=args.max_total_bytes,
            files=args.max_files,
        ),
    )
    print(
        json.dumps(
            {
                "status": "STAGED",
                "release": str(verified.root),
                "version": verified.version,
                "manifest_sha256": verified.manifest_sha256,
                "production_activation": False,
                "production_rollout_approval": False,
            }
        )
    )


if __name__ == "__main__":
    main()
