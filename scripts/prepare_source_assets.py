"""Prepare the exact trusted tokenizer snapshot required by T01/T02.

Use ``--source-dir`` for a previously downloaded original model directory.
Without it, download only four native tokenizer/config files from the pinned
Hugging Face revision; no model weights or dynamic model-info API are requested.
The fifth file, model_info.json, is the reviewed metadata snapshot bundled in
this repository. Every input is checked before the output directory is created.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import sys
import urllib.request
from pathlib import Path

# Resolve repository assets relative to this script, not the caller's cwd.
# This also permits preparation before the package is installed in a venv.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mixed_tokenizer.codec import MAX_JSON_BYTES, read_bounded_bytes
from mixed_tokenizer.reference import MODEL_ID, REVISION, SOURCE_SHA256

NATIVE_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "config.json",
    "generation_config.json",
)
METADATA_PATH = ROOT / "docs" / "assets" / "model_info.json"
DOWNLOAD_ATTEMPTS = 3
DOWNLOAD_CHUNK_BYTES = 1024 * 1024


def read_download_response(response, filename: str) -> bytes:
    """Read to EOF: a short read is not itself proof that a file is complete.

    Check both HTTP framing (when Content-Length is supplied) and the final
    pinned digest. An internally consistent but truncated cached response can
    satisfy its own Content-Length, so length validation cannot replace SHA.
    """
    length_header = response.headers.get("Content-Length")
    expected_length = None
    if length_header is not None:
        if not length_header.isascii() or not length_header.isdecimal():
            raise ValueError(f"invalid Content-Length: {filename}")
        expected_length = int(length_header)
        if expected_length > MAX_JSON_BYTES:
            raise ValueError(f"source asset exceeds the size limit: {filename}")

    chunks = []
    received = 0
    while True:
        # The extra byte detects overflow without allowing an unbounded read.
        chunk = response.read(min(DOWNLOAD_CHUNK_BYTES, MAX_JSON_BYTES + 1 - received))
        if not chunk:
            break
        received += len(chunk)
        if received > MAX_JSON_BYTES:
            raise ValueError(f"source asset exceeds the size limit: {filename}")
        chunks.append(chunk)
    if expected_length is not None and received != expected_length:
        raise ValueError(
            f"incomplete HTTP body: {filename}; "
            f"received {received} bytes, Content-Length {expected_length}"
        )
    data = b"".join(chunks)
    if hashlib.sha256(data).hexdigest() != SOURCE_SHA256[filename]:
        raise ValueError(
            f"source checksum mismatch: {filename}; received {received} bytes"
        )
    return data


def download_pinned_asset(filename: str) -> bytes:
    """Download at most three times; only the pinned SHA can approve bytes.

    Retry the official download URL with cache revalidation after a bad body.
    This changes neither the trusted host/revision nor the accepted content:
    even a correct-length response is rejected when its digest is different.
    No response body or file contents are included in diagnostics.
    """
    url = f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{filename}"
    last_reason = "no response"
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        headers = {
            "User-Agent": "mixed-tokenizer-demo-source-preparation/1",
            "Accept-Encoding": "identity",
        }
        if attempt > 1:
            headers.update({"Cache-Control": "no-cache", "Pragma": "no-cache"})
        request = urllib.request.Request(
            url if attempt == 1 else url + "?download=true", headers=headers
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return read_download_response(response, filename)
        except ValueError as error:
            last_reason = str(error)
        except (OSError, http.client.HTTPException) as error:
            # Network exception messages may include server-provided text;
            # report only the exception class, with no remote response body.
            last_reason = f"network error: {type(error).__name__}"
        print(
            f"Download attempt {attempt}/{DOWNLOAD_ATTEMPTS} failed: {last_reason}",
            file=sys.stderr,
        )
    raise RuntimeError(
        f"could not obtain verified {filename} after {DOWNLOAD_ATTEMPTS} attempts; "
        f"{last_reason}. Use --source-dir with the reviewed fixed asset snapshot."
    )


def prepare_source_assets(source_dir: Path | None, output_dir: Path) -> dict:
    """Validate all five buffers, then write them to a new trusted directory.

    Files are copied byte-for-byte. In particular, model_info.json must not be
    regenerated from today's HF API response: changing metadata formatting or
    counters would violate the existing reviewed source digest. An existing
    destination, including a symlink, is never overwritten.
    """
    output_dir = Path(output_dir).absolute()
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    if source_dir is not None:
        source_dir = Path(source_dir).resolve(strict=True)
        if not source_dir.is_dir():
            raise NotADirectoryError(source_dir)

    buffers = {}
    for filename in NATIVE_FILES:
        buffers[filename] = (
            read_bounded_bytes(source_dir / filename)
            if source_dir is not None
            else download_pinned_asset(filename)
        )
    buffers["model_info.json"] = read_bounded_bytes(METADATA_PATH)
    for filename, data in buffers.items():
        if hashlib.sha256(data).hexdigest() != SOURCE_SHA256[filename]:
            raise ValueError(f"source checksum mismatch: {filename}")

    # No destination or parent is created until all digests pass. Exclusive
    # directory creation rejects an output path created by a concurrent caller.
    # In the event of disk I/O failure, discard the incomplete output directory
    # before retrying; the script will not reuse or overwrite it.
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(exist_ok=False)
    for filename, data in buffers.items():
        with (output_dir / filename).open("xb") as stream:
            stream.write(data)

    return {
        "status": "PREPARED",
        "model_id": MODEL_ID,
        "revision": REVISION,
        "output_dir": str(output_dir),
        "native_asset_origin": "local"
        if source_dir is not None
        else "pinned_hf_revision",
        "metadata_origin": "repository_reviewed_snapshot",
        "files_sha256": dict(SOURCE_SHA256),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        help="optional original model directory containing the four pinned native files",
    )
    parser.add_argument(
        "--output-dir", required=True, type=Path, help="new trusted asset directory"
    )
    args = parser.parse_args()
    try:
        result = prepare_source_assets(args.source_dir, args.output_dir)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"error: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
