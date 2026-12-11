"""Download pinned tokenizer/config materials without model weights or code execution."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

ALLOW_PATTERNS = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template*",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "spiece.model",
    "*.tiktoken",
    "*.vocab",
    "*.py",
]
REQUIRED_ANY_TOKENIZER = (
    "tokenizer.json",
    "tokenizer.model",
    "spiece.model",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-id", required=True, help="Exact HF repo ID, for example org/name"
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Branch/tag/full commit; resolved to an immutable commit before download",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New, nonexistent directory"
    )
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise SystemExit(f"output must be a new directory: {output}")

    token = os.environ.get("HF_TOKEN") or None
    info = HfApi(token=token).model_info(args.repo_id, revision=args.revision)
    if not info.sha:
        raise SystemExit("Hub did not return an immutable commit SHA")
    snapshot_download(
        repo_id=args.repo_id,
        revision=info.sha,
        local_dir=output,
        token=token,
        allow_patterns=ALLOW_PATTERNS,
        max_workers=4,
    )
    metadata = {
        "id": info.id,
        "sha": info.sha,
        "requested_revision": args.revision,
        "private": info.private,
        "gated": info.gated,
        "disabled": info.disabled,
        "library_name": info.library_name,
        "pipeline_tag": info.pipeline_tag,
        "tags": info.tags,
        "config": info.config,
    }
    (output / "model_info.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    if not (output / "config.json").is_file():
        raise SystemExit(
            "downloaded snapshot has no config.json; inspect the partial directory"
        )
    has_tokenizer = (
        any((output / name).is_file() for name in REQUIRED_ANY_TOKENIZER)
        or ((output / "vocab.json").is_file() and (output / "merges.txt").is_file())
        or any(output.rglob("*.tiktoken"))
    )
    if not has_tokenizer:
        raise SystemExit(
            "no recognized tokenizer material; inspect the partial directory"
        )

    files = []
    for path in sorted(output.rglob("*")):
        if not path.is_file() or ".cache" in path.parts:
            continue
        files.append(
            {
                "path": path.relative_to(output).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    manifest = {
        "format": "scheme3-model-materials-v1",
        "repo_id": info.id,
        "resolved_revision": info.sha,
        "weights_downloaded": False,
        "remote_code_downloaded_not_executed": any(
            item["path"].endswith(".py") for item in files
        ),
        "files": files,
    }
    (output / "material_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": "MATERIALS_READY",
                "repo_id": info.id,
                "resolved_revision": info.sha,
                "output": str(output),
                "file_count": len(files),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
