"""Supplement the two pinned Kimi material sets with their missing tiktoken.model."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

from huggingface_hub import hf_hub_download

DEFAULT_ROOT = Path("/home/administrator/Constrained-Decoding2/model-materials")
MODELS = {
    "Kimi-K2.6": (
        "moonshotai/Kimi-K2.6",
        "7eb5002f6aadc958aed6a9177b7ed26bb94011bb",
    ),
    "Kimi-K3": (
        "moonshotai/Kimi-K3",
        "c7945ea0e737dcaddd22c68ddb7639b1407c081c",
    ),
}
REQUIRED_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "model_info.json",
    "tiktoken.model",
)
WEIGHT_SUFFIXES = {".safetensors", ".bin", ".pt", ".pth", ".gguf"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def payload_files(model_dir: Path) -> list[Path]:
    return [
        path
        for path in sorted(model_dir.rglob("*"))
        if path.is_file()
        and ".cache" not in path.relative_to(model_dir).parts
        and path.name != "material_manifest.json"
    ]


def write_manifest(model_dir: Path, repo_id: str, revision: str) -> tuple[Path, int]:
    files = payload_files(model_dir)
    for path in files:
        if path.suffix in WEIGHT_SUFFIXES:
            raise RuntimeError(
                f"unexpected model weight in tokenizer materials: {path}"
            )
    records = [
        {
            "path": path.relative_to(model_dir).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        for path in files
    ]
    manifest = {
        "format": "scheme3-model-materials-v1",
        "repo_id": repo_id,
        "resolved_revision": revision,
        "weights_downloaded": False,
        "remote_code_downloaded_not_executed": any(
            record["path"].endswith(".py") for record in records
        ),
        "files": records,
    }
    destination = model_dir / "material_manifest.json"
    fd, temporary = tempfile.mkstemp(prefix=".material-manifest-", dir=model_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(manifest, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return destination, len(records)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(MODELS), required=True)
    parser.add_argument("--material-root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    repo_id, revision = MODELS[args.model]
    model_dir = (args.material_root / args.model).resolve()
    info = json.loads((model_dir / "model_info.json").read_text(encoding="utf-8"))
    if info.get("id") != repo_id or info.get("sha") != revision:
        raise SystemExit(f"model_info identity mismatch in {model_dir}")

    downloaded = Path(
        hf_hub_download(
            repo_id=repo_id,
            filename="tiktoken.model",
            revision=revision,
            local_dir=model_dir,
            token=False,
        )
    ).resolve()
    expected = (model_dir / "tiktoken.model").resolve()
    if downloaded != expected:
        raise SystemExit(f"unexpected tokenizer destination: {downloaded}")
    missing = [name for name in REQUIRED_FILES if not (model_dir / name).is_file()]
    if missing:
        raise SystemExit(f"still missing required files: {missing}")
    manifest, file_count = write_manifest(model_dir, repo_id, revision)
    print(
        json.dumps(
            {
                "status": "MATERIALS_READY",
                "model": args.model,
                "repo_id": repo_id,
                "resolved_revision": revision,
                "tokenizer_bytes": expected.stat().st_size,
                "tokenizer_sha256": sha256(expected),
                "manifest": str(manifest),
                "file_count": file_count,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
