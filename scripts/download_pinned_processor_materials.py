"""Download an exact allow-list of pinned processor files, never model weights."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path, PurePosixPath

from huggingface_hub import hf_hub_download
from mixed_tokenizer.profiles import PROFILES

WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".ckpt")


def validate_file_list(values: list[str]) -> tuple[str, ...]:
    if not values:
        raise ValueError("at least one exact remote file is required")
    result = tuple(dict.fromkeys(values))
    for value in result:
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts or value.endswith(WEIGHT_SUFFIXES):
            raise ValueError(f"unsafe or weight file requested: {value}")
        if path.suffix not in {".json", ".jinja", ".py", ".md"}:
            raise ValueError(f"not a reviewed small-text material: {value}")
    return result


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_pinned_file(profile, name: str, path: Path) -> dict:
    """Match content to the immutable tree cached with the original materials."""
    root = Path(__file__).resolve().parents[1]
    tree_path = (
        root.parent / "model-materials" / profile.material_dir
        / ".cache" / "huggingface" / "trees" / f"{profile.revision}.json"
    )
    tree = json.loads(tree_path.read_text(encoding="utf-8"))
    entry = tree.get("files", {}).get(name)
    if not isinstance(entry, dict):
        raise ValueError(f"pinned tree has no reviewed entry for {name}")
    blob_id = entry.get("blob_id")
    if not isinstance(blob_id, str) or len(blob_id) != 40 or any(
        char not in "0123456789abcdef" for char in blob_id
    ):
        raise ValueError(f"invalid pinned Git blob identity for {name}")
    data = path.read_bytes()
    if len(data) != entry.get("size"):
        raise ValueError(f"pinned size mismatch for {name}")
    git_header = f"blob {len(data)}\0".encode("ascii")
    if hashlib.sha1(git_header + data).hexdigest() != blob_id:
        raise ValueError(f"pinned Git blob mismatch for {name}")
    if "lfs_sha256" in entry and hashlib.sha256(data).hexdigest() != entry["lfs_sha256"]:
        raise ValueError(f"pinned LFS SHA-256 mismatch for {name}")
    return entry


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=sorted(PROFILES), required=True)
    parser.add_argument("--file", action="append", required=True, help="Exact remote path; repeat as needed")
    parser.add_argument("--output", type=Path, required=True, help="New directory; originals are never overwritten")
    args = parser.parse_args()
    files = validate_file_list(args.file)
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"output must be new: {output}")
    profile = PROFILES[args.profile]
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output.name}.partial-", dir=output.parent)
    )
    try:
        for name in files:
            hf_hub_download(
                repo_id=profile.model_id,
                revision=profile.revision,
                filename=name,
                local_dir=staging,
                token=os.environ.get("HF_TOKEN") or None,
            )
    except Exception as exc:
        raise RuntimeError(f"incomplete pinned download retained at {staging}") from exc
    records = []
    for name in files:
        path = staging / name
        if not path.is_file():
            raise FileNotFoundError(f"pinned remote file was not downloaded: {name}")
        if path.suffix in WEIGHT_SUFFIXES:
            raise ValueError(f"weight file is forbidden: {name}")
        entry = verify_pinned_file(profile, name, path)
        records.append({
            "path": name,
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
            "pinned_git_blob_sha1": entry["blob_id"],
        })
    unexpected = [
        path.relative_to(staging).as_posix()
        for path in staging.rglob("*")
        if path.is_file() and ".cache" not in path.parts and path.relative_to(staging).as_posix() not in files
    ]
    if unexpected:
        raise ValueError(f"unexpected downloaded files: {unexpected}")
    manifest = {
        "format": "scheme3-pinned-processor-materials-v1",
        "profile": profile.name,
        "repo_id": profile.model_id,
        "resolved_revision": profile.revision,
        "source_material_manifest_sha256": profile.manifest_sha256,
        "weights_downloaded": False,
        "integrity": "immutable cached tree: exact size + Git blob; LFS SHA-256 when present",
        "files": records,
    }
    (staging / "processor_material_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    staging.rename(output)
    print(json.dumps({"status": "PASS", "output": str(output), "files": records}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())