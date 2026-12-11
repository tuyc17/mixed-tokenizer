"""Offline audit of six real pinned multimodal processors (processor-only).

Builds fresh merged small-text/tokenizer material directories, verifies SHA-256
and pinned Git blobs, and executes real image/video preprocessing. Tokenizer-only
output is FAIL. No vision forward, embed_multimodal, vLLM, or HTTP is claimed.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
import traceback
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import Any, Callable

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
# Remote/custom imports must not add bytecode to exact merged material trees.
sys.dont_write_bytecode = True

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
from mixed_tokenizer.profiles import PROFILES, ModelProfile  # noqa: E402

WORKSPACE_ROOT = REPO_ROOT.parent
MATERIALS = WORKSPACE_ROOT / "model-materials"
EXTRAS = WORKSPACE_ROOT / "model-materials-extra"
ARTIFACT_ROOT = REPO_ROOT / "artifacts" / "p4-processors"
REPORT_PATH = REPO_ROOT / "verification" / "reports" / "nine-model-p4" / "processors-v1.json"
MODALITIES = {
    "qwen36-27b": ("image", "video"),
    "qwen38-27b-current": ("image", "video"),
    "deepseek-v41-flash": ("image",),
    "kimi-k26": ("image", "video"),
    "kimi-k3": ("image",),
    "minimax-m3": ("image", "video"),
}
AUDIT_PROFILES = tuple(MODALITIES)
CUSTOM_PROCESSORS = {"kimi-k26", "kimi-k3", "minimax-m3"}
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".onnx", ".gguf")
SCOPE_STATEMENT = (
    "Offline processor/material audit only: no vision-tower forward, "
    "embed_multimodal, model generation, vLLM execution, or HTTP is claimed. "
    "No network access, weight download, tokenizer-only fallback, or modification "
    "of pinned source materials is used."
)


class AuditAssertion(AssertionError):
    """A failed audit invariant, distinct from an unexpected processor error."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def safe_relative_name(value: str) -> str:
    path = PurePosixPath(value)
    if not value or path.is_absolute() or ".." in path.parts or "." in path.parts:
        raise ValueError(f"unsafe material path: {value!r}")
    if value.endswith(WEIGHT_SUFFIXES):
        raise ValueError(f"weight file is forbidden in processor artifacts: {value}")
    return path.as_posix()


def verify_pinned_bytes(
    data: bytes, record: dict[str, Any], tree_entry: dict[str, Any], *, context: str
) -> dict[str, Any]:
    """Verify exact size, SHA-256, and immutable Git blob identity."""
    name = safe_relative_name(str(record.get("path", "")))
    if len(data) != record.get("bytes") or len(data) != tree_entry.get("size"):
        raise ValueError(f"pinned size mismatch for {context}:{name}")
    actual_sha = sha256_bytes(data)
    if actual_sha != record.get("sha256"):
        raise ValueError(f"SHA-256 mismatch for {context}:{name}")
    blob_id = tree_entry.get("blob_id")
    if not isinstance(blob_id, str) or len(blob_id) != 40:
        raise ValueError(f"missing pinned Git blob for {context}:{name}")
    if record.get("pinned_git_blob_sha1", blob_id) != blob_id:
        raise ValueError(f"manifest/tree Git blob disagreement for {context}:{name}")
    lfs_sha = tree_entry.get("lfs_sha256")
    if lfs_sha is None:
        git_header = f"blob {len(data)}\0".encode("ascii")
        if hashlib.sha1(git_header + data).hexdigest() != blob_id:
            raise ValueError(f"pinned Git blob mismatch for {context}:{name}")
    else:
        # blob_id identifies the LFS pointer, not the downloaded payload. The
        # immutable tree separately pins the payload SHA-256 and exact size.
        if actual_sha != lfs_sha or len(data) != tree_entry.get("lfs_size"):
            raise ValueError(f"pinned LFS SHA-256/size mismatch for {context}:{name}")
    verified = {"path": name, "bytes": len(data), "sha256": actual_sha,
                "pinned_git_blob_sha1": blob_id,
                "integrity": "Git blob" if lfs_sha is None else "LFS SHA-256 + pinned pointer"}
    if lfs_sha is not None:
        verified["lfs_sha256"] = lfs_sha
    return verified


def pinned_tree(source: Path, profile: ModelProfile) -> dict[str, Any]:
    path = source / ".cache" / "huggingface" / "trees" / f"{profile.revision}.json"
    tree = load_json(path)
    if not isinstance(tree.get("files"), dict):
        raise ValueError(f"invalid pinned tree: {path}")
    return tree


def _merge_source(
    *, source: Path, manifest: dict[str, Any], tree: dict[str, Any], origin: str,
    staging: Path, merged: dict[str, dict[str, Any]],
) -> None:
    for record in manifest.get("files", []):
        name = safe_relative_name(str(record.get("path", "")))
        # model_info.json is generated by the original downloader, not a Git tree
        # object or processor input. Keep its source manifest binding, but do not
        # copy unverifiable local metadata into a processor-only artifact.
        if name == "model_info.json":
            continue
        source_path = source / name
        if source_path.is_symlink() or not source_path.is_file():
            raise FileNotFoundError(f"pinned regular file missing: {source_path}")
        tree_entry = tree["files"].get(name)
        if not isinstance(tree_entry, dict):
            raise ValueError(f"pinned tree has no entry for {origin}:{name}")
        verified = verify_pinned_bytes(
            source_path.read_bytes(), record, tree_entry, context=origin
        )
        if name in merged:
            previous = merged[name]
            if previous["sha256"] != verified["sha256"]:
                raise ValueError(f"conflicting original/extra bytes for {name}")
            previous["sources"].append(origin)
            continue
        destination = staging / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_path, destination)
        if sha256(destination) != verified["sha256"]:
            raise ValueError(f"copied artifact hash mismatch for {name}")
        merged[name] = {**verified, "sources": [origin]}


def build_merged_artifact(
    name: str, *, materials_root: Path = MATERIALS, extras_root: Path = EXTRAS,
    artifact_root: Path = ARTIFACT_ROOT,
) -> dict[str, Any]:
    """Build a new merged directory atomically; retain incomplete staging on error."""
    if name not in MODALITIES:
        raise ValueError(f"not a P4 processor audit profile: {name}")
    profile = PROFILES[name]
    source = materials_root / profile.material_dir
    extra = extras_root / profile.material_dir / profile.revision
    source_manifest_path = source / "material_manifest.json"
    extra_manifest_path = extra / "processor_material_manifest.json"
    source_manifest = load_json(source_manifest_path)
    extra_manifest = load_json(extra_manifest_path)
    source_manifest_sha = sha256(source_manifest_path)
    if source_manifest_sha != profile.manifest_sha256:
        raise ValueError(f"immutable profile manifest hash mismatch: {name}")
    for manifest, label in ((source_manifest, "original"), (extra_manifest, "extra")):
        if manifest.get("repo_id") != profile.model_id:
            raise ValueError(f"{label} repo_id mismatch: {name}")
        if manifest.get("resolved_revision") != profile.revision:
            raise ValueError(f"{label} revision mismatch: {name}")
        if manifest.get("weights_downloaded") is not False:
            raise ValueError(f"{label} manifest does not exclude weights: {name}")
    if extra_manifest.get("profile") != name:
        raise ValueError(f"extra profile mismatch: {name}")
    if extra_manifest.get("source_material_manifest_sha256") != source_manifest_sha:
        raise ValueError(f"extra/source manifest binding mismatch: {name}")
    tree = pinned_tree(source, profile)
    target = artifact_root / name
    if target.exists():
        raise FileExistsError(f"refusing to overwrite processor artifact: {target}")
    artifact_root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{name}.partial-", dir=artifact_root))
    try:
        merged: dict[str, dict[str, Any]] = {}
        _merge_source(source=source, manifest=source_manifest, tree=tree,
                      origin="original", staging=staging, merged=merged)
        _merge_source(source=extra, manifest=extra_manifest, tree=tree,
                      origin="extra", staging=staging, merged=merged)
        records = [merged[key] for key in sorted(merged)]
        artifact_manifest = {
            "format": "scheme3-p4-merged-processor-artifact-v1",
            "profile": name,
            "repo_id": profile.model_id,
            "resolved_revision": profile.revision,
            "source_material_manifest_sha256": source_manifest_sha,
            "extra_material_manifest_sha256": sha256(extra_manifest_path),
            "weights_downloaded": False,
            "source_files_modified": False,
            "excluded_local_metadata": ["model_info.json"],
            "files": records,
        }
        manifest_output = staging / "processor_artifact_manifest.json"
        manifest_output.write_text(
            json.dumps(artifact_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        staging.rename(target)
    except Exception as error:
        raise RuntimeError(
            f"incomplete merged artifact retained at {staging}: {type(error).__name__}: {error}"
        ) from error
    return {
        **artifact_manifest,
        "artifact_dir": str(target),
        "artifact_manifest_path": str(target / "processor_artifact_manifest.json"),
        "artifact_manifest_sha256": sha256(target / "processor_artifact_manifest.json"),
        "file_count": len(records),
    }



def verify_final_artifact(artifact: dict[str, Any]) -> dict[str, Any]:
    """Ensure processor imports did not alter or add any artifact files."""
    target = Path(artifact["artifact_dir"])
    expected = {record["path"] for record in artifact["files"]}
    actual = {path.relative_to(target).as_posix() for path in target.rglob("*") if path.is_file()}
    required = expected | {"processor_artifact_manifest.json"}
    if actual != required:
        raise AuditAssertion(
            f"artifact file set changed during processing: missing={sorted(required - actual)}, "
            f"unexpected={sorted(actual - required)}"
        )
    for record in artifact["files"]:
        path = target / record["path"]
        if path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
            raise AuditAssertion(f"artifact content changed during processing: {record['path']}")
    if sha256(target / "processor_artifact_manifest.json") != artifact["artifact_manifest_sha256"]:
        raise AuditAssertion("artifact manifest changed during processing")
    return {
        "status": "PASS",
        "declared_source_files": len(expected),
        "actual_files_including_manifest": len(actual),
        "unexpected_files": [],
        "hashes_recomputed_after_processing": True,
    }

def deterministic_media() -> tuple[Image.Image, list[Image.Image], dict[str, Any]]:
    """Create real, non-uniform RGB media with fixed integer arithmetic."""
    y, x = np.indices((56, 64), dtype=np.uint16)
    image_array = np.stack(
        ((17 * x + 3 * y) % 256, (5 * x + 11 * y) % 256, (x * y + 29) % 256),
        axis=-1,
    ).astype(np.uint8)
    image = Image.fromarray(image_array, mode="RGB")
    frames = []
    for index in range(4):
        fy, fx = np.indices((56, 56), dtype=np.uint16)
        frame_array = np.stack((
            (9 * fx + 7 * fy + 31 * index) % 256,
            (3 * fx + 13 * fy + 47 * index) % 256,
            (fx * fy + 19 * index + 61) % 256,
        ), axis=-1).astype(np.uint8)
        frames.append(Image.fromarray(frame_array, mode="RGB"))
    witness = {
        "generator": "fixed uint16 index arithmetic; RGB uint8; no random state",
        "image": {"size": list(image.size), "mode": image.mode,
                  "sha256": sha256_bytes(np.asarray(image).tobytes())},
        "video": {"frame_count": len(frames), "frame_size": list(frames[0].size),
                  "mode": frames[0].mode,
                  "frame_sha256": [sha256_bytes(np.asarray(f).tobytes()) for f in frames]},
    }
    return image, frames, witness


def _tensor_summary(value: Any) -> dict[str, Any]:
    import torch
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu().contiguous()
        raw = tensor.view(torch.uint8).numpy().tobytes()
        numeric = tensor.to(torch.float32).numpy()
        dtype = str(tensor.dtype).removeprefix("torch.")
        shape = list(tensor.shape)
    elif isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        raw = array.tobytes()
        numeric = array.astype(np.float32, copy=False)
        dtype = str(array.dtype)
        shape = list(array.shape)
    else:
        raise AuditAssertion(f"expected a real torch/numpy tensor, got {type(value).__name__}")
    if not shape or not numeric.size:
        raise AuditAssertion("empty media/tensor output")
    if not np.isfinite(numeric).all():
        raise AuditAssertion("non-finite processor output")
    return {
        "shape": shape, "dtype": dtype, "numel": int(numeric.size),
        "sha256": sha256_bytes(raw), "min": float(numeric.min()),
        "max": float(numeric.max()), "mean": float(numeric.mean()),
        "std": float(numeric.std()),
    }


def require_media_output(output: Any, required: tuple[str, ...]) -> dict[str, Any]:
    """Reject missing/tokenizer-only outputs and summarize actual numeric evidence."""
    if not hasattr(output, "keys"):
        raise AuditAssertion(f"processor returned non-mapping {type(output).__name__}")
    keys = sorted(str(key) for key in output.keys())
    missing = [key for key in required if key not in output]
    if missing:
        raise AuditAssertion(f"tokenizer-only/incomplete processor output; missing {missing}")
    selected = list(dict.fromkeys((*required, "input_ids", "attention_mask")))
    tensors = {key: _tensor_summary(output[key]) for key in selected if key in output}
    pixel_keys = [key for key in required if "pixel" in key or key == "patches"]
    if not pixel_keys:
        raise AuditAssertion("no actual pixel/patch tensor was required")
    for key in pixel_keys:
        if tensors[key]["std"] <= 0:
            raise AuditAssertion(f"pixel output is uniform, not a valid media witness: {key}")
    return {"output_keys": keys, "tensors": tensors}


def _ids(output: Any) -> Any:
    import torch
    if "input_ids" not in output:
        raise AuditAssertion("processor output has no input_ids")
    value = output["input_ids"]
    return value.detach().cpu().reshape(-1) if isinstance(value, torch.Tensor) else torch.as_tensor(value).reshape(-1)


def _token_count(output: Any, token_id: int) -> int:
    if not isinstance(token_id, int) or token_id < 0:
        raise AuditAssertion(f"invalid special token id: {token_id!r}")
    return int((_ids(output) == token_id).sum().item())


def _grid_list(value: Any) -> list[list[int]]:
    return value.detach().cpu().tolist() if hasattr(value, "detach") else np.asarray(value).tolist()


def expect_rejection(callback: Callable[[], Any]) -> dict[str, str]:
    try:
        callback()
    except Exception as error:
        return {"status": "PASS", "exception_type": type(error).__name__,
                "message": str(error)[:2000]}
    raise AuditAssertion("malformed media was accepted")


def load_auto_processor(name: str, artifact_dir: Path) -> Any:
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(
        str(artifact_dir), local_files_only=True, trust_remote_code=name in CUSTOM_PROCESSORS
    )
    if not hasattr(processor, "image_processor") and not hasattr(processor, "media_processor"):
        raise AuditAssertion(f"tokenizer-only AutoProcessor fallback is FAIL: {type(processor).__name__}")
    expected = {
        "qwen36-27b": "Qwen3VLProcessor", "qwen38-27b-current": "Qwen3VLProcessor",
        "kimi-k26": "KimiK25Processor", "kimi-k3": "KimiK3Processor",
        "minimax-m3": "MiniMaxVLProcessor",
    }[name]
    if type(processor).__name__ != expected:
        raise AuditAssertion(f"unexpected processor class {type(processor).__name__}; expected {expected}")
    return processor


def processor_metadata(processor: Any) -> dict[str, Any]:
    cls = type(processor)
    media = getattr(processor, "image_processor", getattr(processor, "media_processor", None))
    video = getattr(processor, "video_processor", None)
    return {
        "kind": "pinned AutoProcessor", "class": cls.__name__, "module": cls.__module__,
        "image_processor_class": type(media).__name__,
        "video_processor_class": type(video).__name__ if video is not None else None,
        "local_files_only": True, "trust_remote_code": cls.__name__ != "Qwen3VLProcessor",
    }



def install_minimax_compatibility(processor: Any) -> dict[str, Any]:
    """Adapt only the Transformers dispatch mismatch; delegate all math to pinned code."""
    import functools
    import inspect

    video_processor = processor.video_processor
    original = video_processor._preprocess  # preserve the original bound method
    version = importlib.metadata.version("transformers")
    parameter = inspect.signature(original).parameters.get("do_convert_rgb")
    record = {
        "component": "MiniMaxM3VLVideoProcessor._preprocess",
        "transformers_version": version,
        "finding": (
            "Pinned _preprocess requires do_convert_rgb, but this Transformers base "
            "class consumes it before dispatch. The unmodified pinned call raises TypeError."
        ),
        "pinned_source_modified": False,
        "outputs_mocked": False,
        "production_adapter_required": True,
        "scope": "this audit process and this video_processor instance only",
    }
    if parameter is None or parameter.default is not inspect.Parameter.empty:
        record["status"] = "NOT_NEEDED"
        return record

    @functools.wraps(original)
    def compatible_preprocess(*args, **kwargs):
        kwargs.setdefault(
            "do_convert_rgb", bool(getattr(video_processor, "do_convert_rgb", True))
        )
        return original(*args, **kwargs)

    video_processor._p4_original_preprocess = original
    video_processor._preprocess = compatible_preprocess
    record.update({
        "status": "APPLIED",
        "action": (
            "Preserve the original bound _preprocess, add only the absent "
            "do_convert_rgb value from the real processor configuration, and delegate "
            "all preprocessing to that original pinned implementation."
        ),
        "injected_do_convert_rgb": bool(getattr(video_processor, "do_convert_rgb", True)),
    })
    return record

def audit_qwen(processor: Any, image: Image.Image, frames: list[Image.Image], mode: str) -> dict[str, Any]:
    image_prompt = "Inspect <|vision_start|><|image_pad|><|vision_end|>"
    image_output = processor(text=image_prompt, images=image, return_tensors="pt")
    image_result = require_media_output(image_output, ("pixel_values", "image_grid_thw"))
    grid = image_output["image_grid_thw"]
    expected = int(grid[0].prod().item()) // int(processor.image_processor.merge_size) ** 2
    actual = _token_count(image_output, processor.image_token_id)
    if actual != expected or actual <= 1:
        raise AuditAssertion(f"Qwen image expansion mismatch: {actual} != {expected}")
    image_result["token_expansion"] = {
        "token_id": processor.image_token_id, "actual_count": actual,
        "expected_count": expected, "grid_thw": _grid_list(grid),
    }
    image_result["malformed_media_rejection"] = expect_rejection(
        lambda: processor(text=image_prompt, images=[b"not-a-png"], return_tensors="pt")
    )
    if mode == "image":
        return {"image": image_result}
    if mode != "video":
        raise ValueError(f"unknown Qwen modality: {mode}")

    video_prompt = "Inspect <|vision_start|><|video_pad|><|vision_end|>"
    video_array = np.stack([np.asarray(frame) for frame in frames])
    video_output = processor(text=video_prompt, videos=video_array, return_tensors="pt")
    video_result = require_media_output(video_output, ("pixel_values_videos", "video_grid_thw"))
    grid = video_output["video_grid_thw"]
    expected = int(grid[0].prod().item()) // int(processor.video_processor.merge_size) ** 2
    actual = _token_count(video_output, processor.video_token_id)
    if actual != expected or actual <= 1:
        raise AuditAssertion(f"Qwen video expansion mismatch: {actual} != {expected}")
    video_result["token_expansion"] = {
        "token_id": processor.video_token_id, "actual_count": actual,
        "expected_count": expected, "grid_thw": _grid_list(grid),
    }
    video_result["malformed_media_rejection"] = expect_rejection(
        lambda: processor(text=video_prompt, videos=np.zeros((4, 56, 56, 3), dtype=object), return_tensors="pt")
    )
    return {"video": video_result}


def _kimi_image(processor: Any, image: Image.Image, *, k3: bool) -> dict[str, Any]:
    placeholder = "<|kimi_image_placeholder|>" if k3 else "<|media_begin|>image<|media_content|><|media_pad|><|media_end|>"
    output = processor(medias=[{"type": "image", "image": image}],
                       text=placeholder, return_tensors="pt")
    result = require_media_output(output, ("pixel_values", "grid_thws"))
    media_pad_id = processor.tokenizer.convert_tokens_to_ids("<|media_pad|>")
    actual = _token_count(output, media_pad_id)
    if actual != 1:
        raise AuditAssertion(f"Kimi media placeholder count {actual} != 1")
    grid = output["grid_thws"]
    if int(grid[0].prod().item()) != int(output["pixel_values"].shape[0]):
        raise AuditAssertion("Kimi pixel patch count and grid_thws disagree")
    expected = processor.media_processor.media_tokens_calculator({"type": "image", "image": image})
    merge = int(processor.media_processor.media_proc_cfg["merge_kernel_size"]) ** 2
    if int(grid[0].prod().item()) // merge != int(expected):
        raise AuditAssertion("Kimi image token calculator and grid disagree")
    expanded = None
    if k3:
        prompt = processor.media_processor.make_image_prompt(*image.size)
        expanded = processor.update_raw_text(placeholder, [prompt])
        if expanded != prompt:
            raise AuditAssertion("Kimi K3 image placeholder expansion failed")
    result["placeholders"] = {
        "input_placeholder": placeholder, "media_pad_token_id": media_pad_id,
        "actual_count": actual, "calculated_media_tokens": int(expected),
        "grid_thws": _grid_list(grid), "expanded_text": expanded,
    }
    result["malformed_media_rejection"] = expect_rejection(
        lambda: processor(medias=[{"type": "image", "image": b"not-a-png"}],
                          text=placeholder, return_tensors="pt")
    )
    return result


def audit_kimi_k3(processor: Any, image: Image.Image) -> dict[str, Any]:
    result = {"image": _kimi_image(processor, image, k3=True)}
    result["image"]["unsupported_video_rejection"] = expect_rejection(
        lambda: processor(medias=[{"type": "video", "video": b"not-supported"}],
                          text="<|kimi_image_placeholder|>", return_tensors="pt")
    )
    return result


def audit_kimi_k26(processor: Any, image: Image.Image, frames: list[Image.Image], mode: str) -> dict[str, Any]:
    if mode == "image":
        return {"image": _kimi_image(processor, image, k3=False)}
    if mode != "video":
        raise ValueError(f"unknown Kimi modality: {mode}")
    # Use the pinned pre-decoded frame API, not a decoder mock or substitute.
    chunk_prompt = processor.media_processor.make_chunk_prompt("00:00:00.000")
    chunk = {"type": "video_chunk", "video_chunk": frames, "prompt": chunk_prompt}
    vision_output = processor.media_processor.preprocess([chunk], return_tensors="pt")
    expanded_text = processor.update_raw_text(processor.video_placeholder, [chunk_prompt])
    if expanded_text != chunk_prompt or processor.video_placeholder in expanded_text:
        raise AuditAssertion("Kimi K2.6 video placeholder expansion failed")
    text_output = processor.tokenizer(expanded_text, return_tensors="pt")
    output = {**text_output, **vision_output.data}
    video_result = require_media_output(output, ("pixel_values", "grid_thws"))
    media_pad_id = processor.tokenizer.convert_tokens_to_ids("<|media_pad|>")
    actual = _token_count(output, media_pad_id)
    if actual != 1:
        raise AuditAssertion(f"Kimi video media placeholder count {actual} != 1")
    grid = output["grid_thws"]
    if int(grid[0].prod().item()) != int(output["pixel_values"].shape[0]):
        raise AuditAssertion("Kimi video patch count and grid_thws disagree")
    if int(grid[0][0].item()) != len(frames):
        raise AuditAssertion("Kimi video frame dimension does not match real frames")
    video_result["placeholders"] = {
        "special_temporal_placeholder": processor.video_placeholder,
        "expanded_text": expanded_text, "media_pad_token_id": media_pad_id,
        "actual_count": actual, "grid_thws": _grid_list(grid),
    }
    video_result["entry_point"] = (
        "Pinned KimiK25VisionProcessor.preprocess(video_chunk) on real PIL frames plus "
        "pinned KimiK25Processor.update_raw_text and pinned tokenizer"
    )
    video_result["encoded_video_decode"] = {
        "status": "NOT_RUN", "mecord_installed": importlib.util.find_spec("mecord") is not None,
        "reason": "The pinned encoded-video __call__ decoder requires mecord, which is not installed. "
                  "No decoder substitute/download or encoded-video PASS is claimed; only the frame API is audited.",
    }
    video_result["malformed_media_rejection"] = expect_rejection(
        lambda: processor.media_processor.preprocess(
            [{"type": "video_chunk", "video_chunk": [b"not-a-png"]}], return_tensors="pt"
        )
    )
    return {"video": video_result}


def audit_minimax(processor: Any, image: Image.Image, frames: list[Image.Image], mode: str) -> dict[str, Any]:
    image_prompt = f"Inspect {processor.IMAGE_TOKEN}"
    image_output = processor(text=image_prompt, images=image, return_tensors="pt")
    image_result = require_media_output(image_output, ("pixel_values", "image_grid_thw"))
    merge = int(processor.image_processor.merge_size) ** 2
    expected = int(image_output["image_grid_thw"][0].prod().item()) // merge
    actual = _token_count(image_output, processor.image_token_id)
    if actual != expected or actual <= 1:
        raise AuditAssertion(f"MiniMax image expansion mismatch: {actual} != {expected}")
    image_result["token_expansion"] = {
        "token": processor.IMAGE_TOKEN, "token_id": processor.image_token_id,
        "actual_count": actual, "expected_count": expected,
        "grid_thw": _grid_list(image_output["image_grid_thw"]),
    }
    image_result["malformed_media_rejection"] = expect_rejection(
        lambda: processor(text=image_prompt, images=[b"not-a-png"], return_tensors="pt")
    )
    if mode == "image":
        return {"image": image_result}
    if mode != "video":
        raise ValueError(f"unknown MiniMax modality: {mode}")

    merge = int(processor.image_processor.merge_size) ** 2
    video_prompt = f"Inspect {processor.VIDEO_TOKEN}"
    video_array = np.stack([np.asarray(frame) for frame in frames])
    video_output = processor(text=video_prompt, videos=video_array, return_tensors="pt")
    video_result = require_media_output(video_output, ("pixel_values_videos", "video_grid_thw"))
    expected = int(video_output["video_grid_thw"][0].prod().item()) // merge
    actual = _token_count(video_output, processor.video_token_id)
    if actual != expected or actual <= 1:
        raise AuditAssertion(f"MiniMax video expansion mismatch: {actual} != {expected}")
    video_result["token_expansion"] = {
        "token": processor.VIDEO_TOKEN, "token_id": processor.video_token_id,
        "actual_count": actual, "expected_count": expected,
        "grid_thw": _grid_list(video_output["video_grid_thw"]),
    }
    video_result["malformed_media_rejection"] = expect_rejection(
        lambda: processor(text=video_prompt, videos=np.zeros((4, 56, 56, 3), dtype=object), return_tensors="pt")
    )
    return {"video": video_result}


def audit_deepseek(artifact_dir: Path, image: Image.Image) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load and execute the required pinned custom DeepSeek preprocessing path."""
    import torch
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        str(artifact_dir), local_files_only=True, trust_remote_code=False
    )
    encoding_dir = artifact_dir / "encoding"
    sys.path.insert(0, str(encoding_dir))
    previous = sys.modules.get("encoding")
    try:
        spec = importlib.util.spec_from_file_location("encoding", encoding_dir / "encoding.py")
        if spec is None or spec.loader is None:
            raise ImportError("cannot load pinned DeepSeek encoding.py")
        encoding_module = importlib.util.module_from_spec(spec)
        sys.modules["encoding"] = encoding_module
        spec.loader.exec_module(encoding_module)
        image_spec = importlib.util.spec_from_file_location(
            "_p4_deepseek_image_processor", artifact_dir / "inference" / "image_processor.py"
        )
        if image_spec is None or image_spec.loader is None:
            raise ImportError("cannot load pinned DeepSeek image_processor.py")
        module = importlib.util.module_from_spec(image_spec)
        sys.modules[image_spec.name] = module
        image_spec.loader.exec_module(module)
        args = SimpleNamespace(**load_json(artifact_dir / "inference" / "config.json"))
        args.vision_enabled = bool(args.vision_n_layers > 0)
        metadata = {
            "kind": "required pinned custom processor", "class": "prepare_vl_inputs",
            "module": str(artifact_dir / "inference" / "image_processor.py"),
            "image_processor_class": "Pinned load_image/prepare_vl_inputs",
            "video_processor_class": None, "local_files_only": True,
            "trust_remote_code": False, "tokenizer_class": type(tokenizer).__name__,
        }
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        prompt = f"Inspect {encoding_module.IMAGE_PLACEHOLDER}"
        tokens, token_types, image_inputs = module.prepare_vl_inputs(
            prompt, [{"data": buffer.getvalue()}], tokenizer, args
        )
        if not image_inputs or len(image_inputs) != 1:
            raise AuditAssertion("DeepSeek returned tokenizer-only/no image input")
        image_input = image_inputs[0]
        output = {"input_ids": torch.tensor(tokens, dtype=torch.long),
                  "patches": image_input.patches, "token_types": torch.tensor(token_types)}
        result = require_media_output(output, ("patches", "token_types"))
        expected = len(image_input.types)
        actual = _token_count(output, args.image_token_id)
        if actual != expected or actual <= 2:
            raise AuditAssertion(f"DeepSeek image span expansion mismatch: {actual} != {expected}")
        if image_input.patches.shape[0] != image_input.n_vit_h * image_input.n_vit_w:
            raise AuditAssertion("DeepSeek ViT patch count/grid mismatch")
        if token_types.count(module.TEXT) + expected != len(token_types):
            raise AuditAssertion("DeepSeek text/image token-type partition mismatch")
        result["token_expansion"] = {
            "placeholder": encoding_module.IMAGE_PLACEHOLDER, "image_token_id": args.image_token_id,
            "actual_count": actual, "expected_count": expected,
            "vit_grid": [image_input.n_vit_h, image_input.n_vit_w],
            "image_span_length": int(image_input.types.numel()),
            "image_start_offset": image_input.start,
        }
        result["malformed_media_rejection"] = expect_rejection(
            lambda: module.prepare_vl_inputs(prompt, [{"data": b"not-a-png"}], tokenizer, args)
        )
        result["placeholder_count_rejection"] = expect_rejection(
            lambda: module.prepare_vl_inputs(prompt, [], tokenizer, args)
        )
        result["expected_modality"] = "image only; no video API or video PASS is claimed"
        return {"image": result}, metadata
    finally:
        sys.path.remove(str(encoding_dir))
        if previous is None:
            sys.modules.pop("encoding", None)
        else:
            sys.modules["encoding"] = previous


def _error(stage: str, error: BaseException) -> dict[str, str]:
    return {"stage": stage, "type": type(error).__name__, "message": str(error)[:8000],
            "traceback": "".join(traceback.format_exception(error))[-20000:]}


def audit_one(
    name: str, *, materials_root: Path = MATERIALS, extras_root: Path = EXTRAS,
    artifact_root: Path = ARTIFACT_ROOT,
) -> dict[str, Any]:
    profile = PROFILES[name]
    result: dict[str, Any] = {
        "profile": name, "material_dir": profile.material_dir, "repo_id": profile.model_id,
        "revision": profile.revision, "expected_modalities": list(MODALITIES[name]),
        "status": "FAIL", "errors": [], "missing_dependencies": [],
        "modalities": {mode: {"status": "NOT_RUN"} for mode in MODALITIES[name]},
    }

    def record_error(stage: str, error: BaseException, mode: str | None = None) -> None:
        details = _error(stage, error)
        result["errors"].append(details)
        if mode is not None:
            result["modalities"][mode] = {"status": "FAIL", "error": details}
        if isinstance(error, ModuleNotFoundError):
            result["missing_dependencies"].append(
                {"name": error.name, "message": str(error), "downloaded": False}
            )

    try:
        artifact = build_merged_artifact(name, materials_root=materials_root,
                                         extras_root=extras_root, artifact_root=artifact_root)
        result["artifact"] = artifact
    except Exception as error:
        record_error("merge_materials", error)
        return result
    artifact_dir = Path(artifact["artifact_dir"])
    image, frames, witness = deterministic_media()
    result["input_media"] = witness

    if name == "deepseek-v41-flash":
        try:
            modalities, metadata = audit_deepseek(artifact_dir, image)
            result["processor"] = metadata
            result["modalities"]["image"] = {**modalities["image"], "status": "PASS"}
        except Exception as error:
            record_error("image_processor", error, "image")
    else:
        try:
            processor = load_auto_processor(name, artifact_dir)
            result["processor"] = processor_metadata(processor)
            if name == "minimax-m3":
                result["compatibility_wrappers"] = [install_minimax_compatibility(processor)]
        except Exception as error:
            record_error("load_processor", error)
            return result
        for mode in MODALITIES[name]:
            try:
                if name.startswith("qwen"):
                    modalities = audit_qwen(processor, image, frames, mode)
                elif name == "kimi-k26":
                    modalities = audit_kimi_k26(processor, image, frames, mode)
                elif name == "kimi-k3":
                    modalities = audit_kimi_k3(processor, image)
                else:
                    modalities = audit_minimax(processor, image, frames, mode)
                result["modalities"][mode] = {**modalities[mode], "status": "PASS"}
            except Exception as error:
                record_error(f"{mode}_processor", error, mode)
    try:
        result["artifact_verification"] = verify_final_artifact(artifact)
    except Exception as error:
        record_error("verify_final_artifact", error)
    if not result["errors"] and all(
        result["modalities"][mode].get("status") == "PASS" for mode in MODALITIES[name]
    ):
        result["status"] = "PASS"
    return result


def runtime_versions() -> dict[str, str]:
    versions = {"python": sys.version.split()[0]}
    for distribution in ("transformers", "torch", "numpy", "Pillow", "tokenizers", "tiktoken"):
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[distribution] = "NOT_INSTALLED"
    return versions


def run_audit(
    *, materials_root: Path = MATERIALS, extras_root: Path = EXTRAS,
    artifact_root: Path = ARTIFACT_ROOT,
) -> dict[str, Any]:
    models = []
    for name in AUDIT_PROFILES:
        print(f"P4_PROCESSOR_AUDIT_START {name}", flush=True)
        model = audit_one(name, materials_root=materials_root,
                          extras_root=extras_root, artifact_root=artifact_root)
        models.append(model)
        print(f"P4_PROCESSOR_AUDIT_END {name} {model['status']} errors={len(model['errors'])}", flush=True)
    expected = sum(len(modes) for modes in MODALITIES.values())
    passed = sum(mode.get("status") == "PASS" for model in models for mode in model["modalities"].values())
    not_run = sum(mode.get("status") == "NOT_RUN" for model in models for mode in model["modalities"].values())
    model_pass = sum(model["status"] == "PASS" for model in models)
    return {
        "format": "scheme3-nine-model-p4-processors-v1",
        "status": "PASS" if model_pass == len(AUDIT_PROFILES) else "FAIL",
        "audit_only_not_feature_acceptance": True,
        "scope_statement": SCOPE_STATEMENT,
        "scope": {
            "profiles": list(AUDIT_PROFILES),
            "modalities": {name: list(modes) for name, modes in MODALITIES.items()},
            "vision_forward_executed": False, "embed_multimodal_executed": False,
            "http_executed": False, "vllm_executed": False, "network_used": False,
            "weights_downloaded": False, "tokenizer_only_fallback_accepted": False,
            "pinned_sources_modified": False, "kimi_k26_encoded_video_decode_claimed": False,
            "production_multimodal_adapter_claimed": False,
        },
        "runtime": {
            "executable": sys.executable, "versions": runtime_versions(),
            "offline_environment": {key: os.environ[key] for key in
                ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE")},
        },
        "summary": {
            "models_total": len(models), "models_passed": model_pass,
            "models_failed": len(models) - model_pass,
            "runtime_compatibility_wrappers_applied": sum(
                item.get("status") == "APPLIED"
                for model in models for item in model.get("compatibility_wrappers", [])
            ),
            "modality_checks_expected": expected, "modality_checks_passed": passed,
            "modality_checks_failed": expected - passed - not_run,
            "modality_checks_not_run": not_run,
            "artifact_files_total": sum(model.get("artifact", {}).get("file_count", 0) for model in models),
            "malformed_media_rejections_passed": sum(
                mode.get("malformed_media_rejection", {}).get("status") == "PASS"
                for model in models for mode in model["modalities"].values()),
        },
        "models": models,
        "implementation_sha256": {
            "audit_script": sha256(Path(__file__).resolve()),
            "focused_tests": sha256(REPO_ROOT / "tests" / "test_p4_processors.py")
            if (REPO_ROOT / "tests" / "test_p4_processors.py").is_file() else None,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, default=ARTIFACT_ROOT)
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    args = parser.parse_args()
    if set(AUDIT_PROFILES) != {
        "qwen36-27b", "qwen38-27b-current", "deepseek-v41-flash",
        "kimi-k26", "kimi-k3", "minimax-m3",
    }:
        raise ValueError("P4 processor audit profile scope drift")
    if args.report.exists():
        raise FileExistsError(f"refusing to overwrite evidence: {args.report}")
    report = run_audit(artifact_root=args.artifact_root)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({"status": report["status"], "report": str(args.report), **report["summary"]}, indent=2))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
