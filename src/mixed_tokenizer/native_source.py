"""Explicit, unpinned local-source options for trusted native construction.

This module describes functional adapters only. It is not a model registry and
it never supplies expected vocabulary widths or remote revisions.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from .codec import canonical_json, read_bounded_bytes


@dataclass(frozen=True)
class NativeSourceOptions:
    tokenizer_kind: str
    added_policy: str
    byte_alphabet_policy: str = "complete"
    frontend_adapter: str = "default"
    model_id: str | None = None

    def __post_init__(self) -> None:
        if self.tokenizer_kind not in {"hf_bytelevel_bpe", "tiktoken"}:
            raise ValueError("unsupported native tokenizer kind")
        if self.added_policy not in {
            "none", "config_overlay", "exact_model_overlap",
            "special_overlay_0_1_2", "reserved_256"
        }:
            raise ValueError("unsupported native added-token policy")
        if self.byte_alphabet_policy != "complete":
            raise ValueError("native construction currently requires a complete byte alphabet")
        if self.frontend_adapter not in {
            "default", "deepseek", "glm", "minimax_m3", "kimi_k3"
        }:
            raise ValueError("unsupported native frontend adapter")
        if self.model_id is not None and (
            not isinstance(self.model_id, str) or not self.model_id
        ):
            raise ValueError("native model_id must be a nonempty string or None")
        if self.tokenizer_kind == "tiktoken" and (
            self.added_policy != "reserved_256"
            or self.frontend_adapter not in {"default", "kimi_k3"}
        ):
            raise ValueError("TikToken native source requires the reserved_256 adapter")


def read_native_materials(
    source_dir: Path, required: tuple[str, ...], optional: tuple[str, ...] = ()
) -> dict[str, bytes]:
    """Read each fixed safe filename once and bind its actual bytes."""
    source_dir = Path(source_dir)
    materials: dict[str, bytes] = {}
    for name in (*required, *optional):
        path = source_dir / name
        if name in required or path.is_file():
            materials[name] = read_bounded_bytes(path)
    return materials


def native_source_identity(
    source_dir: Path,
    options: NativeSourceOptions,
    materials: dict[str, bytes],
    *,
    effective_name: str,
    effective_raw: bytes,
) -> dict:
    files_sha256 = {
        name: hashlib.sha256(raw).hexdigest()
        for name, raw in sorted(materials.items())
    }
    files_sha256[effective_name] = hashlib.sha256(effective_raw).hexdigest()
    revision_payload = canonical_json(files_sha256)
    return {
        "model_id": options.model_id or f"local:{Path(source_dir).resolve().name}",
        "revision": "content-sha256:" + hashlib.sha256(revision_payload).hexdigest(),
        "files_sha256": files_sha256,
    }


def recover_native_options(
    source_dir: Path, artifact: Path
) -> NativeSourceOptions | None:
    """Recover native grammar inputs bound by an existing artifact identity."""
    from .codec import parse_json
    from .runtime import MixedTokenizer

    MixedTokenizer.from_file(artifact)
    envelope = parse_json(read_bounded_bytes(artifact))
    source = envelope["payload"]["source"]
    if not source["revision"].startswith("content-sha256:"):
        return None
    kind = (
        "tiktoken"
        if "effective_tiktoken.json" in source["files_sha256"]
        else "hf_bytelevel_bpe"
    )
    policies = (
        ("reserved_256",)
        if kind == "tiktoken"
        else (
            "none",
            "config_overlay",
            "exact_model_overlap",
            "special_overlay_0_1_2",
        )
    )
    from .reference import load_reference

    for added_policy in policies:
        options = NativeSourceOptions(
            tokenizer_kind=kind,
            added_policy=added_policy,
            model_id=source["model_id"],
        )
        try:
            reference = load_reference(
                Path(source_dir), native_options=options
            )
        except (KeyError, TypeError, ValueError):
            continue
        if reference.source == source:
            return options
    raise ValueError(
        "native tokenizer options do not reproduce the artifact source identity"
    )


def frontend_adapter_for_profile(name: str | None) -> str:
    """Preserve existing profile behavior without using native names as policy."""
    return {
        "smolvlm2-256m-instruct": "smolvlm2",
        "deepseek-v4-flash": "deepseek",
        "deepseek-v41-flash": "deepseek",
        "glm52": "glm",
        "glm53": "glm",
        "minimax-m3": "minimax_m3",
        "kimi-k3": "kimi_k3",
    }.get(name or "", "default")