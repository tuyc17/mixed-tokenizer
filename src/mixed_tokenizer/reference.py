"""Pinned trusted source adapter for this demo's Qwen tokenizer.

Adding a model requires a new reviewed adapter/manifest, not silently accepting
a similarly named BPE model. Hashes bind the original frontend and chat template
even though this first task does not execute them.
"""

from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

from .bytelevel import decode_vocab_spelling
from .codec import canonical_json, parse_json, read_bounded_bytes
from .native_source import (
    NativeSourceOptions,
    frontend_adapter_for_profile,
    native_source_identity,
    read_native_materials,
)

if TYPE_CHECKING:
    from .profiles import ModelProfile

MODEL_ID = "Qwen/Qwen3.8-27B"
REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
SOURCE_SHA256 = {
    "tokenizer.json": "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
    "tokenizer_config.json": "b11349aafa7cdc6a320767cf7ceb29ed82f7eda5d65e8e0819e76f0ce947bf27",
    "config.json": "191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab",
    "generation_config.json": "e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e",
    "model_info.json": "9139d718ba3cea8df06b31972b9f4f2dbe23ddc4185e002b98ad888a1f03774e",
}
BPE_OPTIONS = {
    "type": "BPE",
    "dropout": None,
    "unk_token": None,
    "continuing_subword_prefix": "",
    "end_of_word_suffix": "",
    "fuse_unk": False,
    "byte_fallback": False,
    "ignore_merges": False,
}


@dataclass(frozen=True)
class ReferenceTokenizer:
    """Trusted source data. Never pass this object into the service runtime."""

    tokenizer: dict
    vocab: dict[int, bytes]
    merges: tuple[tuple[int, int, int, int], ...]
    vocab_size: int
    control_ids: dict[str, list[int]]
    profile_name: str = "qwen38-27b-legacy"
    source: dict[str, object] | None = None
    effective_tokenizer_json: bytes | None = None
    control_sources: dict[str, dict[str, list[int]]] = field(default_factory=dict)
    bpe_ignore_merges: bool = False
    native_tiktoken_model: bytes | None = None
    frontend_adapter: str | None = None

    @property
    def stop_token_ids(self) -> tuple[int, ...]:
        """Explicit union used only by the tiny functional generation harness."""
        return tuple(
            sorted(
                set(self.control_ids["tokenizer_eos"])
                | set(self.control_ids["model_eos"])
                | set(self.control_ids["generation_eos"])
            )
        )


def _load_legacy_reference(source_dir: Path) -> ReferenceTokenizer:
    """Verify every source file before interpreting its contents.

    This adapter deliberately has no 'skip verification' switch. A different
    snapshot must be reviewed rather than changing golden data until tests pass.
    """
    documents = {}
    for filename, expected in SOURCE_SHA256.items():
        path = Path(source_dir) / filename
        raw = read_bounded_bytes(path)
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"source checksum mismatch: {filename}")
        # Parsing the same buffer closes a file-swap window between validation
        # and use. Reopening the path here would invalidate the hash guarantee.
        documents[filename] = parse_json(raw)
    tokenizer = documents["tokenizer.json"]
    model = tokenizer["model"]
    options = {
        key: value for key, value in model.items() if key not in {"vocab", "merges"}
    }
    if options != BPE_OPTIONS:
        raise ValueError("unsupported BPE options")
    info = documents["model_info.json"]
    if info["id"] != MODEL_ID or info["sha"] != REVISION:
        raise ValueError("source model identity mismatch")

    # Tokenizer display spellings are an alphabet, not UTF-8 token text.
    spellings = model["vocab"]
    vocab = {
        token_id: decode_vocab_spelling(text) for text, token_id in spellings.items()
    }
    merges = []
    for rank, pair in enumerate(model["merges"]):
        left, right = pair.split(" ") if isinstance(pair, str) else pair
        # Preserve all four fields. In particular, result_id is not the rank.
        merges.append(
            (spellings[left], spellings[right], spellings[left + right], rank)
        )
    config = documents["config.json"]["text_config"]
    generation = documents["generation_config.json"]
    tokenizer_eos = documents["tokenizer_config.json"]["eos_token"]
    if isinstance(tokenizer_eos, dict):
        tokenizer_eos = tokenizer_eos["content"]
    added_ids = {entry["content"]: entry["id"] for entry in tokenizer["added_tokens"]}
    # These are distinct configuration roles, not an inferred XGrammar policy.
    controls = {
        "tokenizer_eos": [added_ids[tokenizer_eos]],
        "model_eos": [config["eos_token_id"]],
        "generation_eos": list(generation["eos_token_id"]),
        "generation_bos": [generation["bos_token_id"]],
        "generation_pad": [generation["pad_token_id"]],
    }
    return ReferenceTokenizer(
        tokenizer, vocab, tuple(merges), config["vocab_size"], controls
    )


def verify_profile_materials(
    source_dir: Path, profile: ModelProfile
) -> tuple[dict[str, bytes], dict]:
    """Verify a complete reviewed snapshot and return the exact validated buffers."""
    source_dir = Path(source_dir)
    manifest_raw = read_bounded_bytes(source_dir / "material_manifest.json")
    if hashlib.sha256(manifest_raw).hexdigest() != profile.manifest_sha256:
        raise ValueError(f"source manifest checksum mismatch: {profile.name}")
    manifest = parse_json(manifest_raw)
    if manifest.get("format") != "scheme3-model-materials-v1":
        raise ValueError("unsupported material manifest format")
    if (
        manifest.get("repo_id") != profile.model_id
        or manifest.get("resolved_revision") != profile.revision
        or manifest.get("weights_downloaded") is not False
    ):
        raise ValueError(f"source model identity mismatch: {profile.name}")
    records = manifest.get("files")
    if not isinstance(records, list) or not records:
        raise ValueError("material manifest has no file records")
    materials: dict[str, bytes] = {}
    files_sha256: dict[str, str] = {}
    for record in records:
        if not isinstance(record, dict) or set(record) != {"path", "bytes", "sha256"}:
            raise ValueError("invalid material manifest record")
        name = record["path"]
        relative = Path(name)
        if (
            not isinstance(name, str)
            or relative.is_absolute()
            or ".." in relative.parts
            or ".cache" in relative.parts
            or name == "material_manifest.json"
            or name in materials
        ):
            raise ValueError(f"unsafe or duplicate material path: {name}")
        raw = read_bounded_bytes(source_dir / relative)
        if (
            len(raw) != record["bytes"]
            or hashlib.sha256(raw).hexdigest() != record["sha256"]
        ):
            raise ValueError(f"source checksum mismatch: {name}")
        materials[name] = raw
        files_sha256[name] = record["sha256"]
    info = parse_json(materials["model_info.json"])
    if info.get("id") != profile.model_id or info.get("sha") != profile.revision:
        raise ValueError(f"model_info identity mismatch: {profile.name}")
    manifest = dict(manifest)
    manifest["files_sha256"] = files_sha256
    return materials, manifest


def _config_value(config: dict, key: str):
    if key in config:
        return config[key]
    text = config.get("text_config")
    if isinstance(text, dict):
        return text.get(key)
    return None


def _as_ids(value) -> list[int]:
    if value is None:
        return []
    if type(value) is int:
        return [value]
    if isinstance(value, list) and all(type(item) is int for item in value):
        return list(value)
    raise ValueError("control token ID must be an integer, integer list, or absent")


def _tokenizer_ids(value, added_ids: dict[str, int]) -> list[int]:
    if value is None:
        return []
    if isinstance(value, dict):
        value = value.get("content")
    if not isinstance(value, str) or value not in added_ids:
        raise ValueError(f"tokenizer control is not a declared added token: {value}")
    return [added_ids[value]]


def _merge_config_added(tokenizer: dict, tokenizer_config: dict) -> None:
    """Match HF's effective added-token view without modifying source buffers."""
    configured = tokenizer_config.get("added_tokens_decoder", {})
    if not isinstance(configured, dict):
        raise TypeError("added_tokens_decoder must be an object")
    by_id = {entry["id"]: entry for entry in tokenizer["added_tokens"]}
    for raw_id, raw_entry in configured.items():
        token_id = int(raw_id)
        if not isinstance(raw_entry, dict):
            raise TypeError("invalid added token decoder entry")
        entry = {"id": token_id, **raw_entry}
        required = {
            "id",
            "content",
            "lstrip",
            "normalized",
            "rstrip",
            "single_word",
            "special",
        }
        if set(entry) != required:
            raise ValueError(f"unsupported added token fields at ID {token_id}")
        if token_id in by_id:
            if by_id[token_id] != entry:
                raise ValueError(f"conflicting added token overlay at ID {token_id}")
        else:
            by_id[token_id] = entry
    tokenizer["added_tokens"] = [by_id[token_id] for token_id in sorted(by_id)]


def _load_profile_reference(
    source_dir: Path, profile: ModelProfile
) -> ReferenceTokenizer:
    materials, manifest = verify_profile_materials(source_dir, profile)
    if profile.tokenizer_kind == "tiktoken":
        from .tiktoken_native import load_tiktoken_reference

        return load_tiktoken_reference(source_dir, profile, materials, manifest)
    if profile.tokenizer_kind != "hf_bytelevel_bpe":
        raise ValueError(f"unsupported tokenizer kind: {profile.tokenizer_kind}")
    for name in ("tokenizer.json", "tokenizer_config.json", "config.json"):
        if name not in materials:
            raise ValueError(f"missing required source file: {name}")
    reference = _parse_hf_reference(
        materials,
        profile_name=profile.name,
        added_policy=profile.added_policy,
        bpe_options=profile.bpe_options,
        frontend_adapter=frontend_adapter_for_profile(profile.name),
        expected_vocab_size=profile.model_vocab_size,
    )
    source = {
        "model_id": profile.model_id,
        "revision": profile.revision,
        "files_sha256": {
            **manifest["files_sha256"],
            "material_manifest.json": profile.manifest_sha256,
            "effective_tokenizer.json": hashlib.sha256(
                reference.effective_tokenizer_json
            ).hexdigest(),
        },
    }
    return replace(reference, source=source)


def _supported_native_bpe(options: dict) -> bool:
    from .profiles import (
        _DEEPSEEK_BPE_OPTIONS,
        _GLM_BPE_OPTIONS,
        _MINIMAX_BPE_OPTIONS,
        _SMOL_BPE_OPTIONS,
        _STANDARD_BPE_OPTIONS,
    )

    return any(
        options == supported
        for supported in (
            _STANDARD_BPE_OPTIONS,
            _GLM_BPE_OPTIONS,
            _DEEPSEEK_BPE_OPTIONS,
            _SMOL_BPE_OPTIONS,
            _MINIMAX_BPE_OPTIONS,
        )
    )


def _parse_hf_reference(
    materials: dict[str, bytes],
    *,
    profile_name: str | None,
    added_policy: str,
    bpe_options: dict | None,
    frontend_adapter: str,
    expected_vocab_size: int | None = None,
) -> ReferenceTokenizer:
    tokenizer = copy.deepcopy(parse_json(materials["tokenizer.json"]))
    tokenizer_config = parse_json(materials["tokenizer_config.json"])
    config = parse_json(materials["config.json"])
    generation = (
        parse_json(materials["generation_config.json"])
        if "generation_config.json" in materials
        else {}
    )
    if added_policy == "config_overlay":
        _merge_config_added(tokenizer, tokenizer_config)
    elif added_policy not in {
        "none",
        "special_overlay_0_1_2",
        "exact_model_overlap",
    }:
        raise ValueError(f"unsupported added-token policy: {added_policy}")
    model = tokenizer["model"]
    options = {
        key: value for key, value in model.items() if key not in {"vocab", "merges"}
    }
    if bpe_options is None:
        if not _supported_native_bpe(options):
            raise ValueError("unsupported native BPE options")
    elif options != bpe_options:
        raise ValueError(f"unsupported BPE options: {profile_name}")
    spellings = {
        text: token_id
        for text, token_id in model["vocab"].items()
        if added_policy != "special_overlay_0_1_2" or token_id not in {0, 1, 2}
    }
    vocab = {
        token_id: decode_vocab_spelling(text) for text, token_id in spellings.items()
    }
    merges = []
    for rank, pair in enumerate(model["merges"]):
        left, right = pair.split(" ") if isinstance(pair, str) else pair
        merges.append(
            (spellings[left], spellings[right], spellings[left + right], rank)
        )
    vocab_size = _config_value(config, "vocab_size")
    if type(vocab_size) is not int or not 0 < vocab_size <= (1 << 24):
        raise ValueError("invalid model vocab_size")
    if expected_vocab_size is not None and vocab_size != expected_vocab_size:
        raise ValueError(f"model vocabulary width mismatch: {profile_name}")
    if expected_vocab_size is None:
        vocab_bytes = set(vocab.values())
        if any(bytes([value]) not in vocab_bytes for value in range(256)):
            raise ValueError("native tokenizer is missing required single-byte entries")
    added_ids = {entry["content"]: entry["id"] for entry in tokenizer["added_tokens"]}
    tokenizer_roles = {
        role: _tokenizer_ids(tokenizer_config.get(f"{role}_token"), added_ids)
        for role in ("bos", "eos", "pad")
    }
    model_roles = {
        role: _as_ids(_config_value(config, f"{role}_token_id"))
        for role in ("bos", "eos", "pad")
    }
    generation_roles = {
        role: _as_ids(generation.get(f"{role}_token_id"))
        for role in ("bos", "eos", "pad")
    }
    controls = {
        "tokenizer_eos": tokenizer_roles["eos"],
        "model_eos": model_roles["eos"],
        "generation_eos": generation_roles["eos"],
        "generation_bos": generation_roles["bos"],
        "generation_pad": generation_roles["pad"],
    }
    return ReferenceTokenizer(
        tokenizer=tokenizer,
        vocab=vocab,
        merges=tuple(merges),
        vocab_size=vocab_size,
        control_ids=controls,
        profile_name=profile_name,
        effective_tokenizer_json=canonical_json(tokenizer),
        control_sources={
            "tokenizer": tokenizer_roles,
            "model": model_roles,
            "generation": generation_roles,
        },
        bpe_ignore_merges=model.get("ignore_merges") is True,
        frontend_adapter=frontend_adapter,
    )


def _load_native_hf_reference(
    source_dir: Path, options: NativeSourceOptions
) -> ReferenceTokenizer:
    materials = read_native_materials(
        source_dir,
        ("tokenizer.json", "tokenizer_config.json", "config.json"),
        ("generation_config.json", "chat_template.jinja", "model_info.json"),
    )
    reference = _parse_hf_reference(
        materials,
        profile_name=None,
        added_policy=options.added_policy,
        bpe_options=None,
        frontend_adapter=options.frontend_adapter,
    )
    source = native_source_identity(
        source_dir,
        options,
        materials,
        effective_name="effective_tokenizer.json",
        effective_raw=reference.effective_tokenizer_json,
    )
    return replace(
        reference,
        profile_name="native-" + source["revision"].split(":", 1)[1][:16],
        source=source,
    )


def load_reference(
    source_dir: Path,
    profile: str | ModelProfile | None = None,
    *,
    native_options: NativeSourceOptions | None = None,
) -> ReferenceTokenizer:
    """Load strict profile, legacy Qwen, or explicit unpinned native source."""
    if profile is not None and native_options is not None:
        raise ValueError("profile and native_options are mutually exclusive")
    if native_options is not None:
        if not isinstance(native_options, NativeSourceOptions):
            raise TypeError("native_options must be NativeSourceOptions")
        if native_options.tokenizer_kind == "hf_bytelevel_bpe":
            return _load_native_hf_reference(Path(source_dir), native_options)
        from .tiktoken_native import load_native_tiktoken_reference

        return load_native_tiktoken_reference(Path(source_dir), native_options)
    if profile is None:
        return _load_legacy_reference(source_dir)
    from .profiles import resolve_profile

    return _load_profile_reference(Path(source_dir), resolve_profile(profile))
