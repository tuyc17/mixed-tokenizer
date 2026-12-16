"""Trusted Kimi TikToken loading without executing model-repository Python."""

from __future__ import annotations

import base64
import hashlib
from dataclasses import replace
from pathlib import Path

from .codec import canonical_json, parse_json
from .native_source import (
    NativeSourceOptions,
    frontend_adapter_for_profile,
    native_source_identity,
    read_native_materials,
)
from .profiles import ModelProfile
from .reference import ReferenceTokenizer, _as_ids, _config_value, _tokenizer_ids

KIMI_PAT_STR = (
    r"""[\p{Han}]+|"""
    r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"""
    r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"""
    r"""\p{N}{1,3}|"""
    r""" ?[^\s\p{L}\p{N}]+[\r\n]*|"""
    r"""\s*[\r\n]+|"""
    r"""\s+(?!\S)|"""
    r"""\s+"""
)
MERGEABLE_COUNT = 163_584
RESERVED_COUNT = 256
MODEL_VOCAB_SIZE = MERGEABLE_COUNT + RESERVED_COUNT


def parse_tiktoken_model(raw: bytes) -> dict[bytes, int]:
    """Parse the verified tiktoken.model buffer with strict canonical rows."""
    if not isinstance(raw, bytes):
        raise TypeError("tiktoken.model must be bytes")
    ranks: dict[bytes, int] = {}
    used_ranks: set[int] = set()
    for line_number, line in enumerate(raw.splitlines(), 1):
        if not line:
            continue
        fields = line.split()
        if len(fields) != 2:
            raise ValueError(f"invalid tiktoken.model row {line_number}")
        encoded, rank_text = fields
        token = base64.b64decode(encoded, validate=True)
        if not token or base64.b64encode(token) != encoded:
            raise ValueError(f"noncanonical token bytes at row {line_number}")
        try:
            rank = int(rank_text)
        except ValueError:
            raise ValueError(f"invalid rank at row {line_number}") from None
        if str(rank).encode("ascii") != rank_text or rank < 0:
            raise ValueError(f"noncanonical rank at row {line_number}")
        if token in ranks or rank in used_ranks:
            raise ValueError(f"duplicate token or rank at row {line_number}")
        ranks[token] = rank
        used_ranks.add(rank)
    return ranks


def _derive_merges(ranks: dict[bytes, int]) -> tuple[tuple[int, int, int, int], ...]:
    """Expose TikToken's implicit pair-rank table as explicit validated edges."""
    if len(ranks) != MERGEABLE_COUNT or set(ranks.values()) != set(
        range(MERGEABLE_COUNT)
    ):
        raise ValueError("Kimi mergeable ranks must be exactly 0..163583")
    if sum(len(token) == 1 for token in ranks) != 256 or any(
        bytes([value]) not in ranks for value in range(256)
    ):
        raise ValueError("Kimi mergeable vocabulary must contain every byte")
    by_id = {rank: token for token, rank in ranks.items()}
    derived = []
    for token, native_rank in ranks.items():
        if len(token) == 1:
            continue
        splits = []
        for split in range(1, len(token)):
            left = ranks.get(token[:split])
            right = ranks.get(token[split:])
            if left is not None and right is not None:
                splits.append((split, left, right))
        if not splits:
            raise ValueError(f"TikToken token {native_rank} has no legal pair split")
        for split, left, right in splits:
            derived.append((native_rank, native_rank, split, left, right))
    derived.sort()
    merges = tuple(
        (left, right, result, rank)
        for rank, (_native_rank, result, _split, left, right) in enumerate(derived)
    )
    for left, right, result, _rank in merges:
        if by_id[left] + by_id[right] != by_id[result]:
            raise AssertionError("derived TikToken merge does not preserve bytes")
    return merges


def _special_entries(tokenizer_config: dict) -> tuple[list[dict], dict[str, int]]:
    configured = tokenizer_config.get("added_tokens_decoder", {})
    if not isinstance(configured, dict):
        raise TypeError("added_tokens_decoder must be an object")
    required = {
        "content",
        "lstrip",
        "normalized",
        "rstrip",
        "single_word",
        "special",
    }
    declared: dict[int, dict] = {}
    for raw_id, raw_entry in configured.items():
        if not isinstance(raw_id, str) or not raw_id.isdigit():
            raise ValueError("invalid Kimi added-token ID")
        token_id = int(raw_id)
        if (
            str(token_id) != raw_id
            or not MERGEABLE_COUNT <= token_id < MODEL_VOCAB_SIZE
        ):
            raise ValueError("Kimi added-token ID is outside the reserved range")
        if not isinstance(raw_entry, dict) or set(raw_entry) != required:
            raise ValueError("unsupported Kimi added-token fields")
        if not isinstance(raw_entry["content"], str) or any(
            type(raw_entry[key]) is not bool for key in required - {"content"}
        ):
            raise ValueError("invalid Kimi added-token values")
        declared[token_id] = dict(raw_entry)
    entries = []
    special_tokens = {}
    for token_id in range(MERGEABLE_COUNT, MODEL_VOCAB_SIZE):
        entry = declared.get(
            token_id,
            {
                "content": f"<|reserved_token_{token_id}|>",
                "lstrip": False,
                "normalized": False,
                "rstrip": False,
                "single_word": False,
                "special": True,
            },
        )
        content = entry["content"]
        content.encode("utf-8")
        if content in special_tokens:
            raise ValueError("duplicate Kimi special-token spelling")
        special_tokens[content] = token_id
        # TikToken treats every reserved entry as special, including entries
        # whose HF metadata marks them non-special for template purposes.
        entries.append({"id": token_id, **entry, "special": True})
    return entries, special_tokens


def load_tiktoken_reference(
    _source_dir: Path,
    profile: ModelProfile,
    materials: dict[str, bytes],
    manifest: dict,
) -> ReferenceTokenizer:
    if profile.tokenizer_kind != "tiktoken" or profile.added_policy != "reserved_256":
        raise ValueError("unsupported TikToken profile policy")
    reference = _parse_tiktoken_reference(
        materials,
        profile_name=profile.name,
        frontend_adapter=frontend_adapter_for_profile(profile.name),
        expected_vocab_size=profile.model_vocab_size,
    )
    source = {
        "model_id": profile.model_id,
        "revision": profile.revision,
        "files_sha256": {
            **manifest["files_sha256"],
            "material_manifest.json": profile.manifest_sha256,
            "effective_tiktoken.json": hashlib.sha256(
                reference.effective_tokenizer_json
            ).hexdigest(),
        },
    }
    return replace(reference, source=source)


def _parse_tiktoken_reference(
    materials: dict[str, bytes],
    *,
    profile_name: str,
    frontend_adapter: str,
    expected_vocab_size: int | None = None,
) -> ReferenceTokenizer:
    for name in (
        "tiktoken.model",
        "tokenizer_config.json",
        "config.json",
        "generation_config.json",
    ):
        if name not in materials:
            raise ValueError(f"missing required Kimi source file: {name}")
    ranks = parse_tiktoken_model(materials["tiktoken.model"])
    vocab = {rank: token for token, rank in ranks.items()}
    merges = _derive_merges(ranks)
    tokenizer_config = parse_json(materials["tokenizer_config.json"])
    config = parse_json(materials["config.json"])
    generation = parse_json(materials["generation_config.json"])
    added_tokens, special_tokens = _special_entries(tokenizer_config)
    added_ids = {entry["content"]: entry["id"] for entry in added_tokens}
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
    vocab_size = _config_value(config, "vocab_size")
    if type(vocab_size) is not int or vocab_size != MODEL_VOCAB_SIZE:
        raise ValueError(f"model vocabulary width mismatch: {profile_name}")
    if expected_vocab_size is not None and vocab_size != expected_vocab_size:
        raise ValueError(f"model vocabulary width mismatch: {profile_name}")
    spec = {
        "format": "kimi-tiktoken-native-v1",
        "pat_str": KIMI_PAT_STR,
        "mergeable_token_count": MERGEABLE_COUNT,
        "model_vocab_size": MODEL_VOCAB_SIZE,
        "special_tokens": special_tokens,
    }
    tokenizer = {
        "format": "kimi-tiktoken-reference-v1",
        "model": {"type": "TikTokenBPE"},
        "added_tokens": added_tokens,
        "declared_special_ids": [
            int(raw_id)
            for raw_id, entry in tokenizer_config["added_tokens_decoder"].items()
            if entry["special"]
        ],
    }
    return ReferenceTokenizer(
        tokenizer=tokenizer,
        vocab=vocab,
        merges=merges,
        vocab_size=vocab_size,
        control_ids=controls,
        profile_name=profile_name,
        effective_tokenizer_json=canonical_json(spec),
        control_sources={
            "tokenizer": tokenizer_roles,
            "model": model_roles,
            "generation": generation_roles,
        },
        native_tiktoken_model=materials["tiktoken.model"],
        frontend_adapter=frontend_adapter,
    )


def load_native_tiktoken_reference(
    source_dir: Path, options: NativeSourceOptions
) -> ReferenceTokenizer:
    materials = read_native_materials(
        source_dir,
        ("tiktoken.model", "tokenizer_config.json", "config.json", "generation_config.json"),
        ("chat_template.jinja", "model_info.json"),
    )
    reference = _parse_tiktoken_reference(
        materials,
        profile_name="native-tiktoken",
        frontend_adapter=options.frontend_adapter,
    )
    source = native_source_identity(
        source_dir,
        options,
        materials,
        effective_name="effective_tiktoken.json",
        effective_raw=reference.effective_tokenizer_json,
    )
    return replace(
        reference,
        profile_name="native-" + source["revision"].split(":", 1)[1][:16],
        source=source,
    )

def native_tiktoken_encoding(reference: ReferenceTokenizer):
    """Construct the native oracle directly through tiktoken, never remote code."""
    if (
        reference.native_tiktoken_model is None
        or reference.effective_tokenizer_json is None
    ):
        raise ValueError("reference is not a TikToken native binding")
    import tiktoken

    spec = parse_json(reference.effective_tokenizer_json)
    if spec.get("format") != "kimi-tiktoken-native-v1":
        raise ValueError("unsupported TikToken native spec")
    return tiktoken.Encoding(
        name=reference.profile_name,
        pat_str=spec["pat_str"],
        mergeable_ranks=parse_tiktoken_model(reference.native_tiktoken_model),
        special_tokens=spec["special_tokens"],
    )
