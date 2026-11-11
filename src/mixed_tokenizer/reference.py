"""Pinned trusted source adapter for this demo's Qwen tokenizer.

Adding a model requires a new reviewed adapter/manifest, not silently accepting
a similarly named BPE model. Hashes bind the original frontend and chat template
even though this first task does not execute them.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from .bytelevel import decode_vocab_spelling
from .codec import parse_json, read_bounded_bytes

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
    "type": "BPE", "dropout": None, "unk_token": None,
    "continuing_subword_prefix": "", "end_of_word_suffix": "",
    "fuse_unk": False, "byte_fallback": False, "ignore_merges": False,
}


@dataclass(frozen=True)
class ReferenceTokenizer:
    """Trusted source data. Never pass this object into the service runtime."""

    tokenizer: dict
    vocab: dict[int, bytes]
    merges: tuple[tuple[int, int, int, int], ...]
    vocab_size: int
    control_ids: dict[str, list[int]]


def load_reference(source_dir: Path) -> ReferenceTokenizer:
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
    options = {key: value for key, value in model.items() if key not in {"vocab", "merges"}}
    if options != BPE_OPTIONS:
        raise ValueError("unsupported BPE options")
    info = documents["model_info.json"]
    if info["id"] != MODEL_ID or info["sha"] != REVISION:
        raise ValueError("source model identity mismatch")

    # Tokenizer display spellings are an alphabet, not UTF-8 token text.
    spellings = model["vocab"]
    vocab = {token_id: decode_vocab_spelling(text) for text, token_id in spellings.items()}
    merges = []
    for rank, pair in enumerate(model["merges"]):
        left, right = pair.split(" ") if isinstance(pair, str) else pair
        # Preserve all four fields. In particular, result_id is not the rank.
        merges.append((spellings[left], spellings[right], spellings[left + right], rank))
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
    return ReferenceTokenizer(tokenizer, vocab, tuple(merges), config["vocab_size"], controls)
