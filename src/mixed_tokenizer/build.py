"""Trusted offline artifact construction, isolated from runtime BPE imports."""

from __future__ import annotations

import hmac
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from .codec import (
    canonical_json,
    decode_bytes,
    digest_json,
    encode_bytes,
    load_json,
    require_keys,
    require_sha256,
)
from .permutation import BytePermutation
from .reference import MODEL_ID, REVISION, SOURCE_SHA256, load_reference
from .runtime import ADDED_FLAGS, FORMAT, MixedTokenizer, validate_profile_id


@dataclass(frozen=True)
class BuildResult:
    runtime_path: Path
    trusted_mapping_path: Path
    profile_id: str
    artifact_digest: str
    ordinary_count: int
    added_count: int
    merge_count: int
    model_vocab_size: int


def construct_payload(
    source_dir: Path,
    permutation: BytePermutation,
    profile_id: str,
    *,
    model_profile=None,
    native_options=None,
    generation_config: dict | None = None,
) -> dict:
    """Transform byte strings, preserving every original ID and merge rank.

    Source vocabulary insertion order is not XGrammar's sorted layout. This
    artifact stores ID rows only; native TokenizerInfo σ/trie import belongs to
    subtask 3 and must not be reconstructed by sorting these mixed byte strings.
    """
    validate_profile_id(profile_id)
    reference = load_reference(source_dir, model_profile, native_options=native_options)
    ordinary = [
        [token_id, encode_bytes(permutation.apply(raw))]
        for token_id, raw in sorted(reference.vocab.items())
    ]
    added = []
    for entry in reference.tokenizer["added_tokens"]:
        added.append(
            {
                "id": entry["id"],
                "bytes": encode_bytes(
                    permutation.apply(entry["content"].encode("utf-8"))
                ),
                "flags": {flag: entry[flag] for flag in sorted(ADDED_FLAGS)},
            }
        )
    payload = {
        "format": FORMAT,
        "profile_id": profile_id,
        "permutation_commitment": permutation.commitment(profile_id),
        "source": reference.source
        or {
            "model_id": MODEL_ID,
            "revision": REVISION,
            "files_sha256": dict(SOURCE_SHA256),
        },
        "model_vocab_size": reference.vocab_size,
        "ordinary_vocab": ordinary,
        # ID-based edges implicitly reference the already transformed operands
        # and output bytes. No plaintext merge spellings are copied to runtime.
        "merges": [list(row) for row in reference.merges],
        "added_tokens": added,
        "control_ids": reference.control_ids,
        "input_contract": "canonical-presegmented-bytes-v1",
    }
    if generation_config is not None:
        required = {"bos_token_id", "eos_token_id", "pad_token_id"}
        if not isinstance(generation_config, dict) or set(generation_config) != required:
            raise ValueError("generation override requires exactly BOS/EOS/PAD IDs")
        for role, key in (("bos", "bos_token_id"), ("eos", "eos_token_id"), ("pad", "pad_token_id")):
            value = generation_config[key]
            values = value if isinstance(value, list) else [value]
            if not values or any(
                type(token_id) is not int or not 0 <= token_id < reference.vocab_size
                for token_id in values
            ):
                raise ValueError("generation override contains an invalid token ID")
            payload["control_ids"][f"generation_{role}"] = values
    if reference.bpe_ignore_merges:
        payload["bpe_ignore_merges"] = True
    if native_options is not None:
        if model_profile is not None:
            raise ValueError("model_profile and native_options are mutually exclusive")
        if native_options.added_policy == "exact_model_overlap":
            payload["added_overlap_policy"] = "exact_model_overlap"
        if native_options.byte_alphabet_policy != "complete":
            payload["byte_alphabet_policy"] = native_options.byte_alphabet_policy
    if model_profile is not None:
        from .profiles import resolve_profile

        profile = resolve_profile(model_profile)
        if profile.added_policy == "exact_model_overlap":
            payload["added_overlap_policy"] = "exact_model_overlap"
        if profile.byte_alphabet_policy != "complete":
            payload["byte_alphabet_policy"] = profile.byte_alphabet_policy
        if profile.name == "smolvlm2-256m-instruct":
            original_missing = {
                byte for byte in range(256)
                if bytes([byte]) not in {raw for raw in reference.vocab.values()}
            }
            if original_missing != {
                4, 6, 19, 20, 22, 29, 192, 193, 241, 242, 245,
                246, 247, 248, 249, 250, 251, 252, 253, 254, 255,
            }:
                raise ValueError("SmolVLM native byte alphabet changed")
            added_by_content = {item["content"]: item["id"] for item in reference.tokenizer["added_tokens"]}
            ordinary_by_bytes = {raw: tid for tid, raw in reference.vocab.items()}
            row_col_ids = [
                added_by_content[f"<row_{row}_col_{col}>"]
                for row in range(1, 7)
                for col in range(1, 7)
            ]
            image_id = added_by_content["<image>"]
            model_config = load_json(source_dir / "config.json")
            if model_config.get("image_token_id") != image_id:
                raise ValueError("SmolVLM image-token metadata mismatch")
            payload["smolvlm_media"] = {
                "image_token_id": image_id,
                "fake_image_token_id": added_by_content["<fake_token_around_image>"],
                "global_image_token_id": added_by_content["<global-img>"],
                "end_of_utterance_id": added_by_content["<end_of_utterance>"],
                "newline_token_id": ordinary_by_bytes[b"\n"],
                "row_col_ids": row_col_ids,
            }
            from datetime import timedelta

            import tokenizers

            native = tokenizers.Tokenizer.from_str(
                reference.effective_tokenizer_json.decode("utf-8")
            )
            words = {1: "one", 2: "two", 3: "three", 4: "four"}
            intro_prefix_ids = {}
            for frame_count, word in words.items():
                for duration in range(60):
                    prefix = (
                        "You are provided the following series of "
                        f"{word} frames from a {timedelta(seconds=duration)} "
                        "[H:MM:SS] video.\n\nFrame from 00:00:"
                    )
                    intro_prefix_ids[f"{frame_count}:{duration}"] = native.encode(
                        prefix, add_special_tokens=False
                    ).ids
            payload["smolvlm_video"] = {
                "intro_prefix_ids": intro_prefix_ids,
                "frame_prefix_ids": [
                    native.encode(
                        f"\nFrame from 00:{second:02d}:",
                        add_special_tokens=False,
                    ).ids
                    for second in range(60)
                ],
                "outro_ids": native.encode("\n\n", add_special_tokens=False).ids,
                "target_ids": native.encode("<video>", add_special_tokens=False).ids,
                "target_mixed_bytes_b64": encode_bytes(permutation.apply(b"<video>")),
            }
    return payload


def build_bundle(
    source_dir: Path,
    output_dir: Path,
    *,
    permutation: BytePermutation | None = None,
    model_profile=None,
    native_options=None,
    generation_config: dict | None = None,
) -> BuildResult:
    """Export a runtime-only artifact and a separate trusted permutation file.

    Refuse to overwrite any existing output directory, including a symlink.
    Profile identifiers are independently random. The private directory/file
    receive 0700/0600 permissions. Never send the entire export root to a worker;
    only ``runtime/mixed_tokenizer.json`` belongs on the runtime side.
    """
    permutation = permutation if permutation is not None else BytePermutation.random()
    profile_id = str(uuid4())
    payload = construct_payload(
        source_dir, permutation, profile_id, model_profile=model_profile,
        native_options=native_options, generation_config=generation_config,
    )
    digest = digest_json(payload)
    envelope = {"payload": payload, "sha256": digest}
    # Validate the real runtime path before publishing any artifact. This checks
    # all merge references, ranks and concatenations, not a handful of samples.
    MixedTokenizer(envelope, expected_digest=digest)

    output_dir = Path(output_dir)
    output_dir.mkdir(mode=0o700, parents=False, exist_ok=False)
    runtime_dir = output_dir / "runtime"
    trusted_dir = output_dir / "trusted"
    runtime_dir.mkdir(mode=0o700)
    trusted_dir.mkdir(mode=0o700)
    runtime_path = runtime_dir / "mixed_tokenizer.json"
    mapping_path = trusted_dir / "byte_permutation.json"
    mapping = {
        "format": "trusted-byte-permutation-v1",
        "profile_id": profile_id,
        "artifact_sha256": digest,
        "table_base64": encode_bytes(permutation.table),
    }
    # Files are created exclusively; a completed CLI prints only after both
    # writes succeed. A partial failed export is never returned as ready.
    for path, value in ((runtime_path, envelope), (mapping_path, mapping)):
        with path.open("xb") as stream:
            path.chmod(0o600)
            stream.write(canonical_json(value))
    return BuildResult(
        runtime_path,
        mapping_path,
        profile_id,
        digest,
        len(payload["ordinary_vocab"]),
        len(payload["added_tokens"]),
        len(payload["merges"]),
        payload["model_vocab_size"],
    )


def load_trusted_mapping(
    path: Path, *, profile_id: str, artifact_digest: str, permutation_commitment: str
) -> BytePermutation:
    """Load the private table only on a trusted input/output endpoint."""
    value = require_keys(
        load_json(path),
        {"format", "profile_id", "artifact_sha256", "table_base64"},
        "trusted mapping",
    )
    if value["format"] != "trusted-byte-permutation-v1":
        raise ValueError("unsupported trusted mapping format")
    if value["profile_id"] != profile_id or value["artifact_sha256"] != artifact_digest:
        raise ValueError("trusted mapping/profile binding mismatch")
    permutation = BytePermutation(decode_bytes(value["table_base64"]))
    require_sha256(permutation_commitment, "permutation commitment")
    if not hmac.compare_digest(
        permutation.commitment(profile_id), permutation_commitment
    ):
        raise ValueError("trusted table does not match the runtime commitment")
    return permutation
