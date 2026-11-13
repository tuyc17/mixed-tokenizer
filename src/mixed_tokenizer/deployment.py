"""Offline vLLM tokenizer deployment builder.

The BPE artifact remains the authority for input IDs.  A separate Rust tokenizer
contains only mixed output spellings and a Fuse decoder, so native vLLM
DecodeStream can emit every byte immediately without decoding permuted UTF-8.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .codec import (
    canonical_json,
    load_json,
    parse_json,
    read_bounded_bytes,
    require_keys,
)
from .runtime import MixedTokenizer
from .transport import bytes_to_carrier

LEGACY_DEPLOYMENT_FORMAT = "mixed-vllm-deployment-v1"
DEPLOYMENT_FORMAT = "mixed-vllm-deployment-v2"
SUPPORTED_DEPLOYMENT_FORMATS = frozenset({LEGACY_DEPLOYMENT_FORMAT, DEPLOYMENT_FORMAT})
DEPLOYMENT_FILES = ("mixed_tokenizer.json", "tokenizer.json", "tokenizer_config.json")


def file_digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_tokenizer_deployment(artifact: Path, output: Path) -> Path:
    """Create startup inputs, without copying any original tokenizer or map.

    The added-token flags affect native output filtering only; input recognition
    already happened in the trusted frontend. Padding slots receive explicit
    invalid-carrier sentinels: native DecodeStream must not silently drop them.
    The trusted output boundary rejects these sentinels as protocol errors.

    Version 2 deliberately has no model context length. The same immutable
    tokenizer is reusable by services with different model/engine limits; vLLM
    supplies request-specific truncation parameters and checks the resulting
    token count. A service length is therefore not an input to this builder.
    """
    from tokenizers import AddedToken, Tokenizer, decoders, models

    artifact_bytes = read_bounded_bytes(artifact)
    runtime = MixedTokenizer(parse_json(artifact_bytes))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    vocab = {bytes_to_carrier(raw): tid for tid, raw in runtime.vocab_bytes.items()}
    if len(vocab) != runtime.real_token_count:
        raise ValueError("this deployment requires distinct carrier spellings")
    for tid in range(runtime.model_vocab_size):
        if tid not in runtime.vocab_bytes:
            vocab[f"\ue100INVALID_ID_{tid}"] = tid
    decoder = Tokenizer(models.WordLevel(vocab=vocab, unk_token=None))
    decoder.decoder = decoders.Fuse()
    # All IDs already exist in the WordLevel vocabulary. AddedToken registration
    # preserves those IDs while retaining the original special/non-special flag.
    decoder.add_tokens(
        [
            AddedToken(
                bytes_to_carrier(runtime.token_bytes(tid)),
                normalized=False,
                special=tid in runtime.special_ids,
            )
            for tid in sorted(runtime.added_ids)
        ]
    )
    for spelling, tid in vocab.items():
        if decoder.token_to_id(spelling) != tid:
            raise ValueError("decoder construction changed a token ID")
    decoder.save(str(output / "tokenizer.json"))
    (output / "mixed_tokenizer.json").write_bytes(artifact_bytes)
    roles = runtime.control_ids
    config = {
        "tokenizer_class": "MixedVllmTokenizer",
        "clean_up_tokenization_spaces": False,
        "input_contract": "mixed-input-v1",
        "output_contract": "mixed-pua-byte-carrier-v1",
        "profile_id": runtime.profile_id,
        "bos_token_id": roles["generation_bos"][0],
        "eos_token_id": roles["tokenizer_eos"][0],
        "pad_token_id": roles["generation_pad"][0],
    }
    (output / "tokenizer_config.json").write_bytes(canonical_json(config))
    manifest = {
        "format": DEPLOYMENT_FORMAT,
        "profile_id": runtime.profile_id,
        "artifact_sha256": runtime.artifact_digest,
        "files_sha256": {name: file_digest(output / name) for name in DEPLOYMENT_FILES},
    }
    (output / "deployment.json").write_bytes(canonical_json(manifest))
    return output


def load_deployment(directory: Path) -> tuple[dict, dict[str, bytes]]:
    """Hash and return the exact buffers the runtime will subsequently parse."""
    directory = Path(directory)
    manifest = require_keys(
        load_json(directory / "deployment.json"),
        {"format", "profile_id", "artifact_sha256", "files_sha256"},
        "deployment manifest",
    )
    if (
        not isinstance(manifest["format"], str)
        or manifest["format"] not in SUPPORTED_DEPLOYMENT_FORMATS
    ):
        raise ValueError("unsupported deployment format")
    hashes = require_keys(
        manifest["files_sha256"], set(DEPLOYMENT_FILES), "file hashes"
    )
    blobs = {}
    for name, expected in hashes.items():
        data = read_bounded_bytes(directory / name)
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"deployment file checksum mismatch: {name}")
        blobs[name] = data
    return manifest, blobs


def verify_deployment(directory: Path) -> dict:
    return load_deployment(directory)[0]


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build_tokenizer_deployment(args.artifact, args.output)
    print(json.dumps({"deployment": str(args.output), "status": "BUILT"}))


if __name__ == "__main__":
    main()
