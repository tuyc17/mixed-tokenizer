"""Prepare and restore the T02 standard completion API example on the trusted side.

This utility performs no HTTP requests and never computes ordinary prompt IDs.
``prepare`` writes a request for curl; ``decode`` restores a saved, non-streaming
HTTP response. Keep the original assets and private permutation on this trusted
machine. Output files are created exclusively with mode 0600, never overwritten.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.frontend import (
    TrustedFrontend,
    TrustedOutputDecoder,
    serialize_envelope,
)
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.transport import carrier_to_bytes


def load_bound_runtime(args: argparse.Namespace):
    """Reject a private map that does not belong to the supplied runtime asset."""
    runtime = MixedTokenizer.from_file(args.artifact)
    mapping = load_trusted_mapping(
        args.trusted_map,
        profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )
    return runtime, mapping


def write_new_json(path: Path, document: dict) -> None:
    """Create a local private file atomically with respect to name collisions."""
    # O_EXCL also rejects an existing symlink. A separate existence check alone
    # would leave a race that could overwrite an unrelated request or response.
    encoded = (json.dumps(document, ensure_ascii=True, indent=2) + "\n").encode()
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as output:
        output.write(encoded)


def prepare_request(args: argparse.Namespace) -> dict:
    """Apply trusted preprocessing and serialize mixed segments into prompt."""
    if args.max_tokens < 1:
        raise ValueError("--max-tokens must be positive")
    runtime, mapping = load_bound_runtime(args)
    frontend = TrustedFrontend(
        args.source_dir,
        mapping,
        profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )
    envelope = (
        frontend.prepare_chat([{"role": "user", "content": args.text}])
        if args.chat
        else frontend.prepare_text(args.text)
    )
    return {
        "model": "mixed-tiny",
        "prompt": serialize_envelope(envelope),
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "seed": 19,
        "skip_special_tokens": False,
        "ignore_eos": True,
        "return_token_ids": True,
        "stream": False,
    }


def require_ids(value: object, field: str) -> list[int]:
    """Require the numeric evidence requested by return_token_ids=True."""
    if not isinstance(value, list) or any(
        type(token_id) is not int or token_id < 0 for token_id in value
    ):
        raise ValueError(
            f"response {field} is missing or invalid; use return_token_ids=true"
        )
    return value


def decode_response(args: argparse.Namespace) -> dict:
    """Restore carrier bytes before UTF-8 decoding, retaining special spellings.

    Every choice receives a separate incremental decoder. Finalization handles
    an incomplete UTF-8 suffix exactly as the trusted T02 output policy does;
    token/frame boundaries are never treated as Unicode character boundaries.
    Special IDs are reported unchanged and are not removed or guessed from text.
    """
    runtime, mapping = load_bound_runtime(args)
    response = json.loads(args.response.read_text(encoding="utf-8"))
    if not isinstance(response, dict) or "error" in response:
        raise ValueError("expected a successful /v1/completions JSON response")
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("response must contain at least one completion choice")
    restored = []
    for choice in choices:
        if not isinstance(choice, dict) or not isinstance(choice.get("text"), str):
            raise ValueError("response choice must contain carrier text")  # noqa: TRY004 -- JSON protocol validation
        token_ids = require_ids(choice.get("token_ids"), "token_ids")
        prompt_ids = require_ids(
            choice.get("prompt_token_ids", response.get("prompt_token_ids")),
            "prompt_token_ids",
        )
        decoder = TrustedOutputDecoder(mapping)
        text = decoder.feed_bytes(carrier_to_bytes(choice["text"]))
        text += decoder.finish()
        restored.append(
            {
                "index": choice.get("index"),
                "text": text,
                "token_ids": token_ids,
                "prompt_token_ids": prompt_ids,
                "finish_reason": choice.get("finish_reason"),
                "stop_reason": choice.get("stop_reason"),
            }
        )
    return {
        "id": response.get("id"),
        "model": response.get("model"),
        "profile_id": runtime.profile_id,
        "artifact_sha256": runtime.artifact_digest,
        "choices": restored,
        "usage": response.get("usage"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="write a mixed curl request")
    decode = commands.add_parser("decode", help="restore a saved JSON response")
    for command in (prepare, decode):
        command.add_argument("--artifact", type=Path, required=True)
        command.add_argument("--trusted-map", type=Path, required=True)
    prepare.add_argument("--source-dir", type=Path, required=True)
    prepare.add_argument("--text", required=True)
    prepare.add_argument(
        "--chat", action="store_true", help="render one user message; thinking off"
    )
    prepare.add_argument("--max-tokens", type=int, default=12)
    prepare.add_argument("--output", type=Path, required=True)
    decode.add_argument("--response", type=Path, required=True)
    decode.add_argument(
        "--output", type=Path, help="create a new JSON file; otherwise print to stdout"
    )
    args = parser.parse_args()
    try:
        document = (
            prepare_request(args)
            if args.command == "prepare"
            else decode_response(args)
        )
        if args.output is None:
            print(json.dumps(document, ensure_ascii=False, indent=2))
        else:
            write_new_json(args.output, document)
            print(f"Created {args.output}")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
