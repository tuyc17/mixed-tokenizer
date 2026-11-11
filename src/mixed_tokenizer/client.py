"""Trusted local demo client: raw text in, restored text out, no prompt-ID bypass."""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

from .build import load_trusted_mapping
from .codec import canonical_json
from .frontend import TrustedFrontend, TrustedOutputDecoder, serialize_envelope
from .runtime import MixedTokenizer
from .transport import carrier_to_bytes


class TrustedInferenceClient:
    """Keep template rendering and the inverse map outside the vLLM data path."""

    def __init__(
        self,
        source_dir: Path,
        artifact: Path,
        trusted_map: Path,
        base_url: str = "http://127.0.0.1:8127",
    ):
        runtime = MixedTokenizer.from_file(artifact)
        self.mapping = load_trusted_mapping(
            trusted_map,
            profile_id=runtime.profile_id,
            artifact_digest=runtime.artifact_digest,
            permutation_commitment=runtime.permutation_commitment,
        )
        self.frontend = TrustedFrontend(
            source_dir,
            self.mapping,
            profile_id=runtime.profile_id,
            artifact_digest=runtime.artifact_digest,
            permutation_commitment=runtime.permutation_commitment,
        )
        self.base_url = base_url.rstrip("/")

    def generate(
        self,
        *,
        text: str | None = None,
        messages: list[dict] | None = None,
        max_tokens: int = 16,
        stream: bool = False,
    ):
        """Yield trusted restored text chunks from the native completion API.

        Chat is rendered here with thinking disabled; the runtime receives only
        the resulting envelope. Original text is never supplied as the server
        prompt, and the client never computes ordinary BPE token IDs.
        """
        if (text is None) == (messages is None):
            raise ValueError("supply exactly one of text or messages")
        envelope = (
            self.frontend.prepare_text(text)
            if messages is None
            else self.frontend.prepare_chat(messages)
        )
        body = {
            "model": "mixed-tiny",
            "prompt": serialize_envelope(envelope),
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": stream,
            "skip_special_tokens": False,
        }
        request = urllib.request.Request(
            self.base_url + "/v1/completions",
            data=canonical_json(body),
            headers={"Content-Type": "application/json"},
        )
        decoder = TrustedOutputDecoder(self.mapping)
        with urllib.request.urlopen(request, timeout=120) as response:
            if not stream:
                carrier = json.load(response)["choices"][0]["text"]
                yield decoder.feed_bytes(carrier_to_bytes(carrier), final=True)
                return
            done = False
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                if line.strip() == b"data: [DONE]":
                    done = True
                    break
                chunk = json.loads(line[6:])
                if "error" in chunk:
                    raise RuntimeError("inference service returned a streaming error")
                if chunk.get("choices"):
                    carrier = chunk["choices"][0]["text"]
                    yield decoder.feed_bytes(carrier_to_bytes(carrier))
            if not done:
                raise RuntimeError(
                    "inference stream ended before its completion marker"
                )
            yield decoder.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True, type=Path)
    parser.add_argument("--artifact", required=True, type=Path)
    parser.add_argument("--trusted-map", required=True, type=Path)
    parser.add_argument("--base-url", default="http://127.0.0.1:8127")
    parser.add_argument("--text", required=True)
    parser.add_argument("--chat", action="store_true")
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=16)
    args = parser.parse_args()
    client = TrustedInferenceClient(
        args.source_dir, args.artifact, args.trusted_map, args.base_url
    )
    prompt = (
        {"messages": [{"role": "user", "content": args.text}]}
        if args.chat
        else {"text": args.text}
    )
    for chunk in client.generate(
        **prompt, max_tokens=args.max_tokens, stream=args.stream
    ):
        print(chunk, end="", flush=True)
    print()


if __name__ == "__main__":
    main()
