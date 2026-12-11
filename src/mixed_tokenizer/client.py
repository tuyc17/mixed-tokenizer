"""Trusted local demo client: raw text in, restored text out, no prompt-ID bypass."""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

from .build import load_trusted_mapping
from .codec import canonical_json
from .frontend import (
    TrustedFrontend,
    TrustedNativeOutputDecoder,
    TrustedOutputDecoder,
    serialize_envelope,
)
from .runtime import MixedTokenizer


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
        # This legacy client is bound to the reviewed TokenizersBackend profile.
        # Other tokenizers require a separately reviewed full native adapter.
        from tokenizers import Tokenizer
        from transformers import TokenizersBackend

        self.native_tokenizer = TokenizersBackend(
            tokenizer_object=Tokenizer.from_file(str(source_dir / "tokenizer.json"))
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
            "return_token_ids": True,
        }
        request = urllib.request.Request(
            self.base_url + "/v1/completions",
            data=canonical_json(body),
            headers={"Content-Type": "application/json"},
        )
        from vllm.sampling_params import RequestOutputKind, SamplingParams

        params = SamplingParams(
            max_tokens=max_tokens,
            temperature=0,
            skip_special_tokens=False,
            spaces_between_special_tokens=True,
            output_kind=(
                RequestOutputKind.DELTA if stream else RequestOutputKind.FINAL_ONLY
            ),
        )
        decoder = None
        done = False
        pending_events = []

        def flush_pending(final_empty_stop=False):
            assert decoder is not None
            stop_index = None
            if final_empty_stop:
                stop_index = next(
                    (
                        index
                        for index in range(len(pending_events) - 1, -1, -1)
                        if pending_events[index][1]
                    ),
                    None,
                )
            parts = []
            terminal_seen = False
            for index, (_, token_ids) in enumerate(pending_events):
                if terminal_seen:
                    assert not token_ids
                    parts.append("")
                    continue
                terminal = index == stop_index
                parts.append(
                    decoder.feed_token_ids(
                        token_ids,
                        finished=terminal,
                        stop_terminated=terminal,
                        delta=True,
                    )
                )
                terminal_seen = terminal
            pending_events.clear()
            return parts

        with urllib.request.urlopen(request, timeout=120) as response:
            if not stream:
                body = json.load(response)
                if len(body.get("choices", [])) != 1:
                    raise RuntimeError("legacy client requires exactly one choice")
                choice = body["choices"][0]
                prompt_ids = choice.get("prompt_token_ids")
                if prompt_ids is None:
                    prompt_ids = body.get("prompt_token_ids")
                decoder = TrustedNativeOutputDecoder(
                    self.native_tokenizer,
                    request_id=body.get("id", "legacy-client"),
                    prompt_token_ids=self._token_ids(prompt_ids, "prompt_token_ids"),
                    sampling_params=params,
                )
                token_ids = self._token_ids(choice.get("token_ids"), "token_ids")
                finish_reason = choice.get("finish_reason")
                if finish_reason is None:
                    raise RuntimeError("completion response is missing finish_reason")
                yield decoder.feed_token_ids(
                    token_ids,
                    finished=True,
                    stop_terminated=finish_reason == "stop",
                    delta=False,
                )
                return
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                if line.strip() == b"data: [DONE]":
                    done = True
                    break
                chunk = json.loads(line[6:])
                if "error" in chunk:
                    raise RuntimeError("inference service returned a streaming error")
                for choice in chunk.get("choices", []):
                    if choice.get("index") != 0:
                        raise RuntimeError("legacy client requires exactly choice zero")
                    if decoder is None:
                        prompt_ids = choice.get("prompt_token_ids")
                        if prompt_ids is None:
                            prompt_ids = chunk.get("prompt_token_ids")
                        if prompt_ids is None:
                            raise RuntimeError("first SSE event is missing prompt IDs")
                        decoder = TrustedNativeOutputDecoder(
                            self.native_tokenizer,
                            request_id=chunk.get("id", "legacy-client"),
                            prompt_token_ids=self._token_ids(
                                prompt_ids, "prompt_token_ids"
                            ),
                            sampling_params=params,
                        )
                    if decoder.finished:
                        raise RuntimeError("completion stream emitted data after its final event")
                    token_ids = self._token_ids(choice.get("token_ids"), "token_ids")
                    finish_reason = choice.get("finish_reason")
                    if finish_reason is None:
                        if token_ids:
                            for text in flush_pending():
                                yield text
                            pending_events.append((choice, token_ids))
                        elif pending_events:
                            pending_events.append((choice, token_ids))
                        else:
                            yield decoder.feed_token_ids(
                                [], finished=False, stop_terminated=False, delta=True
                            )
                        continue
                    final_empty_stop = finish_reason == "stop" and not token_ids
                    for text in flush_pending(final_empty_stop=final_empty_stop):
                        yield text
                    if final_empty_stop and decoder.finished:
                        yield ""
                    else:
                        yield decoder.feed_token_ids(
                            token_ids,
                            finished=True,
                            stop_terminated=finish_reason == "stop",
                            delta=True,
                        )
            if not done:
                raise RuntimeError(
                    "inference stream ended before its completion marker"
                )
            if decoder is None or not decoder.finished:
                raise RuntimeError("inference stream is missing its final choice event")

    @staticmethod
    def _token_ids(value, field: str) -> list[int]:
        if not isinstance(value, list) or any(
            type(token_id) is not int or token_id < 0 for token_id in value
        ):
            raise RuntimeError(f"completion response is missing valid {field}")
        return list(value)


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
