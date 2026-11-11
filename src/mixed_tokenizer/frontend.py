"""Trusted text frontend and output restoration for the fixed Qwen profile.

This module must stay outside the inference service.  It holds original text,
the original tokenizer configuration and the byte permutation.  It never runs
the original BPE model or computes ordinary prompt token IDs.

The supported snapshot has 33 added tokens, all with normalized, single_word,
lstrip and rstrip false.  We implement exactly that matching domain: literal
leftmost-longest extraction *before* native NFC, then the original native
Split/ByteLevel pre-tokenizer on each remaining span.  Any other added-token
flags require a separately reviewed adapter, not a best-effort approximation.
"""

from __future__ import annotations

import codecs
import hashlib
import hmac
import re
import threading
from pathlib import Path

from .bytelevel import decode_vocab_spelling
from .codec import (
    canonical_json,
    decode_bytes,
    encode_bytes,
    parse_json,
    read_bounded_bytes,
    require_keys,
    require_sha256,
)
from .permutation import BytePermutation
from .reference import SOURCE_SHA256, load_reference
from .runtime import validate_profile_id

INPUT_FORMAT = "mixed-input-v1"
INPUT_PREFIX = INPUT_FORMAT + ":"
TOKENIZERS_VERSION = "0.23.2"
TRANSFORMERS_VERSION = "5.19.0"
JINJA_VERSION = "3.1.6"


def _verified_document(source_dir: Path, filename: str) -> dict:
    raw = read_bounded_bytes(Path(source_dir) / filename)
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256[filename]:
        raise ValueError(f"source checksum mismatch: {filename}")
    return parse_json(raw)


def _literal_added_pattern(entries: list[dict]) -> tuple[re.Pattern, dict[str, int]]:
    """Special/non-special added entries share the same extraction layer.

    Python re is used only for escaped ASCII literals, never for the model's
    Unicode pre-tokenization regex.  Descending literal length gives the same
    leftmost-longest selection as tokenizers' AddedVocabulary matching trie.
    No whitespace is consumed and no word boundary is required in this fixed
    domain.  Repeated equivalent spellings are rejected rather than re-ranked.
    """
    by_text: dict[str, int] = {}
    ids: set[int] = set()
    for entry in entries:
        if any(
            entry.get(flag) is not False
            for flag in ("normalized", "single_word", "lstrip", "rstrip")
        ):
            raise ValueError("unsupported added-token matching flags")
        content, token_id = entry["content"], entry["id"]
        if (
            not isinstance(content, str)
            or not content
            or not content.isascii()
            or type(token_id) is not int
            or token_id < 0
            or type(entry.get("special")) is not bool
            or content in by_text
            or token_id in ids
        ):
            raise ValueError("unsupported added-token entry")
        by_text[content] = token_id
        ids.add(token_id)
    if not by_text:
        raise ValueError("fixed frontend requires its added-token vocabulary")
    ordered = sorted(by_text, key=lambda text: (-len(text), text))
    return re.compile("|".join(re.escape(text) for text in ordered)), by_text


def serialize_envelope(envelope: dict) -> str:
    """Serialize the explicit service input, never a plaintext prompt.

    The prefix prevents accidental interpretation as an ordinary JSON prompt.
    The service remains responsible for binding the request to its loaded
    artifact and enforcing its resource limits and added-ID allowlist.
    """
    value = require_keys(
        envelope, {"format", "profile_id", "artifact_sha256", "segments"}, "mixed input"
    )
    if value["format"] != INPUT_FORMAT:
        raise ValueError("unsupported mixed input format")
    validate_profile_id(value["profile_id"])
    require_sha256(value["artifact_sha256"], "input artifact digest")
    if not isinstance(value["segments"], list):
        raise ValueError("mixed input segments must be a list")  # noqa: TRY004 -- JSON protocol validation
    for segment in value["segments"]:
        if not isinstance(segment, dict):
            raise ValueError("invalid mixed input segment")  # noqa: TRY004 -- JSON protocol validation
        if segment.get("kind") == "ordinary":
            require_keys(segment, {"kind", "bytes_b64"}, "ordinary segment")
            if not decode_bytes(segment["bytes_b64"]):
                raise ValueError("ordinary segment must not be empty")
        elif segment.get("kind") == "added":
            require_keys(segment, {"kind", "id"}, "added segment")
            if type(segment["id"]) is not int or segment["id"] < 0:
                raise ValueError("invalid added ID")
        else:
            raise ValueError("unknown mixed input segment kind")
    return INPUT_PREFIX + canonical_json(value).decode("ascii")


class TrustedFrontend:
    """Prepare canonical mixed byte segments without ordinary BPE inference.

    Plain text and text-only chat are separate entry points.  Chat uses the
    original verified Jinja template through transformers, with thinking off
    and an assistant generation prefix.  Tool objects, media content and other
    template options are intentionally outside this task's accepted API.

    The result preserves IDs, not pre-normalization text or offset mappings.
    NFC is intentionally applied exactly where the original tokenizer does it.
    """

    def __init__(
        self,
        source_dir: Path,
        permutation: BytePermutation,
        *,
        profile_id: str,
        artifact_digest: str,
        permutation_commitment: str,
    ) -> None:
        import tokenizers

        if tokenizers.__version__ != TOKENIZERS_VERSION:
            raise RuntimeError("trusted frontend requires tokenizers==0.23.2")
        if not isinstance(permutation, BytePermutation):
            raise TypeError("trusted frontend requires a BytePermutation")
        validate_profile_id(profile_id)
        require_sha256(artifact_digest, "input artifact digest")
        require_sha256(permutation_commitment, "permutation commitment")
        if not hmac.compare_digest(
            permutation.commitment(profile_id), permutation_commitment
        ):
            raise ValueError("frontend permutation/profile binding mismatch")

        reference = load_reference(Path(source_dir))
        config = _verified_document(Path(source_dir), "tokenizer_config.json")
        if config.get("split_special_tokens") is not False:
            raise ValueError("split_special_tokens is outside the fixed frontend")
        tokenizer_data = reference.tokenizer
        if tokenizer_data["normalizer"] != {"type": "NFC"}:
            raise ValueError("unsupported trusted normalizer")
        if (
            tokenizer_data["truncation"] is not None
            or tokenizer_data["padding"] is not None
        ):
            raise ValueError("implicit truncation/padding is unsupported")
        if tokenizer_data["post_processor"] != {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        }:
            raise ValueError("postprocessor changes require a new adapter")

        # Build from the already verified in-memory snapshot, not a second
        # unverified file read.  Retain only native preprocessing components;
        # text preparation has no reference to a native model.encode/tokenize.
        native = tokenizers.Tokenizer.from_str(
            canonical_json(tokenizer_data).decode("ascii")
        )
        self._normalizer = native.normalizer
        self._pre_tokenizer = native.pre_tokenizer
        self._added_pattern, self._added_by_text = _literal_added_pattern(
            tokenizer_data["added_tokens"]
        )
        self._tokenizer_json = canonical_json(tokenizer_data).decode("ascii")
        self._config = config
        self._permutation = permutation
        self._profile_id = profile_id
        self._artifact_digest = artifact_digest
        self._template_tokenizer = None
        self._template_lock = threading.Lock()

    def _ordinary_segments(self, text: str) -> list[dict]:
        if not text:
            return []
        normalized = self._normalizer.normalize_str(text)
        result = []
        # Original Rust regex and ByteLevel components execute here.  Only the
        # resulting carrier spellings are inverted; ordinary text is not fed
        # to decode_vocab_spelling directly.
        for spelling, _offsets in self._pre_tokenizer.pre_tokenize_str(normalized):
            raw = decode_vocab_spelling(spelling)
            result.append(
                {
                    "kind": "ordinary",
                    "bytes_b64": encode_bytes(self._permutation.apply(raw)),
                }
            )
        return result

    def prepare_text(self, text: str) -> dict:
        """Extract added events, then normalize/pre-tokenize ordinary spans."""
        if not isinstance(text, str):
            raise TypeError("trusted text input must be a string")
        try:
            text.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError(
                "trusted text must contain valid Unicode scalars"
            ) from None
        segments = []
        cursor = 0
        for match in self._added_pattern.finditer(text):
            segments.extend(self._ordinary_segments(text[cursor : match.start()]))
            segments.append({"kind": "added", "id": self._added_by_text[match.group()]})
            cursor = match.end()
        segments.extend(self._ordinary_segments(text[cursor:]))
        return {
            "format": INPUT_FORMAT,
            "profile_id": self._profile_id,
            "artifact_sha256": self._artifact_digest,
            "segments": segments,
        }

    def _get_template_tokenizer(self):
        # Lazy import: plain-text preparation does not initialize transformers
        # or torch.  The tokenizer is used only for tokenize=False rendering.
        with self._template_lock:
            if self._template_tokenizer is None:
                import jinja2
                import tokenizers
                import transformers

                if (
                    transformers.__version__ != TRANSFORMERS_VERSION
                    or jinja2.__version__ != JINJA_VERSION
                ):
                    raise RuntimeError(
                        "chat frontend requires transformers==5.19.0 and Jinja2==3.1.6"
                    )
                backend = tokenizers.Tokenizer.from_str(self._tokenizer_json)
                # The generic fast-tokenizer template method uses these
                # verified special-token/template fields. It never needs to
                # infer a remote tokenizer class or load model weights.
                self._template_tokenizer = transformers.PreTrainedTokenizerFast(
                    tokenizer_object=backend,
                    chat_template=self._config["chat_template"],
                    bos_token=self._config["bos_token"],
                    eos_token=self._config["eos_token"],
                    pad_token=self._config["pad_token"],
                    clean_up_tokenization_spaces=False,
                    model_max_length=self._config["model_max_length"],
                )
            return self._template_tokenizer

    def render_chat(self, messages: list[dict]) -> str:
        """Trusted-only rendered text; never send this value to the service."""
        if not isinstance(messages, list) or not messages:
            raise ValueError("chat requires a nonempty message list")
        has_user = False
        for index, message in enumerate(messages):
            require_keys(message, {"role", "content"}, "text-only chat message")
            if message["role"] not in ("system", "user", "assistant") or not isinstance(
                message["content"], str
            ):
                raise ValueError(
                    "only text system/user/assistant messages are supported"
                )
            if message["role"] == "system" and index != 0:
                raise ValueError("system message must be first")
            has_user |= message["role"] == "user"
            try:
                message["content"].encode("utf-8")
            except UnicodeEncodeError:
                raise ValueError(
                    "chat content must contain valid Unicode scalars"
                ) from None
        if not has_user:
            raise ValueError("chat requires a user message")
        return self._get_template_tokenizer().apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    def prepare_chat(self, messages: list[dict]) -> dict:
        return self.prepare_text(self.render_chat(messages))


class TrustedOutputDecoder:
    """Invert mixed bytes before stateful UTF-8 decoding at the trusted client.

    The default replacement behavior matches the fixed tokenizer's full byte
    decoder.  Never decode each token/frame independently: a Unicode character
    may span multiple token IDs and transport frames.  Control/stop events are
    handled by the caller and are not inferred from text spellings here.
    """

    def __init__(
        self, permutation: BytePermutation, *, errors: str = "replace"
    ) -> None:
        if not isinstance(permutation, BytePermutation):
            raise TypeError("output restoration requires a BytePermutation")
        if errors not in ("replace", "strict"):
            raise ValueError("unsupported UTF-8 error policy")
        self._permutation = permutation
        self._errors = errors
        self.reset()

    def reset(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors=self._errors)
        self._finished = False

    def feed_bytes(self, mixed_bytes: bytes, *, final: bool = False) -> str:
        if self._finished:
            raise ValueError("output stream has already finished")
        if type(final) is not bool:
            raise TypeError("final must be a boolean")
        raw = self._permutation.restore(mixed_bytes)
        try:
            text = self._decoder.decode(raw, final=final)
        except UnicodeDecodeError:
            # A strict-policy failure is not a resumable partial response.
            # Require an explicit reset before this object serves a new stream.
            self._finished = True
            raise
        if final:
            self._finished = True
        return text

    def finish(self) -> str:
        return self.feed_bytes(b"", final=True)
