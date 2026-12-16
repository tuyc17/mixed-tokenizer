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


def _literal_added_pattern(
    entries: list[dict], *, allow_non_ascii: bool = False,
    identity_normalized: bool = False,
) -> tuple[re.Pattern, dict[str, int]]:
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
            for flag in ("single_word", "lstrip", "rstrip")
        ) or (entry.get("normalized") is not False and not identity_normalized):
            raise ValueError("unsupported added-token matching flags")
        content, token_id = entry["content"], entry["id"]
        if (
            not isinstance(content, str)
            or not content
            or (not allow_non_ascii and not content.isascii())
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
    if isinstance(envelope, dict) and envelope.get("format") == "mixed-input-v2":
        from .media import serialize_media_envelope

        return serialize_media_envelope(envelope)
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
        model_profile=None,
        native_options=None,
        mixed_runtime=None,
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

        reference = load_reference(Path(source_dir), model_profile, native_options=native_options)
        if reference.source is None:
            config = _verified_document(Path(source_dir), "tokenizer_config.json")
        else:
            config_path = Path(source_dir) / "tokenizer_config.json"
            config_raw = read_bounded_bytes(config_path)
            expected = reference.source["files_sha256"]["tokenizer_config.json"]
            if hashlib.sha256(config_raw).hexdigest() != expected:
                raise ValueError("source checksum mismatch: tokenizer_config.json")
            config = parse_json(config_raw)
        if config.get("split_special_tokens", False) is not False:
            raise ValueError("split_special_tokens is outside the fixed frontend")
        template_path = Path(source_dir) / "chat_template.jinja"
        if template_path.is_file():
            template_raw = read_bounded_bytes(template_path)
            expected_template = (
                reference.source["files_sha256"].get("chat_template.jinja")
                if reference.source is not None
                else None
            )
            if expected_template is not None and hashlib.sha256(template_raw).hexdigest() != expected_template:
                raise ValueError("source checksum mismatch: chat_template.jinja")
            config = dict(config)
            config["chat_template"] = template_raw.decode("utf-8")
        tokenizer_data = reference.tokenizer
        self._tiktoken_encoding = None
        self._tiktoken_vocab = None
        self._unsupported_normalized_added = ()
        self._mixed_runtime = mixed_runtime
        self._minimax_native_tokenizer = None
        self._minimax_original_by_id = None
        if reference.native_tiktoken_model is not None:
            from .tiktoken_native import native_tiktoken_encoding

            if mixed_runtime is None:
                raise ValueError("TikToken frontend requires the bound mixed runtime")
            self._tiktoken_encoding = native_tiktoken_encoding(reference)
            self._tiktoken_vocab = reference.vocab
            self._added_pattern = None
            self._added_by_text = {
                entry["content"]: entry["id"]
                for entry in tokenizer_data["added_tokens"]
            }
            self._normalizer = None
            self._pre_tokenizer = None
            self._tokenizer_json = reference.effective_tokenizer_json.decode("utf-8")
        else:
            adapter = reference.frontend_adapter
            is_smol = adapter == "smolvlm2"
            is_deepseek = adapter == "deepseek"
            is_glm = adapter == "glm"
            is_minimax = adapter == "minimax_m3"
            if is_minimax and mixed_runtime is None:
                raise ValueError("MiniMax per-ID frontend requires the bound mixed runtime")
            if is_smol or is_glm:
                expected_normalizer = None
            elif is_deepseek:
                # Exact pinned V4/V4.1 identity normalizer; native Split/ByteLevel
                # components below remain mandatory and are never bypassed.
                expected_normalizer = {"type": "Sequence", "normalizers": []}
            else:
                expected_normalizer = {"type": "NFC"}
            if tokenizer_data["normalizer"] != expected_normalizer:
                raise ValueError("unsupported trusted normalizer")
            if (
                tokenizer_data["truncation"] is not None
                or tokenizer_data["padding"] is not None
            ):
                raise ValueError("implicit truncation/padding is unsupported")
            bytelevel_postprocessor = {
                "type": "ByteLevel",
                "add_prefix_space": False,
                "trim_offsets": False,
                "use_regex": False,
            }
            if is_smol or is_minimax:
                expected_postprocessor = None
            elif is_deepseek or is_glm:
                expected_postprocessor = {
                    "type": "ByteLevel", "add_prefix_space": True,
                    "trim_offsets": False, "use_regex": True,
                }
            else:
                expected_postprocessor = bytelevel_postprocessor
            if tokenizer_data["post_processor"] != expected_postprocessor:
                raise ValueError("postprocessor changes require a new adapter")

            # Build from the already verified in-memory snapshot, not a second
            # unverified file read. Retain only native preprocessing components.
            native = tokenizers.Tokenizer.from_str(
                canonical_json(tokenizer_data).decode("ascii")
            )
            self._normalizer = native.normalizer
            self._pre_tokenizer = native.pre_tokenizer
            added_entries = tokenizer_data["added_tokens"]
            if is_minimax:
                # The scoped MiniMax adapter preserves native tokenization IDs
                # exactly, then transports each original token independently.
                # It never infers IDs from generic pre-tokenizer segments.
                self._minimax_native_tokenizer = native
                original_by_id = dict(reference.vocab)
                for entry in added_entries:
                    token_id = entry["id"]
                    raw = entry["content"].encode("utf-8")
                    if token_id in original_by_id and original_by_id[token_id] != raw:
                        raise ValueError("native ordinary/added token bytes disagree")
                    original_by_id[token_id] = raw
                self._minimax_original_by_id = original_by_id
                self._added_pattern = None
                self._added_by_text = {
                    entry["content"]: entry["id"] for entry in added_entries
                }
            else:
                # With the verified identity DeepSeek normalizer, normalized=true
                # and normalized=false added-token matching are exactly equivalent.
                # Other profiles retain the original normalized=false restriction.
                self._added_pattern, self._added_by_text = _literal_added_pattern(
                    added_entries, allow_non_ascii=is_deepseek,
                    identity_normalized=is_deepseek,
                )
            self._tokenizer_json = canonical_json(tokenizer_data).decode("ascii")
        self._config = config
        self._model_profile_name = reference.profile_name
        self._frontend_adapter = reference.frontend_adapter
        self._permutation = permutation
        self._profile_id = profile_id
        self._artifact_digest = artifact_digest
        self._template_tokenizer = None
        self._template_lock = threading.Lock()

    def _ordinary_segments(self, text: str) -> list[dict]:
        if not text:
            return []
        normalized = (
            self._normalizer.normalize_str(text)
            if self._normalizer is not None
            else text
        )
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

    def _prepare_minimax_text(self, text: str) -> dict:
        """Preserve exact MiniMax native IDs using the reviewed P4 transport."""
        ids = self._minimax_native_tokenizer.encode(
            text, add_special_tokens=False
        ).ids
        segments = []
        for token_id in ids:
            if token_id in self._mixed_runtime.added_ids:
                self._mixed_runtime.accept_added_id(token_id)
                segments.append({"kind": "added", "id": token_id})
                continue
            original = self._minimax_original_by_id.get(token_id)
            if original is None:
                raise ValueError(f"native token {token_id} lacks trusted original bytes")
            mixed = self._permutation.apply(original)
            if self._mixed_runtime.encode_segment(mixed) != [token_id]:
                raise ValueError(
                    f"native token {token_id} lacks exact mixed one-token span"
                )
            segments.append({"kind": "ordinary", "bytes_b64": encode_bytes(mixed)})
        return {
            "format": INPUT_FORMAT,
            "profile_id": self._profile_id,
            "artifact_sha256": self._artifact_digest,
            "segments": segments,
        }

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
        if any(literal in text for literal in self._unsupported_normalized_added):
            raise ValueError("normalized added tokens are outside the fixed DeepSeek image frontend")
        if self._minimax_native_tokenizer is not None:
            return self._prepare_minimax_text(text)
        if self._tiktoken_encoding is not None:
            segments = []
            added_ids = set(self._added_by_text.values())
            for token_id in self._tiktoken_encoding.encode(text, allowed_special="all"):
                if token_id in added_ids:
                    self._mixed_runtime.accept_added_id(token_id)
                    segments.append({"kind": "added", "id": token_id})
                    continue
                mixed = self._permutation.apply(self._tiktoken_vocab[token_id])
                if self._mixed_runtime.encode_segment(mixed) != [token_id]:
                    raise ValueError(
                        f"TikToken token {token_id} lacks an exact mixed one-token span"
                    )
                segments.append(
                    {"kind": "ordinary", "bytes_b64": encode_bytes(mixed)}
                )
            return {
                "format": INPUT_FORMAT,
                "profile_id": self._profile_id,
                "artifact_sha256": self._artifact_digest,
                "segments": segments,
            }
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
                if self._tiktoken_encoding is not None:
                    # Rendering only: an empty HF backend cannot tokenize input.
                    # Exact Kimi IDs are produced by the TikToken path above.
                    backend = tokenizers.Tokenizer(
                        tokenizers.models.BPE(vocab={}, merges=[])
                    )
                else:
                    backend = tokenizers.Tokenizer.from_str(self._tokenizer_json)
                # The generic fast-tokenizer template method uses these
                # verified special-token/template fields. It never needs to
                # infer a remote tokenizer class or load model weights.
                special_tokens = {}
                for name in ("bos_token", "eos_token", "pad_token"):
                    value = self._config.get(name)
                    if self._frontend_adapter == "deepseek" and isinstance(value, dict):
                        value = value.get("content")
                        if not isinstance(value, str) or not value:
                            raise ValueError("invalid DeepSeek special-token content")
                    special_tokens[name] = value
                self._template_tokenizer = transformers.PreTrainedTokenizerFast(
                    tokenizer_object=backend,
                    chat_template=self._config.get("chat_template"),
                    bos_token=special_tokens["bos_token"],
                    eos_token=special_tokens["eos_token"],
                    pad_token=special_tokens["pad_token"],
                    clean_up_tokenization_spaces=False,
                    model_max_length=self._config.get("model_max_length", 2**30),
                )
            return self._template_tokenizer

    def _render_kimi_k3_chat(self, messages: list[dict], kwargs: dict) -> str:
        """Narrow text-only port of the pinned XTML build_chat_segments path."""
        if set(kwargs) != {"thinking"} or type(kwargs["thinking"]) is not bool:
            raise ValueError("Kimi-K3 chat accepts only an explicit boolean thinking flag")
        opening, closing, separator = "<|open|>", "<|close|>", "<|sep|>"
        chunks = []
        for message in messages:
            role, content = message["role"], message["content"]
            if not isinstance(content, str) or "<|" in content:
                raise ValueError("Kimi-K3 narrow renderer requires plain text without controls")
            chunks.extend(
                (
                    opening + f'message role="{role}"' + separator,
                    content,
                    closing + "message" + separator,
                    "<|end_of_msg|>",
                )
            )
        chunks.append(opening + 'message role="assistant"' + separator)
        chunks.append(opening + ("think" if kwargs["thinking"] else "response") + separator)
        return "".join(chunks)

    def render_chat(
        self, messages: list[dict], *, chat_template_kwargs: dict | None = None
    ) -> str:
        """Trusted-only rendered text; never send this value to the service."""
        if not isinstance(messages, list) or not messages:
            raise ValueError("chat requires a nonempty message list")
        has_user = False
        for index, message in enumerate(messages):
            require_keys(message, {"role", "content"}, "chat message")
            content = message["content"]
            content_valid = isinstance(content, str)
            if self._model_profile_name in {
                "smolvlm2-256m-instruct", "deepseek-v41-flash"
            }:
                content_valid = content_valid or isinstance(content, list)
            elif isinstance(content, list):
                content_valid = False
            if message["role"] not in ("system", "user", "assistant") or not content_valid:
                raise ValueError("unsupported system/user/assistant message content")
            if isinstance(content, list):
                if not content:
                    raise ValueError("chat content parts must not be empty")
                for part in content:
                    if not isinstance(part, dict) or part.get("type") not in {"text", "image"}:
                        raise ValueError("only text and image content parts are supported")
                    if part["type"] == "text":
                        require_keys(part, {"type", "text"}, "text content part")
                        if not isinstance(part["text"], str):
                            raise ValueError("text content part must be a string")
                    elif set(part) != {"type"}:
                        raise ValueError("image marker must not carry untrusted fields")
            if message["role"] == "system" and index != 0:
                raise ValueError("system message must be first")
            has_user |= message["role"] == "user"
            text_values = (
                [content]
                if isinstance(content, str)
                else [part["text"] for part in content if part["type"] == "text"]
            )
            for value in text_values:
                try:
                    value.encode("utf-8")
                except UnicodeEncodeError:
                    raise ValueError(
                        "chat content must contain valid Unicode scalars"
                    ) from None
        if not has_user:
            raise ValueError("chat requires a user message")
        kwargs = (
            {"enable_thinking": False}
            if chat_template_kwargs is None
            else dict(chat_template_kwargs)
        )
        if self._frontend_adapter == "kimi_k3":
            return self._render_kimi_k3_chat(messages, kwargs)
        return self._get_template_tokenizer().apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            **kwargs,
        )

    def prepare_chat(
        self, messages: list[dict], *, chat_template_kwargs: dict | None = None
    ) -> dict:
        return self.prepare_text(
            self.render_chat(messages, chat_template_kwargs=chat_template_kwargs)
        )

    def prepare_image_chat(self, messages: list[dict], images: list) -> dict:
        """Attach canonical RGB images to text-only placeholder segments."""
        import hashlib

        import numpy as np
        from PIL import Image

        from .media import MAX_MEDIA_EDGE, MAX_MEDIA_ITEMS

        if self._model_profile_name != "smolvlm2-256m-instruct":
            raise ValueError("image chat requires the reviewed SmolVLM profile")
        if not isinstance(images, list) or not 1 <= len(images) <= MAX_MEDIA_ITEMS:
            raise ValueError("unsupported image count")
        text_envelope = self.prepare_chat(messages)
        # The image ID is read from the same verified added-token table used
        # for segmentation, never from a caller-supplied token ID.
        native = __import__("json").loads(self._tokenizer_json)
        image_id = next(
            row["id"] for row in native["added_tokens"] if row["content"] == "<image>"
        )
        if sum(
            segment["kind"] == "added" and segment["id"] == image_id
            for segment in text_envelope["segments"]
        ) != len(images):
            raise ValueError("image placeholders and images are not aligned")
        media = []
        for image in images:
            if not isinstance(image, Image.Image):
                raise ValueError("trusted images must be PIL images, not paths or URLs")
            array = np.asarray(image.convert("RGB"), dtype=np.uint8)
            if (
                array.ndim != 3
                or array.shape[2] != 3
                or any(not 1 <= edge <= MAX_MEDIA_EDGE for edge in array.shape[:2])
            ):
                raise ValueError("image exceeds the reviewed RGB resource limits")
            raw = array.tobytes(order="C")
            media.append({
                "modality": "image",
                "shape": list(array.shape),
                "data_b64": encode_bytes(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            })
        return {**text_envelope, "format": "mixed-input-v2", "media": media}

    def prepare_video(self, text: str, frames, metadata: dict) -> dict:
        """Attach one bounded presampled clip to a literal <video> placeholder."""
        import hashlib

        import numpy as np

        from .media import validate_video_metadata

        if self._model_profile_name != "smolvlm2-256m-instruct":
            raise ValueError("video requires the reviewed SmolVLM profile")
        if not isinstance(text, str) or not text.startswith("<video>") or text.count("<video>") != 1 or "<image>" in text:
            raise ValueError("video text requires exactly one <video> placeholder")
        if not isinstance(frames, np.ndarray) or frames.dtype != np.uint8:
            raise ValueError("trusted video frames must be a uint8 numpy array")
        if frames.ndim != 4 or frames.shape[-1] != 3 or not 1 <= frames.shape[0] <= 4:
            raise ValueError("video must contain 1--4 RGB frames")
        shape = list(frames.shape)
        metadata = validate_video_metadata(metadata, shape)
        text_envelope = self.prepare_text(text)
        raw = np.ascontiguousarray(frames).tobytes(order="C")
        media = [{
            "modality": "video",
            "shape": shape,
            "data_b64": encode_bytes(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "metadata": metadata,
        }]
        return {**text_envelope, "format": "mixed-input-v2", "media": media}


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



class TrustedNativeOutputDecoder:
    """Detokenize original token IDs with stock vLLM at the trusted edge.

    One instance owns the output state for exactly one request choice.  The
    caller supplies the real native tokenizer and effective SamplingParams,
    then forwards nonstream IDs or streaming delta IDs together with the
    engine's finish/stop state.  No carrier bytes are interpreted here and no
    detokenization algorithm is reimplemented.

    vLLM is imported lazily so existing byte-restoration clients retain their
    lightweight import path.  Callers must use ``delta=False`` for a nonstream
    full response and normally ``delta=True`` for SSE chunks.
    """

    def __init__(
        self,
        tokenizer: object,
        *,
        request_id: str,
        prompt_token_ids: list[int] | None,
        sampling_params: object,
    ) -> None:
        if tokenizer is None:
            raise TypeError("native output decoding requires a real tokenizer")
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("request_id must be a nonempty string")
        if prompt_token_ids is not None:
            prompt_token_ids = self._validate_token_ids(
                prompt_token_ids, field="prompt_token_ids"
            )

        from vllm.sampling_params import SamplingParams
        from vllm.v1.engine import EngineCoreRequest
        from vllm.v1.engine.detokenizer import IncrementalDetokenizer

        if not isinstance(sampling_params, SamplingParams):
            raise TypeError("sampling_params must be a vLLM SamplingParams")
        request = EngineCoreRequest(
            request_id=request_id,
            prompt_token_ids=prompt_token_ids,
            mm_features=None,
            sampling_params=sampling_params,
            pooling_params=None,
            arrival_time=0.0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
        )
        self._detokenizer = IncrementalDetokenizer.from_new_request(
            tokenizer, request
        )
        self._finished = False
        self._stop_reason = None

    @staticmethod
    def _validate_token_ids(token_ids: list[int], *, field: str) -> list[int]:
        if not isinstance(token_ids, list):
            raise TypeError(f"{field} must be a list of token IDs")
        if any(type(token_id) is not int or token_id < 0 for token_id in token_ids):
            raise ValueError(f"{field} must contain nonnegative integer token IDs")
        return list(token_ids)

    @property
    def finished(self) -> bool:
        return self._finished

    @property
    def stop_reason(self) -> str | None:
        return self._stop_reason

    @property
    def output_token_ids(self) -> list[int]:
        return list(self._detokenizer.output_token_ids)

    def feed_token_ids(
        self,
        token_ids: list[int],
        *,
        finished: bool = False,
        stop_terminated: bool = False,
        delta: bool = True,
    ) -> str:
        """Consume one nonstream or SSE ID event and return its display text."""
        if self._finished:
            raise ValueError("native output stream has already finished")
        if type(finished) is not bool:
            raise TypeError("finished must be a boolean")
        if type(stop_terminated) is not bool:
            raise TypeError("stop_terminated must be a boolean")
        if type(delta) is not bool:
            raise TypeError("delta must be a boolean")
        if stop_terminated and not finished:
            raise ValueError("stop_terminated requires the finished event")
        token_ids = self._validate_token_ids(token_ids, field="token_ids")
        try:
            stop_reason = self._detokenizer.update(token_ids, stop_terminated)
            text = self._detokenizer.get_next_output_text(finished, delta)
        except Exception:
            # A stock detokenizer failure is not known to be resumable.
            self._finished = True
            raise
        if stop_reason is not None:
            self._stop_reason = stop_reason
        if finished:
            self._finished = True
        return text

    def finish(self, *, stop_terminated: bool = False, delta: bool = True) -> str:
        """Forward a final empty SSE event, including its stop state."""
        return self.feed_token_ids(
            [], finished=True, stop_terminated=stop_terminated, delta=delta
        )
