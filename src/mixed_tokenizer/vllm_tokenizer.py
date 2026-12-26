"""Native vLLM tokenizer-mode adapter with a mixed-only runtime vocabulary."""

from __future__ import annotations

import logging
from pathlib import Path

from tokenizers import Tokenizer
from transformers import BatchEncoding, TokenizersBackend

from .codec import parse_json, require_keys
from .deployment import (
    LEGACY_DEPLOYMENT_FORMAT,
    load_deployment,
    validate_qwen3_reasoning_ids,
)
from .legacy_bindings import validate_legacy_parser_bindings
from .parser_bindings import validate_parser_terminal_bindings
from .runtime import MixedTokenizer
from .transport import MAX_INPUT_BYTES, bytes_to_carrier, encode_envelope

# Inherit vLLM's configured service handler so startup evidence includes the
# actual process, bound artifact, and resolved local directory (never bytes).
logger = logging.getLogger("vllm.mixed_tokenizer")


class MixedVllmTokenizer(TokenizersBackend):
    """Encode envelopes with mixed BPE and decode with native Rust Fuse.

    The Rust WordLevel model is an output lookup table, not the input tokenizer.
    Both public input entry points below dispatch to the same envelope parser.
    This distinction prevents accidentally applying WordLevel to a prompt.
    """

    @classmethod
    def from_pretrained(cls, path_or_repo_id, *args, **kwargs):
        if args:
            raise ValueError("positional tokenizer overrides are unsupported")
        allowed = {"truncation_side", "trust_remote_code", "revision", "download_dir"}
        if kwargs.keys() - allowed:
            raise ValueError("unsupported tokenizer loading overrides")
        # Historically this loader rejected trust_remote_code/revision
        # outright: a mixed deployment is a local, content-addressed pinned
        # bundle and those flags are HF-Hub semantics (mutable remote
        # revision, remote code execution). vLLM's config loader always
        # passes them from ModelConfig, so the guard also refused stock
        # `vllm serve` commands that merely set --trust-remote-code on a
        # fully local deployment, where the flags have no effect at all.
        # They are accepted and ignored here: a non-local source still
        # fails structurally in load_deployment (it needs a directory), and
        # the deployment manifest/binding checksums remain the real
        # fail-closed gate. Restore the check below if refusing these
        # flags explicitly is ever required again.
        # if kwargs.get("trust_remote_code") or kwargs.get("revision") is not None:
        #     raise ValueError("mixed tokenizer requires a local pinned deployment")
        return cls(
            Path(path_or_repo_id), truncation_side=kwargs.get("truncation_side", "left")
        )

    def __init__(self, directory: Path, *, truncation_side: str = "left"):
        if truncation_side not in {"left", "right"}:
            raise ValueError("invalid truncation side")
        directory = directory.resolve()
        manifest, blobs = load_deployment(directory)
        mixed = MixedTokenizer(
            parse_json(blobs["mixed_tokenizer.json"]),
            expected_digest=manifest["artifact_sha256"],
        )
        if mixed.profile_id != manifest["profile_id"]:
            raise ValueError("deployment profile mismatch")
        expected_config = {
            "tokenizer_class": "MixedVllmTokenizer",
            "clean_up_tokenization_spaces": False,
            "input_contract": "mixed-input-v1",
            "output_contract": "mixed-pua-byte-carrier-v1",
            "profile_id": mixed.profile_id,
            "bos_token_id": next(iter(mixed.control_ids["generation_bos"]), None),
            "eos_token_id": mixed.control_ids["tokenizer_eos"][0],
            "pad_token_id": next(iter(mixed.control_ids["generation_pad"]), None),
        }
        # V1's 512 was test-model metadata, never a BPE limit. Retain its exact
        # read-only format (and public attribute) so old checksummed bundles
        # need not be rewritten. V2 must not acquire a model-specific length.
        # Neither value controls encode(): vLLM provides the request's limit.
        length_metadata = {}
        if manifest["format"] == LEGACY_DEPLOYMENT_FORMAT:
            expected_config["model_max_length"] = 512
            length_metadata["model_max_length"] = 512
        raw_config = parse_json(blobs["tokenizer_config.json"])
        reasoning_ids = raw_config.get("qwen3_reasoning_token_ids")
        if reasoning_ids is not None:
            reasoning_ids = validate_qwen3_reasoning_ids(mixed, reasoning_ids)
            expected_config["qwen3_reasoning_token_ids"] = reasoning_ids
        parser_bindings = raw_config.get("parser_terminal_bindings")
        if parser_bindings is not None:
            parser_bindings = validate_parser_terminal_bindings(mixed, parser_bindings)
            expected_config["parser_terminal_bindings"] = parser_bindings
        legacy_bindings = raw_config.get("legacy_parser_bindings")
        if legacy_bindings is not None:
            legacy_bindings = validate_legacy_parser_bindings(mixed, legacy_bindings)
            expected_config["legacy_parser_bindings"] = legacy_bindings
        config = require_keys(
            raw_config,
            set(expected_config),
            "tokenizer configuration",
        )
        if config != expected_config:
            raise ValueError("tokenizer configuration differs from the bound profile")
        decoder_json = parse_json(blobs["tokenizer.json"])
        if decoder_json["decoder"] != {"type": "Fuse"} or any(
            decoder_json[key] is not None
            for key in (
                "normalizer",
                "pre_tokenizer",
                "post_processor",
                "padding",
                "truncation",
            )
        ):
            raise ValueError("unexpected decoder processing configuration")
        backend = Tokenizer.from_str(blobs["tokenizer.json"].decode("utf-8"))
        expected_vocab = {
            bytes_to_carrier(data): tid for tid, data in mixed.vocab_bytes.items()
        }
        for tid in range(mixed.model_vocab_size):
            if tid not in mixed.vocab_bytes:
                expected_vocab[f"\ue100INVALID_ID_{tid}"] = tid
        if backend.get_vocab() != expected_vocab:
            raise ValueError("decoder ID/bytes mapping differs from the bound profile")
        super().__init__(
            tokenizer_object=backend,
            bos_token=(
                bytes_to_carrier(mixed.token_bytes(config["bos_token_id"]))
                if config["bos_token_id"] is not None
                else None
            ),
            eos_token=bytes_to_carrier(mixed.token_bytes(config["eos_token_id"])),
            pad_token=(
                bytes_to_carrier(mixed.token_bytes(config["pad_token_id"]))
                if config["pad_token_id"] is not None
                else None
            ),
            extra_special_tokens=[
                bytes_to_carrier(mixed.token_bytes(tid))
                for tid in sorted(mixed.special_ids)
            ],
            clean_up_tokenization_spaces=False,
            # For V2, omitting model_max_length uses Transformers' standard
            # "unspecified" metadata. It is not a claim of infinite context;
            # ModelConfig and native post-tokenization checks enforce limits.
            **length_metadata,
            truncation_side=truncation_side,
        )
        self.mixed = mixed
        self.qwen3_reasoning_token_ids = reasoning_ids or {}
        self.parser_terminal_bindings = parser_bindings or {}
        self.legacy_parser_bindings = legacy_bindings or {"format": "mixed-legacy-parser-bindings-v1", "configs": {}}
        self.smolvlm_media = mixed.smolvlm_media
        if mixed.smolvlm_media is not None:
            controls = mixed.smolvlm_media
            self.image_token = bytes_to_carrier(
                mixed.token_bytes(controls["image_token_id"])
            )
            self.fake_image_token = bytes_to_carrier(
                mixed.token_bytes(controls["fake_image_token_id"])
            )
            self.global_image_token = bytes_to_carrier(
                mixed.token_bytes(controls["global_image_token_id"])
            )
            self.end_of_utterance_token = bytes_to_carrier(
                mixed.token_bytes(controls["end_of_utterance_id"])
            )
        self.deployment_directory = directory
        self.name_or_path = str(directory)
        if set(self.all_special_ids) != mixed.special_ids:
            raise ValueError("decoder special-token identity changed")
        if len(self) != mixed.model_vocab_size:
            raise ValueError("decoder vocabulary width changed")
        for tid, token in self._tokenizer.get_added_tokens_decoder().items():
            if (
                tid not in mixed.added_ids
                or token.content != bytes_to_carrier(mixed.token_bytes(tid))
                or token.special != (tid in mixed.special_ids)
            ):
                raise ValueError("decoder added-token identity changed")
        if set(self._tokenizer.get_added_tokens_decoder()) != mixed.added_ids:
            raise ValueError("decoder added-token set changed")
        logger.info(
            "Loaded mixed tokenizer profile=%s artifact=%s directory=%s",
            mixed.profile_id,
            mixed.artifact_digest,
            directory,
        )

    @property
    def max_token_id(self) -> int:
        return self.mixed.model_vocab_size - 1

    @property
    def max_chars_per_token(self) -> int:
        # Native char pre-trimming would cut JSON framing before BPE runs.
        # The bounded envelope parser limits bytes; native post-tokenization
        # checks still enforce model context length on the actual token IDs.
        return MAX_INPUT_BYTES

    def encode(
        self, text, truncation=None, max_length=None, add_special_tokens=True, **kwargs
    ):
        """Encode fully, then apply only an explicitly requested ID slice.

        ``max_length`` is a non-negative integer, never tokenizer state.
        ``truncation=True`` requires it; False/None leaves all IDs intact.
        Even a zero-length slice first validates the complete input envelope,
        so service context limits cannot bypass the independent byte limit.
        """
        if kwargs:
            raise ValueError(f"unsupported tokenizer options: {sorted(kwargs)}")
        if truncation is not None and type(truncation) is not bool:
            raise ValueError("truncation must be bool or None")
        if type(add_special_tokens) is not bool:
            raise ValueError("add_special_tokens must be bool")
        if max_length is not None and (type(max_length) is not int or max_length < 0):
            raise ValueError("invalid tokenizer max_length")
        if truncation and max_length is None:
            # Never fall back to V1's 512 or the V2 HF unspecified sentinel.
            # Native vLLM's TokenizeParams always provides an explicit length
            # when asking for truncation (including its L+1 rejection probe).
            raise ValueError("explicit truncation requires max_length")
        ids = encode_envelope(text, self.mixed)
        # Its ByteLevel postprocessor changes offsets only and adds no BOS.
        # Trusted chat rendering already supplied explicit added-token events.
        if truncation and max_length is not None:
            ids = (
                ids[-max_length:]
                if self.truncation_side == "left" and max_length
                else ids[:max_length]
            )
        return ids

    def __call__(
        self,
        text,
        text_pair=None,
        add_special_tokens=True,
        truncation=False,
        max_length=None,
        **kwargs,
    ):
        if text_pair is not None or kwargs:
            raise ValueError(
                "paired text, offsets and extra tokenizer options are unsupported"
            )
        if isinstance(text, list):
            rows = [
                self.encode(item, truncation, max_length, add_special_tokens)
                for item in text
            ]
            return BatchEncoding(
                {"input_ids": rows, "attention_mask": [[1] * len(row) for row in rows]}
            )
        ids = self.encode(text, truncation, max_length, add_special_tokens)
        return BatchEncoding({"input_ids": ids, "attention_mask": [1] * len(ids)})

    def apply_chat_template(self, *args, **kwargs):
        raise ValueError("chat rendering belongs to the trusted frontend")

    def __deepcopy__(self, memo):
        # MappingProxyType in the BPE snapshot is intentionally not picklable.
        # Reconstruct from the verified startup bundle if a consumer needs a copy.
        duplicate = type(self)(
            self.deployment_directory, truncation_side=self.truncation_side
        )
        memo[id(self)] = duplicate
        return duplicate

    def __reduce__(self):
        return _restore_tokenizer, (
            str(self.deployment_directory),
            self.truncation_side,
        )


def _restore_tokenizer(directory: str, truncation_side: str):
    return MixedVllmTokenizer(Path(directory), truncation_side=truncation_side)
