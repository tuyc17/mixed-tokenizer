"""Trusted reasoning/tool superset bindings for one model and parser family."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .build import load_trusted_mapping
from .codec import parse_json, read_bounded_bytes
from .deployment import build_tokenizer_deployment, verify_deployment
from .legacy_bindings import build_legacy_parser_bindings
from .native_source import NativeSourceOptions
from .parser_bindings import build_parser_terminal_bindings
from .reference import load_reference
from .runtime import MixedTokenizer

GENERIC_PARSERS = frozenset(
    {"qwen3", "glm47_moe", "deepseek_v4", "deepseek_v41", "kimi_k2", "minimax_m3"}
)
SUPPORTED_PARSERS = GENERIC_PARSERS | {"kimi_k3"}


@dataclass(frozen=True)
class SupersetBindings:
    reference: object
    runtime: MixedTokenizer
    permutation: object
    native_parser: str
    parser_terminal_bindings: dict | None
    legacy_parser_bindings: dict | None
    chat_template: str | None


@dataclass(frozen=True)
class SupersetDeploymentResult:
    deployment: Path
    profile_id: str
    artifact_sha256: str
    native_parser: str
    generic_binding: bool
    legacy_binding: bool
    files_sha256: dict[str, str]


class _NativeTiktokenTokenizer:
    """In-process native oracle; no repository Python or network is executed."""

    def __init__(self, reference, chat_template: str | None = None) -> None:
        from .tiktoken_native import native_tiktoken_encoding

        self.encoding = native_tiktoken_encoding(reference)
        spec = json.loads(reference.effective_tokenizer_json)
        self._vocab = dict(spec["special_tokens"])
        self.chat_template = chat_template

    def get_vocab(self):
        return dict(self._vocab)

    def encode(self, text, **_kwargs):
        return self.encoding.encode(text, allowed_special="all")

    def decode(self, ids, skip_special_tokens=False):
        return self.encoding.decode(list(ids))

    @property
    def all_special_tokens(self):
        return list(self._vocab)

    @property
    def all_special_ids(self):
        return list(self._vocab.values())


def native_tokenizer(reference, chat_template: str | None = None):
    """Construct the exact original tokenizer used as binding oracle."""
    if reference.native_tiktoken_model is not None:
        return _NativeTiktokenTokenizer(reference, chat_template)
    from tokenizers import Tokenizer
    from transformers import TokenizersBackend

    return TokenizersBackend(
        tokenizer_object=Tokenizer.from_str(
            reference.effective_tokenizer_json.decode("utf-8")
        ),
        chat_template=chat_template,
    )


def verified_chat_template(source_dir: Path, reference) -> str | None:
    """Read template bytes only while checking their Reference source binding."""
    source_dir = Path(source_dir)
    template_path = source_dir / "chat_template.jinja"
    if template_path.is_file():
        raw = read_bounded_bytes(template_path)
        expected = reference.source["files_sha256"].get("chat_template.jinja")
        if expected is None or hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("source checksum mismatch: chat_template.jinja")
        return raw.decode("utf-8")
    raw = read_bounded_bytes(source_dir / "tokenizer_config.json")
    expected = reference.source["files_sha256"].get("tokenizer_config.json")
    if expected is None or hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("source checksum mismatch: tokenizer_config.json")
    value = parse_json(raw).get("chat_template")
    return value if isinstance(value, str) else None


def _kimi_k3_literals() -> dict[str, str]:
    from .vllm_kimi_k3_tools import JSON_ALPHABET, XML_WHITESPACE

    o = "<|" + "open|>"
    c = "<|" + "close|>"
    s = "<|" + "sep|>"
    return {
        "think_open": o + "think" + s,
        "think_close": c + "think" + s,
        "response_open": o + "response" + s,
        "response_close": c + "response" + s,
        "message_close": c + "message" + s,
        "tools_open": o + "tools" + s,
        "tools_close": c + "tools" + s,
        "call_open": o + "call",
        "call_close": c + "call" + s,
        "argument_open": o + "argument",
        "argument_close": c + "argument" + s,
        "attribute_tool": "tool",
        "attribute_key": "key",
        "attribute_type": "type",
        "attribute_assignment": '="',
        "attribute_quote_entity": "&quot;",
        "attribute_amp_entity": "&amp;",
        "type_string": "string",
        "xml_whitespace": XML_WHITESPACE,
        "json_alphabet": JSON_ALPHABET,
    }


def build_superset_bindings(
    reference,
    runtime: MixedTokenizer,
    permutation,
    *,
    native_parser: str,
    chat_template: str | None = None,
) -> SupersetBindings:
    """Build every reasoning/tool role for one explicitly selected family."""
    if native_parser not in SUPPORTED_PARSERS:
        raise ValueError(f"unsupported native parser: {native_parser}")
    generic = None
    legacy = None
    if native_parser in GENERIC_PARSERS:
        generic = build_parser_terminal_bindings(
            reference,
            runtime,
            permutation,
            native_parser,
            chat_template=chat_template,
        )
    legacy_name = None
    if native_parser == "kimi_k3":
        legacy_name = "kimi_k3"
        literals = _kimi_k3_literals()
    elif native_parser == "minimax_m3":
        legacy_name = "minimax_m3"
        literals = {"think_start": "<mm:think>", "think_end": "</mm:think>"}
    if legacy_name is not None:
        original = native_tokenizer(reference, chat_template)
        legacy = build_legacy_parser_bindings(
            runtime,
            permutation,
            legacy_name,
            literals,
            original.encode,
            original.decode,
        )
    return SupersetBindings(
        reference=reference,
        runtime=runtime,
        permutation=permutation,
        native_parser=native_parser,
        parser_terminal_bindings=generic,
        legacy_parser_bindings=legacy,
        chat_template=chat_template,
    )


def build_superset_tokenizer_deployment(
    source_dir: Path,
    artifact: Path,
    trusted_map: Path,
    output: Path,
    *,
    native_options: NativeSourceOptions,
    native_parser: str,
) -> SupersetDeploymentResult:
    """Build one complete native deployment without changing artifact formats."""
    if not isinstance(native_options, NativeSourceOptions):
        raise TypeError("native_options must be NativeSourceOptions")
    reference = load_reference(source_dir, native_options=native_options)
    runtime = MixedTokenizer.from_file(artifact)
    permutation = load_trusted_mapping(
        trusted_map,
        profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )
    template = verified_chat_template(source_dir, reference)
    bindings = build_superset_bindings(
        reference,
        runtime,
        permutation,
        native_parser=native_parser,
        chat_template=template,
    )
    build_tokenizer_deployment(
        artifact,
        output,
        parser_terminal_bindings=bindings.parser_terminal_bindings,
        legacy_parser_bindings=bindings.legacy_parser_bindings,
    )
    manifest = verify_deployment(output)
    return SupersetDeploymentResult(
        deployment=Path(output),
        profile_id=manifest["profile_id"],
        artifact_sha256=manifest["artifact_sha256"],
        native_parser=native_parser,
        generic_binding=bindings.parser_terminal_bindings is not None,
        legacy_binding=bindings.legacy_parser_bindings is not None,
        files_sha256=dict(manifest["files_sha256"]),
    )
