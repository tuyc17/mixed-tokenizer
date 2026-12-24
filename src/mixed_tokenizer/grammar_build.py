"""Trusted scheme-3 frontend and byte-Grammar artifact builder.

Only this offline module reads the original tokenizer, schema and permutation.
The service imports grammar_runtime instead. A profile is shared by all schemas;
each schema artifact carries optimized byte IR and a native query plan, never a
reference CompiledGrammar or its token masks. The candidate builds those itself.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import tempfile
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path

from .build import load_trusted_mapping
from .codec import (
    canonical_json,
    digest_json,
    load_json,
    parse_json,
    read_bounded_bytes,
    require_keys,
)
from .grammar_ir import (
    COMPILE_OPTIONS,
    GRAMMAR_FORMAT,
    PROFILE_FORMAT,
    SERIALIZER_VERSION,
    XGRAMMAR_COMMIT,
    layout_digest,
    translate_compilation_plan,
    translate_optimized_grammar,
    translate_tokenizer_info,
)
from .grammar_raw import translate_compilation_plan_raw
from .grammar_options import (
    EXACT_GUIDANCE_SEMANTICS,
    RELAXED_GUIDANCE_SEMANTICS,
    frontend_options_from_vllm,
    normalize_frontend_options,
)
from .reference import load_reference
from .runtime import MixedTokenizer


class XGrammarCapabilityError(ValueError):
    """A reviewed XGrammar-only incompatibility eligible for trusted auto."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"XGrammar capability incompatibility: {reason}")


_NATIVE_CAPABILITY_REASONS = {
    "capture metadata is unsupported": "capture-metadata",
    "capture and temperature rules are unsupported": "capture-temperature",
}
_PREPARE_CAPABILITY_REASONS = {
    f"mixed byte plan: {message}": reason
    for message, reason in _NATIVE_CAPABILITY_REASONS.items()
}
_COMPILE_OPTIONS_DIGEST = digest_json(COMPILE_OPTIONS)
_GZIP_DIAGNOSTICS_ENV = "MIXED_GRAMMAR_GZIP_DIAGNOSTICS"


def _write_new(path: Path, value: dict, *, raw: bytes | None = None) -> None:
    """Publish a complete immutable file, and refuse an accidental replacement.

    link() is an atomic create-if-absent on the destination filesystem. A failed
    process can leave a hidden temporary file, but never a ready partial JSON.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".grammar-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(canonical_json(value) if raw is None else raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        os.unlink(temporary)


def _publish_mgram(path: Path, envelope: dict | None, *, raw: bytes | None = None) -> None:
    """Idempotently publish one immutable mgram, including concurrent losers.

    Raw transport deliberately has no Python envelope on a fresh build. If an
    immutable destination already exists, reconstruct the expected object only
    on that rare path so the historical semantic comparison remains unchanged.
    """
    if envelope is None and raw is None:
        raise ValueError("raw publication requires canonical bytes")

    def expected_envelope() -> dict:
        if envelope is not None:
            return envelope
        expected = parse_json(raw)
        if not isinstance(expected, dict):
            raise ValueError("invalid raw grammar envelope")
        return expected

    if path.exists():
        if load_json(path) != expected_envelope():
            raise ValueError("existing grammar handle has different content")
        return
    try:
        if raw is None:
            _write_new(path, envelope)
        else:
            _write_new(path, envelope, raw=raw)
    except FileExistsError as error:
        if load_json(path) != expected_envelope():
            raise ValueError("existing grammar handle has different content") from error


def reference_tokenizer_info(reference, xgr):
    """Construct XGrammar's native raw-byte view without repository Python code."""
    added = {
        entry["id"]: entry["content"].encode("utf-8")
        for entry in reference.tokenizer["added_tokens"]
    }
    encoded_vocab = [
        reference.vocab.get(token_id, added.get(token_id, b""))
        for token_id in range(reference.vocab_size)
    ]
    if reference.native_tiktoken_model is None:
        bytelevel = []

        def visit(value):
            if isinstance(value, dict):
                if value.get("type") == "ByteLevel":
                    bytelevel.append(value)
                for child in value.values():
                    visit(child)
            elif isinstance(value, list):
                for child in value:
                    visit(child)

        visit(reference.tokenizer.get("pre_tokenizer"))
        if len(bytelevel) != 1 or bytelevel[0].get("add_prefix_space") is not False:
            raise ValueError("unsupported native ByteLevel prefix-space policy")
    return xgr.TokenizerInfo(
        encoded_vocab,
        xgr.VocabType.RAW,
        vocab_size=reference.vocab_size,
        stop_token_ids=list(reference.control_ids["tokenizer_eos"]),
        add_prefix_space=False,
    )


def _trusted_context(
    source_dir: Path, artifact: Path, trusted_map: Path, model_profile=None, native_options=None,
    *, _binding=None,
):
    """Bind original assets and the private mapping to the T01 artifact."""
    import xgrammar as xgr

    if _binding is None:
        reference = load_reference(source_dir, model_profile, native_options=native_options)
        mixed = MixedTokenizer.from_file(artifact)
        if mixed.model_vocab_size != reference.vocab_size:
            raise ValueError("model vocabulary width differs from the source")
        permutation = load_trusted_mapping(
            trusted_map,
            profile_id=mixed.profile_id,
            artifact_digest=mixed.artifact_digest,
            permutation_commitment=mixed.permutation_commitment,
        )
    else:
        reference = _binding.reference
        mixed = _binding.mixed
        permutation = _binding.permutation
    if model_profile is None and native_options is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(source_dir, local_files_only=True)
        info = xgr.TokenizerInfo.from_huggingface(
            tokenizer, vocab_size=reference.vocab_size
        )
    else:
        info = reference_tokenizer_info(reference, xgr)
    original_info = json.loads(info.serialize_json())
    translated_info = translate_tokenizer_info(original_info, permutation)
    # Check every actual ID, including added/control tokens. Padding is a native
    # classification, not a text token; it stays excluded by TokenizerInfo.
    for token_id, text in enumerate(translated_info["decoded_vocab"]):
        if token_id in mixed.vocab_bytes and text.encode(
            "latin-1"
        ) != mixed.token_bytes(token_id):
            raise ValueError(f"mixed TokenizerInfo byte mismatch at ID {token_id}")
    return xgr, mixed, permutation, info, translated_info


def _model_profile_identity(model_profile):
    if model_profile is None or isinstance(model_profile, str):
        return model_profile
    if is_dataclass(model_profile) and not isinstance(model_profile, type):
        return asdict(model_profile)
    raise TypeError("model_profile must be None, a profile name, or ModelProfile")


def _validated_profile_envelope(profile: Path, mixed, mixed_info: dict) -> dict:
    envelope = require_keys(load_json(profile), {"payload", "sha256"}, "profile envelope")
    payload = envelope["payload"]
    if envelope["sha256"] != digest_json(payload):
        raise ValueError("profile checksum mismatch")
    if (
        payload["profile_id"] != mixed.profile_id
        or payload["tokenizer_artifact_sha256"] != mixed.artifact_digest
        or payload["tokenizer_info"] != mixed_info
        or payload["compile_options"] != COMPILE_OPTIONS
        or payload["backend_commit"] != XGRAMMAR_COMMIT
        or payload["serializer_version"] != SERIALIZER_VERSION
    ):
        raise ValueError("grammar build/profile binding mismatch")
    return envelope


class TrustedBuildContext:
    """Factory-local immutable model/deployment inputs for trusted cold builds.

    Direct build_grammar calls retain their reread/revalidate behavior. A caller
    sharing this context explicitly assumes the validated deployment is immutable
    for the context lifetime. Native preparation remains serialized by the factory.
    """

    def __init__(self, source_dir: Path, artifact: Path, trusted_map: Path, model_profile=None, *, native_options=None):
        self.source_dir = Path(source_dir)
        self.artifact = Path(artifact)
        self.trusted_map = Path(trusted_map)
        self.model_profile = model_profile
        self.native_options = native_options
        self.reference = load_reference(self.source_dir, model_profile, native_options=native_options)
        self.mixed = MixedTokenizer.from_file(self.artifact)
        if self.mixed.model_vocab_size != self.reference.vocab_size:
            raise ValueError("model vocabulary width differs from the source")
        self.permutation = load_trusted_mapping(
            self.trusted_map,
            profile_id=self.mixed.profile_id,
            artifact_digest=self.mixed.artifact_digest,
            permutation_commitment=self.mixed.permutation_commitment,
        )
        self.identity = {
            "source_dir": str(self.source_dir.resolve()),
            "artifact": str(self.artifact.resolve()),
            "trusted_map": str(self.trusted_map.resolve()),
            "model_profile": _model_profile_identity(model_profile),
            "native_options": _model_profile_identity(native_options),
            "reference_profile": self.reference.profile_name,
            "profile_id": self.mixed.profile_id,
            "artifact_digest": self.mixed.artifact_digest,
            "permutation_commitment": self.mixed.permutation_commitment,
        }
        self._xgrammar = None
        self._llguidance = None
        self._compiler = None
        self._profiles: dict[str, dict] = {}
        self._mixed_artifact: bytes | None = None
        self._layout_digest: str | None = None
        self._llguidance_native_metadata = None

    def xgrammar(self):
        if self._xgrammar is None:
            self._xgrammar = _trusted_context(
                self.source_dir, self.artifact, self.trusted_map, self.model_profile, self.native_options,
                _binding=self,
            )
        return self._xgrammar

    def llguidance(self):
        """Return the factory-local trusted LLGuidance model binding.

        Constraint-specific grammars, maps and result caches never enter this
        object. Direct one-shot build_grammar calls retain their legacy path.
        """
        if self._llguidance is None:
            from llguidance import LLScheme3Env

            native_tokenizer_json = self.reference.effective_tokenizer_json or read_bounded_bytes(
                self.source_dir / "tokenizer.json"
            )
            mixed_artifact = self.mixed_artifact_bytes()
            if self.reference.native_tiktoken_model is not None:
                self._llguidance = LLScheme3Env.trusted_tiktoken(
                    mixed_artifact,
                    native_tokenizer_json,
                    self.reference.native_tiktoken_model,
                    self.permutation.table,
                )
            else:
                self._llguidance = LLScheme3Env.trusted_native(
                    mixed_artifact, native_tokenizer_json, self.permutation.table
                )
        return self._llguidance

    def llguidance_native_metadata(self):
        """Immutable model-level vocabulary metadata shared by all constraints.

        Native preparation remains serialized by TrustedGrammarFactory. The
        tuple/bytes result cannot be mutated by one grammar to affect another.
        """
        if self._llguidance_native_metadata is None:
            from .llguidance_build import _llguidance_native_metadata

            self._llguidance_native_metadata = _llguidance_native_metadata(
                self.reference
            )
        return self._llguidance_native_metadata

    def compiler(self):
        if self._compiler is None:
            xgr, _, _, original_info, _ = self.xgrammar()
            self._compiler = xgr.GrammarCompiler(original_info, **COMPILE_OPTIONS)
        return self._compiler

    def profile(self, profile: Path) -> dict:
        key = str(Path(profile).resolve())
        if key not in self._profiles:
            mixed_info = self.xgrammar()[4]
            self._profiles[key] = _validated_profile_envelope(
                profile, self.mixed, mixed_info
            )
        return self._profiles[key]

    def mixed_artifact_bytes(self) -> bytes:
        if self._mixed_artifact is None:
            self._mixed_artifact = read_bounded_bytes(self.artifact)
        return self._mixed_artifact

    def tokenizer_layout_digest(self) -> str:
        if self._layout_digest is None:
            self._layout_digest = layout_digest(self.xgrammar()[4])
        return self._layout_digest


def build_profile(
    source_dir: Path,
    artifact: Path,
    trusted_map: Path,
    tokenizer_dir: Path,
    *,
    model_profile=None,
    native_options=None,
) -> dict:
    """Write the frozen vocabulary layout next to the deployed mixed tokenizer."""
    from .deployment import load_deployment

    _, mixed, _, _, info = _trusted_context(
        source_dir, artifact, trusted_map, model_profile, native_options=native_options
    )
    deployment, _ = load_deployment(tokenizer_dir)
    if deployment["artifact_sha256"] != mixed.artifact_digest:
        raise ValueError("profile target uses a different tokenizer artifact")
    payload = {
        "format": PROFILE_FORMAT,
        "backend_commit": XGRAMMAR_COMMIT,
        "serializer_version": SERIALIZER_VERSION,
        "profile_id": mixed.profile_id,
        "tokenizer_artifact_sha256": mixed.artifact_digest,
        "tokenizer_layout_digest": layout_digest(info),
        "tokenizer_info": info,
        "compile_options": dict(COMPILE_OPTIONS),
        "model_vocab_size": mixed.model_vocab_size,
    }
    envelope = {"payload": payload, "sha256": digest_json(payload)}
    path = Path(tokenizer_dir) / "grammar_profile.json"
    _write_new(path, envelope)
    return {
        "profile_path": str(path.resolve()),
        "sha256": envelope["sha256"],
        **size_record(envelope),
    }


def _lower_qwen_triggered_tags(source: dict) -> dict:
    """Lower Qwen auto tools to exact zero/one-literal-tag modern AST branches."""
    root_format = source.get("format")
    if not isinstance(root_format, dict) or root_format.get("type") != "triggered_tags":
        return source
    tags = root_format.get("tags")
    if not isinstance(tags, list) or not tags or not all(
        isinstance(tag, dict)
        and isinstance(tag.get("content"), dict)
        and tag["content"].get("style") == "qwen_xml"
        for tag in tags
    ):
        return source
    allowed = {"type", "triggers", "tags", "at_least_one", "stop_after_first", "excludes"}
    if set(root_format) - allowed:
        raise ValueError("Qwen triggered_tags contains unsupported fields")
    triggers = root_format.get("triggers")
    if triggers != ["<tool_call>\n<function="]:
        raise ValueError("Qwen triggered_tags has an unexpected tool trigger")
    excludes = root_format.get("excludes", [])
    if not isinstance(excludes, list) or any(
        not isinstance(item, str) or not item for item in excludes
    ):
        raise ValueError("Qwen triggered_tags requires literal excludes")
    at_least_one = root_format.get("at_least_one", False)
    if type(at_least_one) is not bool or root_format.get("stop_after_first") is not True:
        raise ValueError("Qwen triggered_tags lowering requires stop_after_first=true")

    def free_text():
        return {
            "type": "any_text",
            # The special <tool_call> token itself is the parser boundary. A
            # newline-bearing regex exclusion is neither needed nor portable.
            "excludes": list(dict.fromkeys(["<tool_call>", *excludes])),
        }

    choice = tags[0] if len(tags) == 1 else {"type": "or", "elements": tags}
    call = {"type": "sequence", "elements": [free_text(), choice, free_text()]}
    branches = [call] if at_least_one else [free_text(), call]
    return {
        "type": "structural_tag",
        "format": {"type": "or", "elements": branches},
    }


def _qwen_xml_whitespace(maximum: int | None) -> dict:
    characters = [
        {"type": "const_string", "value": value}
        for value in (" ", "\n", "\r", "\t")
    ]
    content = {"type": "or", "elements": characters}
    if maximum is None:
        return {"type": "star", "content": content}
    if type(maximum) is not int or maximum < 1:
        raise ValueError("Qwen XML max_whitespace_cnt must be positive")
    return {"type": "repeat", "content": content, "min": 0, "max": maximum}


def _qwen_xml_parameter(name: str, schema: dict, maximum: int | None) -> dict:
    if (
        not name
        or any(character in name for character in ("<", ">", "&", "\r", "\n"))
        or not isinstance(schema, dict)
        or set(schema) - {"type", "enum"}
        or schema.get("type") != "string"
    ):
        raise ValueError("unsupported Qwen XML string parameter schema")
    enum = schema.get("enum")
    if enum is None:
        value = {"type": "any_text", "excludes": ["</parameter>"]}
    else:
        if (
            not isinstance(enum, list)
            or not enum
            or any(not isinstance(item, str) for item in enum)
            or len(set(enum)) != len(enum)
            or any("</parameter>" in item for item in enum)
        ):
            raise ValueError("unsupported Qwen XML string enum")
        values = [{"type": "const_string", "value": item} for item in enum]
        value = values[0] if len(values) == 1 else {"type": "or", "elements": values}
    return {
        "type": "sequence",
        "elements": [
            {"type": "const_string", "value": f"<parameter={name}>"},
            _qwen_xml_whitespace(maximum),
            value,
            _qwen_xml_whitespace(maximum),
            {"type": "const_string", "value": "</parameter>"},
        ],
    }


def _lower_qwen_xml_content(content: dict) -> dict:
    schema = content.get("json_schema")
    if (
        content.get("type") != "json_schema"
        or content.get("any_order", False) is not False
        or content.get("excludes", []) != []
        or not isinstance(schema, dict)
        or set(schema) - {"type", "properties", "required", "additionalProperties"}
        or schema.get("type") != "object"
        or schema.get("additionalProperties") is not False
    ):
        raise ValueError("unsupported Qwen XML object content")
    properties = schema.get("properties")
    required = schema.get("required")
    if (
        not isinstance(properties, dict)
        or not isinstance(required, list)
        or len(required) != len(properties)
        or set(required) != set(properties)
    ):
        raise ValueError("Qwen XML lowering requires every declared parameter")
    elements = [_qwen_xml_whitespace(content.get("max_whitespace_cnt"))]
    for name, parameter in properties.items():
        elements.append(_qwen_xml_parameter(name, parameter, content.get("max_whitespace_cnt")))
        elements.append(_qwen_xml_whitespace(content.get("max_whitespace_cnt")))
    return {"type": "sequence", "elements": elements}


def _lower_qwen_xml_formats(node, token_ids: tuple[int, int] | None):
    if isinstance(node, dict):
        if (
            node.get("type") == "tag"
            and isinstance(node.get("content"), dict)
            and node["content"].get("style") == "qwen_xml"
        ):
            if (
                set(node) != {"type", "begin", "content", "end"}
                or token_ids is None
                or len(token_ids) != 2
                or any(type(token) is not int or token < 0 for token in token_ids)
                or token_ids[0] == token_ids[1]
            ):
                raise ValueError("Qwen XML requires two distinct native tool token IDs")
            begin = node["begin"]
            end = node["end"]
            if (
                not isinstance(begin, str)
                or not begin.startswith("<tool_call>")
                or not isinstance(end, str)
                or not end.endswith("</tool_call>")
            ):
                raise ValueError("Qwen XML tag has unexpected outer tool markers")
            elements = [{"type": "or", "elements": [
                {"type": "const_string", "value": "<tool_call>"},
                {"type": "token", "token": token_ids[0]},
            ]}]
            if begin[len("<tool_call>"):]:
                elements.append({
                    "type": "const_string", "value": begin[len("<tool_call>"):]
                })
            elements.append(_lower_qwen_xml_content(node["content"]))
            if end[:-len("</tool_call>")]:
                elements.append({
                    "type": "const_string", "value": end[:-len("</tool_call>")]
                })
            elements.append({"type": "or", "elements": [
                {"type": "const_string", "value": "</tool_call>"},
                {"type": "token", "token": token_ids[1]},
            ]})
            return {"type": "sequence", "elements": elements}
        if node.get("type") == "json_schema" and node.get("style") == "qwen_xml":
            raise ValueError("Qwen XML content must be enclosed by a tool tag")
        return {
            key: _lower_qwen_xml_formats(value, token_ids)
            for key, value in node.items()
        }
    if isinstance(node, list):
        return [_lower_qwen_xml_formats(value, token_ids) for value in node]
    return node


def _qwen_literal_token_paths(literal: str, native_byte_vocab: dict[int, bytes]) -> dict:
    """Expose every native tokenization when a special token shadows a literal."""
    raw = literal.encode("utf-8")
    paths = sorted(
        (token_id, prefix) for token_id, prefix in native_byte_vocab.items()
        if prefix and len(prefix) <= len(raw) and raw.startswith(prefix)
    )
    if not paths:
        raise ValueError("Qwen literal has no native token paths")
    elements = []
    for token_id, prefix in paths:
        if type(token_id) is not int or token_id < 0 or not isinstance(prefix, bytes):
            raise ValueError("invalid Qwen native prefix binding")
        if len(prefix) == len(raw):
            elements.append({"type": "token", "token": token_id})
        else:
            elements.append({"type": "sequence", "elements": [
                {"type": "token", "token": token_id},
                {"type": "const_string", "value": raw[len(prefix):].decode("utf-8")},
            ]})
    return {"type": "or", "elements": elements}


def _lower_qwen_special_prefix_paths(node, token_ids, native_byte_vocab):
    if isinstance(node, dict):
        if node.get("type") == "or" and len(node.get("elements", [])) == 2:
            options = node["elements"]
            literal = next((item.get("value") for item in options if item.get("type") == "const_string"), None)
            signed = next((item.get("token") for item in options if item.get("type") == "token"), None)
            if literal in ("<tool_call>", "</tool_call>") and signed in token_ids:
                return _qwen_literal_token_paths(literal, native_byte_vocab)
        if node.get("type") == "const_string" and isinstance(node.get("value"), str) and "</function>" in node["value"]:
            value = node["value"]
            if value.count("</function>") != 1:
                raise ValueError("ambiguous Qwen closing-function literal")
            before, after = value.split("</function>", 1)
            elements = []
            if before:
                elements.append({"type": "const_string", "value": before})
            elements.append(_qwen_literal_token_paths("</function>", native_byte_vocab))
            if after:
                elements.append({"type": "const_string", "value": after})
            return {"type": "sequence", "elements": elements}
        return {key: _lower_qwen_special_prefix_paths(value, token_ids, native_byte_vocab) for key, value in node.items()}
    if isinstance(node, list):
        return [_lower_qwen_special_prefix_paths(value, token_ids, native_byte_vocab) for value in node]
    return node


def lower_qwen_structural_tag(
    source: dict, token_ids: tuple[int, int] | None, *,
    native_byte_vocab: dict[int, bytes] | None = None,
) -> dict:
    """Use one exact disclosed effective Qwen AST for both native matchers."""
    lowered = _lower_qwen_xml_formats(_lower_qwen_triggered_tags(source), token_ids)
    if native_byte_vocab is not None:
        lowered = _lower_qwen_special_prefix_paths(lowered, token_ids, native_byte_vocab)
    return lowered



_EXTENDED_XML_STYLES = frozenset(("glm_xml", "deepseek_xml", "deepseek_v4_1_xml"))
_EXTENDED_KIMI_MARKERS = (
    "<|tool_calls_section_begin|>",
    "<|tool_call_begin|>",
    "<|open|>tools<|sep|>",
    "<|open|>call tool=",
)


def uses_extended_native_structural_tag(node) -> bool:
    """Recognize only the reviewed GLM/DeepSeek/Kimi modern AST families."""
    if isinstance(node, dict):
        if node.get("style") in _EXTENDED_XML_STYLES:
            return True
        for key, value in node.items():
            if (
                key in {"begin", "end", "value"}
                and isinstance(value, str)
                and any(marker in value for marker in _EXTENDED_KIMI_MARKERS)
            ):
                return True
            if uses_extended_native_structural_tag(value):
                return True
    elif isinstance(node, list):
        return any(uses_extended_native_structural_tag(value) for value in node)
    return False


def uses_minimax_native_structural_tag(node) -> bool:
    """Recognize the reviewed MiniMax XML family without mistaking Qwen/extended ASTs."""
    if isinstance(node, dict):
        if node.get("style") == "minimax_m3_xml":
            return True
        return any(uses_minimax_native_structural_tag(value) for value in node.values())
    if isinstance(node, list):
        return any(uses_minimax_native_structural_tag(value) for value in node)
    return False


def _extended_object_properties(content: dict, style: str):
    schema = content.get("json_schema")
    if (
        content.get("type") != "json_schema"
        or content.get("style") != style
        or content.get("any_order", False) is not False
        or content.get("excludes", []) != []
        or not isinstance(schema, dict)
        or set(schema) - {"type", "properties", "required", "additionalProperties"}
        or schema.get("type") != "object"
        or schema.get("additionalProperties") is not False
    ):
        raise ValueError(f"unsupported {style} object content")
    properties = schema.get("properties")
    required = schema.get("required")
    if (
        not isinstance(properties, dict)
        or not isinstance(required, list)
        or len(required) != len(properties)
        or set(required) != set(properties)
    ):
        raise ValueError(f"{style} lowering requires every declared parameter")
    return properties


def _extended_string_value(schema: dict, closing: str, style: str):
    if (
        not isinstance(schema, dict)
        or set(schema) - {"type", "enum"}
        or schema.get("type") != "string"
    ):
        raise ValueError(f"unsupported {style} string parameter schema")
    enum = schema.get("enum")
    if enum is None:
        return {"type": "any_text", "excludes": [closing]}
    if (
        not isinstance(enum, list)
        or not enum
        or any(not isinstance(item, str) for item in enum)
        or len(set(enum)) != len(enum)
        or any(closing in item for item in enum)
    ):
        raise ValueError(f"unsupported {style} string enum")
    values = [{"type": "const_string", "value": item} for item in enum]
    return values[0] if len(values) == 1 else {"type": "or", "elements": values}


def _extended_xml_parameter(name: str, schema: dict, style: str, maximum):
    if (
        not name
        or any(character in name for character in ("<", ">", "&", "\r", "\n", '"'))
    ):
        raise ValueError(f"invalid {style} parameter name")
    if style == "glm_xml":
        closing = "</arg_value>"
        value = _extended_string_value(schema, closing, style)
        # Native GLM puts whitespace on both sides of an enum value. The native
        # parser preserves that whitespace as data, so it can invalidate an
        # otherwise exact enum. Keep formatting outside the value, not inside.
        return [
            {"type": "const_string", "value": f"<arg_key>{name}</arg_key>"},
            _qwen_xml_whitespace(maximum),
            {"type": "const_string", "value": "<arg_value>"},
            value,
            {"type": "const_string", "value": closing},
        ]
    spaced = style == "deepseek_v4_1_xml"
    word = " parameter" if spaced else "parameter"
    opening = f'<｜DSML｜{word} name="{name}" string="true">'
    closing = f"</｜DSML｜{word}>"
    return [
        {"type": "const_string", "value": opening},
        _extended_string_value(schema, closing, style),
        {"type": "const_string", "value": closing},
    ]


def _lower_extended_xml_content(content: dict) -> dict:
    style = content.get("style")
    properties = _extended_object_properties(content, style)
    maximum = content.get("max_whitespace_cnt")
    elements = [_qwen_xml_whitespace(maximum)]
    for name, schema in properties.items():
        elements.extend(_extended_xml_parameter(name, schema, style, maximum))
        elements.append(_qwen_xml_whitespace(maximum))
    return {"type": "sequence", "elements": elements}


def _lower_extended_triggered_tags(node: dict, guidance_auto: bool) -> dict:
    allowed = {"type", "triggers", "tags", "at_least_one", "stop_after_first", "excludes"}
    triggers = node.get("triggers")
    tags = node.get("tags")
    excludes = node.get("excludes", [])
    at_least_one = node.get("at_least_one", False)
    if (
        set(node) - allowed
        or not isinstance(triggers, list)
        or not triggers
        or any(not isinstance(item, str) or not item for item in triggers)
        or not isinstance(tags, list)
        or not tags
        or not isinstance(excludes, list)
        or any(not isinstance(item, str) or not item for item in excludes)
        or type(at_least_one) is not bool
        or node.get("stop_after_first") is not True
    ):
        raise ValueError("extended triggered_tags has unsupported fields or semantics")

    allowed_excludes = {
        "<think>", "</think>", "</tool_call>", "<arg_key>", "</arg_key>",
        "<arg_value>", "</arg_value>", "<|tool_call_begin|>",
    }
    if set(excludes) - allowed_excludes:
        raise ValueError("extended triggered_tags has an unreviewed exclusion")
    # XGrammar retains the outer trigger. Guidance's Kimi26 native path needs
    # the exact inner special call token to avoid its outer-section lexer defect.
    reasoning = [item for item in excludes if item in {"<think>", "</think>"}]
    call_excludes = triggers
    if guidance_auto and triggers == ["<|tool_calls_section_begin|>"]:
        call_excludes = []
        for outer in tags:
            content = outer.get("content", {}) if isinstance(outer, dict) else {}
            nested = content.get("tags") if content.get("type") == "tags_with_separator" else None
            if not isinstance(nested, list) or not nested:
                raise ValueError("Kimi26 Guidance auto has no inner call boundary")
            for inner in nested:
                begin = inner.get("begin") if isinstance(inner, dict) else None
                if not isinstance(begin, str) or not begin.startswith("<|tool_call_begin|>"):
                    raise ValueError("Kimi26 Guidance auto inner boundary is invalid")
                call_excludes.append("<|tool_call_begin|>")

    def free_text():
        return {"type": "any_text", "excludes": list(dict.fromkeys([*call_excludes, *reasoning]))}

    lowered = [_lower_extended_formats(tag, guidance_auto) for tag in tags]
    choice = lowered[0] if len(lowered) == 1 else {"type": "or", "elements": lowered}
    call = {"type": "sequence", "elements": [free_text(), choice, free_text()]}
    branches = [call] if at_least_one else [free_text(), call]
    return {"type": "or", "elements": branches}


def _lower_extended_formats(node, guidance_auto: bool = False):
    if isinstance(node, dict):
        if node.get("type") == "json_schema" and node.get("style") in _EXTENDED_XML_STYLES:
            return _lower_extended_xml_content(node)
        if node.get("type") == "regex":
            if node.get("pattern") not in (r"\d+", r"[0-9]+") or set(node) != {"type", "pattern"}:
                raise ValueError("extended lowering supports only nonempty ASCII digit regex")
            digits = {"type": "or", "elements": [
                {"type": "const_string", "value": str(value)} for value in range(10)
            ]}
            return {"type": "plus", "content": digits}
        if node.get("type") == "triggered_tags":
            return _lower_extended_triggered_tags(node, guidance_auto)
        if node.get("type") == "tags_with_separator":
            tags = node.get("tags")
            if (
                set(node) - {"type", "tags", "separator", "at_least_one", "stop_after_first"}
                or node.get("separator") != ""
                or node.get("at_least_one") is not True
                or node.get("stop_after_first") is not True
                or not isinstance(tags, list)
                or not tags
            ):
                raise ValueError("extended tags_with_separator requires nonempty single-call semantics")
            lowered = [_lower_extended_formats(tag, guidance_auto) for tag in tags]
            return lowered[0] if len(lowered) == 1 else {"type": "or", "elements": lowered}
        return {key: _lower_extended_formats(value, guidance_auto) for key, value in node.items()}
    if isinstance(node, list):
        return [_lower_extended_formats(value, guidance_auto) for value in node]
    return node


def _native_marker_table(decoded_vocab):
    if decoded_vocab is None:
        raise ValueError("extended native AST lowering requires decoded vocabulary bytes")
    table = {}
    items = decoded_vocab.items() if isinstance(decoded_vocab, dict) else enumerate(decoded_vocab)
    for token_id, raw in items:
        if not isinstance(raw, bytes):
            continue
        try:
            value = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if len(value) < 3:
            continue
        marker = (
            (value.startswith("<|") and value.endswith("|>"))
            or (value.startswith("<") and value.endswith(">"))
            or value.startswith("<｜DSML｜")
        )
        if marker:
            table.setdefault(value, []).append(token_id)
    return [(value, ids) for value, ids in sorted(table.items(), key=lambda item: -len(item[0]))]


def _expand_native_literal(value: str, markers):
    if not isinstance(value, str):
        raise ValueError("extended native literal must be a string")
    elements = []
    cursor = 0
    while cursor < len(value):
        found = None
        for marker, ids in markers:
            index = value.find(marker, cursor)
            if index >= 0 and (found is None or index < found[0]):
                found = (index, marker, ids)
        if found is None:
            if cursor < len(value):
                elements.append({"type": "const_string", "value": value[cursor:]})
            break
        index, marker, ids = found
        if len(ids) != 1:
            raise ValueError("extended native marker token binding is ambiguous")
        if index > cursor:
            elements.append({"type": "const_string", "value": value[cursor:index]})
        # Preserve the native literal-tokenization alternative and add the
        # uniquely bound special-token path.  Replacing the literal with only
        # the special token would shrink the native language (e.g. ordinary
        # "<" remains a legal prefix of a structural marker).
        elements.append({
            "type": "or",
            "elements": [
                {"type": "const_string", "value": marker},
                {"type": "token", "token": ids[0]},
            ],
        })
        cursor = index + len(marker)
    return elements


def _is_lowered_native_literal_union(node: dict) -> bool:
    if node.get("type") != "or" or set(node) != {"type", "elements"}:
        return False
    elements = node.get("elements")
    if not isinstance(elements, list) or len(elements) != 2:
        return False
    literal, token = elements
    return (
        isinstance(literal, dict) and literal.get("type") == "const_string"
        and set(literal) == {"type", "value"} and isinstance(literal.get("value"), str)
        and isinstance(token, dict) and token.get("type") == "token"
        and set(token) == {"type", "token"} and type(token.get("token")) is int
    )


def _lower_extended_native_tokens(node, markers):
    if isinstance(node, dict):
        # A second factory pass must preserve the exact literal-or-native-token
        # alternative emitted by the first pass; nesting it changes the AST.
        if _is_lowered_native_literal_union(node):
            return node
        if node.get("type") == "const_string" and set(node) == {"type", "value"}:
            elements = _expand_native_literal(node["value"], markers)
            if not elements:
                return {"type": "const_string", "value": ""}
            return elements[0] if len(elements) == 1 else {"type": "sequence", "elements": elements}
        if node.get("type") == "tag":
            if (
                set(node) != {"type", "begin", "content", "end"}
                or not isinstance(node.get("begin"), str)
                or not isinstance(node.get("end"), str)
            ):
                raise ValueError("extended native tag has unsupported fields")
            elements = _expand_native_literal(node["begin"], markers)
            elements.append(_lower_extended_native_tokens(node["content"], markers))
            elements.extend(_expand_native_literal(node["end"], markers))
            return {"type": "sequence", "elements": elements}
        return {key: _lower_extended_native_tokens(value, markers) for key, value in node.items()}
    if isinstance(node, list):
        return [_lower_extended_native_tokens(value, markers) for value in node]
    return node


def lower_extended_structural_tag(
    source: dict, decoded_vocab, *, guidance_auto: bool = False
) -> dict:
    """Lower reviewed non-Qwen native tool ASTs without changing JSON semantics."""
    if not uses_extended_native_structural_tag(source):
        return source
    return _lower_extended_native_tokens(
        _lower_extended_formats(source, guidance_auto), _native_marker_table(decoded_vocab)
    )

def _uses_qwen_xml(node) -> bool:
    if isinstance(node, dict):
        return node.get("style") == "qwen_xml" or any(
            _uses_qwen_xml(value) for value in node.values()
        )
    if isinstance(node, list):
        return any(_uses_qwen_xml(value) for value in node)
    return False


def _qwen_tool_token_ids(tokenizer_info) -> tuple[int, int]:
    if tokenizer_info is None:
        raise ValueError("Qwen XML lowering requires native tokenizer metadata")
    decoded = list(tokenizer_info.decoded_vocab)
    resolved = []
    for marker in (b"<tool_call>", b"</tool_call>"):
        matches = [index for index, value in enumerate(decoded) if value == marker]
        if len(matches) != 1:
            raise ValueError("Qwen native tool marker token binding is ambiguous")
        resolved.append(matches[0])
    return resolved[0], resolved[1]


def source_grammar(kind: str, source, *, frontend_options=None, tokenizer_info=None):
    """Use the fixed native semantic frontend; never permute schema syntax."""
    import xgrammar as xgr

    options = normalize_frontend_options(kind, frontend_options)

    if kind == "regex":
        from vllm.v1.structured_output.utils import compile_regex_with_timeout

        if "\x00" in source:
            raise ValueError("regex contains an explicit NUL character")
        return compile_regex_with_timeout(
            lambda pattern: xgr.Grammar.from_regex(pattern, print_converted_ebnf=False),
            source,
        )
    if kind == "ebnf":
        return xgr.Grammar.from_ebnf(source)
    if kind == "lark":
        return xgr.Grammar.from_lark(source, tokenizer_info=tokenizer_info)
    if kind == "choice":
        from vllm.v1.structured_output.utils import choice_as_grammar

        return xgr.Grammar.from_ebnf(choice_as_grammar(source))
    if kind == "structural_tag":
        document = json.loads(source) if isinstance(source, str) else source
        if (
            "structures" not in document and _uses_qwen_xml(document)
            and document.get("format", {}).get("type") != "triggered_tags"
        ):
            document = _lower_qwen_xml_formats(
                document, _qwen_tool_token_ids(tokenizer_info)
            )
        if uses_extended_native_structural_tag(document):
            if not options.get("native_raw_auto", False):
                document = lower_extended_structural_tag(
                    document,
                    None if tokenizer_info is None else tokenizer_info.decoded_vocab,
                )
        if "structures" in document:
            return xgr.Grammar.from_structural_tag(
                [
                    xgr.StructuralTagItem(
                        begin=item["begin"],
                        schema=json.dumps(item["schema"]),
                        end=item["end"],
                    )
                    for item in document["structures"]
                ],
                document["triggers"],
            )
        return xgr.Grammar.from_structural_tag(document)
    if kind == "json_object":
        source = {"type": "object"}
    elif kind != "json_schema":
        raise ValueError("unsupported schema kind")
    if options["separators"] is not None:
        options["separators"] = tuple(options["separators"])
    return xgr.Grammar.from_json_schema(
        json.dumps(source, ensure_ascii=False) if isinstance(source, dict) else source,
        print_converted_ebnf=False,
        **options,
    )


def validate_source_schema(kind: str, source: str | dict) -> None:
    """Reject a known frontend loss before it disappears from optimized IR.

    XGrammar 0.2.8 ignores minLength/maxLength when pattern is present (F15).
    Byte relabeling cannot reconstruct an omitted semantic constraint. Walk
    actual schema positions only: an enum value or property *name* containing
    these strings is data, not a schema keyword combination.
    """
    if kind == "structural_tag":
        from vllm.sampling_params import check_json_nesting

        check_json_nesting(source, structural_tag=True)
        return
    if kind != "json_schema":
        return
    from vllm.sampling_params import check_json_nesting
    from vllm.v1.structured_output.backend_xgrammar import (
        has_xgrammar_unsupported_json_features,
    )

    # The new offline route bypasses the HTTP validator. Retain its native
    # admission predicate, rather than admitting silently ignored uniqueItems,
    # multipleOf, multi-branch allOf or unsupported property-name combinations.
    check_json_nesting(source)
    document = json.loads(source) if isinstance(source, str) else source
    if has_xgrammar_unsupported_json_features(document):
        raise XGrammarCapabilityError("native-json-schema-feature")
    stack = [document]
    single = {
        "items",
        "additionalProperties",
        "contains",
        "not",
        "if",
        "then",
        "else",
        "propertyNames",
        "unevaluatedProperties",
        "unevaluatedItems",
    }
    arrays = {"allOf", "anyOf", "oneOf", "prefixItems"}
    maps = {
        "properties",
        "patternProperties",
        "$defs",
        "definitions",
        "dependentSchemas",
    }
    while stack:
        node = stack.pop()
        if isinstance(node, bool):
            continue
        if not isinstance(node, dict):
            raise TypeError("invalid JSON Schema node")
        # Also reject the lossy pattern/format combination when the schema
        # omits an explicit type; native's predicate is type-conditional.
        if ({"pattern", "format"} & node.keys()) and (
            {"minLength", "maxLength"} & node.keys()
        ):
            raise XGrammarCapabilityError("pattern-with-length-f15")
        stack.extend(node[key] for key in single & node.keys())
        for key in arrays & node.keys():
            if not isinstance(node[key], list):
                raise TypeError("invalid JSON Schema keyword array")
            stack.extend(node[key])
        for key in maps & node.keys():
            if not isinstance(node[key], dict):
                raise TypeError("invalid JSON Schema keyword map")
            stack.extend(node[key].values())


def _gzip_diagnostics_enabled() -> bool:
    raw = os.environ.get(_GZIP_DIAGNOSTICS_ENV, "0")
    if raw not in {"0", "1"}:
        raise ValueError(f"{_GZIP_DIAGNOSTICS_ENV} must be 0 or 1")
    return raw == "1"


def _canonical_envelope_bytes(payload_raw: bytes, digest: str) -> bytes:
    # canonical_json sorts payload before sha256; a validated digest is plain hex.
    return b'{"payload":' + payload_raw + b',"sha256":"' + digest.encode("ascii") + b'"}'


def _canonical_object_with_raw_fields(value: dict, raw_fields: dict[str, bytes]) -> bytes:
    """Canonicalize an object while reusing already canonical nested values."""
    if not value.keys() >= raw_fields.keys():
        raise ValueError("raw JSON field is absent from the payload")
    members = []
    for key in sorted(value):
        raw = raw_fields[key] if key in raw_fields else canonical_json(value[key])
        members.append(canonical_json(key) + b":" + raw)
    return b"{" + b",".join(members) + b"}"


def size_record(
    value: object, *, raw: bytes | None = None, gzip_diagnostic: bool = True
) -> dict:
    if raw is None:
        raw = canonical_json(value)
    return {
        "raw_bytes": len(raw),
        "gzip9_bytes": len(gzip.compress(raw, compresslevel=9, mtime=0))
        if gzip_diagnostic
        else None,
    }


_RAW_TRANSPORT_MIN_GRAMMAR_BYTES = 8192


def _build_xgrammar_grammar(
    source_dir: Path,
    artifact: Path,
    trusted_map: Path,
    profile: Path,
    kind: str,
    source: str | dict,
    output_dir: Path,
    *,
    dumps_dir: Path | None = None,
    diagnostic_only: bool = False,
    frontend_options: dict | None = None,
    experimental_unproven: bool = False,
    auto_select: bool = False,
    model_profile=None,
    native_options=None,
    _context: TrustedBuildContext | None = None,
) -> dict:
    """Produce the unchanged XGrammar mgram payload in trusted memory."""
    from .grammar_gate import semantic_gate, semantic_risks

    start = time.perf_counter()
    if type(experimental_unproven) is not bool:
        raise TypeError("experimental_unproven must be a bool")
    if diagnostic_only and experimental_unproven:
        raise ValueError("diagnostic_only is not the experimental compilation mode")
    options = normalize_frontend_options(kind, frontend_options)
    if "trigger_mode" in options:
        # Never let the XGrammar frontend silently discard a Guidance-only
        # semantic option. Trusted auto uses its normal capability fallback.
        if auto_select:
            raise XGrammarCapabilityError("guidance-only-trigger-mode")
        raise ValueError("structural tag trigger_mode is Guidance-only")
    if not diagnostic_only:
        validate_source_schema(kind, source)
    if _context is None:
        xgr, mixed, permutation, original_info, mixed_info = _trusted_context(
            source_dir, artifact, trusted_map, model_profile, native_options=native_options
        )
        envelope = _validated_profile_envelope(profile, mixed, mixed_info)
        compiler = xgr.GrammarCompiler(original_info, **COMPILE_OPTIONS)
    else:
        xgr, mixed, permutation, original_info, mixed_info = _context.xgrammar()
        envelope = _context.profile(profile)
        compiler = _context.compiler()
    grammar_source = source_grammar(
        kind, source, frontend_options=options, tokenizer_info=original_info
    )
    prepare_kwargs = {"experimental_unproven": True} if experimental_unproven else {}
    raw_plan_transport = False
    if dumps_dir is None:
        # Small graphs are cheaper through the historical structured API. Raw
        # transport pays off only once the graph is large enough to amortize its
        # native serialization/scanning cost. This is a semantic-neutral size
        # choice, never a schema, case-name, or cache-identity switch.
        serialized_source = grammar_source.serialize_json()
        raw_plan_transport = (
            len(serialized_source.encode("utf-8"))
            >= _RAW_TRANSPORT_MIN_GRAMMAR_BYTES
        )
    original_plan_raw: str | None = None
    try:
        if raw_plan_transport:
            # The native outer object contains two canonical JSON strings. Keep
            # the large plan as text instead of recreating its Python object graph.
            prepared_raw = compiler.prepare_byte_grammar(grammar_source, **prepare_kwargs)
            prepared = require_keys(
                parse_json(prepared_raw.encode("utf-8")),
                {"grammar_json", "plan_json"},
                "native raw preparation",
            )
            if type(prepared["grammar_json"]) is not str or type(prepared["plan_json"]) is not str:
                raise ValueError("native raw preparation must contain JSON strings")
            original_grammar = parse_json(prepared["grammar_json"].encode("utf-8"))
            original_plan = None
            original_plan_raw = prepared["plan_json"]
        else:
            # Diagnostic dumps retain the historical independent Python objects.
            prepared = compiler.prepare_byte_grammar_value(grammar_source, **prepare_kwargs)
            original_grammar = prepared["grammar"]
            original_plan = prepared["plan"]
    except RuntimeError as error:
        reason = _PREPARE_CAPABILITY_REASONS.get(str(error)) if auto_select else None
        if reason is None:
            raise
        raise XGrammarCapabilityError(reason) from error
    risks = semantic_risks(original_grammar) if experimental_unproven else []
    if not diagnostic_only and not experimental_unproven:
        try:
            semantic_gate(original_grammar)
        except ValueError as error:
            if auto_select and str(error).startswith(
                ("semantic gate F13:", "semantic gate F14:")
            ):
                raise XGrammarCapabilityError("reviewed-semantic-gate") from error
            raise
    if auto_select and not diagnostic_only and not experimental_unproven:
        # The cloud byte-plan compiler has a smaller strict capability set than
        # native XGrammar. Validate that exact set before choosing or publishing.
        # Only these explicit adapter errors are eligible for fallback; source,
        # binding, resource and arbitrary native failures remain fatal.
        capability_reasons = _NATIVE_CAPABILITY_REASONS
        try:
            compiler.compile_optimized_byte_grammar(
                xgr.Grammar.deserialize_json(canonical_json(original_grammar).decode("utf-8")),
                original_plan_raw
                if raw_plan_transport
                else canonical_json(original_plan).decode("utf-8"),
            )
        except RuntimeError as error:
            reason = capability_reasons.get(str(error))
            if reason is None:
                raise
            raise XGrammarCapabilityError(reason) from error
    # Raw transport owns the ephemeral grammar and never materializes a plan
    # object. The legacy no-dumps path retains its observer-specific consuming
    # rule; diagnostic dumps always retain both originals.
    consume_prepared = raw_plan_transport or (
        not raw_plan_transport and not original_plan.get("observers", [])
    )
    grammar = translate_optimized_grammar(
        original_grammar,
        permutation,
        experimental_unproven=experimental_unproven,
        _consume=consume_prepared,
    )
    if raw_plan_transport:
        plan = None
        plan_raw = translate_compilation_plan_raw(
            original_plan_raw, permutation
        ).encode("ascii")
    else:
        plan = translate_compilation_plan(
            original_plan, permutation, _consume=consume_prepared
        )
        plan_raw = canonical_json(plan)
    grammar_raw = canonical_json(grammar)
    grammar_payload = {
        "format": GRAMMAR_FORMAT,
        "backend_commit": XGRAMMAR_COMMIT,
        "serializer_version": SERIALIZER_VERSION,
        "profile_id": mixed.profile_id,
        "profile_sha256": envelope["sha256"],
        "tokenizer_layout_digest": layout_digest(mixed_info)
        if _context is None
        else _context.tokenizer_layout_digest(),
        "compile_options_digest": _COMPILE_OPTIONS_DIGEST,
        "grammar_json": grammar,
        "plan_json": plan,
        "capability_manifest": {
            "mode": "experimental-unproven-v1"
            if experimental_unproven
            else "fsm-r3-strict-v1",
            "semantic_gate": "risk-recorded"
            if experimental_unproven
            else ("diagnostic-only" if diagnostic_only else "passed"),
            "max_threads": 1,
            "cache_enabled": False,
        },
    }
    # Add semantic parameters to the content-addressed artifact. Old artifacts
    # remain readable; a True/False whitespace switch can never reuse a handle.
    grammar_payload["frontend_options"] = {"source_kind": kind, "options": options}
    if experimental_unproven:
        grammar_payload["experimental_unproven"] = True
        grammar_payload["semantic_risks"] = risks
    payload_raw = _canonical_object_with_raw_fields(
        grammar_payload, {"grammar_json": grammar_raw, "plan_json": plan_raw}
    )
    digest = hashlib.sha256(payload_raw).hexdigest()
    artifact_envelope = (
        None if raw_plan_transport else {"payload": grammar_payload, "sha256": digest}
    )
    envelope_raw = _canonical_envelope_bytes(payload_raw, digest)
    handle = "mgram_" + digest
    artifact_path = Path(output_dir) / (handle + ".json")
    # Idempotent regeneration may encounter the same immutable content. Verify
    # the entire object; never overwrite an artifact already used by a request.
    _publish_mgram(artifact_path, artifact_envelope, raw=envelope_raw)
    gzip_diagnostic = _gzip_diagnostics_enabled()
    result = {
        "backend": "xgrammar",
        "selection": "auto" if auto_select else "explicit",
        "handle": handle,
        "path": str(artifact_path.resolve()),
        "diagnostic_only": diagnostic_only,
        "experimental_unproven": experimental_unproven,
        "effective_frontend_options": options,
        "semantic_risks": risks,
        "grammar": size_record(
            grammar, raw=grammar_raw, gzip_diagnostic=gzip_diagnostic
        ),
        "plan": size_record(
            plan, raw=plan_raw, gzip_diagnostic=gzip_diagnostic
        ),
        "envelope": size_record(
            artifact_envelope, raw=envelope_raw, gzip_diagnostic=gzip_diagnostic
        ),
        "prepare_and_export_seconds": time.perf_counter() - start,
    }
    if dumps_dir is not None:
        _write_new(
            Path(dumps_dir) / "effective_frontend_options.json",
            {"source_kind": kind, "options": options},
        )
        # Trusted report evidence is intentionally outside the online directory.
        _write_new(
            Path(dumps_dir) / "original_optimized_grammar.json", original_grammar
        )
        _write_new(Path(dumps_dir) / "mixed_optimized_grammar.json", grammar)
        _write_new(Path(dumps_dir) / "original_compilation_plan.json", original_plan)
        _write_new(Path(dumps_dir) / "mixed_compilation_plan.json", plan)
        _write_new(Path(dumps_dir) / "measurements.json", result)
    return result


def build_grammar(
    source_dir: Path,
    artifact: Path,
    trusted_map: Path,
    profile: Path,
    kind: str,
    source: str | dict,
    output_dir: Path,
    *,
    dumps_dir: Path | None = None,
    diagnostic_only: bool = False,
    frontend_options: dict | None = None,
    experimental_unproven: bool = False,
    backend: str = "xgrammar",
    guidance_semantics: str = EXACT_GUIDANCE_SEMANTICS,
    auto_select: bool = False,
    model_profile=None,
    native_options=None,
    _context: TrustedBuildContext | None = None,
) -> dict:
    """Select and publish exactly one trusted Scheme-3 backend artifact.

    The default remains the historical XGrammar-only API. Trusted auto tries
    XGrammar first and falls back only for XGrammarCapabilityError. It never
    catches generic source, profile, permutation, resource, or internal errors.
    """
    if backend not in {"xgrammar", "guidance", "auto"}:
        raise ValueError("backend must be xgrammar, guidance, or auto")
    if backend != "xgrammar" and (diagnostic_only or experimental_unproven):
        raise ValueError("diagnostic and experimental modes are XGrammar-only")
    if backend in {"guidance", "auto"} and guidance_semantics not in {
        EXACT_GUIDANCE_SEMANTICS,
        RELAXED_GUIDANCE_SEMANTICS,
    }:
        raise ValueError("unknown Guidance grammar semantics")
    if backend == "guidance":
        from .llguidance_build import (
            build_llguidance_grammar,
            build_relaxed_llguidance_grammar,
        )

        builder = (
            build_relaxed_llguidance_grammar
            if guidance_semantics == RELAXED_GUIDANCE_SEMANTICS
            else build_llguidance_grammar
        )
        return builder(
            source_dir,
            artifact,
            trusted_map,
            kind,
            source,
            output_dir,
            frontend_options=frontend_options,
            model_profile=model_profile,
            native_options=native_options,
            _context=_context,
        )
    if backend == "auto":
        try:
            return _build_xgrammar_grammar(
                source_dir,
                artifact,
                trusted_map,
                profile,
                kind,
                source,
                output_dir,
                dumps_dir=dumps_dir,
                frontend_options=frontend_options,
                auto_select=True,
                model_profile=model_profile,
                native_options=native_options,
                _context=_context,
            )
        except XGrammarCapabilityError as error:
            from .llguidance_build import (
                build_llguidance_grammar,
                build_relaxed_llguidance_grammar,
            )

            builder = (
                build_relaxed_llguidance_grammar
                if guidance_semantics == RELAXED_GUIDANCE_SEMANTICS
                else build_llguidance_grammar
            )
            return builder(
                source_dir,
                artifact,
                trusted_map,
                kind,
                source,
                output_dir,
                frontend_options=frontend_options,
                selection="auto_fallback",
                fallback_reason=error.reason,
                model_profile=model_profile,
                native_options=native_options,
                _context=_context,
            )
    return _build_xgrammar_grammar(
        source_dir,
        artifact,
        trusted_map,
        profile,
        kind,
        source,
        output_dir,
        dumps_dir=dumps_dir,
        diagnostic_only=diagnostic_only,
        frontend_options=frontend_options,
        auto_select=auto_select,
        experimental_unproven=experimental_unproven,
        model_profile=model_profile,
        native_options=native_options,
        _context=_context,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("profile", "grammar"):
        from .cli import _add_native_options

        sub = commands.add_parser(name)
        _add_native_options(sub, required=False)
        sub.add_argument("--source-dir", type=Path, required=True)
        sub.add_argument("--artifact", type=Path, required=True)
        sub.add_argument("--trusted-map", type=Path, required=True)
        if name == "profile":
            sub.add_argument("--tokenizer-dir", type=Path, required=True)
        else:
            sub.add_argument("--profile", type=Path, required=True)
            sub.add_argument(
                "--backend",
                choices=("auto", "xgrammar", "guidance"),
                default="xgrammar",
            )
            sub.add_argument(
                "--kind",
                choices=(
                    "regex",
                    "ebnf",
                    "json_schema",
                    "json_object",
                    "lark",
                    "choice",
                    "structural_tag",
                ),
                required=True,
            )
            sub.add_argument("--source-file", type=Path, required=True)
            sub.add_argument("--output-dir", type=Path, required=True)
            sub.add_argument("--dumps-dir", type=Path)
            sub.add_argument("--diagnostic-only", action="store_true")
            sub.add_argument("--experimental-unproven", action="store_true")
            sub.add_argument("--frontend-options", type=Path)
            sub.add_argument(
                "--disable-any-whitespace",
                action="store_true",
                help="Use native vLLM compact JSON mode (default: allow whitespace)",
            )
    args = parser.parse_args()
    from .cli import _native_options

    native_options = _native_options(args)
    common = (args.source_dir, args.artifact, args.trusted_map)
    if args.command == "profile":
        result = build_profile(
            *common, args.tokenizer_dir, native_options=native_options
        )
    else:
        if args.frontend_options and args.disable_any_whitespace:
            parser.error("use --frontend-options or --disable-any-whitespace, not both")
        source = args.source_file.read_text(encoding="utf-8")
        if args.kind in {"json_schema", "json_object", "choice", "structural_tag"}:
            source = json.loads(source)
        result = build_grammar(
            *common,
            args.profile,
            args.kind,
            source,
            args.output_dir,
            dumps_dir=args.dumps_dir,
            diagnostic_only=args.diagnostic_only,
            experimental_unproven=args.experimental_unproven,
            native_options=native_options,
            backend=args.backend,
            frontend_options=(
                load_json(args.frontend_options)
                if args.frontend_options
                else frontend_options_from_vllm(args.disable_any_whitespace)
                if args.kind in {"json_schema", "json_object"}
                else None
            ),
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
