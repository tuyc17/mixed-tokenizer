"""Build immutable, bound P5 native/mixed service inputs without overwriting."""

from __future__ import annotations

import json
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path

from .build import load_trusted_mapping
from .codec import canonical_json, load_json
from .legacy_bindings import build_legacy_parser_bindings
from .parser_bindings import build_parser_terminal_bindings, native_parser_engine_config
from .p5_text import P5InputError, P5TextProfile, sha256_file
from .reference import load_reference
from .runtime import MixedTokenizer
from .service import build_service_bundle, service_command

P5_INPUT_FORMAT = "scheme3-p5-text-inputs-v1"


def _chat_template(profile: P5TextProfile) -> str | None:
    template_file = profile.source_dir / "chat_template.jinja"
    if template_file.is_file():
        return template_file.read_text(encoding="utf-8")
    value = load_json(profile.source_dir / "tokenizer_config.json").get("chat_template")
    return value if isinstance(value, str) else None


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

    def encode(self, text, **kwargs):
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
    """Construct the exact original tokenizer used by P2 binding tests."""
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


@dataclass(frozen=True)
class ProfileParserBindings:
    reference: object
    runtime: MixedTokenizer
    permutation: object
    parser_terminal_bindings: dict | None
    legacy_parser_bindings: dict | None
    chat_template: str | None


def build_profile_parser_bindings(profile: P5TextProfile) -> ProfileParserBindings:
    """Build bindings from the exact pinned source, artifact and private map."""
    reference = load_reference(profile.source_dir, profile.model_profile)
    runtime = MixedTokenizer.from_file(profile.runtime_artifact)
    permutation = load_trusted_mapping(
        profile.trusted_map,
        profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )
    template = _chat_template(profile)
    generic = None
    legacy = None
    if profile.is_generic_parser:
        generic = build_parser_terminal_bindings(
            reference,
            runtime,
            permutation,
            profile.native_parser,
            chat_template=template,
        )
        actual_always_thinks = generic["configs"][profile.native_parser]["always_thinks"]
        if actual_always_thinks != profile.always_thinks:
            raise P5InputError(
                f"{profile.alias}: manifest always_thinks differs from native binding"
            )
    legacy_name = profile.parser.get("legacy_parser")
    if legacy_name is not None:
        if legacy_name == "kimi_k3":
            from .vllm_kimi_k3_tools import JSON_ALPHABET, XML_WHITESPACE

            o, c, s = "<|open|>", "<|close|>", "<|sep|>"
            literals = {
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
        elif legacy_name == "minimax_m3":
            literals = {"think_start": "<mm:think>", "think_end": "</mm:think>"}
        else:
            raise P5InputError(f"{profile.alias}: unsupported legacy parser {legacy_name}")
        original = native_tokenizer(reference, template)
        legacy = build_legacy_parser_bindings(
            runtime,
            permutation,
            legacy_name,
            literals,
            original.encode,
            original.decode,
        )
    return ProfileParserBindings(
        reference=reference,
        runtime=runtime,
        permutation=permutation,
        parser_terminal_bindings=generic,
        legacy_parser_bindings=legacy,
        chat_template=template,
    )


def thinking_contract(profile: P5TextProfile, bindings: ProfileParserBindings) -> dict:
    """Return native prompt literals plus the exact mixed reasoning-end IDs."""
    legacy_name = profile.parser.get("legacy_parser")
    if legacy_name == "kimi_k3":
        config = bindings.legacy_parser_bindings["configs"]["kimi_k3"]
        return {
            "think_start": _KIMI_K3_LITERALS["think_open"],
            "think_end": _KIMI_K3_LITERALS["think_close"],
            "think_end_ids": tuple(config["roles"]["think_close"]),
            "response_open": _KIMI_K3_LITERALS["response_open"],
            "response_open_ids": tuple(config["roles"].get("response_open", ())),
            "response_close": _KIMI_K3_LITERALS["response_close"],
            "response_close_ids": tuple(config["roles"].get("response_close", ())),
        }
    if legacy_name == "minimax_m3":
        config = bindings.legacy_parser_bindings["configs"]["minimax_m3"]
        return {
            "think_start": "<mm:think>",
            "think_end": "</mm:think>",
            "think_end_ids": tuple(config["roles"]["think_end"]),
            "response_open": "",
            "response_open_ids": (),
            "response_close": "",
            "response_close_ids": (),
        }
    if bindings.parser_terminal_bindings is None:
        raise P5InputError(f"{profile.alias}: missing generic parser bindings")
    config = native_parser_engine_config(profile.native_parser)
    start = config.terminals.get("THINK_START")
    end = config.terminals.get("THINK_END")
    if not isinstance(start, str) or not isinstance(end, str):
        raise P5InputError(f"{profile.alias}: parser lacks atomic thinking literals")
    bound = bindings.parser_terminal_bindings["configs"][profile.native_parser]
    sequences = bound["token_id_terminal_sequences"].get("THINK_END")
    if not sequences or len(sequences) != 1:
        raise P5InputError(f"{profile.alias}: ambiguous reasoning-end ID sequence")
    return {
        "think_start": start,
        "think_end": end,
        "think_end_ids": tuple(sequences[0]),
        "response_open": "",
        "response_open_ids": (),
        "response_close": "",
        "response_close_ids": (),
    }


def _tree_hashes(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): sha256_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "preparation.json"
    }


def _publish_json(path: Path, value: dict) -> None:
    path.write_bytes(canonical_json(value) + b"\n")


def _native_adapter_document(profile: P5TextProfile) -> dict | None:
    adapter = profile.native_tiktoken_adapter
    if adapter is None:
        return None
    return {
        "name": adapter.name,
        "report_sha256": adapter.report_sha256,
        "source_sha256": adapter.source_sha256,
        "registry_sha256": adapter.registry_sha256,
        "tokenizer_mode": adapter.tokenizer_mode,
        "trust_remote_code": adapter.trust_remote_code,
        "native_files": dict(adapter.native_files),
    }


def _prepare_new(profile: P5TextProfile, output: Path, source_hashes: dict) -> None:
    staging = output.with_name(output.name + f".tmp-{uuid.uuid4().hex}")
    staging.mkdir(parents=True, exist_ok=False)
    try:
        bindings = build_profile_parser_bindings(profile)
        service = build_service_bundle(
            profile.native_fixture,
            profile.runtime_artifact,
            staging / "base-service",
            parser_terminal_bindings=bindings.parser_terminal_bindings,
            legacy_parser_bindings=bindings.legacy_parser_bindings,
        )
        shutil.copyfile(
            profile.grammar_profile, service / "tokenizer/grammar_profile.json"
        )
        native = staging / "native-model"
        native.mkdir()
        for name in (
            "config.json",
            "generation_config.json",
            "model.safetensors",
            "tiny_model_manifest.json",
        ):
            shutil.copyfile(profile.native_fixture / name, native / name)
        shutil.copyfile(profile.native_effective_tokenizer, native / "tokenizer.json")
        shutil.copyfile(
            profile.source_dir / "tokenizer_config.json", native / "tokenizer_config.json"
        )
        if (profile.source_dir / "chat_template.jinja").is_file():
            shutil.copyfile(
                profile.source_dir / "chat_template.jinja", native / "chat_template.jinja"
            )
        adapter = profile.native_tiktoken_adapter
        if adapter is not None:
            native_tokenizer = native / "tokenizer"
            native_tokenizer.mkdir()
            for name, expected in adapter.native_files.items():
                if source_hashes.get(f"native_tokenizer:{name}") != expected:
                    raise P5InputError(
                        f"{profile.alias}: verified source binding mismatch: {name}"
                    )
                destination = native_tokenizer / name
                shutil.copyfile(profile.source_dir / name, destination)
                if sha256_file(destination) != expected:
                    raise P5InputError(
                        f"{profile.alias}: copied native tokenizer checksum mismatch: {name}"
                    )
        _verify_service_bundle(service)
        document = {
            "format": P5_INPUT_FORMAT,
            "canonical_profile": profile.canonical_profile,
            "parser": dict(profile.parser),
            "native_tiktoken_adapter": _native_adapter_document(profile),
            "source_hashes": source_hashes,
            "files_sha256": _tree_hashes(staging),
            "native_mixed_weights_identical": True,
            "real_mtp_head": False,
            "scope": "generic full-vocabulary tiny text functionality only",
        }
        _publish_json(staging / "preparation.json", document)
        staging.rename(output)
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def _verify_service_bundle(service: Path) -> None:
    """Run existing bundle validation without binding the validation port."""
    service_command(service, 18127)


def prepare_profile_inputs(profile: P5TextProfile, output: Path) -> dict:
    """Publish once or validate/reuse; an existing different input is an error."""
    output = Path(output).resolve()
    source_hashes = profile.verify_files()
    preparation = output / "preparation.json"
    if output.exists():
        document = load_json(preparation)
        if (
            document.get("format") != P5_INPUT_FORMAT
            or document.get("canonical_profile") != profile.canonical_profile
            or document.get("parser") != dict(profile.parser)
            or document.get("native_tiktoken_adapter")
            != _native_adapter_document(profile)
            or document.get("source_hashes") != source_hashes
        ):
            raise P5InputError(
                f"refusing to overwrite or reuse different P5 inputs: {output}"
            )
        if document.get("files_sha256") != _tree_hashes(output):
            raise P5InputError(f"prepared P5 input checksum mismatch: {output}")
        _verify_service_bundle(output / "base-service")
        return document
    output.parent.mkdir(parents=True, exist_ok=True)
    _prepare_new(profile, output, source_hashes)
    return load_json(preparation)


_KIMI_K3_LITERALS = {
    "think_open": "<|open|>think<|sep|>",
    "think_close": "<|close|>think<|sep|>",
    "response_open": "<|open|>response<|sep|>",
    "response_close": "<|close|>response<|sep|>",
}
