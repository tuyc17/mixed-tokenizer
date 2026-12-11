"""Declarative, fail-closed inputs for the Scheme-3 P5 text matrix.

The small P5 manifest owns parser/orchestration policy. Material identities and
fixture hashes remain in the immutable inventory; this loader pins that
inventory by SHA-256 and checks both documents against ``profiles.PROFILES``.
No loader path starts a server, downloads material, or manufactures evidence.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from .profiles import ModelProfile, resolve_profile

P5_TEXT_MANIFEST_SCHEMA = "scheme3-nine-model-p5-text-manifest-v1"
P5_FEATURES = tuple(f"F{index}" for index in range(1, 9))
P5_BACKENDS = ("xgrammar", "guidance")
P5_ALIASES = (
    "qwen36",
    "qwen38",
    "glm52",
    "glm53",
    "deepseek-v4-flash",
    "deepseek41",
    "kimi26",
    "kimi3",
    "minimax3",
)
P5_PARSER_FAMILIES = frozenset(
    {"generic_parser_engine", "legacy_xtml", "legacy_reasoning_generic_tools"}
)
_SHA256 = frozenset("0123456789abcdef")
_KIMI_ADAPTER_NAME = "kimi-native-tiktoken-v1"
_KIMI_ADAPTER_SCHEMA = "scheme3-nine-model-p5-kimi-native-tiktoken-v1"
_KIMI_ADAPTER_REPORT = "verification/reports/nine-model-p5/kimi-native-tiktoken-v1.json"
_KIMI_ADAPTER_SOURCE = "../vllm/vllm/tokenizers/kimi_tiktoken.py"
_KIMI_ADAPTER_REGISTRY = "../vllm/vllm/tokenizers/registry.py"
_MINIMAX_TOOLS_NAME = "minimax-tools-v1"
_MINIMAX_TOOLS_REPORT = "verification/reports/nine-model-p5/minimax-tools-v1.json"
_MINIMAX_TOOLS_SOURCES = (
    "../vllm/vllm/tool_parsers/structural_tag_registry.py",
    "../vllm/vllm/v1/structured_output/minimax_m3_structural_tag.py",
    "../vllm/vllm/v1/structured_output/structural_tag.py",
    "../vllm/vllm/parser/engine/registered_adapters.py",
    "../vllm/vllm/tool_parsers/minimax_m3_tool_parser.py",
    "src/mixed_tokenizer/vllm_minimax_m3_tools.py",
    "tests/test_p5_minimax_tools.py",
)
_MINIMAX_TOOLS_INTERNAL_FALSE = {
    "vllm/vllm/parser/engine/registered_adapters.py:54": False,
    "vllm/vllm/tool_parsers/minimax_m3_tool_parser.py:10": False,
    "mixed-tokenizer/src/mixed_tokenizer/vllm_minimax_m3_tools.py:96": False,
}
_KIMI_NATIVE_FILES = {
    "kimi26": frozenset(
        {
            "chat_template.jinja",
            "config.json",
            "generation_config.json",
            "tiktoken.model",
            "tokenization_kimi.py",
            "tokenizer_config.json",
            "tool_declaration_ts.py",
        }
    ),
    "kimi3": frozenset(
        {
            "config.json",
            "encoding_k3.py",
            "generation_config.json",
            "tiktoken.model",
            "tokenization_kimi.py",
            "tokenizer_config.json",
        }
    ),
}


class P5InputError(ValueError):
    """An input identity or capability is not valid for real P5 execution."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path: Path) -> dict:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise P5InputError(f"expected a JSON object: {path}")
    return value


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise P5InputError(message)


def _sha(value: object, label: str) -> str:
    _require(
        isinstance(value, str)
        and len(value) == 64
        and set(value).issubset(_SHA256),
        f"{label}: expected lowercase SHA-256",
    )
    return value


def _absolute(value: object, label: str) -> Path:
    _require(isinstance(value, str) and bool(value), f"{label}: missing path")
    path = Path(value)
    _require(path.is_absolute(), f"{label}: path must be absolute")
    return path


@dataclass(frozen=True)
class NativeTikTokenAdapter:
    """Hash-bound stock-vLLM native tokenizer capability for one Kimi pin."""

    name: str
    report_path: Path
    report_sha256: str
    source_path: Path
    source_sha256: str
    registry_path: Path
    registry_sha256: str
    tokenizer_mode: str
    trust_remote_code: bool
    native_files: Mapping[str, str]


@dataclass(frozen=True)
class NativeToolsAdapter:
    """Signed, hash-pinned scoped native tool capability."""

    name: str
    report_path: Path
    report_sha256: str
    structural_tag_model: str
    supports_required_and_named_tools: bool
    source_sha256: Mapping[str, str]


@dataclass(frozen=True)
class P5TextProfile:
    alias: str
    canonical_profile: str
    model_profile: ModelProfile
    modalities: tuple[str, ...]
    grammar_profile: Path
    parser: Mapping[str, object]
    chat: Mapping[str, object]
    inventory_entry: Mapping[str, object]
    native_tiktoken_adapter: NativeTikTokenAdapter | None = None
    native_tools_adapter: NativeToolsAdapter | None = None

    @property
    def source_dir(self) -> Path:
        return _absolute(
            self.inventory_entry["material"]["directory"],
            f"{self.alias}.material.directory",
        )

    @property
    def material_manifest(self) -> Path:
        return _absolute(
            self.inventory_entry["material"]["manifest"],
            f"{self.alias}.material.manifest",
        )

    @property
    def runtime_artifact(self) -> Path:
        return _absolute(
            self.inventory_entry["trusted_bundle"]["runtime_artifact"],
            f"{self.alias}.trusted_bundle.runtime_artifact",
        )

    @property
    def trusted_map(self) -> Path:
        return _absolute(
            self.inventory_entry["trusted_bundle"]["byte_permutation"],
            f"{self.alias}.trusted_bundle.byte_permutation",
        )

    @property
    def native_fixture(self) -> Path:
        return _absolute(
            self.inventory_entry["native_models"]["full_vocab_text"]["path"],
            f"{self.alias}.native_models.full_vocab_text.path",
        )

    @property
    def mixed_fixture(self) -> Path:
        return _absolute(
            self.inventory_entry["native_models"]["full_vocab_text"]["mixed_path"],
            f"{self.alias}.native_models.full_vocab_text.mixed_path",
        )

    @property
    def fixture_manifest(self) -> Path:
        return _absolute(
            self.inventory_entry["native_models"]["full_vocab_text"]["manifest"],
            f"{self.alias}.native_models.full_vocab_text.manifest",
        )

    @property
    def native_effective_tokenizer(self) -> Path:
        filename = (
            "native-effective-tiktoken.json"
            if self.model_profile.tokenizer_kind == "tiktoken"
            else "native-effective-tokenizer.json"
        )
        return self.native_fixture.parent / filename

    @property
    def native_parser(self) -> str:
        return str(self.parser["native_parser"])

    @property
    def mixed_parser(self) -> str:
        return str(self.parser["mixed_parser"])

    @property
    def native_reasoner(self) -> str:
        return str(self.parser["native_reasoner"])

    @property
    def mixed_reasoner(self) -> str:
        return str(self.parser["mixed_reasoner"])

    @property
    def structural_tag_model(self) -> str | None:
        value = self.parser.get("structural_tag_model")
        return None if value is None else str(value)

    @property
    def is_generic_parser(self) -> bool:
        return self.native_parser in {
            "qwen3",
            "glm47_moe",
            "deepseek_v4",
            "deepseek_v41",
            "kimi_k2",
            "minimax_m3",
        }

    @property
    def always_thinks(self) -> bool:
        return bool(self.chat.get("always_thinks", False))

    def chat_kwargs(self, prompt_state: str) -> dict:
        if prompt_state not in {"open", "closed"}:
            raise P5InputError(f"{self.alias}: invalid prompt state {prompt_state}")
        key = f"{prompt_state}_kwargs"
        value = self.chat.get(key)
        _require(isinstance(value, dict), f"{self.alias}.chat.{key}: expected object")
        if self.always_thinks and prompt_state == "closed":
            raise P5InputError(
                "glm53: native GLM-5.3 template always emits <think>; "
                "reasoning_effort=none does not create a closed-think prompt"
            )
        return dict(value)

    def verify_files(self, *, verify_material: bool = True) -> dict:
        """Verify every bound input before any service or grammar is built."""
        from .build import load_trusted_mapping
        from .runtime import MixedTokenizer

        material = self.inventory_entry["material"]
        expected_material_sha = _sha(
            material["manifest_sha256"], f"{self.alias}.material.manifest_sha256"
        )
        actual_material_sha = sha256_file(self.material_manifest)
        _require(
            actual_material_sha == expected_material_sha,
            f"{self.alias}: material manifest SHA-256 mismatch",
        )
        native_source_hashes = {}
        if verify_material:
            from .reference import verify_profile_materials

            _, verified_material = verify_profile_materials(
                self.source_dir, self.model_profile
            )
            adapter = self.native_tiktoken_adapter
            if adapter is not None:
                for name, expected in adapter.native_files.items():
                    _require(
                        verified_material["files_sha256"].get(name) == expected,
                        f"{self.alias}: native adapter source checksum mismatch: {name}",
                    )
                    native_source_hashes[f"native_tokenizer:{name}"] = expected
        elif self.native_tiktoken_adapter is not None:
            raise P5InputError(
                f"{self.alias}: native TikToken binding requires material verification"
            )

        bundle = self.inventory_entry["trusted_bundle"]
        _require(bundle["binding_required"] is True, f"{self.alias}: binding required")
        actual_artifact_file_sha = sha256_file(self.runtime_artifact)
        actual_map_sha = sha256_file(self.trusted_map)
        _require(
            actual_map_sha == bundle["byte_permutation_file_sha256"],
            f"{self.alias}: trusted map SHA-256 mismatch",
        )
        # bound_artifact_sha256 is digest_json(payload), not the envelope file
        # byte hash. MixedTokenizer verifies both the envelope checksum and the
        # inventory-pinned canonical payload digest before any binding is used.
        runtime = MixedTokenizer.from_file(
            self.runtime_artifact,
            expected_digest=bundle["bound_artifact_sha256"],
        )
        _require(
            runtime.profile_id == bundle["profile_id"],
            f"{self.alias}: runtime profile_id mismatch",
        )
        _require(
            runtime.artifact_digest == bundle["bound_artifact_sha256"],
            f"{self.alias}: runtime artifact digest mismatch",
        )
        load_trusted_mapping(
            self.trusted_map,
            profile_id=runtime.profile_id,
            artifact_digest=runtime.artifact_digest,
            permutation_commitment=runtime.permutation_commitment,
        )

        fixture = self.inventory_entry["native_models"]["full_vocab_text"]
        _require(fixture["observed"] is True, f"{self.alias}: text fixture unobserved")
        _require(
            fixture["vocab_size"] == self.model_profile.model_vocab_size,
            f"{self.alias}: fixture vocabulary width mismatch",
        )
        fixture_sha = sha256_file(self.fixture_manifest)
        _require(
            fixture_sha == fixture["manifest_sha256"],
            f"{self.alias}: native fixture manifest SHA-256 mismatch",
        )
        native_manifest = _json(self.fixture_manifest)
        mixed_manifest_path = self.mixed_fixture / "tiny_model_manifest.json"
        mixed_manifest = _json(mixed_manifest_path)
        _require(
            native_manifest == mixed_manifest,
            f"{self.alias}: native/mixed tiny manifests differ",
        )
        _require(
            native_manifest.get("profile_name") == self.canonical_profile,
            f"{self.alias}: fixture profile_name mismatch",
        )
        source = native_manifest.get("source", {})
        _require(
            source.get("model_id") == self.model_profile.model_id
            and source.get("revision") == self.model_profile.revision,
            f"{self.alias}: fixture source identity/revision mismatch",
        )
        expected_weights = _sha(
            fixture["model_weights_sha256"], f"{self.alias}.model_weights_sha256"
        )
        native_weights = sha256_file(self.native_fixture / "model.safetensors")
        mixed_weights = sha256_file(self.mixed_fixture / "model.safetensors")
        _require(
            native_weights == expected_weights and mixed_weights == expected_weights,
            f"{self.alias}: native/mixed weights differ from pinned bytes",
        )
        for directory in (self.native_fixture, self.mixed_fixture):
            for name in ("config.json", "generation_config.json", "model.safetensors"):
                _require(
                    sha256_file(directory / name)
                    == native_manifest["files_sha256"][name],
                    f"{self.alias}: fixture checksum mismatch: {directory.name}/{name}",
                )
        grammar = _json(self.grammar_profile)
        payload = grammar.get("payload", {})
        _require(
            payload.get("profile_id") == runtime.profile_id
            and payload.get("tokenizer_artifact_sha256") == runtime.artifact_digest
            and payload.get("model_vocab_size") == self.model_profile.model_vocab_size,
            f"{self.alias}: grammar profile is not bound to runtime artifact",
        )
        from .reference import load_reference

        reference = load_reference(self.source_dir, self.model_profile)
        effective_sha = sha256_file(self.native_effective_tokenizer)
        _require(
            reference.effective_tokenizer_json is not None
            and effective_sha
            == hashlib.sha256(reference.effective_tokenizer_json).hexdigest(),
            f"{self.alias}: native effective tokenizer is not source-bound",
        )
        return {
            "canonical_profile": self.canonical_profile,
            "material_manifest_sha256": actual_material_sha,
            "runtime_artifact_file_sha256": actual_artifact_file_sha,
            "runtime_artifact_digest": runtime.artifact_digest,
            "trusted_map_sha256": actual_map_sha,
            "native_fixture_manifest_sha256": fixture_sha,
            "mixed_fixture_manifest_sha256": sha256_file(mixed_manifest_path),
            "native_weights_sha256": native_weights,
            "mixed_weights_sha256": mixed_weights,
            "native_effective_tokenizer_sha256": effective_sha,
            "grammar_profile_sha256": sha256_file(self.grammar_profile),
            "scope": "generic full-vocabulary tiny text functionality only",
            **native_source_hashes,
        }


@dataclass(frozen=True)
class P5TextManifest:
    path: Path
    repository_root: Path
    inventory_path: Path
    inventory_sha256: str
    features: Mapping[str, Mapping[str, object]]
    profiles: Mapping[str, P5TextProfile]
    source_sha256: str

    def by_alias(self, alias: str) -> P5TextProfile:
        try:
            return self.profiles[alias]
        except KeyError as error:
            raise P5InputError(f"unknown P5 profile alias: {alias}") from error

    def by_canonical(self, canonical: str) -> P5TextProfile:
        matches = [p for p in self.profiles.values() if p.canonical_profile == canonical]
        _require(len(matches) == 1, f"unknown or ambiguous canonical profile: {canonical}")
        return matches[0]


def _pinned_adapter_file(
    root: Path, declaration: object, expected_relative: str, label: str
) -> tuple[Path, str]:
    _require(
        isinstance(declaration, dict) and set(declaration) == {"path", "sha256"},
        f"{label}: expected path/sha256 object",
    )
    _require(
        declaration.get("path") == expected_relative,
        f"{label}: unexpected reviewed source path",
    )
    expected = _sha(declaration.get("sha256"), f"{label}.sha256")
    path = (root / expected_relative).resolve()
    try:
        actual = sha256_file(path)
    except OSError as error:
        raise P5InputError(f"{label} unavailable: {path}") from error
    _require(actual == expected, f"{label} SHA-256 mismatch")
    return path, expected


def _load_native_tiktoken_declaration(document: dict, root: Path) -> dict:
    declarations = document.get("native_tiktoken_adapters")
    _require(
        isinstance(declarations, dict) and set(declarations) == {_KIMI_ADAPTER_NAME},
        "P5 manifest must declare exactly the reviewed Kimi native adapter",
    )
    declaration = declarations[_KIMI_ADAPTER_NAME]
    _require(
        isinstance(declaration, dict)
        and set(declaration)
        == {
            "report",
            "source",
            "registry",
            "tokenizer_mode",
            "trust_remote_code",
            "profiles",
        },
        "Kimi native adapter declaration fields",
    )
    report_path, report_sha256 = _pinned_adapter_file(
        root, declaration["report"], _KIMI_ADAPTER_REPORT, "Kimi adapter report"
    )
    source_path, source_sha256 = _pinned_adapter_file(
        root, declaration["source"], _KIMI_ADAPTER_SOURCE, "Kimi adapter source"
    )
    registry_path, registry_sha256 = _pinned_adapter_file(
        root,
        declaration["registry"],
        _KIMI_ADAPTER_REGISTRY,
        "Kimi adapter registry",
    )
    report = _json(report_path)
    _require(
        report.get("schema") == _KIMI_ADAPTER_SCHEMA
        and report.get("status") == "PASS_OFFLINE_ADAPTER_NO_HTTP_EXECUTION",
        "Kimi adapter report schema/status mismatch",
    )
    scope = report.get("scope", {})
    _require(
        isinstance(scope, dict)
        and isinstance(scope.get("profiles"), list)
        and set(scope["profiles"]) == {"kimi26", "kimi3"}
        and len(scope["profiles"]) == 2
        and scope.get("native_stock_vllm_baseline") is True
        and scope.get("mixed_trusted_tiktoken_used_as_native_baseline") is False
        and scope.get("mixed_byte_substitution") is False
        and scope.get("real_pinned_tokenizer_oracles") is True
        and scope.get("offline") is True
        and scope.get("mocks") is False
        and scope.get("servers_started") == 0
        and scope.get("http_requests") == 0
        and scope.get("adapter_handoff_ready") is True,
        "Kimi adapter report scope/capability mismatch",
    )
    report_sources = report.get("source_sha256", {})
    _require(
        report_sources.get(_KIMI_ADAPTER_SOURCE) == source_sha256
        and report_sources.get(_KIMI_ADAPTER_REGISTRY) == registry_sha256,
        "Kimi adapter report/source/registry binding mismatch",
    )
    integration = report.get("integration_points", {})
    expected_modes = {
        "kimi_k3": "vllm.tokenizers.kimi_tiktoken.KimiTikTokenTokenizer",
        "kimi_tiktoken": "vllm.tokenizers.kimi_tiktoken.KimiTikTokenTokenizer",
    }
    auto_selection = integration.get("auto_selection", "")
    native_operations = integration.get("native_token_operations", "")
    chat_rendering = integration.get("chat_rendering", "")
    _require(
        integration.get("registry_modes") == expected_modes
        and "tokenizer_class=TikTokenTokenizer" in auto_selection
        and "tokenization_kimi.TikTokenTokenizer" in auto_selection
        and "selects the native adapter" in auto_selection
        and "mixed_tokenizer is not imported by the adapter" in native_operations
        and "trust_remote_code=True" in chat_rendering
        and "Native encode/decode and grammar bytes remain direct TikToken"
        in chat_rendering,
        "Kimi adapter stock registry/native-capability binding mismatch",
    )
    verification = report.get("verification")
    _require(isinstance(verification, list), "Kimi adapter verification must be a list")
    unit_results = [
        entry
        for entry in verification
        if isinstance(entry, dict)
        and entry.get("name") == "real offline native adapter unittest"
    ]
    _require(
        len(unit_results) == 1
        and unit_results[0].get("status") == "PASS"
        and unit_results[0].get("tests_run") == 14
        and unit_results[0].get("failures") == 0
        and unit_results[0].get("errors") == 0,
        "Kimi adapter offline verification is not valid",
    )
    final_attempts = [
        entry
        for entry in report.get("failure_chain", [])
        if isinstance(entry, dict) and entry.get("id") == "native-unittest-attempt3"
    ]
    _require(
        len(final_attempts) == 1
        and final_attempts[0].get("status") == "PASS"
        and final_attempts[0].get("tests_run") == 14
        and final_attempts[0].get("failures") == 0
        and final_attempts[0].get("errors") == 0
        and final_attempts[0].get("log_sha256")
        == unit_results[0].get("log_sha256"),
        "Kimi adapter final verification chain mismatch",
    )
    _require(
        declaration.get("tokenizer_mode") == "auto"
        and declaration.get("trust_remote_code") is True
        and isinstance(declaration.get("profiles"), dict)
        and set(declaration["profiles"]) == {"kimi26", "kimi3"},
        "Kimi adapter tokenizer/profile declaration mismatch",
    )
    return {
        "name": _KIMI_ADAPTER_NAME,
        "declaration": declaration,
        "report": report,
        "report_path": report_path,
        "report_sha256": report_sha256,
        "source_path": source_path,
        "source_sha256": source_sha256,
        "registry_path": registry_path,
        "registry_sha256": registry_sha256,
    }


def _bind_native_tiktoken_adapter(
    alias: str,
    canonical: str,
    model_profile: ModelProfile,
    inventory_entry: Mapping[str, object],
    adapter_name: object,
    adapter: dict,
) -> NativeTikTokenAdapter | None:
    if model_profile.tokenizer_kind != "tiktoken":
        _require(
            adapter_name is None,
            f"{alias}: non-TikToken profile cannot bind the Kimi adapter",
        )
        return None
    _require(
        adapter_name == _KIMI_ADAPTER_NAME,
        f"{alias}: TikToken profile lacks a valid reviewed native adapter binding",
    )
    profile_declaration = adapter["declaration"]["profiles"].get(alias)
    _require(
        isinstance(profile_declaration, dict)
        and set(profile_declaration)
        == {"canonical_profile", "model_id", "resolved_revision", "native_files"},
        f"{alias}: Kimi adapter profile declaration fields",
    )
    material = inventory_entry["material"]
    _require(
        profile_declaration.get("canonical_profile") == canonical
        and profile_declaration.get("model_id") == model_profile.model_id
        and profile_declaration.get("resolved_revision") == model_profile.revision,
        f"{alias}: Kimi adapter profile identity/revision mismatch",
    )
    report_material = adapter["report"].get("model_materials", {}).get(alias)
    _require(
        isinstance(report_material, dict)
        and report_material.get("path") == material.get("directory")
        and report_material.get("repo_id") == model_profile.model_id
        and report_material.get("resolved_revision") == model_profile.revision
        and report_material.get("manifest_sha256") == model_profile.manifest_sha256
        and report_material.get("all_manifest_file_hashes_rechecked_by_setup") is True,
        f"{alias}: Kimi adapter report/material binding mismatch",
    )
    native_files = profile_declaration.get("native_files")
    _require(
        isinstance(native_files, dict)
        and set(native_files) == _KIMI_NATIVE_FILES[alias],
        f"{alias}: Kimi adapter native file set mismatch",
    )
    report_files = report_material.get("files_sha256", {})
    material_manifest_path = _absolute(
        material.get("manifest"), f"{alias}.material.manifest"
    )
    _require(
        sha256_file(material_manifest_path) == model_profile.manifest_sha256,
        f"{alias}: Kimi adapter material manifest SHA-256 mismatch",
    )
    material_manifest = _json(material_manifest_path)
    _require(
        material_manifest.get("format") == "scheme3-model-materials-v1"
        and material_manifest.get("repo_id") == model_profile.model_id
        and material_manifest.get("resolved_revision") == model_profile.revision,
        f"{alias}: Kimi adapter material manifest identity mismatch",
    )
    material_files = {
        record.get("path"): record.get("sha256")
        for record in material_manifest.get("files", [])
        if isinstance(record, dict)
    }
    bound_files = {}
    for name, expected in native_files.items():
        bound_files[name] = _sha(expected, f"{alias}.native_files.{name}")
        _require(
            material_files.get(name) == expected,
            f"{alias}: pinned material native file mismatch: {name}",
        )
        if name in {"config.json", "tool_declaration_ts.py"}:
            # The v1 adapter report predates this explicit dependency closure;
            # the exact material manifest above owns these two pinned hashes.
            _require(
                name not in report_files or report_files[name] == expected,
                f"{alias}: Kimi adapter report dependency mismatch: {name}",
            )
        else:
            _require(
                report_files.get(name) == expected,
                f"{alias}: Kimi adapter report native file mismatch: {name}",
            )
    return NativeTikTokenAdapter(
        name=_KIMI_ADAPTER_NAME,
        report_path=adapter["report_path"],
        report_sha256=adapter["report_sha256"],
        source_path=adapter["source_path"],
        source_sha256=adapter["source_sha256"],
        registry_path=adapter["registry_path"],
        registry_sha256=adapter["registry_sha256"],
        tokenizer_mode=adapter["declaration"]["tokenizer_mode"],
        trust_remote_code=adapter["declaration"]["trust_remote_code"],
        native_files=bound_files,
    )


def _minimax_report_source_name(local_path: str) -> str:
    if local_path.startswith("../vllm/"):
        return local_path[3:]
    return f"mixed-tokenizer/{local_path}"


def _load_native_tools_declaration(document: dict, root: Path) -> NativeToolsAdapter:
    declarations = document.get("native_tools_adapters")
    _require(
        isinstance(declarations, dict) and set(declarations) == {_MINIMAX_TOOLS_NAME},
        "P5 manifest must declare exactly the reviewed MiniMax tools adapter",
    )
    declaration = declarations[_MINIMAX_TOOLS_NAME]
    _require(
        isinstance(declaration, dict)
        and set(declaration)
        == {
            "schema",
            "profile",
            "canonical_profile",
            "structural_tag_model",
            "supports_required_and_named_tools",
            "reviewed_manifest_sha256",
            "report",
            "sources",
        },
        "MiniMax tools declaration fields",
    )
    _require(
        declaration.get("schema") == "scheme3-p5-minimax-tools-binding-v1"
        and declaration.get("profile") == "minimax3"
        and declaration.get("canonical_profile") == "minimax-m3"
        and declaration.get("structural_tag_model") == "minimax_m3"
        and declaration.get("supports_required_and_named_tools") is True,
        "MiniMax tools declaration capability/profile mismatch",
    )
    report_path, report_sha256 = _pinned_adapter_file(
        root, declaration["report"], _MINIMAX_TOOLS_REPORT, "MiniMax tools report"
    )
    report = _json(report_path)
    _require(
        report.get("schema") == "minimax-m3-required-named-tools-v1"
        and report.get("scoped_status") == "pass"
        and report.get("ready_for_parent_integration") is True
        and report.get("full_p5_server_model_e2e_status")
        == "not_run_by_this_worker",
        "MiniMax tools report schema/status mismatch",
    )
    scope = report.get("scope", {})
    _require(
        scope.get("model") == "minimax_m3"
        and scope.get("tool_choices") == ["required", "named_function"]
        and scope.get("frontends")
        == [
            "native_xgrammar",
            "native_llguidance",
            "mixed_xgrammar_handle",
            "mixed_llguidance_handle",
        ]
        and scope.get("new_http_routes") is False
        and scope.get("auto_string_trigger_used_as_required_named_evidence") is False
        and scope.get("forbidden_files_edited_by_this_worker") is False,
        "MiniMax tools report scope/capability mismatch",
    )
    report_sources = report.get("source_hashes_sha256", {})
    sources = declaration.get("sources")
    _require(
        isinstance(sources, dict) and set(sources) == set(_MINIMAX_TOOLS_SOURCES),
        "MiniMax tools source set mismatch",
    )
    bound_sources = {}
    for local_path in _MINIMAX_TOOLS_SOURCES:
        _, expected = _pinned_adapter_file(
            root,
            {"path": local_path, "sha256": sources[local_path]},
            local_path,
            f"MiniMax tools source {local_path}",
        )
        report_name = _minimax_report_source_name(local_path)
        _require(
            report_sources.get(report_name) == expected,
            f"MiniMax tools report/source binding mismatch: {local_path}",
        )
        bound_sources[local_path] = expected
    reviewed_manifest_sha = _sha(
        declaration.get("reviewed_manifest_sha256"),
        "MiniMax tools reviewed_manifest_sha256",
    )
    _require(
        report_sources.get(
            "mixed-tokenizer/verification/manifests/nine-model-p5-text-v1.json"
        )
        == reviewed_manifest_sha,
        "MiniMax tools reviewed base manifest binding mismatch",
    )
    implementation = report.get("implementation", {})
    structural = implementation.get("structural_tags", {})
    _require(
        structural.get("required_parallel_calls") is True
        and structural.get("named_single_call_and_selected_schema_only") is True
        and "no auto string-trigger dispatcher"
        in structural.get("required_named_ast", "")
        and "Adaptive empty prefix" in structural.get("reasoner", ""),
        "MiniMax tools scoped AST/reasoner evidence mismatch",
    )
    internal_flags = implementation.get("internal_parser_flags", {})
    _require(
        {key: value for key, value in internal_flags.items() if key != "note"}
        == _MINIMAX_TOOLS_INTERNAL_FALSE
        and "distinct from the external P5 manifest capability flag"
        in internal_flags.get("note", ""),
        "MiniMax tools internal parser flags must remain false",
    )
    final_tests = report.get("final_tests", [])
    expected_commands = {
        ".venv-t03/bin/python -m unittest tests.test_p5_minimax_tools -v": 10,
        "PYTHONPATH=tests:. .venv-t03/bin/python -m unittest tests.test_s1_trusted_constraints tests.test_p2_minimax_m3_tools -v": 8,
    }
    for command, count in expected_commands.items():
        matches = [
            entry
            for entry in final_tests
            if isinstance(entry, dict) and entry.get("command") == command
        ]
        _require(
            len(matches) == 1
            and matches[0].get("exit_code") == 0
            and matches[0].get("tests") == count
            and matches[0].get("result") == "OK",
            f"MiniMax tools final {count}-test verification mismatch",
        )
    limits = report.get("residual_limits", [])
    _require(
        any(
            "Native XGrammar minimax_m3_xml rejects raw-string pattern and length constraints"
            in entry
            and "LLGuidance M3 serializer rejects pattern" in entry
            for entry in limits
            if isinstance(entry, str)
        ),
        "MiniMax tools residual pattern/length fail-closed limits are required",
    )
    integration = report.get("parent_integration", {})
    _require(
        integration.get("target") == "profiles.minimax3.parser"
        and integration.get("new_fragment")
        == '"structural_tag_model": "minimax_m3", "supports_required_and_named_tools": true'
        and integration.get("applied_by_this_worker") is False,
        "MiniMax tools authorized integration fragment mismatch",
    )
    return NativeToolsAdapter(
        name=_MINIMAX_TOOLS_NAME,
        report_path=report_path,
        report_sha256=report_sha256,
        structural_tag_model="minimax_m3",
        supports_required_and_named_tools=True,
        source_sha256=bound_sources,
    )


def _bind_native_tools_adapter(
    alias: str,
    canonical: str,
    parser: Mapping[str, object],
    adapter: NativeToolsAdapter,
) -> NativeToolsAdapter | None:
    if alias != "minimax3":
        _require(
            parser.get("structural_tag_model") != "minimax_m3"
            and parser.get("supports_required_and_named_tools") is not True,
            f"{alias}: MiniMax tool capability is scoped to minimax3",
        )
        return None
    _require(
        canonical == "minimax-m3"
        and parser.get("structural_tag_model") == adapter.structural_tag_model
        and parser.get("supports_required_and_named_tools")
        is adapter.supports_required_and_named_tools,
        "minimax3: MiniMax external capability mismatch",
    )
    return adapter


def load_p5_text_manifest(
    path: Path,
    *,
    repository_root: Path | None = None,
    inventory_path: Path | None = None,
    verify_inventory: bool = True,
) -> P5TextManifest:
    """Load and cross-check declarative policy without touching model weights."""
    path = Path(path).resolve(strict=True)
    source_sha256 = sha256_file(path)
    document = _json(path)
    _require(document.get("schema") == P5_TEXT_MANIFEST_SCHEMA, "P5 manifest schema")
    _require(
        document.get("evidence_scope")
        == "generic_full_vocab_tiny_text_functionality_only"
        and document.get("native_architecture_or_model_quality_claims") is False,
        "P5 manifest must explicitly deny native architecture/model-quality claims",
    )
    root = (
        Path(repository_root).resolve(strict=True)
        if repository_root is not None
        else path.parents[2]
    )
    adapter_declaration = _load_native_tiktoken_declaration(document, root)
    tools_adapter = _load_native_tools_declaration(document, root)
    inventory_info = document.get("inventory")
    _require(isinstance(inventory_info, dict), "P5 manifest inventory must be an object")
    inventory = (
        Path(inventory_path).resolve(strict=True)
        if inventory_path is not None
        else root / str(inventory_info.get("path", ""))
    ).resolve(strict=True)
    inventory_sha256 = sha256_file(inventory)
    _sha(inventory_info.get("sha256"), "P5 inventory.sha256")
    if verify_inventory:
        _require(
            inventory_sha256 == inventory_info["sha256"],
            "P5 inventory SHA-256 mismatch; refusing stale parser policy",
        )
    inventory_document = _json(inventory)
    _require(
        inventory_document.get("schema") == "scheme3-nine-model-p5-inventory-v1",
        "P5 inventory schema mismatch",
    )
    features = document.get("features")
    _require(
        isinstance(features, dict) and tuple(features) == P5_FEATURES,
        "P5 features must be exactly F1 through F8 in order",
    )
    for feature, config in features.items():
        _require(
            isinstance(config, dict)
            and config.get("grammar_backend_effect")
            in {"selected", "backend_independent_runtime_repetition"},
            f"{feature}: invalid grammar backend classification",
        )
    raw_profiles = document.get("profiles")
    _require(
        isinstance(raw_profiles, dict) and tuple(raw_profiles) == P5_ALIASES,
        "P5 profile aliases must be the exact canonical nine in declared order",
    )
    inventory_profiles = inventory_document.get("profiles", {})
    profiles = {}
    canonical_seen = set()
    for alias, raw in raw_profiles.items():
        _require(isinstance(raw, dict), f"{alias}: expected profile object")
        canonical = raw.get("canonical_profile")
        model_profile = resolve_profile(canonical)
        _require(canonical not in canonical_seen, f"duplicate canonical profile: {canonical}")
        canonical_seen.add(canonical)
        entry = inventory_profiles.get(alias)
        _require(isinstance(entry, dict), f"{alias}: missing inventory entry")
        _require(
            entry.get("canonical_profile") == canonical,
            f"{alias}: canonical profile mismatch with inventory",
        )
        material = entry.get("material", {})
        _require(
            material.get("model_id") == model_profile.model_id
            and material.get("pinned_revision") == model_profile.revision
            and material.get("manifest_sha256") == model_profile.manifest_sha256
            and material.get("directory", "").endswith("/" + model_profile.material_dir),
            f"{alias}: material identity/revision differs from reviewed PROFILES",
        )
        native_tiktoken_adapter = _bind_native_tiktoken_adapter(
            alias,
            canonical,
            model_profile,
            entry,
            raw.get("native_tiktoken_adapter"),
            adapter_declaration,
        )
        parser = raw.get("parser")
        chat = raw.get("chat")
        _require(isinstance(parser, dict), f"{alias}: parser must be an object")
        native_tools_adapter = _bind_native_tools_adapter(
            alias, canonical, parser, tools_adapter
        )
        _require(isinstance(chat, dict), f"{alias}: chat must be an object")
        _require(
            parser.get("family") in P5_PARSER_FAMILIES,
            f"{alias}: unsupported parser family",
        )
        for key in ("native_parser", "native_reasoner", "mixed_parser", "mixed_reasoner"):
            _require(
                isinstance(parser.get(key), str) and bool(parser[key]),
                f"{alias}: missing {key}",
            )
        _require(
            parser["mixed_reasoner"].startswith("mixed_"),
            f"{alias}: mixed reasoner must use a mixed parser registration",
        )
        inventory_parser = entry.get("parser_reasoner", {})
        _require(
            parser["native_reasoner"]
            == inventory_parser.get("native_reasoner_binding_name")
            and parser["mixed_reasoner"]
            == inventory_parser.get("mixed_reasoner_parser"),
            f"{alias}: parser/reasoner registration differs from inventory",
        )
        if parser["family"] == "generic_parser_engine":
            _require(
                parser["native_parser"] == parser["native_reasoner"]
                and parser["mixed_parser"] == parser["native_parser"],
                f"{alias}: generic native/mixed parser family mismatch",
            )
        modalities = raw.get("modalities")
        inventory_modalities = entry.get("modalities", {})
        normalized = inventory_modalities.get("p5_normalized")
        _require(
            isinstance(normalized, list)
            and set(normalized) <= {"image", "video"}
            and len(normalized) == len(set(normalized))
            and modalities == ["text", *normalized]
            and inventory_modalities.get("multimodal") is bool(normalized)
            and inventory_modalities.get("f9_requirement")
            == (
                "PASS_ON_BOTH_BACKENDS"
                if normalized
                else "INTRINSIC_NA_ON_BOTH_BACKENDS"
            ),
            f"{alias}: modality declaration differs from inventory",
        )
        grammar_profile = _absolute(raw.get("grammar_profile"), f"{alias}.grammar_profile")
        expected_grammar = (
            Path(material["directory"]).parents[1]
            / "mixed-tokenizer/artifacts/presearch-nine-v2"
            / canonical
            / "xgrammar-final-v2/registry/grammar_profile.json"
        )
        _require(
            grammar_profile == expected_grammar,
            f"{alias}: grammar profile path escapes the exact presearch artifact",
        )
        fixture = entry.get("native_models", {}).get("full_vocab_text", {})
        for key in ("path", "mixed_path", "manifest"):
            _absolute(fixture.get(key), f"{alias}.fixture.{key}")
        _sha(fixture.get("manifest_sha256"), f"{alias}.fixture.manifest_sha256")
        _sha(fixture.get("model_weights_sha256"), f"{alias}.fixture.weights_sha256")
        profiles[alias] = P5TextProfile(
            alias=alias,
            canonical_profile=canonical,
            model_profile=model_profile,
            modalities=tuple(modalities),
            grammar_profile=grammar_profile,
            parser=dict(parser),
            chat=dict(chat),
            inventory_entry=entry,
            native_tiktoken_adapter=native_tiktoken_adapter,
            native_tools_adapter=native_tools_adapter,
        )
    _require(
        set(profiles) == set(inventory_profiles)
        and {p.canonical_profile for p in profiles.values()}
        == {entry["canonical_profile"] for entry in inventory_profiles.values()},
        "P5 manifest/inventory profile set mismatch",
    )
    return P5TextManifest(
        path=path,
        repository_root=root,
        inventory_path=inventory,
        inventory_sha256=inventory_sha256,
        features=features,
        profiles=profiles,
        source_sha256=source_sha256,
    )
