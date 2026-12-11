"""Strict, offline Scheme-3 nine-model dual-backend acceptance aggregation.

This command reads existing P5 (F1-F8) and P4 (F9) evidence only. It never
starts a server, executes a matrix command, downloads material, or manufactures
HTTP evidence. Overall PASS requires exactly 156 PASS cells and the six
intrinsic text-only F9 N/A cells.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import run_p5_text_matrix as p5_runner

from mixed_tokenizer.codec import digest_json
from mixed_tokenizer.grammar_build import (
    uses_extended_native_structural_tag,
    uses_minimax_native_structural_tag,
)
from mixed_tokenizer.p5_text import P5_ALIASES, P5_BACKENDS, P5_FEATURES
from mixed_tokenizer.p5_text import load_p5_text_manifest, sha256_file

DEFAULT_P5_OUTPUT = ROOT / "verification/reports/nine-model-p5/text-matrix-v1"
DEFAULT_OUTPUT = ROOT / "verification/reports/nine-model-dual-backend"
DEFAULT_MANIFEST = ROOT / "verification/manifests/nine-model-p5-text-v1.json"
FEATURES = (*P5_FEATURES, "F9")
TEXT_ONLY_ALIASES = frozenset({"glm52", "glm53", "deepseek-v4-flash"})
MULTIMODAL_ALIASES = frozenset(P5_ALIASES) - TEXT_ONLY_ALIASES
NA_REASON = (
    "intrinsic text-only profile: F9 multimodal HTTP is not applicable; "
    "no HTTP request or HTTP PASS is fabricated"
)
MATRIX_SCHEMA = "scheme3-nine-model-dual-backend-matrix-v1"
SUMMARY_SCHEMA = "scheme3-nine-model-dual-backend-summary-v1"
MATERIALS_SCHEMA = "scheme3-nine-model-dual-backend-materials-v1"
P4_SUMMARY_SCHEMA = "scheme3-nine-model-p4-http-summary-v1"
P4_EXCLUSIONS_SCHEMA = "scheme3-nine-model-p4-evidence-exclusions-v1"
P4_EXCLUSIONS_SCHEMA_V2 = "scheme3-nine-model-p4-evidence-exclusions-v2"
P4_EXCLUSIONS_SCHEMAS = frozenset({P4_EXCLUSIONS_SCHEMA, P4_EXCLUSIONS_SCHEMA_V2})
DEFAULT_P4_EXCLUSIONS = ROOT / "verification/reports/nine-model-p4/evidence-exclusions-v3.json"
P4_EXECUTION_CELL_SCHEMA = "scheme3-nine-model-p4-f9-execution-cell-v1"
P4_COMPLETE_EXECUTION_FORMAT = "http-summary-v4-complete-execution-v1"
P4_GATE_REFUSAL_SCHEMA = "scheme3-p4-gate-refusal-v1"
P4_GATE_REFUSAL_REASON = "GATE_REFUSED_BEFORE_EXECUTION"
P4_SOURCE_FREEZE_SCHEMA = "scheme3-nine-model-p4-source-freeze-v1"
P5_GENERATE_BASE_PROTOCOL_SOURCE = "../vllm/vllm/entrypoints/generate/base/protocol.py"
P5_OUT_OF_BAND_SOURCE = "../llguidance/parser/src/earley/parser/out_of_band.rs"
P5_REQUIRED_SOURCE_FILES = frozenset({P5_GENERATE_BASE_PROTOCOL_SOURCE, P5_OUT_OF_BAND_SOURCE})
F9_SHARED_SOURCE_FILES = (
    "../vllm/vllm/v1/structured_output/backend_xgrammar.py",
    "../vllm/vllm/v1/structured_output/backend_guidance.py",
    "../vllm/vllm/config/reasoning.py",
    "../vllm/vllm/entrypoints/generate/base/protocol.py",
    "../llguidance/parser/src/earley/parser/out_of_band.rs",
    "src/mixed_tokenizer/runtime.py",
    "src/mixed_tokenizer/vllm_reasoning.py",
    "../vllm/vllm/platforms/cpu.py",
    "../vllm/vllm/v1/worker/cpu_model_runner.py",
    "../vllm/vllm/v1/worker/gpu_model_runner.py",
)
F9_HARNESS_SOURCE_FILES = {
    "qwen36": ("scripts/run_p4_qwen_http.py", "scripts/p4_qwen_http_runtime.py"),
    "qwen38": ("scripts/run_p4_qwen_http.py", "scripts/p4_qwen_http_runtime.py"),
    "deepseek41": ("scripts/run_p4_deepseek_http.py", "scripts/p4_deepseek_http_runtime.py"),
    "kimi26": ("scripts/run_p4_kimi_http.py", "scripts/p4_kimi_http_runtime.py"),
    "kimi3": ("scripts/run_p4_kimi_http.py", "scripts/p4_kimi_http_runtime.py"),
    "minimax3": ("scripts/run_p4_minimax_http.py", "scripts/p4_minimax_http_runtime.py"),
}
F9_RUST_SOURCE_FILES = (
    "../llguidance/parser/src/scheme3.rs",
    "../llguidance/parser/src/scheme3/wire.rs",
    "../llguidance/Cargo.lock",
    "../llguidance/rust-toolchain.toml",
)
F9_REQUIRED_FREEZE_SOURCES = frozenset(
    F9_SHARED_SOURCE_FILES
    + F9_RUST_SOURCE_FILES
    + tuple(dict.fromkeys(
        name for names in F9_HARNESS_SOURCE_FILES.values() for name in names
    ))
)
OUTPUT_NAMES = ("materials.json", "matrix.json", "summary.json")
SHA256_ALPHABET = frozenset("0123456789abcdef")


class AcceptanceError(ValueError):
    """An input is not valid acceptance evidence."""


@dataclass(frozen=True)
class ExclusionPolicy:
    rejected_identities: frozenset[str]
    reviewed_replacement_sha256: dict[str, str]

    def __contains__(self, identity: str) -> bool:
        return identity in self.rejected_identities


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AcceptanceError(message)


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise AcceptanceError(f"duplicate JSON object key: {key}")
        result[key] = value
    return result


def _invalid_constant(value: str) -> None:
    raise AcceptanceError(f"nonstandard JSON number: {value}")


def _load_object(path: Path) -> dict:
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_invalid_constant,
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise AcceptanceError(f"cannot read JSON object {path}: {error}") from error
    _require(isinstance(value, dict), f"expected JSON object: {path}")
    return value


def _sha(value: object, label: str) -> str:
    _require(
        isinstance(value, str)
        and len(value) == 64
        and set(value).issubset(SHA256_ALPHABET),
        f"{label}: expected lowercase SHA-256",
    )
    return value


def _path_identity(path: Path) -> str:
    return os.path.normcase(os.fspath(path.resolve(strict=False)))


def _input_path(value: object, label: str) -> Path:
    _require(isinstance(value, str) and bool(value), f"{label}: missing path")
    path = Path(value)
    if not path.is_absolute():
        path = ROOT / path
    return Path(os.path.abspath(os.fspath(path)))


def _load_exclusions(path: Path) -> tuple[dict, dict, ExclusionPolicy]:
    document = _load_object(path)
    schema = document.get("schema")
    _require(
        schema in P4_EXCLUSIONS_SCHEMAS
        and document.get("final_aggregator_must_reject") is True
        and isinstance(document.get("exclusions"), list),
        "P4 exclusion register schema/policy mismatch",
    )
    if schema == P4_EXCLUSIONS_SCHEMA_V2:
        supersedes = document.get("supersedes")
        _require(isinstance(supersedes, dict), "v2 exclusion register lacks supersedes binding")
        superseded_path = _input_path(supersedes.get("path"), "supersedes.path")
        superseded_sha = _sha(supersedes.get("sha256"), "supersedes.sha256")
        _require(
            sha256_file(superseded_path) == superseded_sha,
            "v2 exclusion register supersedes SHA-256 mismatch",
        )
    identities = set()
    reviewed = {}
    ids = set()
    for index, entry in enumerate(document["exclusions"]):
        label = f"exclusions[{index}]"
        _require(
            isinstance(entry, dict)
            and isinstance(entry.get("id"), str)
            and entry["id"]
            and isinstance(entry.get("paths"), list)
            and entry["paths"],
            f"{label}: invalid exclusion entry",
        )
        _require(entry["id"] not in ids, f"duplicate exclusion id: {entry['id']}")
        ids.add(entry["id"])
        _sha(entry.get("sha256"), f"{label}.sha256")
        for raw in entry["paths"]:
            excluded = _input_path(raw, f"{label}.paths")
            identity = _path_identity(excluded)
            _require(identity not in identities, f"duplicate excluded path: {raw}")
            identities.add(identity)
        former = entry.get("former_ambiguous_path_absent")
        if former is not None:
            identities.add(_path_identity(_input_path(former, f"{label}.former_path")))
        replacement_raw = entry.get("accepted_replacement")
        if replacement_raw is None:
            continue
        replacement = _path_identity(
            _input_path(replacement_raw, f"{label}.accepted_replacement")
        )
        status = entry.get("replacement_status")
        _require(
            isinstance(status, str) and bool(status),
            f"{label}: replacement_status is required with accepted_replacement",
        )
        if status == "PASS_REVIEWED":
            pinned = _sha(entry.get("replacement_sha256"), f"{label}.replacement_sha256")
            previous = reviewed.get(replacement)
            _require(
                previous is None or previous == pinned,
                f"{label}: conflicting reviewed replacement SHA-256 pins",
            )
            reviewed[replacement] = pinned
        else:
            # PENDING, CURRENT_CHANGES_REQUIRED, and every unrecognized state
            # are not acceptance evidence. Fail closed on the replacement path.
            identities.add(replacement)
    _require(
        identities.isdisjoint(reviewed),
        "exclusion register marks the same path both rejected and PASS_REVIEWED",
    )
    provenance = {
        "path": str(path),
        "sha256": sha256_file(path),
        "schema": schema,
        "rejected_path_count": len(identities),
        "reviewed_replacement_path_count": len(reviewed),
    }
    policy = ExclusionPolicy(frozenset(identities), reviewed)
    return document, provenance, policy

def _evidence(path: Path, expected_sha: object, excluded: ExclusionPolicy, label: str) -> dict:
    expected = _sha(expected_sha, f"{label}.sha256")
    try:
        resolved = path.resolve(strict=True)
        _require(resolved.is_file(), f"{label}: evidence is not a regular file")
        actual = sha256_file(resolved)
    except OSError as error:
        raise AcceptanceError(f"{label}: evidence unavailable: {path}: {error}") from error
    _require(actual == expected, f"{label}: evidence SHA-256 mismatch: {path}")
    identity = _path_identity(resolved)
    _require(
        identity not in excluded,
        f"{label}: evidence path is in the P4 exclusion register or is an unreviewed replacement: {path}",
    )
    reviewed_sha = excluded.reviewed_replacement_sha256.get(identity)
    _require(
        reviewed_sha is None or actual == reviewed_sha,
        f"{label}: reviewed replacement SHA-256 does not match the exclusion-register pin: {path}",
    )
    return {"path": str(resolved), "sha256": actual}


def _argv_value(argv: list[str], option: str) -> str:
    positions = [index for index, value in enumerate(argv) if value == option]
    _require(len(positions) == 1 and positions[0] + 1 < len(argv), f"argv requires one {option}")
    return argv[positions[0] + 1]


def _validate_p5_command(manifest, profile, key, result, command, attempt, current_sources) -> None:
    alias, backend, feature = key
    label = f"P5 {alias}/{backend}/{feature}"
    _require(
        command.get("schema") == "scheme3-p5-immutable-command-v1",
        f"{label}: command schema mismatch",
    )
    for field, expected in (
        ("profile_alias", alias),
        ("canonical_profile", profile.canonical_profile),
        ("backend", backend),
        ("feature", feature),
        ("manifest_sha256", manifest.source_sha256),
        ("inventory_sha256", manifest.inventory_sha256),
        ("grammar_backend_effect", manifest.features[feature]["grammar_backend_effect"]),
        ("shared_http_lock", "/tmp/scheme3-p4-http.lock"),
    ):
        _require(command.get(field) == expected, f"{label}: command {field} mismatch")
    _require(
        command.get("source_sha256") == current_sources
        and set(command.get("source_sha256", {})) == set(p5_runner.SOURCE_FILES)
        and P5_REQUIRED_SOURCE_FILES <= set(command.get("source_sha256", {})),
        f"{label}: command does not match every current P5 runner SOURCE_FILES hash",
    )
    argv = result.get("argv")
    _require(
        isinstance(argv, list)
        and len(argv) > 1
        and all(isinstance(value, str) and value for value in argv),
        f"{label}: invalid argv",
    )
    _require(Path(argv[0]).is_absolute(), f"{label}: interpreter path is not absolute")
    deployment = Path(_argv_value(argv, "--deployment"))
    _require(deployment.is_absolute(), f"{label}: deployment path is not absolute")
    prepared = deployment.parent
    _require(prepared.name == alias, f"{label}: prepared input alias mismatch")
    expected_argv = p5_runner.cell_command(
        manifest,
        profile,
        backend,
        feature,
        output=attempt / "work",
        input_root=prepared.parent,
        python=Path(argv[0]),
    )
    _require(argv == expected_argv, f"{label}: argv differs from the current P5 runner command")
    _require(
        result.get("grammar_backend_effect")
        == manifest.features[feature]["grammar_backend_effect"]
        and result.get("native_architecture_or_model_quality_claims") is False
        and result.get("real_mtp_head") == (False if feature == "F8" else None),
        f"{label}: result scope/feature classification mismatch",
    )



PARITY_SCHEMA = "scheme3-native-mixed-parity-v3"
PARITY_BASIS = "native_mixed_parity"
F2_CASE_NAMES = ("text", "json_object", "json_schema", "structural_tag")
F3_CASE_NAMES = ("none", "auto", "required", "named")
COMMON_REQUEST_FIELDS = (
    "max_tokens", "temperature", "seed", "ignore_eos",
    "skip_special_tokens", "return_token_ids", "stream",
)
TRANSPORT_FIELDS = {
    "response_id", "request_options", "extension_options", "prompt_token_ids",
    "token_ids", "output_token_ids", "excluded_terminal_token_ids",
    "native_output_bytes_hex", "http_text", "stock_text", "finish_reason",
    "stop_reason", "transport_complete", "frame_count", "event_count",
}
F3_AST_DECLARATION_FIELDS = {
    "raw_ast", "effective_ast", "raw_ast_sha256", "effective_ast_sha256",
    "native_http_ast_sha256", "mixed_factory_ast_sha256", "mask_replay_ast_sha256",
    "backend_specific_supported_ast", "lowering", "raw_qwen_auto_language_equivalence_claimed",
}
PARITY_CHECK_FIELDS = (
    "common_request_options_equal", "request_extensions_valid", "transport_complete",
    "prompt_ids_equal", "full_token_ids_equal", "output_token_ids_equal",
    "terminal_exclusions_equal", "native_bytes_equal", "stock_text_equal",
    "finish_reason_equal", "stop_reason_equal", "native_nonstream_stream_equal",
    "mixed_nonstream_stream_equal",
)
P5_FEATURE_NAMES = {
    "F1": "unconstrained", "F2": "response_format", "F3": "tools",
    "F4": "stop", "F5": "thinking", "F6": "thinking",
    "F7": "async", "F8": "mtp",
}


def _parity_id_list(value: object, label: str, *, nonempty: bool = False) -> list[int]:
    _require(
        isinstance(value, list)
        and (not nonempty or bool(value))
        and all(type(token) is int and token >= 0 for token in value),
        f"{label}: expected nonnegative integer token IDs",
    )
    return value


def _parity_hex(value: object, label: str) -> bytes:
    _require(
        isinstance(value, str)
        and len(value) % 2 == 0
        and re.fullmatch(r"[0-9a-f]*", value) is not None,
        f"{label}: invalid lowercase hex",
    )
    return bytes.fromhex(value)


def _parity_transport(value: object, stream: bool, label: str) -> dict:
    _require(isinstance(value, dict) and set(value) == TRANSPORT_FIELDS, f"{label}: transport fields mismatch")
    _require(
        isinstance(value.get("response_id"), str) and bool(value["response_id"]),
        f"{label}.response_id: expected nonempty response ID",
    )
    options = value.get("request_options")
    _require(
        isinstance(options, dict) and set(options) == set(COMMON_REQUEST_FIELDS),
        f"{label}.request_options: expected exactly the common seven options",
    )
    _require(
        type(options.get("max_tokens")) is int and options["max_tokens"] > 0
        and type(options.get("temperature")) in {int, float} and options["temperature"] == 0
        and type(options.get("seed")) is int
        and type(options.get("ignore_eos")) is bool
        and options.get("skip_special_tokens") is False
        and options.get("return_token_ids") is True
        and options.get("stream") is stream,
        f"{label}.request_options: invalid sampling/stream/token-ID policy",
    )
    _require(isinstance(value.get("extension_options"), dict), f"{label}.extension_options: expected object")
    _require(
        "model" not in options and "model" not in value["extension_options"],
        f"{label}: actual HTTP request must omit the model field",
    )
    prompt_ids = _parity_id_list(value.get("prompt_token_ids"), f"{label}.prompt_token_ids", nonempty=True)
    full_ids = _parity_id_list(value.get("token_ids"), f"{label}.token_ids")
    output_ids = _parity_id_list(value.get("output_token_ids"), f"{label}.output_token_ids")
    excluded = _parity_id_list(
        value.get("excluded_terminal_token_ids"), f"{label}.excluded_terminal_token_ids"
    )
    _require(
        output_ids + excluded == full_ids,
        f"{label}: full token IDs do not reconstruct as output IDs plus terminal exclusions",
    )
    _parity_hex(value.get("native_output_bytes_hex"), f"{label}.native_output_bytes_hex")
    _require(
        isinstance(value.get("http_text"), str) and isinstance(value.get("stock_text"), str),
        f"{label}: HTTP/stock text must be strings",
    )
    _require(
        isinstance(value.get("finish_reason"), str) and bool(value["finish_reason"])
        and (
            value.get("stop_reason") is None
            or type(value.get("stop_reason")) in {str, int}
        )
        and value.get("transport_complete") is True
        and type(value.get("frame_count")) is int and value["frame_count"] >= 0
        and type(value.get("event_count")) is int and value["event_count"] >= 0,
        f"{label}: incomplete or invalid finish/stop/transport evidence",
    )
    return {
        "response_id": value["response_id"],
        "request_options": options,
        "extension_options": value["extension_options"],
        "prompt_token_ids": prompt_ids,
        "token_ids": full_ids,
        "output_token_ids": output_ids,
        "excluded_terminal_token_ids": excluded,
        "native_output_bytes_hex": value["native_output_bytes_hex"],
        "http_text": value["http_text"],
        "stock_text": value["stock_text"],
        "finish_reason": value["finish_reason"],
        "stop_reason": value["stop_reason"],
        "transport_complete": True,
        "frame_count": value["frame_count"],
        "event_count": value["event_count"],
    }


def _parity_transports(case: dict, label: str) -> dict[str, dict[str, dict]]:
    parity = case.get("parity")
    _require(
        isinstance(parity, dict)
        and parity.get("schema") == PARITY_SCHEMA
        and parity.get("status") == "PASS",
        f"{label}.parity: schema/status mismatch",
    )
    result = {}
    for side in ("native", "mixed"):
        pair = parity.get(side)
        _require(isinstance(pair, dict) and set(pair) == {"nonstream", "stream"}, f"{label}.{side}: expected nonstream/stream pair")
        result[side] = {}
        for transport_name, stream in (("nonstream", False), ("stream", True)):
            result[side][transport_name] = _parity_transport(
                pair.get(transport_name), stream, f"{label}.{side}.{transport_name}"
            )
    return result


def _common_request_options_equal(transports: dict[str, dict[str, dict]]) -> bool:
    observations = [transports[side][mode] for side in ("native", "mixed") for mode in ("nonstream", "stream")]
    for key in COMMON_REQUEST_FIELDS[:-1]:
        if len({repr(observation["request_options"][key]) for observation in observations}) != 1:
            return False
    return all(
        observation["request_options"]["stream"] is (mode == "stream")
        for side in ("native", "mixed")
        for mode, observation in ((mode, transports[side][mode]) for mode in ("nonstream", "stream"))
    )


def _request_extensions_valid(
    feature: str, name: str, grammar: dict, transports: dict[str, dict[str, dict]],
    extensions: object, backend: str, label: str,
) -> bool:
    _require(
        isinstance(extensions, dict)
        and set(extensions) == {"native_allowed", "mixed_allowed", "status", "details"}
        and extensions.get("status") == "PASS",
        f"{label}.request_extensions: shape/status mismatch",
    )
    native_allowed = extensions.get("native_allowed")
    mixed_allowed = extensions.get("mixed_allowed")
    _require(
        isinstance(native_allowed, list) and isinstance(mixed_allowed, list)
        and all(isinstance(key, str) and key for key in native_allowed + mixed_allowed)
        and len(set(native_allowed)) == len(native_allowed)
        and len(set(mixed_allowed)) == len(mixed_allowed),
        f"{label}.request_extensions: invalid allowed-key lists",
    )
    details = extensions.get("details")
    detail_fields = {
        "all_four_extension_sets_exact", "native", "mixed", "native_tiktoken_adapter_required"
    }
    if feature == "F3":
        detail_fields |= F3_AST_DECLARATION_FIELDS
    _require(
        isinstance(details, dict)
        and set(details) == detail_fields
        and details.get("all_four_extension_sets_exact") is True
        and isinstance(details.get("native"), dict) and isinstance(details.get("mixed"), dict)
        and type(details.get("native_tiktoken_adapter_required")) is bool
        and (details["native_tiktoken_adapter_required"] is False or feature == "F6"),
        f"{label}.request_extensions.details: shape/adapter requirement mismatch",
    )
    constrained = grammar["constrained"]
    adapter_required = details["native_tiktoken_adapter_required"]
    spaces = {"spaces_between_special_tokens"} if adapter_required else set()
    if constrained:
        expected_native = ({"structured_outputs"} if feature == "F3" else {"response_format"}) | spaces
        expected_mixed = {"structured_outputs"} | spaces
    elif feature == "F4":
        expected_native = expected_mixed = {"stop", "include_stop_str_in_output"}
    else:
        expected_native = expected_mixed = spaces
    _require(
        set(native_allowed) == expected_native and set(mixed_allowed) == expected_mixed,
        f"{label}.request_extensions: feature/constraint allowed keys mismatch",
    )
    for side, allowed in (("native", expected_native), ("mixed", expected_mixed)):
        nonstream = transports[side]["nonstream"]["extension_options"]
        stream = transports[side]["stream"]["extension_options"]
        _require(
            set(nonstream) == allowed and set(stream) == allowed
            and nonstream == stream == details[side],
            f"{label}.request_extensions: four-way extension values/details differ",
        )
    native = details["native"]
    mixed = details["mixed"]
    if adapter_required:
        _require(
            native.get("spaces_between_special_tokens") is False
            and mixed.get("spaces_between_special_tokens") is False,
            f"{label}.request_extensions: paired native/mixed spaces options must be false",
        )
    else:
        _require(
            "spaces_between_special_tokens" not in native
            and "spaces_between_special_tokens" not in mixed,
            f"{label}.request_extensions: spaces option present without required native adapter",
        )
    if constrained:
        _require(
            mixed.get("structured_outputs") == {"serialized_grammar_handle": grammar["mixed_handle"]},
            f"{label}.request_extensions: mixed constraint is not the declared opaque handle",
        )
        if feature == "F3":
            _require(
                grammar["kind"] == "structural_tag"
                and set(native) == {"structured_outputs"}
                and isinstance(native["structured_outputs"], dict)
                and set(native["structured_outputs"]) == {"structural_tag"}
                and isinstance(native["structured_outputs"].get("structural_tag"), str)
                and bool(native["structured_outputs"]["structural_tag"]),
                f"{label}.request_extensions: native structural-tag mapping mismatch",
            )
        else:
            response_format = native.get("response_format")
            _require(
                isinstance(response_format, dict)
                and response_format.get("type") == grammar["kind"],
                f"{label}.request_extensions: native response-format/kind mapping mismatch",
            )
    elif feature == "F4":
        native_stops = native.get("stop")
        mixed_stops = mixed.get("stop")
        _require(
            isinstance(native_stops, list) and isinstance(mixed_stops, list)
            and len(native_stops) == len(mixed_stops)
            and all(isinstance(stop, str) and stop for stop in native_stops + mixed_stops)
            and type(native.get("include_stop_str_in_output")) is bool
            and native.get("include_stop_str_in_output") == mixed.get("include_stop_str_in_output"),
            f"{label}.request_extensions: native/carrier stop mapping mismatch",
        )
    if feature == "F3":
        _validate_f3_ast_declaration(details, name, grammar["constrained"], backend, label)
    return True


def _validate_f3_ast_declaration(
    details: dict, name: str, constrained: bool, backend: str, label: str
) -> None:
    prefix = f"{label}.request_extensions.details"
    raw = details.get("raw_ast")
    effective = details.get("effective_ast")
    lowering = details.get("lowering")
    supported = details.get("backend_specific_supported_ast")
    raw_claim = details.get("raw_qwen_auto_language_equivalence_claimed")
    _require(
        lowering in {
            None, "lower_qwen_structural_tag", "lower_extended_structural_tag",
            "lower_minimax_triggered_tags",
        }
        and type(supported) is bool,
        f"{prefix}: invalid lowering/backend-specific declaration",
    )
    if not constrained:
        _require(
            name == "none" and raw is None and effective is None
            and all(details.get(field) is None for field in (
                "raw_ast_sha256", "effective_ast_sha256", "native_http_ast_sha256",
                "mixed_factory_ast_sha256", "mask_replay_ast_sha256",
            ))
            and supported is False and lowering is None and raw_claim is None,
            f"{prefix}: none case must have null AST evidence",
        )
        return
    _require(
        isinstance(raw, dict) and isinstance(effective, dict),
        f"{prefix}: constrained raw/effective AST objects are required",
    )
    raw_sha = digest_json(raw)
    effective_sha = digest_json(effective)
    _require(
        details.get("raw_ast_sha256") == raw_sha
        and details.get("effective_ast_sha256") == effective_sha
        and details.get("native_http_ast_sha256") == effective_sha
        and details.get("mixed_factory_ast_sha256") == effective_sha
        and details.get("mask_replay_ast_sha256") == effective_sha,
        f"{prefix}: raw/effective/native/factory/replay AST digest mismatch",
    )
    native_http = details["native"]["structured_outputs"]["structural_tag"]
    try:
        native_ast = json.loads(native_http)
    except (ValueError, RecursionError) as error:
        raise AcceptanceError(f"{prefix}: native HTTP structural-tag AST is not JSON") from error
    _require(
        native_ast == effective and digest_json(native_ast) == effective_sha,
        f"{prefix}: actual native HTTP AST differs from effective AST",
    )
    extended = uses_extended_native_structural_tag(raw)
    minimax = uses_minimax_native_structural_tag(raw)
    _require(not (extended and minimax), f"{prefix}: ambiguous mixed native AST families")
    if lowering == "lower_extended_structural_tag":
        _require(extended, f"{prefix}: extended lowering requires an extended raw AST")
    elif lowering == "lower_minimax_triggered_tags":
        _require(
            minimax and backend == "guidance" and name == "auto",
            f"{prefix}: MiniMax lowering is restricted to Guidance auto MiniMax ASTs",
        )
    elif lowering == "lower_qwen_structural_tag":
        _require(not extended and not minimax, f"{prefix}: Qwen lowering used for a non-Qwen raw AST")
    if lowering is None:
        _require(
            supported is False and raw == effective and raw_sha == effective_sha,
            f"{prefix}: unlowered declaration must use identical raw/effective AST",
        )
    else:
        _require(supported is True, f"{prefix}: lowering requires backend-specific supported AST")
    if backend == "guidance" and name == "auto":
        expected_lowering = (
            "lower_extended_structural_tag" if extended else
            "lower_minimax_triggered_tags" if minimax else
            "lower_qwen_structural_tag"
        )
        _require(
            supported is True and lowering == expected_lowering and raw_claim is False,
            f"{prefix}: Guidance auto requires family-matched lowering without raw-equivalence claim",
        )
    else:
        _require(raw_claim is None, f"{prefix}: raw auto equivalence claim is only defined for Guidance auto")
    if backend == "xgrammar" and name == "auto":
        _require(
            supported is False and lowering is None and raw == effective,
            f"{prefix}: XGrammar auto cannot claim backend-specific lowering",
        )


def _validate_parity_mask(
    value: object, grammar: dict, transports: dict[str, dict[str, dict]], feature: str,
    backend: str, label: str,
) -> None:
    _require(isinstance(value, dict), f"{label}.mask_replay: expected object")
    if not grammar["constrained"]:
        _require(
            value == {"status": "NOT_APPLICABLE", "reason": "NO_GRAMMAR_CONSTRAINT"},
            f"{label}.mask_replay: unconstrained N/A shape mismatch",
        )
        return
    fields = {
        "status", "scope", "native_backend", "mixed_backend", "native_grammar_sha256",
        "mixed_handle", "mixed_grammar_sha256", "mixed_envelope_declared_sha256",
        "mixed_envelope_file_sha256", "mixed_handle_digest_sha256",
        "output_ids_sha256", "output_token_ids", "governed_output_ids_sha256",
        "governed_output_token_ids", "reasoning_prefix", "steps", "all_masks_equal",
        "all_real_tokens_consumed", "final_native_accepting", "final_mixed_accepting",
        "final_state_equal",
    }
    _require(set(value) == fields and value.get("status") == "PASS", f"{label}.mask_replay: constrained fields/status mismatch")
    output_ids = transports["native"]["nonstream"]["output_token_ids"]
    handle = value.get("mixed_handle")
    prefix = "mgram_" if backend == "xgrammar" else "lgram_"
    _require(
        value.get("native_backend") == backend
        and value.get("mixed_backend") == backend
        and handle == grammar["mixed_handle"]
        and isinstance(handle, str) and handle.startswith(prefix)
        and re.fullmatch(r"[0-9a-f]{64}", handle.removeprefix(prefix)) is not None,
        f"{label}.mask_replay: backend/handle binding mismatch",
    )
    declared = _sha(value.get("mixed_envelope_declared_sha256"), f"{label}.mask_replay.mixed_envelope_declared_sha256")
    file_sha = _sha(value.get("mixed_envelope_file_sha256"), f"{label}.mask_replay.mixed_envelope_file_sha256")
    grammar_sha = _sha(value.get("mixed_grammar_sha256"), f"{label}.mask_replay.mixed_grammar_sha256")
    handle_digest = _sha(value.get("mixed_handle_digest_sha256"), f"{label}.mask_replay.mixed_handle_digest_sha256")
    if backend == "xgrammar":
        _require(
            handle == "mgram_" + handle_digest and handle_digest == declared,
            f"{label}.mask_replay: XGrammar handle/declared digest mismatch",
        )
    else:
        _require(
            handle == "lgram_" + handle_digest and handle_digest == file_sha and grammar_sha == declared,
            f"{label}.mask_replay: Guidance handle/file/payload digest mismatch",
        )
    _sha(value.get("native_grammar_sha256"), f"{label}.mask_replay.native_grammar_sha256")
    _require(
        value.get("output_token_ids") == output_ids
        and _sha(value.get("output_ids_sha256"), f"{label}.mask_replay.output_ids_sha256") == digest_json(output_ids),
        f"{label}.mask_replay: complete transport output IDs/digest mismatch",
    )
    governed = _parity_id_list(
        value.get("governed_output_token_ids"), f"{label}.mask_replay.governed_output_token_ids"
    )
    _require(
        _sha(value.get("governed_output_ids_sha256"), f"{label}.mask_replay.governed_output_ids_sha256")
        == digest_json(governed),
        f"{label}.mask_replay: canonical governed output IDs digest mismatch",
    )
    scope = value.get("scope")
    prefix_record = value.get("reasoning_prefix")
    if scope == "FULL_OUTPUT":
        _require(
            prefix_record is None and governed == output_ids,
            f"{label}.mask_replay: FULL_OUTPUT must govern every output token without a prefix",
        )
        prefix_ids = []
    else:
        _require(
            scope == "REASONING_PREFIX_THEN_BODY" and feature == "F6"
            and isinstance(prefix_record, dict)
            and set(prefix_record) == {"status", "reason", "token_ids", "token_ids_sha256", "native_mixed_equal"}
            and prefix_record.get("status") == "PASS"
            and prefix_record.get("reason") == "BODY_ONLY_GRAMMAR_ENABLE_IN_REASONING_FALSE"
            and prefix_record.get("native_mixed_equal") is True,
            f"{label}.mask_replay: invalid reasoning-prefix stage",
        )
        prefix_ids = _parity_id_list(
            prefix_record.get("token_ids"), f"{label}.mask_replay.reasoning_prefix.token_ids", nonempty=True
        )
        _require(
            _sha(prefix_record.get("token_ids_sha256"), f"{label}.mask_replay.reasoning_prefix.token_ids_sha256")
            == digest_json(prefix_ids),
            f"{label}.mask_replay: reasoning-prefix digest mismatch",
        )
    for side in ("native", "mixed"):
        for mode in ("nonstream", "stream"):
            transport = transports[side][mode]
            _require(
                transport["output_token_ids"] == prefix_ids + governed
                and transport["token_ids"] == prefix_ids + governed + transport["excluded_terminal_token_ids"],
                f"{label}.mask_replay: {side} {mode} prefix/governed/terminal decomposition mismatch",
            )
    steps = value.get("steps")
    _require(
        isinstance(steps, list) and len(steps) == len(governed) + 1,
        f"{label}.mask_replay: expected exactly len(governed output IDs)+1 steps",
    )
    base_fields = {"index", "selected_token", "native_mask_sha256", "mixed_mask_sha256", "masks_equal"}
    real_fields = base_fields | {"native_selected_allowed", "mixed_selected_allowed", "native_consumed", "mixed_consumed"}
    for index, step in enumerate(steps):
        step_label = f"{label}.mask_replay.steps[{index}]"
        real = index < len(governed)
        _require(
            isinstance(step, dict) and set(step) == (real_fields if real else base_fields)
            and type(step.get("index")) is int and step["index"] == index,
            f"{step_label}: fields/index mismatch",
        )
        expected = governed[index] if real else None
        _require(
            step.get("selected_token") == expected
            and (type(step.get("selected_token")) is int if real else step.get("selected_token") is None)
            and step.get("masks_equal") is True
            and _sha(step.get("native_mask_sha256"), f"{step_label}.native_mask_sha256")
            == _sha(step.get("mixed_mask_sha256"), f"{step_label}.mixed_mask_sha256"),
            f"{step_label}: selected-token/mask parity mismatch",
        )
        if real:
            _require(
                all(step.get(key) is True for key in real_fields - base_fields),
                f"{step_label}: actual selected token was not allowed/consumed on both sides",
            )
    native_final = value.get("final_native_accepting")
    mixed_final = value.get("final_mixed_accepting")
    _require(
        value.get("all_masks_equal") is True
        and value.get("all_real_tokens_consumed") is True
        and type(native_final) is bool and type(mixed_final) is bool
        and native_final == mixed_final and value.get("final_state_equal") is True,
        f"{label}.mask_replay: aggregate/final-state parity mismatch",
    )


def _validate_speculative_stats(value: object, feature: str, label: str) -> None:
    _require(isinstance(value, dict), f"{label}.speculative_stats: expected object")
    status = value.get("status")
    if feature not in {"F6", "F8"}:
        _require(status == "NOT_APPLICABLE", f"{label}.speculative_stats: unexpected speculative acceptance evidence")
        return
    fields = {"status", "source", "synthetic", "native", "mixed", "exact_equal", "accepted_zero_allowed"}
    _require(
        set(value) == fields and status == "PASS"
        and value.get("source") == "real_http_metrics_only"
        and value.get("synthetic") is False and value.get("exact_equal") is True
        and value.get("accepted_zero_allowed") is True,
        f"{label}.speculative_stats: real/source/exact-parity flags mismatch",
    )
    native = value.get("native")
    mixed = value.get("mixed")
    counters = {"drafts", "draft_tokens", "accepted_tokens", "rejected_tokens"}
    for side, stats in (("native", native), ("mixed", mixed)):
        _require(
            isinstance(stats, dict) and set(stats) == counters
            and all(type(stats[key]) is int and stats[key] >= 0 for key in counters)
            and stats["accepted_tokens"] <= stats["draft_tokens"]
            and stats["rejected_tokens"] == stats["draft_tokens"] - stats["accepted_tokens"],
            f"{label}.speculative_stats.{side}: invalid real HTTP counters",
        )
    _require(native == mixed, f"{label}.speculative_stats: native/mixed counters differ")


def _validate_f7_operational(report: dict, label: str) -> None:
    operational = report.get("operational")
    _require(isinstance(operational, dict), f"{label}: missing F7 operational evidence")
    abort = operational.get("abort")
    timeout = operational.get("timeout")
    post = operational.get("post_recovery")
    _require(
        isinstance(abort, dict) and abort.get("first_token_observed") is True
        and isinstance(abort.get("payload"), dict) and "model" not in abort["payload"]
        and isinstance(abort.get("native_abort_log_lines"), list)
        and bool(abort["native_abort_log_lines"])
        and all(isinstance(line, str) and line for line in abort["native_abort_log_lines"]),
        f"{label}.operational.abort: token/abort evidence missing",
    )
    _require(
        isinstance(timeout, dict) and timeout.get("client") is True and timeout.get("native") is False,
        f"{label}.operational.timeout: client/native classification mismatch",
    )
    _require(
        isinstance(post, dict) and post.get("status") == "PASS"
        and post.get("after_abort") is True and post.get("after_timeout") is True
        and isinstance(post.get("cases"), list) and bool(post["cases"])
        and all(isinstance(case, dict) and case.get("status") == "PASS" for case in post["cases"]),
        f"{label}.operational.post_recovery: recovery evidence mismatch",
    )
    gauges = operational.get("gauges")
    _require(isinstance(gauges, dict), f"{label}.operational.gauges: missing gauges")
    for name in ("baseline", "after_abort", "after_timeout", "final"):
        current = gauges.get(name)
        _require(
            isinstance(current, dict)
            and type(current.get("active")) is int and current["active"] == 0
            and type(current.get("waiting")) is int and current["waiting"] == 0,
            f"{label}.operational.gauges.{name}: not idle",
        )
    peaks = operational.get("peaks")
    _require(
        isinstance(peaks, dict) and type(peaks.get("active")) is int and peaks["active"] >= 2,
        f"{label}.operational: no real concurrency observed",
    )
    assertions = report.get("assertions")
    _require(isinstance(assertions, dict), f"{label}: missing F7 operational assertions")
    for field in ("operational_idle_checks", "plaintext_absent_from_service_log"):
        _require(assertions.get(field) is True, f"{label}: operational assertion {field} is not true")


def _load_stop_reason_inverse_permutation(
    path_value: object, expected_file_sha256: object, label: str
) -> tuple[bytes, str]:
    _require(
        isinstance(path_value, (str, Path)) and bool(str(path_value)),
        f"{label}: trusted byte-permutation path is required",
    )
    path = Path(path_value).resolve(strict=False)
    try:
        actual_sha = sha256_file(path)
    except OSError as error:
        raise AcceptanceError(f"{label}: trusted byte-permutation file unavailable: {error}") from error
    if expected_file_sha256 is not None:
        _require(
            actual_sha == _sha(expected_file_sha256, f"{label}.expected_permutation_table_sha256"),
            f"{label}: trusted table differs from inventory-pinned file",
        )
    document = _load_object(path)
    _require(
        set(document) == {"format", "profile_id", "artifact_sha256", "table_base64"}
        and document.get("format") == "trusted-byte-permutation-v1"
        and isinstance(document.get("table_base64"), str),
        f"{label}: trusted byte-permutation document mismatch",
    )
    try:
        table = base64.b64decode(document["table_base64"], validate=True)
    except (ValueError, TypeError) as error:
        raise AcceptanceError(f"{label}: invalid trusted permutation base64") from error
    _require(
        len(table) == 256 and len(set(table)) == 256,
        f"{label}: trusted table is not a 256-byte permutation",
    )
    inverse = bytearray(256)
    for original, mapped in enumerate(table):
        inverse[mapped] = original
    return bytes(inverse), actual_sha


def _validate_f4_stop_reason_restoration(
    case: dict, transports: dict[str, dict[str, dict]], trusted_map_path: object,
    expected_map_sha256: object, label: str,
) -> None:
    _require(
        "transport_stop_reason" not in case and "restored_stop_reason" not in case,
        f"{label}: legacy flat stop-restoration fields are forbidden",
    )
    inverse = None
    actual_map_sha = None
    fields = {
        "schema", "applies", "transport_stop_reason", "carrier_bytes_hex",
        "permutation_table_sha256", "native_bytes_hex", "native_text",
    }
    for mode, container_name in (
        ("nonstream", "restoration_audit"), ("stream", "stream_restoration_audit")
    ):
        audit_label = f"{label}.{container_name}.stop_reason_restoration"
        container = case.get(container_name)
        _require(isinstance(container, dict), f"{audit_label}: missing audit container")
        audit = container.get("stop_reason_restoration")
        _require(
            isinstance(audit, dict) and set(audit) == fields
            and audit.get("schema") == "scheme3-stop-reason-restoration-v1"
            and type(audit.get("applies")) is bool,
            f"{audit_label}: schema/exact fields mismatch",
        )
        raw = audit.get("transport_stop_reason")
        restored = transports["mixed"][mode]["stop_reason"]
        native = transports["native"][mode]["stop_reason"]
        _require(
            raw is None or type(raw) is int or isinstance(raw, str),
            f"{audit_label}: raw transport stop reason has invalid type",
        )
        if not audit["applies"]:
            _require(
                (raw is None or type(raw) is int) and raw == restored and restored == native
                and all(audit.get(key) is None for key in (
                    "carrier_bytes_hex", "permutation_table_sha256", "native_bytes_hex", "native_text"
                )),
                f"{audit_label}: int/null restoration must be an exact no-op",
            )
            continue
        _require(
            isinstance(raw, str) and bool(raw),
            f"{audit_label}: string restoration requires a nonempty raw carrier",
        )
        _require(
            all(0xE000 <= ord(character) <= 0xE0FF for character in raw),
            f"{audit_label}: raw stop reason is not a strict PUA byte carrier",
        )
        carrier_bytes = bytes(ord(character) - 0xE000 for character in raw)
        _require(
            _parity_hex(audit.get("carrier_bytes_hex"), f"{audit_label}.carrier_bytes_hex")
            == carrier_bytes,
            f"{audit_label}: raw carrier bytes mismatch",
        )
        if inverse is None:
            inverse, actual_map_sha = _load_stop_reason_inverse_permutation(
                trusted_map_path, expected_map_sha256, audit_label
            )
        _require(
            _sha(audit.get("permutation_table_sha256"), f"{audit_label}.permutation_table_sha256")
            == actual_map_sha,
            f"{audit_label}: trusted permutation raw-file SHA mismatch",
        )
        native_bytes = carrier_bytes.translate(inverse)
        try:
            native_text = native_bytes.decode("utf-8", errors="strict")
        except UnicodeDecodeError as error:
            raise AcceptanceError(f"{audit_label}: inverse bytes are not strict UTF-8") from error
        _require(
            _parity_hex(audit.get("native_bytes_hex"), f"{audit_label}.native_bytes_hex") == native_bytes
            and audit.get("native_text") == native_text
            and restored == native_text and native == native_text,
            f"{audit_label}: restored bytes/text or native/mixed transport mismatch",
        )


def _validate_parity_case(case: dict, feature: str, backend: str, label: str, *,
                          trusted_map_path=None, expected_map_sha256=None) -> None:
    _require(
        isinstance(case, dict)
        and case.get("status") == "PASS"
        and case.get("acceptance_basis") == PARITY_BASIS
        and case.get("semantic_diagnostic_only") is True,
        f"{label}: case status/acceptance basis mismatch",
    )
    name = case.get("name")
    _require(isinstance(name, str) and bool(name), f"{label}: invalid case name")
    grammar = case.get("grammar_constraint")
    _require(
        isinstance(grammar, dict) and set(grammar) == {"constrained", "kind", "mixed_handle"}
        and type(grammar.get("constrained")) is bool,
        f"{label}.grammar_constraint: shape mismatch",
    )
    if grammar["constrained"]:
        prefix = "mgram_" if backend == "xgrammar" else "lgram_"
        handle = grammar.get("mixed_handle")
        _require(
            isinstance(grammar.get("kind"), str) and bool(grammar["kind"])
            and isinstance(handle, str) and handle.startswith(prefix)
            and re.fullmatch(r"[0-9a-f]{64}", handle.removeprefix(prefix)) is not None,
            f"{label}.grammar_constraint: invalid constrained kind/handle",
        )
    else:
        _require(
            grammar.get("kind") is None and grammar.get("mixed_handle") is None,
            f"{label}.grammar_constraint: unconstrained kind/handle must be null",
        )
    if feature == "F2":
        _require(grammar["constrained"] is (name != "text"), f"{label}: F2 constraint coverage mismatch")
        if name != "text":
            _require(grammar["kind"] == name, f"{label}: F2 kind/name mismatch")
    if feature == "F3":
        _require(grammar["constrained"] is (name != "none"), f"{label}: F3 constraint coverage mismatch")
    transports = _parity_transports(case, label)
    parity = case["parity"]
    observations = [transports[side][mode] for side in ("native", "mixed") for mode in ("nonstream", "stream")]
    output_ids = observations[0]["output_token_ids"]
    def equal(key):
        return all(observation[key] == observations[0][key] for observation in observations[1:])
    def stream_equal(side):
        pair = transports[side]
        keys = (
            "prompt_token_ids", "token_ids", "output_token_ids", "excluded_terminal_token_ids",
            "native_output_bytes_hex", "stock_text", "finish_reason", "stop_reason", "extension_options",
        )
        return all(pair["nonstream"][key] == pair["stream"][key] for key in keys) and all(
            pair["nonstream"]["request_options"][key] == pair["stream"]["request_options"][key]
            for key in COMMON_REQUEST_FIELDS[:-1]
        )
    extensions_valid = _request_extensions_valid(
        feature, name, grammar, transports, case.get("request_extensions"), backend, label
    )
    expected_checks = {
        "common_request_options_equal": _common_request_options_equal(transports),
        "request_extensions_valid": extensions_valid,
        "transport_complete": all(item["transport_complete"] is True for item in observations),
        "prompt_ids_equal": equal("prompt_token_ids"),
        "full_token_ids_equal": equal("token_ids"),
        "output_token_ids_equal": equal("output_token_ids"),
        "terminal_exclusions_equal": equal("excluded_terminal_token_ids"),
        "native_bytes_equal": equal("native_output_bytes_hex"),
        "stock_text_equal": equal("stock_text"),
        "finish_reason_equal": equal("finish_reason"),
        "stop_reason_equal": equal("stop_reason"),
        "native_nonstream_stream_equal": stream_equal("native"),
        "mixed_nonstream_stream_equal": stream_equal("mixed"),
    }
    checks = parity.get("checks")
    _require(
        isinstance(checks, dict) and set(checks) == set(PARITY_CHECK_FIELDS)
        and all(checks.get(key) is True for key in PARITY_CHECK_FIELDS)
        and checks == expected_checks,
        f"{label}.parity.checks: declared checks differ from recomputed four-way parity",
    )
    diagnostics = parity.get("semantic_diagnostics")
    _require(
        isinstance(diagnostics, dict)
        and set(diagnostics) == {"native_nonstream", "native_stream", "mixed_nonstream", "mixed_stream"}
        and all(isinstance(value, dict) and type(value.get("valid")) is bool for value in diagnostics.values()),
        f"{label}.parity.semantic_diagnostics: expected four diagnostic-only validity records",
    )
    if feature == "F4":
        _validate_f4_stop_reason_restoration(
            case, transports, trusted_map_path, expected_map_sha256, label
        )
    _validate_parity_mask(parity.get("mask_replay"), grammar, transports, feature, backend, label)
    _validate_speculative_stats(parity.get("speculative_stats"), feature, label)


def _validate_fixture_model_identity(report: dict, label: str) -> None:
    identity = report.get("fixture_model_identity")
    _require(
        isinstance(identity, dict)
        and set(identity) == {"schema", "native", "mixed", "common_fixture", "http_model_field_present"}
        and identity.get("schema") == "scheme3-fixture-model-identity-v1",
        f"{label}.fixture_model_identity: schema/shape mismatch",
    )
    common = identity.get("common_fixture")
    _require(
        isinstance(common, dict) and set(common) == {"config_sha256", "model_weights_sha256"}
        and _sha(common.get("config_sha256"), f"{label}.fixture_model_identity.common_fixture.config_sha256")
        == common["config_sha256"]
        and _sha(common.get("model_weights_sha256"), f"{label}.fixture_model_identity.common_fixture.model_weights_sha256")
        == common["model_weights_sha256"],
        f"{label}.fixture_model_identity.common_fixture: shape mismatch",
    )
    for side in ("native", "mixed"):
        record = identity.get(side)
        fields = {"model_path", "served_model_name", "config_sha256", "model_weights_sha256"}
        side_label = f"{label}.fixture_model_identity.{side}"
        _require(isinstance(record, dict) and set(record) == fields, f"{side_label}: fields mismatch")
        model_path = record.get("model_path")
        _require(
            isinstance(model_path, str) and bool(model_path) and Path(model_path).is_absolute()
            and isinstance(record.get("served_model_name"), str) and bool(record["served_model_name"]),
            f"{side_label}: model path/served name must be nonempty",
        )
        config_sha = _sha(record.get("config_sha256"), f"{side_label}.config_sha256")
        weights_sha = _sha(record.get("model_weights_sha256"), f"{side_label}.model_weights_sha256")
        _require(
            config_sha == common["config_sha256"] and weights_sha == common["model_weights_sha256"],
            f"{side_label}: native/mixed/common fixture digests differ",
        )
        try:
            root = Path(model_path).resolve(strict=True)
            actual_config = sha256_file(root / "config.json")
            actual_weights = sha256_file(root / "model.safetensors")
        except OSError as error:
            raise AcceptanceError(f"{side_label}: fixture model files unavailable: {error}") from error
        _require(
            actual_config == config_sha and actual_weights == weights_sha,
            f"{side_label}: actual fixture config/weights SHA mismatch",
        )
    _require(
        identity.get("http_model_field_present") == {"native": False, "mixed": False},
        f"{label}.fixture_model_identity: HTTP model field must be absent on both sides",
    )


def _validate_parity_execution_report(report: dict, feature: str, backend: str, label: str, *,
                                       trusted_map_path=None, expected_map_sha256=None) -> None:
    _require(feature in P5_FEATURES and backend in P5_BACKENDS, f"{label}: invalid feature/backend")
    _validate_fixture_model_identity(report, label)
    _require(
        report.get("format") == "scheme3-eight-features-e2e-v1"
        and report.get("parity_schema") == PARITY_SCHEMA
        and report.get("acceptance_basis") == PARITY_BASIS
        and report.get("semantic_diagnostic_only") is True
        and report.get("feature") == P5_FEATURE_NAMES[feature]
        and report.get("p5_feature") == feature
        and report.get("grammar_backend") == backend
        and report.get("grammar_backend_effect")
        == ("backend_independent_runtime_repetition" if feature in {"F1", "F4", "F7"} else "selected")
        and report.get("status") == "PASS"
        and report.get("real_model_execution") is True
        and report.get("model_runner_mocked") is False
        and report.get("sampler_mocked") is False
        and report.get("native_architecture_or_model_quality_claims") is False,
        f"{label}: parity report identity/execution scope mismatch",
    )
    if feature == "F8":
        _require(report.get("real_mtp_head") is False, f"{label}: F8 must not claim a real MTP head")
    cases = report.get("cases")
    _require(
        isinstance(cases, list) and bool(cases) and all(isinstance(case, dict) for case in cases),
        f"{label}: real parity cases are missing",
    )
    names = [case.get("name") for case in cases]
    _require(
        all(isinstance(name, str) and name for name in names) and len(set(names)) == len(names),
        f"{label}: duplicate or invalid case names",
    )
    if feature in {"F2", "F3"}:
        expected = F2_CASE_NAMES if feature == "F2" else F3_CASE_NAMES
        _require(tuple(names) == expected, f"{label}: exact case set/order mismatch")
    for case, name in zip(cases, names):
        _validate_parity_case(
            case, feature, backend, f"{label}.cases[{name}]",
            trusted_map_path=trusted_map_path, expected_map_sha256=expected_map_sha256,
        )
    if feature == "F7":
        _validate_f7_operational(report, label)


def _validate_f2_execution_report(report: dict, backend: str, label: str) -> None:
    _validate_parity_execution_report(report, "F2", backend, label)


def _validate_f3_execution_report(report: dict, backend: str, label: str) -> None:
    _validate_parity_execution_report(report, "F3", backend, label)


def _p5_observed_cell(manifest, key, result, p5_output, current_sources, excluded) -> dict:
    alias, backend, feature = key
    profile = manifest.by_alias(alias)
    label = f"P5 {alias}/{backend}/{feature}"
    _require(result.get("canonical_profile") == profile.canonical_profile, f"{label}: canonical profile mismatch")
    _require(type(result.get("attempt")) is int and result["attempt"] >= 1, f"{label}: invalid attempt")
    attempt = p5_output / "cells" / alias / backend / feature / "attempts" / f"{result['attempt']:04d}"
    command = _load_object(attempt / "command.json")
    _validate_p5_command(manifest, profile, key, result, command, attempt, current_sources)
    files = result.get("files_sha256")
    _require(isinstance(files, dict), f"{label}: files_sha256 must be an object")
    required = {"command.json", "driver.log"}
    if result["status"] == "PASS":
        required.add("work/report.json")
    _require(required <= set(files), f"{label}: required evidence hashes are missing")
    cell_path = attempt / "cell.json"
    evidence = [_evidence(cell_path, sha256_file(cell_path), excluded, f"{label} cell")]
    for name, expected in sorted(files.items()):
        _require(isinstance(name, str), f"{label}: evidence filename must be a string")
        relative = PurePosixPath(name)
        _require(
            name
            and not relative.is_absolute()
            and ".." not in relative.parts
            and relative.as_posix() == name,
            f"{label}: noncanonical evidence filename {name!r}",
        )
        evidence.append(_evidence(attempt / relative, expected, excluded, f"{label} {name}"))
    if result["status"] == "PASS":
        report = _load_object(attempt / "work/report.json")
        _require(
            report.get("profile") == profile.canonical_profile,
            f"{label}: parity report canonical profile mismatch",
        )
        _validate_parity_execution_report(
            report, feature, backend, label, trusted_map_path=profile.trusted_map,
            expected_map_sha256=profile.inventory_entry["trusted_bundle"]["byte_permutation_file_sha256"],
        )
    return {
        "profile": alias,
        "canonical_profile": profile.canonical_profile,
        "backend": backend,
        "feature": feature,
        "status": result["status"],
        "origin": "P5",
        "attempt": result["attempt"],
        "evidence": evidence,
        "http_evidence_fabricated": False,
    }


def _collect_p5_attempts_for_acceptance(output: Path):
    """Read every P5 attempt strictly while localizing damage to ERROR.

    Any damaged attempt poisons its cell; an older or newer valid attempt cannot
    hide the damage or resurrect a PASS result.
    """
    latest = {}
    errors = {}
    last_attempt = {}
    cells = output / "cells"
    if not cells.exists():
        return latest, errors
    for result_path in sorted(cells.glob("*/*/*/attempts/*/cell.json")):
        attempt = result_path.parent
        relative = result_path.relative_to(cells)
        path_key = tuple(relative.parts[:3])
        number = None
        try:
            number = p5_runner._attempt_number(attempt)
            if path_key in last_attempt and last_attempt[path_key] >= number:
                raise AcceptanceError(f"out-of-order or duplicate attempts for {path_key}")
            last_attempt[path_key] = number
            result = _load_object(result_path)
            if result.get("schema") != p5_runner.CELL_SCHEMA:
                raise AcceptanceError(f"cell schema mismatch: {result_path}")
            key = (result.get("profile_alias"), result.get("backend"), result.get("feature"))
            expected = attempt.parent.parent
            if expected != cells / key[0] / key[1] / key[2]:
                raise AcceptanceError(f"cell key/path mismatch: {result_path}")
            if result.get("attempt") != number or result.get("status") not in {"PASS", "FAILED"}:
                raise AcceptanceError(f"invalid attempt/result status: {result_path}")
            for name, expected_sha in result.get("files_sha256", {}).items():
                evidence_path = attempt / name
                if not evidence_path.is_file() or sha256_file(evidence_path) != expected_sha:
                    raise AcceptanceError(f"cell evidence checksum mismatch: {result_path}: {name}")
            command = _load_object(attempt / "command.json")
            if command.get("argv") != result.get("argv"):
                raise AcceptanceError(f"command/result argv mismatch: {result_path}")
            if result["status"] == "PASS":
                report = _load_object(attempt / "work/report.json")
                if (
                    report.get("status") != "PASS"
                    or report.get("profile") != result.get("canonical_profile")
                    or report.get("p5_feature") != key[2]
                    or report.get("grammar_backend") != key[1]
                ):
                    raise AcceptanceError(f"PASS cell lacks matching real driver report: {result_path}")
            latest[key] = result
        except (AcceptanceError, OSError, ValueError, KeyError, TypeError, IndexError) as error:
            errors[path_key] = (number, error)
    return latest, errors


def _empty_cell(alias: str, canonical: str, backend: str, feature: str, origin: str) -> dict:
    return {
        "profile": alias,
        "canonical_profile": canonical,
        "backend": backend,
        "feature": feature,
        "status": "INCOMPLETE",
        "origin": origin,
        "attempt": None,
        "evidence": [],
        "reason": "execution result or required evidence is missing",
        "http_evidence_fabricated": False,
    }


def _error_cell(alias, canonical, backend, feature, origin, attempt, error) -> dict:
    return {
        "profile": alias, "canonical_profile": canonical, "backend": backend,
        "feature": feature, "status": "ERROR", "origin": origin, "attempt": attempt,
        "evidence": [], "validation_error": f"{type(error).__name__}: {error}",
        "http_evidence_fabricated": False,
    }


def _freeze_reference(value: object, label: str) -> dict:
    _require(
        isinstance(value, dict) and set(value) == {"id", "path", "sha256"},
        f"{label}: expected exactly id/path/sha256",
    )
    _require(
        isinstance(value["id"], str) and bool(value["id"]),
        f"{label}.id: expected nonempty freeze id",
    )
    return {
        "id": value["id"],
        "path": str(_input_path(value["path"], f"{label}.path")),
        "sha256": _sha(value["sha256"], f"{label}.sha256"),
    }


def _freeze_source_path(name: object) -> tuple[str, Path]:
    _require(isinstance(name, str) and bool(name), "freeze source name must be a nonempty string")
    relative = PurePosixPath(name)
    _require(
        relative.as_posix() == name and "\\" not in name,
        f"freeze source path is not canonical POSIX: {name!r}",
    )
    if name.startswith("../vllm/"):
        external_root = "vllm"
        _require(
            relative.parts[:2] == ("..", "vllm") and ".." not in relative.parts[2:],
            f"freeze external source escapes vllm root: {name}",
        )
    elif name.startswith("../llguidance/"):
        external_root = "llguidance"
        _require(
            relative.parts[:2] == ("..", "llguidance") and ".." not in relative.parts[2:],
            f"freeze external source escapes llguidance root: {name}",
        )
    elif name.startswith(("scripts/", "src/mixed_tokenizer/", "tests/")):
        external_root = None
        _require(".." not in relative.parts, f"freeze repository source escapes ROOT: {name}")
    else:
        raise AcceptanceError(f"freeze source is outside the reviewed source roots: {name}")
    path = ROOT / Path(name)
    allowed_root = ROOT / f"../{external_root}" if external_root is not None else ROOT
    resolved = path.resolve(strict=False)
    root = allowed_root.resolve(strict=False)
    _require(
        resolved == root or root in resolved.parents,
        f"freeze source resolves outside its reviewed root: {name}",
    )
    return name, path
def _load_f9_source_freeze(document: dict, excluded: ExclusionPolicy) -> dict:
    reference = _freeze_reference(document.get("source_freeze"), "P4 source_freeze")
    manifest_path = Path(reference["path"])
    record = _evidence(
        manifest_path, reference["sha256"], excluded, "P4 final source-freeze manifest"
    )
    freeze = _load_object(manifest_path)
    _require(
        freeze.get("schema") == P4_SOURCE_FREEZE_SCHEMA
        and freeze.get("id") == reference["id"]
        and isinstance(freeze.get("sources_sha256"), dict),
        "P4 source-freeze manifest schema/id/sources mismatch",
    )
    declared = freeze["sources_sha256"]
    _require(
        F9_REQUIRED_FREEZE_SOURCES <= set(declared),
        "P4 source-freeze manifest lacks shared/worker/model-harness sources",
    )
    current = {}
    for raw_name, expected in declared.items():
        name, path = _freeze_source_path(raw_name)
        expected_sha = _sha(expected, f"source_freeze.sources_sha256.{name}")
        try:
            resolved = path.resolve(strict=True)
            _require(resolved.is_file(), f"freeze source is not a file: {name}")
            actual = sha256_file(resolved)
        except OSError as error:
            raise AcceptanceError(f"freeze source unavailable: {name}: {error}") from error
        _require(actual == expected_sha, f"current source SHA mismatch for frozen source: {name}")
        current[name] = actual
    return {
        "id": reference["id"],
        "path": record["path"],
        "sha256": record["sha256"],
        "identity": _path_identity(manifest_path),
        "sources_sha256": current,
    }


def _validate_execution_cell_report(
    manifest,
    summary_cell: dict,
    report_record: dict,
    model_evidence: dict,
    freeze: dict,
    key: tuple[str, str, str],
) -> None:
    alias, backend, _ = key
    label = f"P4 {alias}/{backend}/F9 execution report"
    _require(
        report_record["path"] != model_evidence["path"],
        f"{label}: cell_report must not be the model-level aggregate report",
    )
    model_report = _load_object(Path(model_evidence["path"]))
    _require(
        model_report.get("status") == summary_cell["status"],
        f"{label}: model-total evidence status mismatch",
    )
    report = _load_object(Path(report_record["path"]))
    _require(
        report.get("evidence") == summary_cell["evidence"]
        and report.get("evidence_sha256") == summary_cell["evidence_sha256"]
        and report.get("scope") == summary_cell["scope"]
        and isinstance(report.get("scope"), str)
        and bool(report["scope"]),
        f"{label}: execution evidence/evidence_sha256/scope do not exactly match the summary cell",
    )
    _require(
        report.get("schema") == P4_EXECUTION_CELL_SCHEMA
        and report.get("status") == summary_cell["status"]
        and report.get("profile") in {alias, manifest.by_alias(alias).canonical_profile}
        and report.get("backend") == backend
        and report.get("feature") == "F9",
        f"{label}: schema/status/profile/backend/feature mismatch",
    )
    _require(
        type(summary_cell.get("attempt")) is int
        and type(report.get("attempt")) is int
        and summary_cell["attempt"] >= 1
        and report["attempt"] == summary_cell["attempt"],
        f"{label}: integer attempt mismatch",
    )
    run_dir = _input_path(report.get("run_dir"), f"{label}.run_dir")
    try:
        _require(
            run_dir.resolve(strict=True) == Path(report_record["path"]).parent.resolve(strict=True),
            f"{label}: run_dir does not identify the cell report directory",
        )
    except OSError as error:
        raise AcceptanceError(f"{label}: run_dir unavailable: {error}") from error
    report_freeze = _freeze_reference(report.get("source_freeze"), f"{label}.source_freeze")
    _require(
        report_freeze["id"] == freeze["id"]
        and report_freeze["sha256"] == freeze["sha256"]
        and _path_identity(Path(report_freeze["path"])) == freeze["identity"],
        f"{label}: cell was not bound to the summary's final source freeze",
    )


def _validate_p4_summary(manifest, path: Path, excluded: ExclusionPolicy) -> tuple[dict, dict]:
    summary_record = _evidence(path, sha256_file(path), excluded, "P4 HTTP summary")
    document = _load_object(path)
    _require(
        document.get("schema") == P4_SUMMARY_SCHEMA and isinstance(document.get("cells"), list),
        "P4 HTTP summary must use the v1 schema and a cells list",
    )
    complete = document.get("format") == P4_COMPLETE_EXECUTION_FORMAT
    _require(
        complete or document.get("format") is None,
        "P4 HTTP summary format is neither legacy PASS-only nor complete-execution-v1",
    )
    jobs = {}
    if complete:
        _require(
            len(document["cells"]) == 12 and isinstance(document.get("jobs"), list)
            and len(document["jobs"]) == 12
            and document.get("jobs_sha256") == digest_json(document["jobs"]),
            "P4 complete report requires twelve cells/jobs and canonical jobs digest",
        )
        _require(
            document.get("validation", {}).get("post_inventory_global_errors") == [],
            "P4 post-inventory global freeze/source errors remain a hard failure",
        )
        for index, job in enumerate(document["jobs"]):
            _require(
                isinstance(job, dict)
                and job.get("schema") == "scheme3-nine-model-p4-f9-single-shot-job-v1"
                and job.get("invocation") == 1 and job.get("retry_to_pass") is False,
                f"P4 jobs[{index}]: invalid single-shot job schema/policy",
            )
            key = (job.get("profile"), job.get("backend"), job.get("feature"))
            _require(
                key[0] in MULTIMODAL_ALIASES and key[1] in P5_BACKENDS and key[2] == "F9"
                and key not in jobs,
                f"P4 jobs[{index}]: unexpected/duplicate key {key}",
            )
            jobs[key] = job
    freeze = _load_f9_source_freeze(document, excluded)
    cells = {}
    required_fields = {
        "profile", "backend", "feature", "status", "attempt",
        "evidence", "evidence_sha256", "scope", "cell_report", "cell_report_sha256",
    }
    for index, cell in enumerate(document["cells"]):
        label = f"P4 cells[{index}]"
        _require(
            isinstance(cell, dict)
            and {"profile", "backend", "feature", "status"} <= set(cell),
            f"{label}: missing cell identity fields",
        )
        alias, backend, feature = cell["profile"], cell["backend"], cell["feature"]
        _require(
            all(isinstance(value, str) for value in (alias, backend, feature, cell["status"])),
            f"{label}: profile/backend/feature/status must be strings",
        )
        key = (alias, backend, feature)
        _require(
            alias in MULTIMODAL_ALIASES and backend in P5_BACKENDS and feature == "F9",
            f"{label}: unexpected/non-multimodal cell {key}",
        )
        if key in cells:
            cells[key] = {
                "profile": alias, "backend": backend, "feature": feature,
                "status": "ERROR", "attempt": cell.get("attempt"),
                "validation_error": f"{label}: duplicate cell {key}",
                "source_freeze_id": freeze["id"],
            }
            continue
        try:
            _require(required_fields <= set(cell), f"{label}: incomplete final cell schema")
            if complete:
                job = jobs.get(key)
                _require(job is not None, f"{label}: fixed single-shot job is missing")
                for cell_field, job_field in (
                    ("attempt", "attempt"), ("job_id", "job_id"),
                    ("job_sha256", "job_sha256"), ("cell_report", "expected_cell_report"),
                    ("cell_report_sha256", "cell_report_sha256"),
                ):
                    _require(
                        cell.get(cell_field) == job.get(job_field),
                        f"{label}: {cell_field} differs from fixed job binding",
                    )
                _require(
                    type(cell["attempt"]) is int and cell["attempt"] >= 1
                    and (cell.get("reported_status") is None or isinstance(cell.get("reported_status"), str)),
                    f"{label}: invalid fixed attempt/reported_status",
                )
                report_path = _input_path(cell["cell_report"], f"{label}.cell_report")
                cell["cell_report"] = str(report_path)
                _require(
                    cell.get("final_acceptance_eligible") is (cell["status"] == "PASS"),
                    f"{label}: final_acceptance_eligible mismatch",
                )
            if complete and cell["status"] == "INCOMPLETE":
                _require(
                    isinstance(cell.get("validation_error"), str)
                    and all(cell.get(field) is None for field in (
                        "evidence", "evidence_sha256", "scope", "cell_report_sha256"
                    )),
                    f"{label}: INCOMPLETE requires diagnostic and nullable evidence fields",
                )
            elif complete and cell["status"] == "ERROR":
                _require(
                    isinstance(cell.get("validation_error"), str),
                    f"{label}: ERROR requires its preserved validation_error",
                )
                for field in ("evidence", "scope"):
                    _require(
                        cell.get(field) is None or isinstance(cell[field], str),
                        f"{label}: ERROR {field} must be nullable/string without being read",
                    )
                for field in ("evidence_sha256", "cell_report_sha256"):
                    if cell.get(field) is not None:
                        _sha(cell[field], f"{label}.{field}")
            else:
                _require(
                    cell["status"] in {"PASS", "FAILED", "ERROR"}, f"{label}: invalid status"
                )
                if complete:
                    _require(
                        cell["status"] in {"PASS", "FAILED"}
                        and cell.get("reported_status") == cell["status"]
                        and cell.get("validation_error") is None,
                        f"{label}: complete PASS/FAILED reported status/diagnostic mismatch",
                    )
                evidence_path = _input_path(cell["evidence"], f"{label}.evidence")
                evidence = _evidence(evidence_path, cell["evidence_sha256"], excluded, label)
                report_path = _input_path(cell["cell_report"], f"{label}.cell_report")
                report_record = _evidence(
                    report_path, cell["cell_report_sha256"], excluded, f"{label}.cell_report"
                )
                _validate_execution_cell_report(manifest, cell, report_record, evidence, freeze, key)
        except (AcceptanceError, OSError, ValueError, KeyError, TypeError) as error:
            if isinstance(error, AcceptanceError) and "freeze" in str(error).lower():
                raise
            cells[key] = {
                "profile": alias, "backend": backend, "feature": feature,
                "status": "ERROR", "attempt": cell.get("attempt"),
                "validation_error": f"{type(error).__name__}: {error}",
                "source_freeze_id": freeze["id"],
            }
            if complete:
                cells[key]["reported_status"] = cell.get("reported_status")
                cells[key]["cell_report"] = cell.get("cell_report")
            continue
        normalized = dict(cell)
        if not (complete and cell["status"] in {"ERROR", "INCOMPLETE"}):
            normalized["evidence_record"] = evidence
            normalized["cell_report_record"] = report_record
        normalized["source_freeze_id"] = freeze["id"]
        cells[key] = normalized
    if complete:
        expected = {
            (alias, backend, "F9") for alias in MULTIMODAL_ALIASES for backend in P5_BACKENDS
        }
        _require(set(cells) == expected and len(cells) == 12, "P4 complete report key set is not exactly twelve")
    provenance = {
        "path": summary_record["path"],
        "sha256": summary_record["sha256"],
        "schema": document["schema"],
        "format": document.get("format"),
        "declared_status": document.get("status"),
        "top_level_counters_used_for_acceptance": False,
        "source_freeze": {key: value for key, value in freeze.items() if key != "identity"},
        "execution_cell_schema": P4_EXECUTION_CELL_SCHEMA,
        "cell_validation_errors": sum(
            cell.get("status") == "ERROR" and "validation_error" in cell
            for cell in cells.values()
        ),
    }
    return cells, provenance



def _p4_input_mode(args) -> str:
    summary = getattr(args, "p4_http_summary", None)
    refusal = getattr(args, "p4_gate_refusal", None)
    refusal_sha = getattr(args, "p4_gate_refusal_sha256", None)
    authorization = getattr(args, "launch_authorization", None)
    authorization_sha = getattr(args, "launch_authorization_sha256", None)
    _require(authorization is not None and authorization_sha is not None,
             "launch-authorization path/raw SHA256 trust roots are always required")
    _require((summary is None) != (refusal is None),
             "P4 input requires exactly one XOR branch: HTTP summary or gate refusal")
    if summary is not None:
        _require(refusal_sha is None,
                 "P4 HTTP-summary branch forbids refusal path/raw-SHA arguments")
        return "summary"
    _require(refusal_sha is not None,
             "P4 refusal branch requires refusal path/raw-SHA trust roots")
    return "refusal"


def _validate_summary_launch_authorization(args) -> dict:
    import run_p4_final_f9 as p4_formal
    cli_path = Path(os.path.abspath(os.fspath(args.launch_authorization)))
    expected_sha = _sha(args.launch_authorization_sha256, "--launch-authorization-sha256")
    path, actual_sha = p4_formal._authorized_file(str(cli_path), "summary launch authorization")
    _require(path == cli_path and actual_sha == expected_sha,
             "summary launch authorization raw SHA256/path differs from independent CLI allowlist")
    document = _load_object(path)
    fields = {"schema", "launch_authorized", "independent_final_audit_complete", "candidate",
              "freeze", "reference", "audit_report", "formal_p5_output_root", "formal_f9_output_root"}
    _require(set(document) == fields and document.get("schema") == p4_formal.LAUNCH_AUTHORIZATION_SCHEMA
             and document.get("launch_authorized") is True
             and document.get("independent_final_audit_complete") is True,
             "summary launch authorization exact schema/authorization flags mismatch")
    return {"path": str(path), "sha256": actual_sha}


def _validate_p4_gate_refusal(args, excluded: ExclusionPolicy) -> dict:
    # Lazy import avoids the existing P4 runner's module-level aggregator import.
    import run_p4_final_f9 as p4_formal
    raw_refusal_cli = os.fspath(args.p4_gate_refusal)
    _require(Path(raw_refusal_cli).is_absolute() and os.path.abspath(raw_refusal_cli) == raw_refusal_cli,
             "P4 gate-refusal CLI path must be a canonical absolute path, not a relative alias")
    refusal_cli_path = Path(raw_refusal_cli)
    authorization_cli_path = Path(os.path.abspath(os.fspath(args.launch_authorization)))
    expected_refusal_sha = _sha(args.p4_gate_refusal_sha256, "--p4-gate-refusal-sha256")
    expected_authorization_sha = _sha(args.launch_authorization_sha256, "--launch-authorization-sha256")
    refusal_path, refusal_sha = p4_formal._authorized_file(str(refusal_cli_path), "P4 gate refusal")
    _require(refusal_path == refusal_cli_path and refusal_sha == expected_refusal_sha,
             "P4 gate refusal raw SHA256/path differs from independent CLI allowlist")
    authorization_path, authorization_sha = p4_formal._authorized_file(
        str(authorization_cli_path), "refusal launch authorization")
    _require(authorization_path == authorization_cli_path and authorization_sha == expected_authorization_sha,
             "refusal launch authorization raw SHA256/path differs from independent CLI allowlist")
    refusal = _load_object(refusal_path)
    authorization = _load_object(authorization_path)
    refusal_fields = {
        "schema", "created_utc", "status", "final_acceptance", "candidate", "freeze", "reference",
        "audit_report", "launch_authorization", "p5_aggregate", "terminal_marker",
        "formal_f9_output_root", "error", "log", "executed", "attempted_cells", "jobs",
    }
    _require(set(refusal) == refusal_fields and refusal.get("schema") == P4_GATE_REFUSAL_SCHEMA
             and refusal.get("status") == "REFUSED" and refusal.get("final_acceptance") is False
             and isinstance(refusal.get("created_utc"), str)
             and re.fullmatch(r".*T.*(?:Z|[+-][0-9]{2}:[0-9]{2})", refusal["created_utc"])
             and refusal.get("executed") is False and refusal.get("attempted_cells") == 0
             and type(refusal.get("attempted_cells")) is int and refusal.get("jobs") == [],
             "P4 gate refusal exact schema/status/non-execution fields mismatch")
    authorization_fields = {
        "schema", "launch_authorized", "independent_final_audit_complete", "candidate", "freeze",
        "reference", "audit_report", "formal_p5_output_root", "formal_f9_output_root",
    }
    _require(set(authorization) == authorization_fields
             and authorization.get("schema") == p4_formal.LAUNCH_AUTHORIZATION_SCHEMA
             and authorization.get("launch_authorized") is True
             and authorization.get("independent_final_audit_complete") is True,
             "refusal launch authorization exact schema/authorization flags mismatch")
    expected_authorization_binding = {"path": str(authorization_path), "sha256": authorization_sha}
    _require(refusal["launch_authorization"] == expected_authorization_binding,
             "refusal embedded attestation differs from independently allowlisted authorization")
    for field in ("candidate", "freeze", "reference", "audit_report"):
        _require(refusal[field] == authorization[field], f"refusal/authorization {field} binding mismatch")
    candidate, _, candidate_document = p4_formal._authorization_binding(
        authorization["candidate"], "refusal candidate", with_id=True)
    freeze, _, freeze_document = p4_formal._authorization_binding(authorization["freeze"], "refusal freeze")
    reference, _, reference_document = p4_formal._authorization_binding(authorization["reference"], "refusal reference")
    audit, _, audit_document = p4_formal._authorization_binding(authorization["audit_report"], "refusal audit report")
    _require(freeze_document.get("schema") == P4_SOURCE_FREEZE_SCHEMA
             and freeze_document.get("id") == candidate["id"]
             and freeze_document.get("final_acceptance") is False
             and freeze_document.get("full_support_claimed") is False
             and isinstance(freeze_document.get("sources_sha256"), dict),
             "refusal freeze schema/id/sources/non-acceptance flags mismatch")
    marker_contract = freeze_document.get("terminal_marker")
    _require(isinstance(marker_contract, dict)
             and set(marker_contract) == {"filename", "schema_id", "schema", "validator", "publisher"}
             and marker_contract.get("filename") == "completion-marker-v2.json"
             and marker_contract.get("schema_id") == "scheme3-p5-complete144-terminal-marker-v2",
             "freeze terminal_marker must use the exact nested v2 filename/schema_id contract")
    marker_artifacts = {}
    for field in ("schema", "validator", "publisher"):
        binding = marker_contract[field]
        _require(isinstance(binding, dict) and set(binding) == {"path", "sha256"},
                 f"freeze terminal_marker.{field} binding fields mismatch")
        artifact_path, artifact_sha = p4_formal._authorized_file(
            binding["path"], f"freeze terminal_marker {field}")
        _require(artifact_sha == _sha(binding["sha256"], f"freeze terminal_marker.{field}.sha256"),
                 f"freeze terminal_marker {field} raw SHA256 mismatch")
        marker_artifacts[field] = {"path": str(artifact_path), "sha256": artifact_sha}
    gate_contract = freeze_document.get("p4_gate_refusal")
    _require(isinstance(gate_contract, dict)
             and set(gate_contract) == {"filename", "log_filename", "schema_id", "schema", "example"}
             and gate_contract.get("filename") == "p4-gate-refusal.json"
             and gate_contract.get("log_filename") == "p4-gate-refusal.log"
             and gate_contract.get("schema_id") == P4_GATE_REFUSAL_SCHEMA
             and refusal_path.name == gate_contract["filename"],
             "freeze p4_gate_refusal nested filename/schema contract mismatch")
    raw_owner_root = freeze_document.get("formal_orchestration_output_root")
    _require(isinstance(raw_owner_root, str) and bool(raw_owner_root)
             and Path(raw_owner_root).is_absolute()
             and os.path.abspath(raw_owner_root) == raw_owner_root,
             "freeze formal_orchestration_output_root must be canonical absolute")
    expected_owner_root = p4_formal._existing_formal_root(
        raw_owner_root, "freeze formal orchestration output root")
    _require(str(expected_owner_root) == raw_owner_root
             and refusal_path == expected_owner_root / gate_contract["filename"],
             "refusal path must exactly equal freeze owner root plus contract filename")
    gate_artifacts = {}
    for field in ("schema", "example"):
        binding = gate_contract[field]
        _require(isinstance(binding, dict) and set(binding) == {"path", "sha256"},
                 f"freeze p4_gate_refusal.{field} binding fields mismatch")
        artifact_path, artifact_sha = p4_formal._authorized_file(
            binding["path"], f"freeze p4_gate_refusal {field}")
        _require(artifact_sha == _sha(binding["sha256"], f"freeze p4_gate_refusal.{field}.sha256"),
                 f"freeze p4_gate_refusal {field} raw SHA256 mismatch")
        gate_artifacts[field] = {"path": str(artifact_path), "sha256": artifact_sha}
    gate_schema = _load_object(Path(gate_artifacts["schema"]["path"]))
    _require(gate_schema.get("$id") == "urn:scheme3:p4-gate-refusal:v1"
             and gate_schema.get("properties", {}).get("schema", {}).get("const") == P4_GATE_REFUSAL_SCHEMA,
             "freeze-bound refusal schema ID/content mismatch")
    import jsonschema
    jsonschema.Draft202012Validator.check_schema(gate_schema)
    jsonschema.Draft202012Validator(gate_schema, format_checker=jsonschema.FormatChecker()).validate(refusal)
    schema_document = _load_object(Path(marker_artifacts["schema"]["path"]))
    _require(schema_document.get("$schema") == "https://json-schema.org/draft/2020-12/schema"
             and schema_document.get("title") == marker_contract["schema_id"]
             and schema_document.get("properties", {}).get("schema", {}).get("const")
             == marker_contract["schema_id"],
             "freeze-bound marker schema ID/content mismatch")
    jsonschema.Draft202012Validator.check_schema(schema_document)
    validator_path = Path(marker_artifacts["validator"]["path"])
    spec = importlib.util.spec_from_file_location(
        f"scheme3_marker_validator_{marker_artifacts['validator']['sha256']}", validator_path)
    _require(spec is not None and spec.loader is not None, "cannot load freeze-bound marker validator")
    marker_validator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(marker_validator)
    _require(marker_validator.MARKER_FILENAME == marker_contract["filename"]
             and marker_validator.MARKER_SCHEMA == marker_contract["schema_id"],
             "freeze-bound validator filename/schema constants mismatch")
    expected_reference = {"id": candidate["id"], "path": freeze["path"], "sha256": freeze["sha256"]}
    _load_f9_source_freeze({"source_freeze": expected_reference}, excluded)
    _require(reference_document == expected_reference and candidate_document.get("id") == candidate["id"]
             and candidate_document.get("source_freeze") == expected_reference
             and candidate_document.get("prepublished_reference_sha256") == reference["sha256"],
             "refusal candidate/freeze/reference chain mismatch")
    for field in ("independent_final_audit_complete", "final_acceptance", "full_support_claimed",
                  "formal144_started", "f9_started"):
        _require(candidate_document.get(field) is False,
                 f"refusal candidate pre-audit {field} must remain false")
    _require(audit_document.get("schema") == "independent-candidate-audit-v1"
             and audit_document.get("audit_passed") is True
             and audit_document.get("material_failure_count") == 0
             and type(audit_document.get("material_failure_count")) is int
             and audit_document.get("candidate_final_acceptance") is False
             and audit_document.get("candidate_full_support_claimed") is False
             and audit_document.get("real_model_formal_or_f9_execution_performed") is False
             and audit_document.get("errors") == [] and audit_document.get("candidate_id") == candidate["id"],
             "refusal independent audit PASS/non-execution/candidate binding mismatch")
    audit_inputs = audit_document.get("input_sha256")
    _require(isinstance(audit_inputs, dict) and set(audit_inputs) == {"candidate", "freeze", "reference"}
             and audit_inputs == {"candidate": candidate["sha256"], "freeze": freeze["sha256"],
                                  "reference": reference["sha256"]},
             "refusal audit candidate/freeze/reference raw hashes mismatch")
    checks = audit_document.get("checks")
    _require(isinstance(checks, list) and bool(checks)
             and all(isinstance(check, dict)
                     and (check.get("material") is not True or check.get("status") == "PASS") for check in checks)
             and sum(check.get("id") == "formal_roots_and_attestation_absent_before_audit"
                     and check.get("material") is True and check.get("status") == "PASS" for check in checks) == 1,
             "refusal independent audit material/sequencing checks mismatch")
    p5_root = p4_formal._existing_formal_root(
        authorization["formal_p5_output_root"], "refusal authorized formal P5 root")
    f9_root = p4_formal._fresh_formal_root(
        authorization["formal_f9_output_root"], "refusal authorized formal F9 root")
    _require(str(p5_root) != f9_root and freeze_document.get("formal_p5_output_root") == str(p5_root)
             and freeze_document.get("formal_f9_output_root") == f9_root,
             "refusal authorization/freeze formal root mismatch")
    for forbidden_root in (Path(p5_root), Path(f9_root)):
        _require(
            expected_owner_root != forbidden_root
            and forbidden_root not in expected_owner_root.parents
            and expected_owner_root not in forbidden_root.parents,
            "freeze owner orchestration root and refusal/log must be disjoint from P5/F9 roots",
        )
    f9_record = refusal["formal_f9_output_root"]
    _require(isinstance(f9_record, dict) and set(f9_record) == {"path", "lexists"}
             and f9_record.get("path") == f9_root and f9_record.get("lexists") is False
             and not os.path.lexists(f9_root),
             "refusal F9 root must match authorization and remain lexists=false")
    aggregate_binding, aggregate_path, aggregate_document = p4_formal._authorization_binding(
        refusal["p5_aggregate"], "refusal P5 aggregate")
    _require(aggregate_path == p5_root / "aggregates" / "aggregate-0001.json"
             and aggregate_document.get("schema") == "scheme3-nine-model-p5-text-matrix-v1"
             and aggregate_document.get("status") in {"PASS", "FAILED"}
             and aggregate_document.get("expected_cells") == 144
             and type(aggregate_document.get("expected_cells")) is int
             and aggregate_document.get("observed_cells") == 144
             and type(aggregate_document.get("observed_cells")) is int
             and aggregate_document.get("missing_cells") == []
             and aggregate_document.get("source_sha256") == freeze_document.get("source62_sha256")
             and aggregate_document.get("source_sha256_after") == freeze_document.get("source62_sha256"),
             "refusal P5 aggregate path/raw schema/count/source binding mismatch")
    marker = refusal["terminal_marker"]
    _require(isinstance(marker, dict) and set(marker) == {"path", "sha256", "exists"}
             and marker.get("path") == str(p5_root / marker_contract["filename"])
             and type(marker.get("exists")) is bool
             and marker["exists"] == os.path.lexists(marker["path"]),
             "refusal terminal-marker exact fields/path/exists mismatch")
    error = refusal["error"]
    _require(isinstance(error, dict) and set(error) == {"code", "stage", "message"}
             and error.get("code") in {"P5_MARKER_MISSING", "P5_MARKER_INVALID"}
             and error.get("stage") == "P5_TERMINAL_MARKER"
             and isinstance(error.get("message"), str) and bool(error["message"]),
             "refusal terminal-marker error object mismatch")
    if error["code"] == "P5_MARKER_MISSING":
        _require(marker["exists"] is False and marker["sha256"] is None
                 and not os.path.lexists(marker["path"]),
                 "P5_MARKER_MISSING requires actual lexists=false and null SHA")
        marker_binding = {"path": marker["path"], "sha256": None, "exists": False}
    else:
        _require(marker["exists"] is True and marker["sha256"] is not None,
                 "P5_MARKER_INVALID requires an existing hashed marker")
        marker_path, marker_sha = p4_formal._authorized_file(marker["path"], "refusal invalid P5 marker")
        _require(marker_sha == _sha(marker["sha256"], "refusal marker.sha256"),
                 "refusal invalid-marker raw SHA256 mismatch")
        marker_binding = {"path": str(marker_path), "sha256": marker_sha, "exists": True}
    try:
        marker_validator.load_and_validate_completion_marker(
            marker["path"], marker_artifacts["schema"]["path"])
    except Exception as marker_error:
        shared_marker_error = f"{type(marker_error).__name__}: {marker_error}"
    else:
        raise AcceptanceError("freeze-bound shared P5 validator unexpectedly accepted marker; refusal is invalid")
    _require(isinstance(refusal["log"], dict) and set(refusal["log"]) == {"path", "sha256"},
             "refusal log binding fields mismatch")
    raw_log_path = refusal["log"]["path"]
    _require(isinstance(raw_log_path, str) and Path(raw_log_path).is_absolute()
             and os.path.abspath(raw_log_path) == raw_log_path,
             "refusal log path must be canonical absolute, not a relative alias")
    log_path, log_sha = p4_formal._authorized_file(raw_log_path, "refusal log")
    _require(log_sha == _sha(refusal["log"]["sha256"], "refusal log.sha256") and log_path.stat().st_size > 0,
             "refusal log raw SHA256 mismatch or empty log")
    owner_root = expected_owner_root
    _require(refusal_path == expected_owner_root / gate_contract["filename"]
             and log_path == expected_owner_root / gate_contract["log_filename"],
             "refusal/log paths must exactly equal freeze owner-root contract paths")
    return {
        "schema": P4_GATE_REFUSAL_SCHEMA, "path": str(refusal_path), "sha256": refusal_sha,
        "launch_authorization": expected_authorization_binding, "candidate": candidate,
        "freeze": freeze, "reference": reference, "audit_report": audit,
        "p5_aggregate": aggregate_binding, "terminal_marker": marker_binding,
        "terminal_marker_contract": {
            "filename": marker_contract["filename"], "schema_id": marker_contract["schema_id"],
            **marker_artifacts,
        },
        "p4_gate_refusal_contract": {
            "filename": gate_contract["filename"], "log_filename": gate_contract["log_filename"],
            "schema_id": gate_contract["schema_id"], **gate_artifacts,
        },
        "shared_p5_validator_rejected_marker": True, "shared_p5_validator_error": shared_marker_error,
        "formal_f9_output_root": {"path": f9_root, "lexists": False}, "error": error,
        "log": {"path": str(log_path), "sha256": log_sha}, "owner_orchestration_root": str(owner_root),
        "executed": False, "attempted_cells": 0, "jobs": [], "reason": P4_GATE_REFUSAL_REASON,
    }


def _fixture_material(profile, fixture: dict, native_manifest: dict, excluded: ExclusionPolicy) -> dict:
    expected_manifest = _sha(fixture.get("manifest_sha256"), f"{profile.alias}.fixture.manifest_sha256")
    native_path = profile.fixture_manifest
    native_record = _evidence(native_path, expected_manifest, excluded, f"{profile.alias} native fixture manifest")
    _require(_load_object(native_path) == native_manifest, f"{profile.alias}: native fixture manifest changed during read")
    mixed_path = profile.mixed_fixture / "tiny_model_manifest.json"
    mixed_record = _evidence(
        mixed_path, sha256_file(mixed_path), excluded, f"{profile.alias} mixed fixture manifest"
    )
    _require(_load_object(mixed_path) == native_manifest, f"{profile.alias}: native/mixed fixture manifests differ")
    expected_weights = _sha(fixture.get("model_weights_sha256"), f"{profile.alias}.fixture.weights")
    required_files = ("config.json", "generation_config.json", "model.safetensors")
    declared_files = native_manifest.get("files_sha256")
    _require(isinstance(declared_files, dict), f"{profile.alias}: fixture files_sha256 missing")
    result = {
        "native": {"directory": str(profile.native_fixture), "manifest": native_record, "files": []},
        "mixed": {"directory": str(profile.mixed_fixture), "manifest": mixed_record, "files": []},
        "native_mixed_manifest_documents_equal": True,
    }
    for kind, directory in (("native", profile.native_fixture), ("mixed", profile.mixed_fixture)):
        for name in required_files:
            expected = _sha(declared_files.get(name), f"{profile.alias}.fixture.files_sha256.{name}")
            if name == "model.safetensors":
                _require(expected == expected_weights, f"{profile.alias}: fixture weight pin mismatch")
            result[kind]["files"].append(
                _evidence(directory / name, expected, excluded, f"{profile.alias} {kind} fixture {name}")
            )
    result["model_weights_sha256"] = expected_weights
    return result


def _build_materials(manifest, excluded: ExclusionPolicy) -> dict:
    profiles = {}
    for alias in P5_ALIASES:
        profile = manifest.by_alias(alias)
        entry = profile.inventory_entry
        material = entry["material"]
        bundle = entry["trusted_bundle"]
        fixture = entry["native_models"]["full_vocab_text"]
        model = profile.model_profile
        _require(bundle.get("binding_required") is True, f"{alias}: trusted bundle binding is not required")
        _require(
            material["model_id"] == model.model_id
            and material["pinned_revision"] == model.revision
            and material["manifest_sha256"] == model.manifest_sha256,
            f"{alias}: material identity/revision binding mismatch",
        )
        material_record = _evidence(
            profile.material_manifest, material["manifest_sha256"], excluded, f"{alias} material manifest"
        )
        material_document = _load_object(profile.material_manifest)
        _require(
            material_document.get("format") == "scheme3-model-materials-v1"
            and material_document.get("repo_id") == model.model_id
            and material_document.get("resolved_revision") == model.revision,
            f"{alias}: material manifest content identity/revision mismatch",
        )
        runtime_record = _evidence(
            profile.runtime_artifact,
            sha256_file(profile.runtime_artifact),
            excluded,
            f"{alias} runtime artifact envelope",
        )
        envelope = _load_object(profile.runtime_artifact)
        _require(
            set(envelope) == {"payload", "sha256"} and isinstance(envelope["payload"], dict),
            f"{alias}: invalid runtime artifact envelope",
        )
        canonical_digest = digest_json(envelope["payload"])
        _require(
            envelope["sha256"] == canonical_digest
            and canonical_digest == bundle["bound_artifact_sha256"],
            f"{alias}: runtime canonical payload digest/binding mismatch",
        )
        payload = envelope["payload"]
        source = payload.get("source", {})
        _require(
            payload.get("profile_id") == bundle["profile_id"]
            and source.get("model_id") == model.model_id
            and source.get("revision") == model.revision,
            f"{alias}: runtime payload profile/material binding mismatch",
        )
        map_record = _evidence(
            profile.trusted_map,
            bundle["byte_permutation_file_sha256"],
            excluded,
            f"{alias} trusted map",
        )
        trusted_map = _load_object(profile.trusted_map)
        _require(
            trusted_map.get("format") == "trusted-byte-permutation-v1"
            and trusted_map.get("profile_id") == bundle["profile_id"]
            and trusted_map.get("artifact_sha256") == canonical_digest,
            f"{alias}: trusted map content is not bound to the runtime payload",
        )
        _require(fixture.get("observed") is True, f"{alias}: full-vocabulary tiny fixture unavailable")
        native_manifest = _load_object(profile.fixture_manifest)
        _require(
            native_manifest.get("profile_name") == profile.canonical_profile
            and native_manifest.get("source", {}).get("model_id") == model.model_id
            and native_manifest.get("source", {}).get("revision") == model.revision,
            f"{alias}: fixture profile/material identity mismatch",
        )
        fixtures = _fixture_material(profile, fixture, native_manifest, excluded)
        profiles[alias] = {
            "canonical_profile": profile.canonical_profile,
            "model_id": model.model_id,
            "revision": model.revision,
            "material_manifest": material_record,
            "runtime_artifact": {
                "path": runtime_record["path"],
                "file_sha256": runtime_record["sha256"],
                "canonical_payload_digest": canonical_digest,
                "inventory_bound_artifact_sha256": bundle["bound_artifact_sha256"],
                "envelope_declared_payload_sha256": envelope["sha256"],
                "profile_id": bundle["profile_id"],
                "file_sha_and_payload_digest_are_distinct_concepts": True,
            },
            "trusted_map": map_record,
            "fixtures": fixtures,
        }
    return {
        "schema": MATERIALS_SCHEMA,
        "status": "VERIFIED",
        "manifest": {"path": str(manifest.path), "sha256": manifest.source_sha256},
        "inventory": {"path": str(manifest.inventory_path), "sha256": manifest.inventory_sha256},
        "profiles": profiles,
        "scope": {
            "full_vocabulary_tiny_functional_materials_only": True,
            "model_quality_or_performance_claims": False,
            "full_weight_claims": False,
        },
    }


def _counts(cells: list[dict]) -> dict:
    counts = {
        "expected_cells": len(cells),
        "pass_cells": sum(cell["status"] == "PASS" for cell in cells),
        "na_cells": sum(cell["status"] == "N/A" for cell in cells),
        "failed_cells": sum(cell["status"] == "FAILED" for cell in cells),
        "error_cells": sum(cell["status"] == "ERROR" for cell in cells),
        "incomplete_cells": sum(cell["status"] == "INCOMPLETE" for cell in cells),
        # Compatibility counter: every missing result is represented as INCOMPLETE.
        "missing_cells": sum(cell["status"] == "INCOMPLETE" for cell in cells),
        "observed_result_cells": sum(cell["status"] in {"PASS", "FAILED"} for cell in cells),
    }
    for label, predicate in (
        ("f1_f8", lambda cell: cell["feature"] in P5_FEATURES),
        ("f9", lambda cell: cell["feature"] == "F9"),
    ):
        selected = [cell for cell in cells if predicate(cell)]
        counts[label] = {
            "expected_cells": len(selected),
            "pass_cells": sum(cell["status"] == "PASS" for cell in selected),
            "na_cells": sum(cell["status"] == "N/A" for cell in selected),
            "failed_cells": sum(cell["status"] == "FAILED" for cell in selected),
            "error_cells": sum(cell["status"] == "ERROR" for cell in selected),
            "incomplete_cells": sum(cell["status"] == "INCOMPLETE" for cell in selected),
            "missing_cells": sum(cell["status"] == "INCOMPLETE" for cell in selected),
        }
    return counts


def _json_bytes(value: dict) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _preflight_output(output: Path) -> None:
    existing = [str(output / name) for name in OUTPUT_NAMES if os.path.lexists(output / name)]
    if existing:
        raise FileExistsError(f"refusing to overwrite acceptance output: {', '.join(existing)}")


def _atomic_write_new(output: Path, documents: dict[str, bytes]) -> None:
    _require(set(documents) == set(OUTPUT_NAMES), "internal output document set mismatch")
    _preflight_output(output)
    output.mkdir(parents=True, exist_ok=True)
    _preflight_output(output)
    temporary = []
    published = []
    try:
        for name in OUTPUT_NAMES:
            descriptor, raw_path = tempfile.mkstemp(prefix=f".{name}.", suffix=".tmp", dir=output)
            temp_path = Path(raw_path)
            temporary.append(temp_path)
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(documents[name])
                stream.flush()
                os.fsync(stream.fileno())
        for name in OUTPUT_NAMES:
            target = output / name
            if os.path.lexists(target):
                raise FileExistsError(f"refusing to overwrite acceptance output: {target}")
        for name, temp_path in zip(OUTPUT_NAMES, temporary):
            target = output / name
            os.link(temp_path, target)
            published.append(target)
        directory = os.open(output, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except BaseException:
        for path in reversed(published):
            path.unlink(missing_ok=True)
        raise
    finally:
        for path in temporary:
            path.unlink(missing_ok=True)


def aggregate(args) -> dict:
    p4_mode = _p4_input_mode(args)
    p5_output = Path(args.p5_output).resolve()
    p4_summary_path = (Path(os.path.abspath(os.fspath(args.p4_http_summary)))
                       if p4_mode == "summary" else None)
    exclusions_path = Path(os.path.abspath(os.fspath(args.p4_exclusions)))
    output = Path(os.path.abspath(os.fspath(args.output)))
    _preflight_output(output)

    manifest = load_p5_text_manifest(DEFAULT_MANIFEST)
    _require(tuple(manifest.profiles) == P5_ALIASES, "P5 manifest alias set/order mismatch")
    repeated = {
        feature
        for feature in P5_FEATURES
        if manifest.features[feature]["grammar_backend_effect"] == "backend_independent_runtime_repetition"
    }
    _require(repeated == {"F1", "F4", "F7"}, "F1/F4/F7 repetition classification mismatch")
    manifest_text_only = {
        alias for alias in P5_ALIASES if manifest.by_alias(alias).modalities == ("text",)
    }
    _require(manifest_text_only == TEXT_ONLY_ALIASES, "manifest text-only/modality binding mismatch")
    expected_p5 = set(p5_runner.matrix_keys(manifest))
    _require(len(expected_p5) == 144, "P5 runner did not construct exactly 144 F1-F8 cells")
    current_sources = p5_runner.source_hashes()
    _require(set(current_sources) == set(p5_runner.SOURCE_FILES), "current source hash set mismatch")
    _require(
        P5_REQUIRED_SOURCE_FILES <= set(current_sources)
        and P5_REQUIRED_SOURCE_FILES <= set(p5_runner.SOURCE_FILES),
        "current P5 source binding lacks required production sources",
    )
    _, exclusions_provenance, excluded = _load_exclusions(exclusions_path)
    results, collection_errors = _collect_p5_attempts_for_acceptance(p5_output)
    unexpected = (set(results) | set(collection_errors)) - expected_p5
    _require(not unexpected, f"unexpected P5 cells: {sorted(unexpected)}")
    p4_refusal = None
    if p4_mode == "summary":
        p4_cells, p4_provenance = _validate_p4_summary(manifest, p4_summary_path, excluded)
        p4_provenance["launch_authorization"] = _validate_summary_launch_authorization(args)
    else:
        p4_cells = None
        p4_provenance = None
        p4_refusal = _validate_p4_gate_refusal(args, excluded)

    cells = []
    for alias in P5_ALIASES:
        profile = manifest.by_alias(alias)
        for backend in P5_BACKENDS:
            for feature in FEATURES:
                key = (alias, backend, feature)
                if feature in P5_FEATURES:
                    result = results.get(key)
                    if key in collection_errors:
                        attempt_number, error = collection_errors[key]
                        cells.append(_error_cell(
                            alias, profile.canonical_profile, backend, feature, "P5",
                            attempt_number, error,
                        ))
                    elif result is None:
                        cells.append(_empty_cell(alias, profile.canonical_profile, backend, feature, "P5"))
                    else:
                        try:
                            cells.append(
                                _p5_observed_cell(manifest, key, result, p5_output, current_sources, excluded)
                            )
                        except (AcceptanceError, OSError, ValueError, KeyError, TypeError) as error:
                            cells.append(_error_cell(
                                alias, profile.canonical_profile, backend, feature, "P5",
                                result.get("attempt"), error,
                            ))
                elif alias in TEXT_ONLY_ALIASES:
                    cells.append(
                        {
                            "profile": alias,
                            "canonical_profile": profile.canonical_profile,
                            "backend": backend,
                            "feature": "F9",
                            "status": "N/A",
                            "origin": "INTRINSIC_CAPABILITY",
                            "reason": NA_REASON,
                            "attempt": None,
                            "evidence": [],
                            "http_evidence_fabricated": False,
                            "http_requests": 0,
                        }
                    )
                elif p4_refusal is not None:
                    cells.append(_empty_cell(alias, profile.canonical_profile, backend, feature, "P4"))
                    cells[-1].update({
                        "attempt": None, "evidence": [], "cell_report": None,
                        "reason": P4_GATE_REFUSAL_REASON,
                        "gate_refusal": {"path": p4_refusal["path"], "sha256": p4_refusal["sha256"],
                                         "error_code": p4_refusal["error"]["code"]},
                    })
                else:
                    result = p4_cells.get(key)
                    if result is None:
                        cells.append(_empty_cell(alias, profile.canonical_profile, backend, feature, "P4"))
                    elif result.get("status") == "INCOMPLETE":
                        cells.append(_empty_cell(
                            alias, profile.canonical_profile, backend, feature, "P4"
                        ))
                        cells[-1].update({
                            "attempt": result["attempt"], "cell_report": result["cell_report"],
                            "reported_status": result.get("reported_status"),
                            "validation_error": result["validation_error"],
                            "reason": result["validation_error"],
                            "source_freeze_id": result["source_freeze_id"],
                        })
                    elif result.get("status") == "ERROR" or result.get("validation_error") is not None:
                        cells.append(_error_cell(
                            alias, profile.canonical_profile, backend, feature, "P4",
                            result.get("attempt"), result["validation_error"],
                        ))
                        cells[-1].update({
                            "validation_error": result["validation_error"],
                            "cell_report": result.get("cell_report"),
                            "reported_status": result.get("reported_status"),
                            "source_freeze_id": result["source_freeze_id"],
                        })
                    else:
                        cells.append(
                            {
                                "profile": alias,
                                "canonical_profile": profile.canonical_profile,
                                "backend": backend,
                                "feature": "F9",
                                "status": result["status"],
                                "origin": "P4",
                                "attempt": result.get("attempt"),
                                "evidence": [result["evidence_record"], result["cell_report_record"]],
                                "source_freeze_id": result["source_freeze_id"],
                                "reported_status": result.get("reported_status"),
                                "http_evidence_fabricated": False,
                            }
                        )
    _require(len(cells) == 162, "internal unified matrix size mismatch")
    na_keys = {
        (cell["profile"], cell["backend"], cell["feature"])
        for cell in cells
        if cell["status"] == "N/A"
    }
    expected_na = {
        (alias, backend, "F9") for alias in TEXT_ONLY_ALIASES for backend in P5_BACKENDS
    }
    _require(na_keys == expected_na and len(na_keys) == 6, "intrinsic N/A set is not exact")

    counts = _counts(cells)
    overall_pass = (
        counts["expected_cells"] == 162
        and counts["pass_cells"] == 156
        and counts["na_cells"] == 6
        and counts["failed_cells"] == 0
        and counts["error_cells"] == 0
        and counts["incomplete_cells"] == 0
        and counts["missing_cells"] == 0
        and counts["f1_f8"]["pass_cells"] == 144
        and counts["f9"]["pass_cells"] == 12
        and counts["f9"]["na_cells"] == 6
    )
    execution_complete = counts["error_cells"] == 0 and counts["incomplete_cells"] == 0
    status = (
        "PASS" if overall_pass else
        "FAILED" if counts["failed_cells"] or counts["error_cells"] else "INCOMPLETE"
    )
    materials = _build_materials(manifest, excluded)
    provenance = {
        "p5_output": str(p5_output),
        "p4_http_summary": p4_provenance,
        "p4_gate_refusal": p4_refusal,
        "p4_exclusions": exclusions_provenance,
        "manifest": {"path": str(manifest.path), "sha256": manifest.source_sha256},
        "inventory": {"path": str(manifest.inventory_path), "sha256": manifest.inventory_sha256},
        "source_sha256": current_sources,
        "p5_runner_source_files": list(p5_runner.SOURCE_FILES),
    }
    disclosure = {
        "features": ["F1", "F4", "F7"],
        "backend_independent_runtime_repetitions": True,
        "independent_backend_algorithm_proofs": False,
        "statement": "The two backend cells repeat backend-independent runtime paths; they are not independent backend algorithm proofs.",
    }
    scope = {
        "evidence_scope": "generic full-vocabulary tiny functional acceptance only",
        "tiny_functional_claims_only": True,
        "model_quality_or_performance_claims": False,
        "full_weight_claims": False,
        "native_architecture_claims": False,
        "real_mtp_head_claims": False,
        "parity_acceptance_scope": {
            "parity_schema": PARITY_SCHEMA,
            "acceptance_basis": PARITY_BASIS,
            "semantic_diagnostic_only": True,
            "all_real_cases_require_native_mixed_nonstream_sse_evidence": True,
            "required_parity": [
                "common_request_options", "request_extensions", "prompt_ids",
                "full_token_ids", "output_token_ids", "terminal_exclusions",
                "native_bytes", "stock_text", "finish_reason", "stop_reason",
                "native_nonstream_sse", "mixed_nonstream_sse",
            ],
            "constrained_mask_requirements": [
                "native_mixed_backend", "mixed_handle", "canonical_output_ids_digest",
                "every_mask_step", "actual_allow_and_consume", "final_state_parity",
            ],
            "final_accepting_value_required": None,
            "semantic_validity_changes_acceptance_status": False,
            "f2_f3_compatibility_or_out_of_scope_acceptance_categories": False,
            "f6_f8_speculative_stats": "real_http_metrics_exact_native_mixed_parity; accepted zero allowed",
            "f7_operational_abort_timeout_idle_required": True,
            "any_parity_or_operational_mismatch_status": "FAIL",
            "offline_semantic_unit_tests_are_random_cell_gates": False,
            "random_tiny_semantic_quality_claims": False,
            "real_model_quality_claims": False,
            "real_mtp_head_claims": False,
            "disclosure": "Tiny-model PASS is based only on native/mixed generation and output parity under matched requests and applicable production mask replay. Semantic validity, JSON/tool-call content, termination outcome, and accepted-token positivity are diagnostic only. Every parity mismatch is FAIL. F7 abort/timeout/idle operational checks remain mandatory. No model-quality, arbitrary semantic behavior, real-MTP-head, or performance claim is made.",
        },
        "servers_started": 0,
        "http_requests_started": 0,
    }
    matrix = {
        "schema": MATRIX_SCHEMA,
        "status": status,
        "overall_pass": overall_pass,
        "final_acceptance": overall_pass,
        "inventory_complete": len(cells) == 162,
        "execution_complete": execution_complete,
        "counts": counts,
        "acceptance_rule": "partial results are published; final acceptance requires exactly 156 PASS plus six intrinsic N/A cells",
        "reporting_policy": {
            "cell_failures_do_not_stop_remaining_cells": True,
            "cell_evidence_errors_are_not_failures_or_passes": True,
            "global_freeze_and_source_drift_fail_closed": True,
        },
        "cells": cells,
        "backend_independent_repetition_disclosure": disclosure,
        "scope": scope,
        "inputs": provenance,
    }
    summary = {
        "schema": SUMMARY_SCHEMA,
        "status": status,
        "overall_pass": overall_pass,
        "final_acceptance": overall_pass,
        "inventory_complete": len(cells) == 162,
        "execution_complete": execution_complete,
        "counts": counts,
        "failed_cells": [
            [cell["profile"], cell["backend"], cell["feature"]]
            for cell in cells
            if cell["status"] == "FAILED"
        ],
        "error_cells": [
            [cell["profile"], cell["backend"], cell["feature"]]
            for cell in cells if cell["status"] == "ERROR"
        ],
        "incomplete_cells": [
            [cell["profile"], cell["backend"], cell["feature"]]
            for cell in cells if cell["status"] == "INCOMPLETE"
        ],
        "missing_cells": [
            [cell["profile"], cell["backend"], cell["feature"]]
            for cell in cells if cell["status"] == "INCOMPLETE"
        ],
        "intrinsic_na_cells": [list(key) for key in sorted(na_keys)],
        "intrinsic_na_reason": NA_REASON,
        "acceptance_rule": matrix["acceptance_rule"],
        "backend_independent_repetition_disclosure": disclosure,
        "scope": scope,
        "inputs": provenance,
        "p4_http_summary": p4_provenance,
        "provenance": "p4_gate_refusal" if p4_refusal is not None else "p4_http_summary",
        "outputs": {
            "matrix": {
                "path": str(output / "matrix.json"),
                "sha256": hashlib.sha256(_json_bytes(matrix)).hexdigest(),
            },
            "materials": {
                "path": str(output / "materials.json"),
                "sha256": hashlib.sha256(_json_bytes(materials)).hexdigest(),
            },
        },
    }
    documents = {
        "materials.json": _json_bytes(materials),
        "matrix.json": _json_bytes(matrix),
        "summary.json": _json_bytes(summary),
    }
    _require(p5_runner.source_hashes() == current_sources, "P5 source files changed during aggregation")
    _require(sha256_file(manifest.path) == manifest.source_sha256, "P5 manifest changed during aggregation")
    _require(
        sha256_file(manifest.inventory_path) == manifest.inventory_sha256,
        "P5 inventory changed during aggregation",
    )
    if p4_refusal is not None:
        _require(_validate_p4_gate_refusal(args, excluded) == p4_refusal,
                 "P4 gate-refusal chain changed during aggregation")
    _atomic_write_new(output, documents)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p5-output", type=Path, default=DEFAULT_P5_OUTPUT)
    parser.add_argument("--p4-http-summary", type=Path)
    parser.add_argument("--p4-gate-refusal", type=Path)
    parser.add_argument("--p4-gate-refusal-sha256")
    parser.add_argument("--launch-authorization", type=Path)
    parser.add_argument("--launch-authorization-sha256")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--p4-exclusions", type=Path, default=DEFAULT_P4_EXCLUSIONS)
    args = parser.parse_args(argv)
    try:
        summary = aggregate(args)
    except (AcceptanceError, OSError, ValueError) as error:
        print(f"acceptance aggregation rejected: {error}", file=sys.stderr)
        return 2
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if summary["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())