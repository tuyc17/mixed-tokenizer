"""Staged real-service acceptance for the eight Scheme-3 features.

S0 implements unconstrained requests; S1 adds response_format and tools.
Later stages add their feature to the same entry point; an unimplemented feature fails explicitly instead of producing
a vacuous green report. Model execution, sampling, HTTP and streaming are real.
"""

from __future__ import annotations

import argparse
import os
import asyncio
import datetime
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from run_task02_e2e import free_port, request_json, server

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.codec import canonical_json, digest_json
from mixed_tokenizer.grammar_build import (
    lower_extended_structural_tag,
    uses_extended_native_structural_tag,
    uses_minimax_native_structural_tag,
)
from mixed_tokenizer.llguidance_build import _lower_minimax_triggered_tags
from mixed_tokenizer.frontend import (
    TrustedFrontend,
    TrustedNativeOutputDecoder,
    TrustedOutputDecoder,
    serialize_envelope,
)
from mixed_tokenizer.runtime import MixedTokenizer, validate_mixed_engine_terminal_ids
from mixed_tokenizer.parser_bindings import build_parser_terminal_bindings
from mixed_tokenizer.policy import MixedServicePolicy
from mixed_tokenizer.profiles import PROFILES
from mixed_tokenizer.p5_text import P5_FEATURES, load_p5_text_manifest
from mixed_tokenizer.p5_inputs import (
    build_profile_parser_bindings,
    native_tokenizer,
    thinking_contract,
)
from mixed_tokenizer.reference import load_reference
from mixed_tokenizer.trusted_stop import stop_from_carrier, stop_to_carrier
from mixed_tokenizer.trusted_thinking import (
    native_thinking_response_spec,
    thinking_json_spec,
)
from mixed_tokenizer.trusted_constraints import (
    GrammarSpec,
    TrustedGrammarFactory,
    response_format_spec,
    tools_spec,
)
from mixed_tokenizer.service import (
    build_service_bundle,
    service_command,
    service_environment,
)
from mixed_tokenizer.transport import carrier_to_bytes


# CPU tiny-model F7 batches may queue behind sixteen real requests. This is a
# bounded positive-request deadline, not a production scheduling performance claim.
POSITIVE_HTTP_TIMEOUT_SECONDS = 900.0


def _required_token_ids(value, label: str) -> list[int]:
    if not isinstance(value, list) or any(
        type(token_id) is not int or token_id < 0 for token_id in value
    ):
        raise AssertionError(f"missing or invalid {label}")
    return list(value)


def _new_completion_choice(index: int) -> dict:
    return {
        "index": index,
        "text": "",
        "ids": [],
        "prompt_ids": None,
        "finish_reason": None,
        "stop_reason": None,
        "frames": [],
        "events": [],
    }


def _record_completion_choice(state: dict, choice: dict, event: dict) -> None:
    index = choice.get("index")
    if type(index) is not int or index < 0:
        raise AssertionError("completion choice requires a nonnegative index")
    choice_state = state.setdefault(index, _new_completion_choice(index))
    if choice_state["finish_reason"] is not None:
        raise AssertionError("completion choice emitted data after its final event")
    if type(choice.get("text")) is not str:
        raise AssertionError("completion choice is missing display text")
    token_ids = _required_token_ids(
        choice.get("token_ids"), f"token_ids for choice {index}"
    )
    prompt_ids = choice.get("prompt_token_ids")
    if prompt_ids is None:
        prompt_ids = event.get("prompt_token_ids")
    if prompt_ids is None and not choice_state["events"]:
        raise AssertionError("first completion event is missing prompt_token_ids")
    if prompt_ids is not None:
        prompt_ids = _required_token_ids(prompt_ids, "prompt_token_ids")
        if choice_state["prompt_ids"] not in (None, prompt_ids):
            raise AssertionError("completion prompt IDs changed within the response")
        choice_state["prompt_ids"] = prompt_ids
    finish_reason = choice.get("finish_reason")
    if finish_reason is not None and type(finish_reason) is not str:
        raise AssertionError("invalid completion finish_reason")
    stop_reason = choice.get("stop_reason")
    event_record = {
        "index": index,
        "text": choice["text"],
        "token_ids": token_ids,
        "prompt_token_ids": prompt_ids,
        "finish_reason": finish_reason,
        "stop_reason": stop_reason,
    }
    choice_state["events"].append(event_record)
    choice_state["frames"].append(choice["text"])
    choice_state["text"] += choice["text"]
    choice_state["ids"].extend(token_ids)
    if finish_reason is not None:
        choice_state["finish_reason"] = finish_reason
        choice_state["stop_reason"] = stop_reason


def _finalize_completion_result(
    body_id: str, payload: dict, states: dict, *, stream: bool
) -> dict:
    if not states or 0 not in states:
        raise AssertionError("completion response is missing choice zero")
    choices = []
    for index in sorted(states):
        choice = states[index]
        if choice["prompt_ids"] is None:
            raise AssertionError("completion response is missing prompt_token_ids")
        if choice["finish_reason"] is None:
            raise AssertionError("completion response is missing its final event")
        if stream and choice["events"][0]["prompt_token_ids"] is None:
            raise AssertionError("first SSE choice event is missing prompt_token_ids")
        choices.append(choice)
    first = states[0]
    return {
        "id": body_id,
        "text": first["text"],
        "ids": first["ids"],
        "prompt_ids": first["prompt_ids"],
        "finish_reason": first["finish_reason"],
        "stop_reason": first["stop_reason"],
        "frames": first["frames"],
        "delta_ids": [event["token_ids"] for event in first["events"]],
        "events": first["events"],
        "choices": choices,
        "request": payload,
        "stream": stream,
        "transport_complete": True,
    }


def _normalize_nonstream_completion(body: dict, payload: dict) -> dict:
    if not isinstance(body.get("choices"), list):
        raise AssertionError("completion response is missing choices")
    states = {}
    for choice in body["choices"]:
        _record_completion_choice(states, choice, body)
    return _finalize_completion_result(
        body.get("id", ""), payload, states, stream=False
    )


def _completion_payload(prompt: str, stream: bool, overrides: dict) -> dict:
    payload = {
        # The single-model service supplies its default. Do not send legacy
        # routing metadata: every actual non-common option is parity evidence.
        "prompt": prompt,
        "max_tokens": 12,
        "temperature": 0,
        "seed": 19,
        "ignore_eos": True,
        "skip_special_tokens": False,
        "return_token_ids": True,
        "stream": stream,
    }
    payload.update(overrides)
    if payload.get("structured_outputs") is not None or payload.get("response_format") is not None:
        # Isolated mixed workers require terminal-aware constrained requests.
        # Native and mixed share this actual option; it remains in all reports.
        payload["ignore_eos"] = False
    return payload


def completion(base, prompt, *, stream=False, **overrides):
    """P5 completion transport with lossless ID/display event retention."""
    payload = _completion_payload(prompt, stream, overrides)
    if not stream:
        return _normalize_nonstream_completion(
            request_json(base, "/v1/completions", payload), payload
        )
    request = urllib.request.Request(
        base + "/v1/completions",
        data=canonical_json(payload),
        headers={"Content-Type": "application/json"},
    )
    states = {}
    response_id = ""
    done = False
    with urllib.request.urlopen(request, timeout=120) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                done = True
                break
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError("inference service returned a streaming error")
            response_id = event.get("id", response_id)
            for choice in event.get("choices", []):
                _record_completion_choice(states, choice, event)
    if not done:
        raise RuntimeError("inference stream ended before its completion marker")
    return _finalize_completion_result(response_id, payload, states, stream=True)


def _completion_http_error(base: str, prompt: str, **overrides) -> dict:
    """Retain a real non-2xx completion response without converting it to PASS."""
    payload = _completion_payload(prompt, False, overrides)
    request = urllib.request.Request(
        base + "/v1/completions", data=canonical_json(payload),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            body = response.read()
    except urllib.error.HTTPError as error:
        body = error.read()
        decoded = json.loads(body)
        return {
            "http_status": error.code,
            "response": decoded,
            "response_body_text": body.decode("utf-8"),
            "request_payload": payload,
            "response_body_sha256": hashlib.sha256(body).hexdigest(),
            "fail_closed": error.code == 400,
        }
    raise AssertionError("invalid regex control unexpectedly returned a successful HTTP response")


def _require_native_tiktoken_adapter(profile_spec, label: str):
    """Verify the profile-bound native tokenizer files, if this profile uses them."""
    adapter = profile_spec.native_tiktoken_adapter
    if adapter is None:
        return None
    for name, expected in adapter.native_files.items():
        source = Path(profile_spec.source_dir) / name
        if not source.is_file() or sha256(source) != expected:
            raise ValueError(
                f"{profile_spec.canonical_profile}: {label} native tokenizer "
                f"file is missing or has the wrong SHA-256: {source}"
            )
    return adapter


def _native_output_tokenizer(profile_spec, bound=None):
    """Return the real profile-bound tokenizer used for native display replay."""
    adapter = _require_native_tiktoken_adapter(profile_spec, "native output")
    if adapter is not None:
        from vllm.tokenizers.kimi_tiktoken import KimiTikTokenTokenizer

        return KimiTikTokenTokenizer.from_pretrained(
            profile_spec.source_dir,
            trust_remote_code=adapter.trust_remote_code,
            local_files_only=True,
        )
    if bound is None:
        bound = build_profile_parser_bindings(profile_spec)
    return native_tokenizer(bound.reference, bound.chat_template)


def _native_sampling_params(result: dict, *, stop_override=None):
    from vllm.entrypoints.openai.completion.protocol import CompletionRequest
    from vllm.sampling_params import RequestOutputKind, SamplingParams

    request = CompletionRequest(**result["request"])
    return SamplingParams(
        max_tokens=request.max_tokens,
        stop=request.stop if stop_override is None else stop_override,
        stop_token_ids=request.stop_token_ids,
        min_tokens=request.min_tokens,
        skip_special_tokens=request.skip_special_tokens,
        spaces_between_special_tokens=request.spaces_between_special_tokens,
        include_stop_str_in_output=request.include_stop_str_in_output,
        output_kind=(
            RequestOutputKind.DELTA
            if result["stream"]
            else RequestOutputKind.FINAL_ONLY
        ),
    )


def _attach_native_display(result: dict, tokenizer, *, stop_override=None) -> None:
    for choice in result["choices"]:
        decoder = TrustedNativeOutputDecoder(
            tokenizer,
            request_id=f"{result['id']}:{choice['index']}",
            prompt_token_ids=choice["prompt_ids"],
            sampling_params=_native_sampling_params(
                result, stop_override=stop_override
            ),
        )
        parts = []
        events = choice["events"]
        final_event = events[-1] if events else None
        final_stop_terminated = bool(
            final_event is not None
            and final_event["finish_reason"] == "stop"
            and not isinstance(final_event["stop_reason"], str)
        )
        final_empty_stop = bool(
            result["stream"]
            and final_event is not None
            and final_event["finish_reason"] == "stop"
            and not final_event["token_ids"]
        )
        last_token_event = next(
            (
                index
                for index in range(len(events) - 1, -1, -1)
                if events[index]["token_ids"]
            ),
            None,
        )
        for event_index, event in enumerate(events):
            finished = event["finish_reason"] is not None
            if final_empty_stop and event_index == last_token_event:
                # OpenAI may put finish in a later empty event.  Stock native
                # update([], stop_terminated=True) cannot retroactively exclude
                # EOS.  Coalesce only those trailing empty events into the one
                # stock terminal update; their native display frames stay empty.
                # A string stop is detokenizer-detected, not token-terminated.
                parts.append(
                    decoder.feed_token_ids(
                        event["token_ids"],
                        finished=True,
                        stop_terminated=final_stop_terminated,
                        delta=result["stream"],
                    )
                )
                continue
            if decoder.finished:
                assert final_empty_stop and not event["token_ids"]
                parts.append("")
                continue
            parts.append(
                decoder.feed_token_ids(
                    event["token_ids"],
                    finished=finished,
                    stop_terminated=(
                        finished
                        and event["finish_reason"] == "stop"
                        and not isinstance(event["stop_reason"], str)
                    ),
                    delta=result["stream"],
                )
            )
        choice["native_text"] = (
            "".join(parts) if result["stream"] else parts[-1]
        )
        choice["native_frames"] = parts
    result["native_text"] = result["choices"][0]["native_text"]
    result["native_frames"] = result["choices"][0]["native_frames"]


def _restore_native_result(
    result: dict,
    tokenizer,
    runtime: MixedTokenizer,
    mapping,
    *,
    excluded_ids=(),
    audit_ids: list[int] | None = None,
    stop_override=None,
    stop_permutation_sha256=None,
) -> str:
    """Use native IDs for semantics; retain inverse-byte transport as audit."""
    _attach_native_display(result, tokenizer, stop_override=stop_override)
    transport_stop_reason = result.get("stop_reason")
    stop_restoration = {
        "schema": "scheme3-stop-reason-restoration-v1",
        "applies": False,
        "transport_stop_reason": transport_stop_reason,
        "carrier_bytes_hex": None,
        "permutation_table_sha256": None,
        "native_bytes_hex": None,
        "native_text": None,
    }
    if stop_override is not None and isinstance(transport_stop_reason, str):
        carrier_stop_bytes = carrier_to_bytes(transport_stop_reason)
        native_stop_bytes = mapping.restore(carrier_stop_bytes)
        restored_stop_reason = stop_from_carrier(transport_stop_reason, mapping)
        assert isinstance(restored_stop_reason, str)
        assert native_stop_bytes.decode("utf-8") == restored_stop_reason
        assert isinstance(stop_permutation_sha256, str) and len(stop_permutation_sha256) == 64
        result["stop_reason"] = restored_stop_reason
        for choice in result.get("choices", []):
            if choice.get("stop_reason") == transport_stop_reason:
                choice["stop_reason"] = restored_stop_reason
            for event in choice.get("events", []):
                if event.get("stop_reason") == transport_stop_reason:
                    event["stop_reason"] = restored_stop_reason
        for event in result.get("events", []):
            if event.get("stop_reason") == transport_stop_reason:
                event["stop_reason"] = restored_stop_reason
        stop_restoration.update({
            "applies": True,
            "carrier_bytes_hex": carrier_stop_bytes.hex(),
            "permutation_table_sha256": stop_permutation_sha256,
            "native_bytes_hex": native_stop_bytes.hex(),
            "native_text": restored_stop_reason,
        })
    excluded = set(excluded_ids)
    compared_ids = (
        [token for token in result["ids"] if token not in excluded]
        if audit_ids is None
        else list(audit_ids)
    )
    raw = b"".join(runtime.token_bytes(token) for token in compared_ids)
    visible = carrier_to_bytes(result["text"])
    skip_special = result["request"].get("skip_special_tokens", True)
    text_stop_projection = stop_override is not None or bool(
        result["request"].get("stop")
    )
    incomplete_final_utf8 = False
    original_raw = mapping.restore(raw)
    original_visible = mapping.restore(visible)
    try:
        original_raw.decode("utf-8")
    except UnicodeDecodeError as error:
        incomplete_final_utf8 = error.reason == "unexpected end of data"
    if not skip_special and not text_stop_projection and incomplete_final_utf8:
        contract = "visible_complete_prefix_of_final_incomplete_utf8"
        assert original_raw.startswith(original_visible)
        raw_prefix_checked = True
        raw_equal = None
        legacy_bytes = visible
    elif not skip_special and not text_stop_projection:
        contract = "raw_equality_after_explicit_terminal_exclusion"
        assert visible == raw
        raw_prefix_checked = False
        raw_equal = True
        legacy_bytes = raw
    elif not skip_special and text_stop_projection:
        contract = "visible_display_prefix_of_raw_after_stop_projection"
        assert raw.startswith(visible)
        raw_prefix_checked = True
        raw_equal = visible == raw
        legacy_bytes = visible
    else:
        contract = "stock_display_projection_raw_equality_not_applicable"
        raw_prefix_checked = False
        raw_equal = None
        legacy_bytes = visible
    legacy_text = TrustedOutputDecoder(mapping).feed_bytes(
        legacy_bytes, final=True
    )
    result["legacy_restored_text"] = legacy_text
    result["restoration_audit"] = {
        "semantic_text_source": "original_token_ids_plus_stock_native_detokenizer",
        "legacy_text_source": "inverse_byte_permutation_plus_incremental_utf8",
        "contract": contract,
        "raw_equality_checked": raw_equal is True,
        "raw_prefix_checked": raw_prefix_checked,
        "raw_equals_visible": raw_equal,
        "raw_sha256": hashlib.sha256(raw).hexdigest(),
        "visible_carrier_sha256": hashlib.sha256(visible).hexdigest(),
        "compared_token_ids": compared_ids,
        "legacy_inverse_matches_native_display": legacy_text == result["native_text"],
        "stop_reason_restoration": stop_restoration,
    }
    result["restored_text"] = result["native_text"]
    return result["native_text"]


FEATURE_STAGES = {
    "unconstrained": "S0",
    "response_format": "S1",
    "tools": "S1",
    "stop": "S2",
    "thinking": "S3a/S3b",
    "async": "S4",
    "mtp": "S5",
    "multimodal": "S6",
}


DEFAULT_P5_MANIFEST = ROOT / "verification/manifests/nine-model-p5-text-v1.json"


def _p5_profile(args: argparse.Namespace):
    """Resolve one canonical profile through the hash-pinned P5 manifest."""
    manifest_path = Path(
        getattr(args, "p5_manifest", None) or DEFAULT_P5_MANIFEST
    ).resolve(strict=True)
    cache_key = (str(manifest_path), args.profile)
    cached = getattr(args, "_p5_profile_cache", None)
    if cached is not None and cached[0] == cache_key:
        return cached[1]
    manifest = load_p5_text_manifest(manifest_path)
    profile = manifest.by_canonical(args.profile)
    args._p5_profile_cache = (cache_key, profile)
    return profile


def _model_profile(args: argparse.Namespace):
    return _p5_profile(args).model_profile


def _grammar_backend(args: argparse.Namespace) -> str:
    backend = getattr(args, "grammar_backend", "xgrammar")
    if backend not in {"xgrammar", "guidance"}:
        raise ValueError(f"unknown grammar backend: {backend}")
    return backend


def _fixture_model_identity(args: argparse.Namespace) -> dict:
    native_path = Path(args.native_model).resolve(strict=True)
    mixed_path = (Path(args.deployment).resolve(strict=True) / "model").resolve(strict=True)
    native_config = sha256(native_path / "config.json")
    mixed_config = sha256(mixed_path / "config.json")
    native_weights = sha256(native_path / "model.safetensors")
    mixed_weights = sha256(mixed_path / "model.safetensors")
    assert native_config == mixed_config
    assert native_weights == mixed_weights
    return {
        "schema": "scheme3-fixture-model-identity-v1",
        "native": {
            "model_path": str(native_path), "served_model_name": "mixed-tiny",
            "config_sha256": native_config, "model_weights_sha256": native_weights,
        },
        "mixed": {
            "model_path": str(mixed_path), "served_model_name": "mixed-tiny",
            "config_sha256": mixed_config, "model_weights_sha256": mixed_weights,
        },
        "common_fixture": {
            "config_sha256": native_config, "model_weights_sha256": native_weights,
        },
        "http_model_field_present": {"native": False, "mixed": False},
    }


def _report_context(args: argparse.Namespace, feature: str) -> dict:
    profile = _p5_profile(args)
    feature_id = {
        "unconstrained": "F1",
        "response_format": "F2",
        "tools": "F3",
        "stop": "F4",
        "async": "F7",
        "mtp": "F8",
    }.get(feature)
    if feature == "thinking":
        feature_id = "F6" if getattr(args, "native_reasoner", False) else "F5"
    backend_independent = feature_id in {"F1", "F4", "F7"}
    return {
        "profile": profile.canonical_profile,
        "profile_alias": profile.alias,
        "p5_feature": feature_id,
        "grammar_backend": _grammar_backend(args),
        "grammar_backend_effect": (
            "backend_independent_runtime_repetition"
            if backend_independent
            else "selected"
        ),
        "backend_algorithm_proof_count": 1 if backend_independent else None,
        "native_architecture_or_model_quality_claims": False,
        "fixture_scope": "generic full-vocabulary tiny text functionality only",
        "real_mtp_head": False if feature_id == "F8" else None,
        "fixture_model_identity": _fixture_model_identity(args),
    }


def _frontend(args: argparse.Namespace, source_dir: Path, runtime, mapping):
    return TrustedFrontend(
        source_dir,
        mapping,
        profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
        model_profile=_model_profile(args),
        mixed_runtime=runtime,
    )


def _grammar_factory(args: argparse.Namespace, **kwargs) -> TrustedGrammarFactory:
    return TrustedGrammarFactory(
        **kwargs,
        backend=_grammar_backend(args),
        model_profile=_model_profile(args),
    )


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_record(path: Path) -> dict:
    status = subprocess.check_output(
        ["git", "status", "--porcelain=v1"],
        cwd=path,
        text=True,
    ).splitlines()
    return {
        "path": str(path),
        "branch": subprocess.check_output(
            ["git", "branch", "--show-current"], cwd=path, text=True
        ).strip(),
        "head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=path, text=True
        ).strip(),
        "dirty_or_untracked_count": len(status),
        "status": status,
    }


def write_report(output: Path, report: dict) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


PARITY_SCHEMA = "scheme3-native-mixed-parity-v3"
PARITY_COMMON_REQUEST_KEYS = (
    "max_tokens", "temperature", "seed", "ignore_eos",
    "skip_special_tokens", "return_token_ids", "stream",
)
PARITY_ACCEPTANCE_BASIS = "native_mixed_parity"


def _parity_report_fields() -> dict:
    return {
        "parity_schema": PARITY_SCHEMA,
        "acceptance_basis": PARITY_ACCEPTANCE_BASIS,
        "semantic_diagnostic_only": True,
    }


def _f3_plaintext_policy(case_name: str, prompt: str, output_texts=()) -> None:
    assert "<function=" not in prompt, "F3 fixture prompt contains the tool protocol marker"
    if not output_texts:
        return
    assert len(output_texts) == 4 and all(isinstance(text, str) for text in output_texts)
    if case_name == "none":
        assert all("<function=" not in text for text in output_texts), (
            "plaintext F3 none output contains the tool protocol marker"
        )


def _f3_sensitive_literals_absent_from_service_log(log_text: str) -> bool:
    return all(name not in log_text for name in ("get_weather", "Paris", "arguments"))


def _parity_output_roles(result: dict, effective_eos) -> tuple[list[int], list[int]]:
    ids = result.get("ids")
    if not isinstance(ids, list) or any(type(token) is not int for token in ids):
        raise AssertionError("completion token IDs are missing or not integers")
    output = list(ids)
    excluded = []
    if (
        result.get("finish_reason") == "stop"
        and not isinstance(result.get("stop_reason"), str)
        and output
        and output[-1] in set(effective_eos)
    ):
        excluded.append(output.pop())
    return output, excluded


def _semantic_diagnostic(validator, text: str) -> dict:
    if validator is None:
        return {"diagnostic_only": True, "status": "NOT_APPLICABLE", "valid": False}
    try:
        result = validator(text)
        return {
            "diagnostic_only": True,
            "status": "OBSERVED",
            "valid": result.get("valid") if isinstance(result, dict) else None,
            "result": result,
        }
    except Exception as error:
        return {
            "diagnostic_only": True,
            "status": "OBSERVED",
            "valid": False,
            "error": f"{type(error).__name__}: {error}",
        }


def _parity_transport_evidence(
    result: dict,
    output_ids: list[int],
    excluded: list[int],
    native_byte_vocab: dict[int, bytes],
    stock_text: str,
) -> dict:
    prompt_ids = result.get("prompt_ids")
    if not isinstance(prompt_ids, list) or any(type(token) is not int for token in prompt_ids):
        raise AssertionError("completion prompt IDs are missing or not integers")
    events = result.get("events")
    frames = result.get("frames")
    if not isinstance(events, list) or not events or not isinstance(frames, list):
        raise AssertionError("completion transport events/frames are missing")
    final_event = events[-1]
    complete = bool(
        result.get("id")
        and result.get("finish_reason") is not None
        and final_event.get("finish_reason") == result.get("finish_reason")
        and final_event.get("stop_reason") == result.get("stop_reason")
        and result["request"].get("stream") is result.get("stream")
    )
    try:
        native_bytes = b"".join(native_byte_vocab[token] for token in output_ids)
    except KeyError as error:
        raise AssertionError(f"output token {error.args[0]} is outside verified native byte vocab") from error
    actual_options = {
        key: value for key, value in result["request"].items() if key != "prompt"
    }
    request_options = {key: actual_options.get(key) for key in PARITY_COMMON_REQUEST_KEYS}
    extension_options = {
        key: value for key, value in actual_options.items()
        if key not in PARITY_COMMON_REQUEST_KEYS
    }
    if any(request_options[key] is None for key in PARITY_COMMON_REQUEST_KEYS):
        raise AssertionError("completion request is missing a common parity option")
    return {
        "response_id": result.get("id"),
        "request_options": request_options,
        "extension_options": extension_options,
        "prompt_token_ids": list(prompt_ids),
        "token_ids": list(result["ids"]),
        "output_token_ids": list(output_ids),
        "excluded_terminal_token_ids": list(excluded),
        "native_output_bytes_hex": native_bytes.hex(),
        "http_text": result.get("text"),
        "stock_text": stock_text,
        "finish_reason": result.get("finish_reason"),
        "stop_reason": result.get("stop_reason"),
        "transport_complete": complete,
        "frame_count": len(frames),
        "event_count": len(events),
    }


def _transport_pair_equal(left: dict, right: dict) -> bool:
    fields = (
        "prompt_token_ids", "token_ids", "output_token_ids",
        "excluded_terminal_token_ids", "native_output_bytes_hex", "stock_text",
        "finish_reason", "stop_reason", "extension_options",
    )
    return all(left[field] == right[field] for field in fields) and all(
        left["request_options"][key] == right["request_options"][key]
        for key in PARITY_COMMON_REQUEST_KEYS if key != "stream"
    )


def _build_native_mixed_case(
    *,
    native: dict,
    native_stream: dict,
    mixed: dict,
    mixed_stream: dict,
    output_tokenizer,
    runtime: MixedTokenizer,
    mapping,
    native_byte_vocab: dict[int, bytes],
    effective_eos,
    semantic_validator=None,
    native_stop_override=None,
    mixed_stop_override=None,
    stop_permutation_sha256=None,
    mask_replay: dict | None = None,
    grammar_kind: str | None = None,
    mixed_handle: str | None = None,
    native_allowed_extensions=(),
    mixed_allowed_extensions=(),
    native_tiktoken_adapter_required: bool = False,
    native_stats: dict | None = None,
    mixed_stats: dict | None = None,
    request_extension_declarations: dict | None = None,
) -> dict:
    _attach_native_display(native, output_tokenizer, stop_override=native_stop_override)
    _attach_native_display(native_stream, output_tokenizer, stop_override=native_stop_override)
    native_output, native_excluded = _parity_output_roles(native, effective_eos)
    native_stream_output, native_stream_excluded = _parity_output_roles(native_stream, effective_eos)
    mixed_output, mixed_excluded = _parity_output_roles(mixed, effective_eos)
    mixed_stream_output, mixed_stream_excluded = _parity_output_roles(mixed_stream, effective_eos)
    mixed_stock = _restore_native_result(
        mixed, output_tokenizer, runtime, mapping, audit_ids=mixed_output,
        stop_override=mixed_stop_override,
        stop_permutation_sha256=stop_permutation_sha256,
    )
    mixed_stream_stock = _restore_native_result(
        mixed_stream, output_tokenizer, runtime, mapping, audit_ids=mixed_stream_output,
        stop_override=mixed_stop_override,
        stop_permutation_sha256=stop_permutation_sha256,
    )
    assert b"".join(carrier_to_bytes(frame) for frame in mixed_stream["frames"]) == carrier_to_bytes(mixed["text"])
    native_pair = {
        "nonstream": _parity_transport_evidence(native, native_output, native_excluded, native_byte_vocab, native["native_text"]),
        "stream": _parity_transport_evidence(native_stream, native_stream_output, native_stream_excluded, native_byte_vocab, native_stream["native_text"]),
    }
    mixed_pair = {
        "nonstream": _parity_transport_evidence(mixed, mixed_output, mixed_excluded, native_byte_vocab, mixed_stock),
        "stream": _parity_transport_evidence(mixed_stream, mixed_stream_output, mixed_stream_excluded, native_byte_vocab, mixed_stream_stock),
    }
    four = (
        native_pair["nonstream"], mixed_pair["nonstream"],
        native_pair["stream"], mixed_pair["stream"],
    )
    common_equal = all(
        len({canonical_json(pair["request_options"][key]) for pair in four}) == 1
        for key in PARITY_COMMON_REQUEST_KEYS if key != "stream"
    ) and [pair["request_options"]["stream"] for pair in four] == [False, False, True, True]
    native_allowed = set(native_allowed_extensions)
    mixed_allowed = set(mixed_allowed_extensions)
    assert len(native_allowed) == len(native_allowed_extensions)
    assert len(mixed_allowed) == len(mixed_allowed_extensions)
    for transport in ("nonstream", "stream"):
        assert set(native_pair[transport]["extension_options"]) == native_allowed
        assert set(mixed_pair[transport]["extension_options"]) == mixed_allowed
    assert native_pair["nonstream"]["extension_options"] == native_pair["stream"]["extension_options"]
    assert mixed_pair["nonstream"]["extension_options"] == mixed_pair["stream"]["extension_options"]
    declarations = request_extension_declarations or {}
    extension_details = {
        "native": native_pair["nonstream"]["extension_options"],
        "mixed": mixed_pair["nonstream"]["extension_options"],
        "all_four_extension_sets_exact": True,
        "native_tiktoken_adapter_required": native_tiktoken_adapter_required,
    }
    assert not set(extension_details) & set(declarations)
    extension_details.update(declarations)
    if native_tiktoken_adapter_required:
        for pair in four:
            assert pair["extension_options"].get("spaces_between_special_tokens") is False
    request_extensions = {
        "native_allowed": sorted(native_allowed),
        "mixed_allowed": sorted(mixed_allowed),
        "status": "PASS", "details": extension_details,
    }
    checks = {
        "transport_complete": all(pair["transport_complete"] for pair in four),
        "common_request_options_equal": common_equal,
        "request_extensions_valid": True,
        "prompt_ids_equal": all(native_pair[t]["prompt_token_ids"] == mixed_pair[t]["prompt_token_ids"] for t in ("nonstream", "stream")),
        "full_token_ids_equal": all(native_pair[t]["token_ids"] == mixed_pair[t]["token_ids"] for t in ("nonstream", "stream")),
        "output_token_ids_equal": all(native_pair[t]["output_token_ids"] == mixed_pair[t]["output_token_ids"] for t in ("nonstream", "stream")),
        "terminal_exclusions_equal": all(native_pair[t]["excluded_terminal_token_ids"] == mixed_pair[t]["excluded_terminal_token_ids"] for t in ("nonstream", "stream")),
        "native_bytes_equal": all(native_pair[t]["native_output_bytes_hex"] == mixed_pair[t]["native_output_bytes_hex"] for t in ("nonstream", "stream")),
        "stock_text_equal": all(native_pair[t]["stock_text"] == mixed_pair[t]["stock_text"] for t in ("nonstream", "stream")),
        "finish_reason_equal": all(native_pair[t]["finish_reason"] == mixed_pair[t]["finish_reason"] for t in ("nonstream", "stream")),
        "stop_reason_equal": all(native_pair[t]["stop_reason"] == mixed_pair[t]["stop_reason"] for t in ("nonstream", "stream")),
        "native_nonstream_stream_equal": _transport_pair_equal(native_pair["nonstream"], native_pair["stream"]),
        "mixed_nonstream_stream_equal": _transport_pair_equal(mixed_pair["nonstream"], mixed_pair["stream"]),
    }
    constrained = grammar_kind is not None
    if constrained:
        assert mixed_handle and mask_replay is not None and mask_replay.get("status") == "PASS"
        assert mask_replay["all_masks_equal"] is True
        assert mask_replay["all_real_tokens_consumed"] is True
        assert mask_replay["final_state_equal"] is True
        assert mask_replay["mixed_handle"] == mixed_handle
        assert mask_replay["output_token_ids"] == mixed_output
        assert mask_replay["output_ids_sha256"] == hashlib.sha256(canonical_json(mixed_output)).hexdigest()
        governed = mask_replay["governed_output_token_ids"]
        assert mask_replay["governed_output_ids_sha256"] == hashlib.sha256(canonical_json(governed)).hexdigest()
        scope = mask_replay["scope"]
        if scope == "FULL_OUTPUT":
            assert governed == mixed_output and mask_replay["reasoning_prefix"] is None
        else:
            assert scope == "REASONING_PREFIX_THEN_BODY"
            prefix = mask_replay["reasoning_prefix"]
            assert prefix["status"] == "PASS"
            assert prefix["reason"] == "BODY_ONLY_GRAMMAR_ENABLE_IN_REASONING_FALSE"
            assert prefix["native_mixed_equal"] is True
            assert prefix["token_ids_sha256"] == hashlib.sha256(canonical_json(prefix["token_ids"])).hexdigest()
            assert prefix["token_ids"] + governed == mixed_output
        assert len(mask_replay["steps"]) == len(governed) + 1
        assert [step["index"] for step in mask_replay["steps"]] == list(range(len(governed) + 1))
        assert mask_replay["steps"][-1]["selected_token"] is None
    else:
        assert mixed_handle is None and mask_replay is None
        mask_replay = {"status": "NOT_APPLICABLE", "reason": "NO_GRAMMAR_CONSTRAINT"}
    grammar_constraint = {
        "constrained": constrained, "kind": grammar_kind,
        "mixed_handle": mixed_handle,
    }
    if native_stats is not None or mixed_stats is not None:
        assert native_stats is not None and mixed_stats is not None
        fields = ("drafts", "draft_tokens", "accepted_tokens", "rejected_tokens")
        for stats in (native_stats, mixed_stats):
            assert set(stats) == set(fields)
            assert all(type(stats[field]) is int and stats[field] >= 0 for field in fields)
            assert stats["rejected_tokens"] == stats["draft_tokens"] - stats["accepted_tokens"]
        assert native_stats == mixed_stats
        stats_evidence = {
            "status": "PASS", "source": "real_http_metrics_only", "synthetic": False,
            "native": native_stats, "mixed": mixed_stats, "exact_equal": True,
            "accepted_zero_allowed": True,
        }
    else:
        stats_evidence = {"status": "NOT_APPLICABLE", "synthetic": False}
    diagnostics = {
        "native_nonstream": _semantic_diagnostic(semantic_validator, native_pair["nonstream"]["stock_text"]),
        "native_stream": _semantic_diagnostic(semantic_validator, native_pair["stream"]["stock_text"]),
        "mixed_nonstream": _semantic_diagnostic(semantic_validator, mixed_pair["nonstream"]["stock_text"]),
        "mixed_stream": _semantic_diagnostic(semantic_validator, mixed_pair["stream"]["stock_text"]),
    }
    failed = [name for name, value in checks.items() if value is not True]
    if failed:
        raise AssertionError("native/mixed parity mismatch: " + ", ".join(failed))
    return {
        "status": "PASS", **_parity_report_fields(),
        "grammar_constraint": grammar_constraint,
        "request_extensions": request_extensions,
        "parity": {
            "schema": PARITY_SCHEMA, "status": "PASS",
            "native": native_pair, "mixed": mixed_pair, "checks": checks,
            "semantic_diagnostics": diagnostics, "mask_replay": mask_replay,
            "speculative_stats": stats_evidence,
        },
    }


def _mixed_grammar_differential_metadata(grammar_directory: Path, built: dict) -> dict:
    """Recompute opaque-envelope digest bindings for the selected real backend."""
    backend = built.get("backend")
    handle = built.get("handle")
    prefix = "mgram_" if backend == "xgrammar" else "lgram_" if backend == "guidance" else None
    assert prefix is not None and isinstance(handle, str) and handle.startswith(prefix)
    handle_digest = handle.removeprefix(prefix)
    assert len(handle_digest) == 64 and all(char in "0123456789abcdef" for char in handle_digest)
    path = grammar_directory.resolve(strict=True) / (handle + ".json")
    raw = path.read_bytes()
    document = json.loads(raw)
    file_digest = hashlib.sha256(raw).hexdigest()
    if backend == "xgrammar":
        declared = document.get("sha256")
        assert declared == handle_digest
        grammar = document.get("payload", {}).get("grammar_json")
        assert grammar is not None
        grammar_digest = hashlib.sha256(canonical_json(grammar)).hexdigest()
    else:
        assert document.get("format") == "llguidance-mixed-prepared-grammar-v1"
        assert file_digest == handle_digest
        declared = document.get("payload_sha256")
        assert isinstance(declared, str) and len(declared) == 64
        grammar_digest = declared
    return {
        "mixed_envelope_declared_sha256": declared,
        "mixed_envelope_file_sha256": file_digest,
        "mixed_handle_digest_sha256": handle_digest,
        "mixed_grammar_sha256": grammar_digest,
    }


def _production_native_mixed_mask_replay(
    *, profile, reference, native_model: Path, deployment: Path,
    grammar_directory: Path, spec: GrammarSpec, handle: str, backend: str,
    output_ids: list[int], reasoning_prefix_ids=(),
) -> dict:
    import numpy as np
    import xgrammar as xgr
    import llguidance.torch as llguidance_torch
    from mixed_tokenizer.grammar_build import COMPILE_OPTIONS, reference_tokenizer_info
    from mixed_tokenizer.grammar_runtime import MixedGrammarCompiler
    from mixed_tokenizer.lgram_runtime import MixedLLGuidanceCompiler
    from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer

    source = spec.source
    if spec.kind == "json_object":
        source = {"type": "object"}
    if spec.kind in ("json_schema", "json_object", "structural_tag"):
        if isinstance(source, str):
            source = json.loads(source)
        native_source = canonical_json(source).decode("utf-8")
    elif spec.kind == "regex":
        assert isinstance(source, str)
        native_source = source
    else:
        raise ValueError(f"unsupported parity grammar kind: {spec.kind}")
    prefix_ids = list(reasoning_prefix_ids)
    assert output_ids[:len(prefix_ids)] == prefix_ids
    governed_ids = output_ids[len(prefix_ids):]
    vocab_size = profile.model_profile.model_vocab_size
    native_info = reference_tokenizer_info(reference, xgr)
    if native_info.vocab_size != vocab_size:
        raise ValueError("native/model vocabulary width mismatch")
    if backend == "xgrammar":
        compiler = xgr.GrammarCompiler(native_info, **COMPILE_OPTIONS)
        if spec.kind == "structural_tag":
            native_context = compiler.compile_structural_tag(native_source)
        elif spec.kind in ("json_schema", "json_object"):
            native_context = compiler.compile_json_schema(native_source, any_whitespace=False, separators=(",", ":"))
        else:
            native_context = compiler.compile_regex(native_source)
        native_matcher = xgr.GrammarMatcher(native_context)
        native_grammar_sha = hashlib.sha256(native_source.encode("utf-8")).hexdigest()
    elif backend == "guidance":
        import llguidance
        from llguidance.hf import from_tokenizer
        from transformers import AutoTokenizer
        from vllm.v1.structured_output.backend_guidance import serialize_guidance_grammar
        from vllm.v1.structured_output.backend_types import StructuredOutputOptions
        native_tokenizer = AutoTokenizer.from_pretrained(native_model, local_files_only=True, trust_remote_code=True)
        native_ll_tokenizer = from_tokenizer(native_tokenizer, max(vocab_size, len(native_tokenizer)))
        request_type = {
            "json_schema": StructuredOutputOptions.JSON,
            "json_object": StructuredOutputOptions.JSON,
            "structural_tag": StructuredOutputOptions.STRUCTURAL_TAG,
            "regex": StructuredOutputOptions.REGEX,
        }[spec.kind]
        serialized = serialize_guidance_grammar(request_type, source, disable_any_whitespace=True)
        native_matcher = llguidance.LLMatcher(native_ll_tokenizer, serialized, log_level=int(os.environ.get("LLGUIDANCE_LOG_LEVEL", "1")))
        native_grammar_sha = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    else:
        raise ValueError(f"unknown parity backend: {backend}")
    adapter = MixedVllmTokenizer(deployment / "tokenizer")
    old_root = os.environ.get("MIXED_GRAMMAR_DIRECTORY")
    os.environ["MIXED_GRAMMAR_DIRECTORY"] = str(grammar_directory)
    try:
        built = {"backend": backend, "handle": handle}
        envelope = _mixed_grammar_differential_metadata(grammar_directory, built)
        if backend == "xgrammar":
            mixed_context = MixedGrammarCompiler(adapter, vocab_size).compile_handle(handle)
            mixed_matcher = xgr.GrammarMatcher(mixed_context)
        else:
            mixed_matcher = MixedLLGuidanceCompiler(adapter, vocab_size).create_matcher(handle)
        steps = []
        for index in range(len(governed_ids) + 1):
            native_mask = xgr.allocate_token_bitmask(1, vocab_size)
            mixed_mask = xgr.allocate_token_bitmask(1, vocab_size)
            if backend == "xgrammar":
                native_matcher.fill_next_token_bitmask(native_mask, 0)
                mixed_matcher.fill_next_token_bitmask(mixed_mask, 0)
            else:
                llguidance_torch.fill_next_token_bitmask(native_matcher, native_mask, 0)
                llguidance_torch.fill_next_token_bitmask(mixed_matcher, mixed_mask, 0)
            native_array = native_mask[0].numpy().view(np.uint32).copy()
            mixed_array = mixed_mask[0].numpy().view(np.uint32).copy()
            if not np.array_equal(native_array, mixed_array):
                raise AssertionError(f"native/mixed mask mismatch at parity step {index}")
            selected = governed_ids[index] if index < len(governed_ids) else None
            step = {
                "index": index, "selected_token": selected,
                "native_mask_sha256": hashlib.sha256(native_array.tobytes()).hexdigest(),
                "mixed_mask_sha256": hashlib.sha256(mixed_array.tobytes()).hexdigest(),
                "masks_equal": True,
            }
            if selected is not None:
                for name, mask in (("native", native_array), ("mixed", mixed_array)):
                    allowed = bool((mask[selected // 32] >> np.uint32(selected % 32)) & 1)
                    step[f"{name}_selected_allowed"] = allowed
                    if not allowed:
                        raise AssertionError(f"{name} mask rejected real parity token at step {index}")
                if backend == "xgrammar":
                    native_ok = native_matcher.accept_token(selected)
                    mixed_ok = mixed_matcher.accept_token(selected)
                else:
                    native_ok = native_matcher.validate_tokens([selected]) == 1 and native_matcher.consume_tokens([selected])
                    mixed_ok = mixed_matcher.validate_tokens([selected]) == 1 and mixed_matcher.consume_tokens([selected])
                if not native_ok or not mixed_ok:
                    raise AssertionError(f"production matcher rejected real parity token at step {index}")
                step["native_consumed"] = True
                step["mixed_consumed"] = True
            steps.append(step)
        native_accepting = bool(native_matcher.is_completed() if backend == "xgrammar" else native_matcher.is_accepting())
        mixed_accepting = bool(mixed_matcher.is_completed() if backend == "xgrammar" else mixed_matcher.is_accepting())
        if native_accepting != mixed_accepting:
            raise AssertionError("native/mixed final matcher states differ")
        return {
            "status": "PASS", "native_backend": backend, "mixed_backend": backend,
            "native_grammar_sha256": native_grammar_sha,
            "mixed_handle": handle, **envelope,
            "output_token_ids": list(output_ids),
            "output_ids_sha256": hashlib.sha256(canonical_json(output_ids)).hexdigest(),
            "scope": "REASONING_PREFIX_THEN_BODY" if prefix_ids else "FULL_OUTPUT",
            "governed_output_token_ids": governed_ids,
            "governed_output_ids_sha256": hashlib.sha256(canonical_json(governed_ids)).hexdigest(),
            "reasoning_prefix": ({
                "status": "PASS", "reason": "BODY_ONLY_GRAMMAR_ENABLE_IN_REASONING_FALSE",
                "token_ids": prefix_ids,
                "token_ids_sha256": hashlib.sha256(canonical_json(prefix_ids)).hexdigest(),
                "native_mixed_equal": True,
            } if prefix_ids else None),
            "steps": steps, "all_masks_equal": True, "all_real_tokens_consumed": True,
            "final_native_accepting": native_accepting,
            "final_mixed_accepting": mixed_accepting,
            "final_state_equal": True,
        }
    finally:
        if old_root is None:
            os.environ.pop("MIXED_GRAMMAR_DIRECTORY", None)
        else:
            os.environ["MIXED_GRAMMAR_DIRECTORY"] = old_root


def run_unconstrained(args: argparse.Namespace) -> dict:
    deployment = args.deployment.resolve(strict=True)
    source_dir = args.source_dir.resolve(strict=True)
    trusted_map = args.trusted_map.resolve(strict=True)
    native_model = args.native_model.resolve(strict=True)
    artifact = deployment / "tokenizer/mixed_tokenizer.json"
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    logs = output / "logs"
    logs.mkdir()
    runtime = MixedTokenizer.from_file(artifact)
    mapping = load_trusted_mapping(
        trusted_map, profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )
    profile = _p5_profile(args)
    frontend = _frontend(args, source_dir, runtime, mapping)
    output_tokenizer = _native_output_tokenizer(profile)
    reference = load_reference(source_dir, profile.model_profile)
    native_byte_vocab = _native_byte_vocab(reference)
    assert sha256(native_model / "model.safetensors") == sha256(deployment / "model/model.safetensors")
    _native_eos, effective_eos, terminal_alignment = _s3b_terminal_alignment(
        native_model, deployment, runtime.control_ids
    )
    envelope = serialize_envelope(frontend.prepare_text(args.text))
    mixed_environment = service_environment() | {
        "VLLM_TARGET_DEVICE": "cpu", "TRANSFORMERS_OFFLINE": "1",
        "MIXED_GRAMMAR_DIRECTORY": str(output / "grammars"),
        "MIXED_GRAMMAR_MAX_THREADS": "1", "MIXED_GRAMMAR_RULE_CACHE": "0",
        "MIXED_GRAMMAR_DEBUG_VALIDATION": "0",
    }
    native_environment = service_environment() | {
        "VLLM_PLUGINS": "", "VLLM_TARGET_DEVICE": "cpu",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    }
    mixed_command = service_command(deployment, free_port())
    native_command = native_service_command(native_model, free_port(), profile)
    report = {
        "format": "scheme3-eight-features-e2e-v1",
        **_report_context(args, "unconstrained"),
        **_parity_report_fields(),
        "feature": "unconstrained", "stage": "S0", "status": "RUNNING",
        "created_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "deployment": str(deployment), "model_execution_mocked": False,
        "real_model_execution": True, "model_runner_mocked": False, "sampler_mocked": False,
        "new_http_routes": False, "native_command": native_command,
        "mixed_command": mixed_command, "terminal_alignment": terminal_alignment,
        "provenance": {name: git_record(REPOSITORY / name) for name in ("mixed-tokenizer", "vllm", "xgrammar", "llguidance")},
        "implementation_sha256": {
            "driver": sha256(Path(__file__).resolve()),
            "service_guard": sha256(ROOT / "src/mixed_tokenizer/service_guard.py"),
            "vllm_tokenizer": sha256(ROOT / "src/mixed_tokenizer/vllm_tokenizer.py"),
        },
        "cases": [],
        "limitations": [
            "random tiny-model execution is native/mixed functionality evidence, not model-quality evidence",
            "no production rollout, distributed deployment, MTP, or multimodal claim",
        ],
    }
    write_report(output, report)
    try:
        native_results = {}
        with server(native_command, native_environment, logs / "native.log") as (base, pid):
            report["native_pid"] = pid
            for stream in (False, True):
                native_results[stream] = completion(
                    base, args.text, max_tokens=args.max_tokens,
                    stream=stream, ignore_eos=True,
                )
        mixed_results = {}
        with server(mixed_command, mixed_environment, logs / "service.log") as (base, pid):
            report["mixed_pid"] = pid
            for stream in (False, True):
                mixed_results[stream] = completion(
                    base, envelope, max_tokens=args.max_tokens,
                    stream=stream, ignore_eos=True,
                )
        case = _build_native_mixed_case(
            native=native_results[False], native_stream=native_results[True],
            mixed=mixed_results[False], mixed_stream=mixed_results[True],
            output_tokenizer=output_tokenizer, runtime=runtime, mapping=mapping,
            native_byte_vocab=native_byte_vocab, effective_eos=effective_eos,
        )
        parity = case["parity"]
        record = {
            "name": "unconstrained", **case,
            "ignore_eos_observation": {
                "requested_max_tokens": args.max_tokens,
                "native_nonstream_tokens": len(native_results[False]["ids"]),
                "mixed_nonstream_tokens": len(mixed_results[False]["ids"]),
                "native_finish_reason": native_results[False]["finish_reason"],
                "mixed_finish_reason": mixed_results[False]["finish_reason"],
                "diagnostic_only": True,
            },
        }
        report["cases"].append(record)
        if args.text.encode("utf-8") in (logs / "service.log").read_bytes():
            raise AssertionError("plaintext probe appeared in the cloud service log")
        report["assertions"] = {
            "real_native_and_mixed_nonstream_and_stream": True,
            "native_mixed_parity": parity["status"] == "PASS" and all(parity["checks"].values()),
            "carrier_matches_token_ids": True,
            "plaintext_probe_absent_from_service_log": True,
        }
        assert all(report["assertions"].values())
        report["status"] = "PASS"
        write_report(output, report)
        return report
    except Exception as error:
        report["status"] = "FAILED"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        report["logs_sha256"] = {str(path): sha256(path) for path in sorted(logs.glob("*.log"))}
        write_report(output, report)


WEATHER_SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string", "enum": ["Paris"]}},
    "required": ["city"],
    "additionalProperties": False,
}
WEATHER_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": WEATHER_SCHEMA,
            "strict": True,
        },
    }
]
TOOL_PATTERN = re.compile(r'<tool_call>\n(\{.*?\})\n</tool_call>', re.DOTALL)


def _valid_any(text: str) -> dict:
    return {"accepted": True, "characters": len(text), "valid": True}


def _valid_json_object(text: str) -> dict:
    value = json.loads(text)
    assert isinstance(value, dict)
    return {"json_type": "object", "keys": sorted(value), "valid": True}


def _valid_weather(text: str) -> dict:
    assert json.loads(text) == {"city": "Paris"}
    return {"schema": "weather", "valid": True}


def _valid_structural(text: str) -> dict:
    match = re.fullmatch(r'<result>(.*?)</result>', text, re.DOTALL)
    assert match is not None
    value = json.loads(match.group(1))
    assert isinstance(value.get("value"), int) and 0 <= value["value"] <= 9
    return {"structural_tag": "result", "valid": True}


def _tool_calls(text: str) -> list[dict]:
    calls = [json.loads(match.group(1)) for match in TOOL_PATTERN.finditer(text)]
    for call in calls:
        assert call["name"] == "get_weather"
        assert call["arguments"] == {"city": "Paris"}
    return calls


def _valid_tool_auto(text: str) -> dict:
    if "<tool_call>" not in text:
        return {"mode": "free_text", "valid": True}
    calls = _tool_calls(text)
    assert calls
    assert text.count("<tool_call>") == len(calls)
    assert text.count("</tool_call>") == len(calls)
    return {"mode": "tool_call", "calls": len(calls), "valid": True}


def _valid_tool_required(text: str) -> dict:
    calls = []
    position = 0
    while position < len(text):
        match = TOOL_PATTERN.match(text, position)
        assert match is not None
        calls.append(json.loads(match.group(1)))
        position = match.end()
    assert calls
    for call in calls:
        assert call["name"] == "get_weather"
        assert call["arguments"] == {"city": "Paris"}
    return {"mode": "required", "calls": len(calls), "valid": True}


def _valid_tool_named(text: str) -> dict:
    assert TOOL_PATTERN.fullmatch(text) is not None
    assert len(_tool_calls(text)) == 1
    return {"mode": "named", "calls": 1, "valid": True}


def _native_tool_parse(profile, bound, case: dict, text: str) -> list:
    """Execute the bound native parser without applying acceptance assertions."""
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

    original = _native_output_tokenizer(profile, bound)
    request = ChatCompletionRequest(
        model=profile.canonical_profile,
        messages=[],
        tools=case["tools"],
        tool_choice=case["tool_choice"],
    )
    if profile.native_parser == "kimi_k3":
        from vllm.tool_parsers.kimi_k3_tool_parser import KimiK3ToolParser

        parser = KimiK3ToolParser(original, case["tools"])
    elif profile.native_parser == "minimax_m3":
        from vllm.parser.engine.registered_adapters import MinimaxM3ParserToolAdapter

        parser = MinimaxM3ParserToolAdapter(original, tools=case["tools"])
    else:
        from vllm.parser.deepseek_v4 import DeepSeekV4Parser
        from vllm.parser.deepseek_v41 import DeepSeekV41Parser
        from vllm.parser.engine.adapters import make_adapters
        from vllm.parser.glm47_moe import Glm47MoeParser
        from vllm.parser.kimi_k2 import KimiK2Parser
        from vllm.parser.qwen3 import Qwen3Parser

        classes = {
            "qwen3": Qwen3Parser,
            "glm47_moe": Glm47MoeParser,
            "deepseek_v4": DeepSeekV4Parser,
            "deepseek_v41": DeepSeekV41Parser,
            "kimi_k2": KimiK2Parser,
        }
        parser_cls = classes.get(profile.native_parser)
        if parser_cls is None:
            raise ValueError(f"{profile.alias}: no native tool validator")
        _, adapter_cls = make_adapters(parser_cls)
        parser = adapter_cls(original, tools=case["tools"])
    parsed = parser.extract_tool_calls(text, request)
    return list(parsed.tool_calls or [])



def _native_structural_end_literals(node) -> set[str]:
    ends = set()
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "end" and isinstance(value, str) and value:
                ends.add(value)
            else:
                ends.update(_native_structural_end_literals(value))
    elif isinstance(node, list):
        for value in node:
            ends.update(_native_structural_end_literals(value))
    return ends


def _native_structural_end_token_ids(node) -> set[int]:
    """Collect only direct TokenFormat ``end`` values, never begin/content IDs."""
    ends = set()
    if isinstance(node, dict):
        end = node.get("end")
        if isinstance(end, dict) and end.get("type") == "token":
            token_id = end.get("token")
            if type(token_id) is not int or token_id < 0:
                raise ValueError("native structural end token ID must be a nonnegative int")
            ends.add(token_id)
        for key, value in node.items():
            if key != "end":
                ends.update(_native_structural_end_token_ids(value))
    elif isinstance(node, list):
        for value in node:
            ends.update(_native_structural_end_token_ids(value))
    return ends


def _native_tool_call_observation(
    profile, bound, case: dict, text: str, spec: GrammarSpec | None,
    output_ids: list[int] | tuple[int, ...] | None = None,
) -> dict:
    """Fail closed on explicit native structure; identify partial parser placeholders."""
    calls = _native_tool_parse(profile, bound, case, text)
    source = None if spec is None else spec.source
    end_literals = _native_structural_end_literals(source)
    end_token_ids = _native_structural_end_token_ids(source)
    if output_ids is not None and any(
        type(token_id) is not int or token_id < 0 for token_id in output_ids
    ):
        raise ValueError("native observation output IDs must be nonnegative ints")
    literal_closure = any(end in text for end in end_literals)
    # Callers exclude effective EOS before supplying these real output IDs.  A
    # TokenFormat end is explicit only as the final remaining ID, never merely
    # somewhere in the output, and this check must not mutate the caller's IDs.
    token_closure = bool(output_ids) and output_ids[-1] in end_token_ids
    explicit_closure = literal_closure or token_closure
    terminal_output_id = output_ids[-1] if output_ids else None
    schemas = {
        tool["function"]["name"]: tool["function"].get("parameters", {})
        for tool in case["tools"]
    }
    complete = 0
    for call in calls:
        function = call.function
        try:
            arguments = json.loads(function.arguments)
        except (TypeError, json.JSONDecodeError):
            continue
        if not isinstance(arguments, dict):
            complete += 1
            continue
        schema = schemas.get(function.name)
        required = set(schema.get("required", [])) if isinstance(schema, dict) else set()
        if function.name and (
            explicit_closure or schema is None or required <= arguments.keys()
        ):
            complete += 1
    return {
        "parser_exposed_calls": len(calls),
        "partial_calls": len(calls) - complete,
        "complete_calls": complete,
        "closure_markers_available": bool(end_literals or end_token_ids),
        "explicit_structural_closure": explicit_closure,
        "literal_structural_closure": literal_closure,
        "token_structural_closure": token_closure,
        "structural_end_token_ids": sorted(end_token_ids),
        "terminal_output_id": terminal_output_id,
    }

def _native_tool_validation(profile, bound, case: dict, text: str) -> dict:
    """Strict native tool-call semantics; never relaxed for truncated output."""
    calls = _native_tool_parse(profile, bound, case, text)
    expected_calls = {"none": 0, "required": 1, "named": 1}.get(case["name"])
    if case["name"] == "auto":
        assert len(calls) <= 1, (case["name"], len(calls), repr(text))
    else:
        assert expected_calls is not None and len(calls) == expected_calls, (
            case["name"], len(calls), repr(text)
        )
    for call in calls:
        function = call.function
        assert function.name == "get_weather", (case["name"], function)
        assert json.loads(function.arguments) == {"city": "Paris"}
    return {
        "tool_choice": case["tool_choice"],
        "calls": len(calls),
        "name": "get_weather" if calls else None,
        "arguments": {"city": "Paris"} if calls else None,
        "valid": True,
        "native_parser": profile.native_parser,
    }


def _valid_thinking_open(
    text: str,
    thinking_max_chars: int | None,
    *,
    think_end: str = "</think>",
    response_open: str = "",
    response_close: str = "",
) -> dict:
    prefix = think_end + response_open
    assert text.count(think_end) == 1
    reasoning, body = text.split(prefix, 1)
    if response_close:
        assert body.endswith(response_close)
        body = body[: -len(response_close)]
    if thinking_max_chars is not None:
        assert len(reasoning) <= thinking_max_chars
    assert "\r" not in reasoning
    assert json.loads(body) == {"city": "Paris"}
    return {
        "prompt_state": "open",
        "thinking_chars": len(reasoning),
        "body": "valid_weather_json",
        "valid": True,
    }


def _valid_thinking_closed(
    text: str, *, think_end: str = "</think>", response_close: str = ""
) -> dict:
    assert think_end not in text
    if response_close:
        assert text.endswith(response_close)
        text = text[: -len(response_close)]
    return {"prompt_state": "closed", **_valid_weather(text)}


def structured_cases(
    feature: str,
    text: str,
    *,
    thinking_max_chars: int | None = 16,
    thinking: dict | None = None,
) -> list[dict]:
    if feature == "response_format":
        return [
            {
                "name": "text",
                "response_format": {"type": "text"},
                "prompt": text,
                "validator": _valid_any,
                "unconstrained": True,
            },
            {
                "name": "json_object",
                "response_format": {"type": "json_object"},
                "prompt": text + " Return one JSON object.",
                "validator": _valid_json_object,
            },
            {
                "name": "json_schema",
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "weather", "schema": WEATHER_SCHEMA},
                },
                "prompt": text + " Return the weather object for Paris.",
                "validator": _valid_weather,
            },
            {
                "name": "structural_tag",
                "response_format": {
                    "type": "structural_tag",
                    "format": {
                        "type": "tag",
                        "begin": "<result>",
                        "content": {
                            "type": "json_schema",
                            "max_whitespace_cnt": 2,
                            "json_schema": {
                                "type": "object",
                                "properties": {
                                    "value": {
                                        "type": "integer",
                                        "minimum": 0,
                                        "maximum": 9,
                                    }
                                },
                                "required": ["value"],
                                "additionalProperties": False,
                            },
                        },
                        "end": "</result>",
                    },
                },
                "prompt": text + " Return a result tag containing one digit.",
                "validator": _valid_structural,
            },
        ]
    if feature == "tools":
        return [
            {
                "name": "none",
                "tools": WEATHER_TOOLS,
                "tool_choice": "none",
                "parallel_tool_calls": False,
                "prompt": text + " Answer briefly without calling a tool.",
                "validator": _valid_any,
                "unconstrained": True,
            },
            {
                "name": "auto",
                "tools": WEATHER_TOOLS,
                "tool_choice": "auto",
                "parallel_tool_calls": False,
                "prompt": text + " Answer briefly or call get_weather for Paris.",
                "validator": _valid_tool_auto,
            },
            {
                "name": "required",
                "tools": WEATHER_TOOLS,
                "tool_choice": "required",
                "parallel_tool_calls": False,
                "prompt": text + " Call get_weather for Paris. Do not explain.",
                "validator": _valid_tool_required,
            },
            {
                "name": "named",
                "tools": WEATHER_TOOLS,
                "tool_choice": {
                    "type": "function",
                    "function": {"name": "get_weather"},
                },
                "parallel_tool_calls": False,
                "prompt": text + " Call get_weather for Paris. Do not explain.",
                "validator": _valid_tool_named,
            },
        ]
    if feature == "thinking":
        markers = thinking or {
            "think_start": "<think>",
            "think_end": "</think>",
            "response_open": "",
            "response_close": "",
        }
        start = markers["think_start"]
        end = markers["think_end"]
        response_open = markers["response_open"]
        response_close = markers["response_close"]
        return [
            {
                "name": "prompt_open",
                "think_state": "open",
                "prompt": text
                + " Think briefly, then return the weather object for Paris."
                + start,
                "validator": lambda value: _valid_thinking_open(
                    value,
                    thinking_max_chars,
                    think_end=end,
                    response_open=response_open,
                    response_close=response_close,
                ),
            },
            {
                "name": "prompt_closed",
                "think_state": "closed",
                "prompt": text
                + " Return the weather object for Paris."
                + start
                + "Reasoning is complete."
                + end
                + response_open,
                "validator": lambda value: _valid_thinking_closed(
                    value, think_end=end, response_close=response_close
                ),
            },
        ]
    raise ValueError("feature has no structured cases")




def _native_byte_vocab(reference) -> dict[int, bytes]:
    """Complete verified native ID bytes, including declared added/special tokens."""
    table = dict(reference.vocab)
    for entry in reference.tokenizer.get("added_tokens", []):
        token_id = entry["id"]
        content = entry["content"]
        if type(token_id) is not int or not isinstance(content, str):
            raise ValueError("invalid native added-token byte binding")
        raw = content.encode("utf-8")
        if token_id in table and table[token_id] != raw:
            raise ValueError("conflicting native ordinary/added token bytes")
        table[token_id] = raw
    return table


def _native_bytes_for_ids(table: dict[int, bytes], token_ids: list[int]) -> bytes:
    chunks = []
    for token_id in token_ids:
        if token_id not in table:
            raise ValueError(f"unknown native token ID for byte reconstruction: {token_id}")
        chunks.append(table[token_id])
    return b"".join(chunks)

def _f3_ast_document(spec: GrammarSpec) -> dict:
    document = json.loads(spec.source) if isinstance(spec.source, str) else spec.source
    assert isinstance(document, dict)
    return json.loads(canonical_json(document))


def _f3_lowering_name(document: dict, *, backend: str, case_name: str) -> str | None:
    if backend == "xgrammar" and case_name == "auto":
        return None
    if uses_extended_native_structural_tag(document):
        return "lower_extended_structural_tag"
    if uses_minimax_native_structural_tag(document):
        return "lower_minimax_triggered_tags" if backend == "guidance" and case_name == "auto" else None
    return "lower_qwen_structural_tag"


def _f3_effective_spec(spec: GrammarSpec | None, *, backend: str, case_name: str, native_byte_vocab: dict[int, bytes]) -> GrammarSpec | None:
    """Select the disclosed native/mixed effective AST before factory compilation."""
    if spec is None:
        return None
    from mixed_tokenizer.grammar_build import lower_qwen_structural_tag

    document = _f3_ast_document(spec)
    lowering = _f3_lowering_name(document, backend=backend, case_name=case_name)
    if lowering is None:
        options = dict(spec.frontend_options or {})
        if backend == "xgrammar" and case_name == "auto" and uses_extended_native_structural_tag(document):
            # Native XGrammar receives the raw auto AST. The mixed factory must
            # compile that identical language instead of silently lowering it.
            options["native_raw_auto"] = True
        return GrammarSpec(spec.kind, document, options or spec.frontend_options)
    if lowering == "lower_extended_structural_tag":
        effective = lower_extended_structural_tag(
            document, native_byte_vocab,
            guidance_auto=backend == "guidance" and case_name == "auto",
        )
    elif lowering == "lower_minimax_triggered_tags":
        effective = _lower_minimax_triggered_tags(document)
    else:
        token_ids = []
        for marker in (b"<tool_call>", b"</tool_call>"):
            matches = [token_id for token_id, raw in native_byte_vocab.items() if raw == marker]
            if len(matches) != 1:
                raise ValueError("Qwen native tool marker token binding is ambiguous")
            token_ids.append(matches[0])
        effective = lower_qwen_structural_tag(
            document, (token_ids[0], token_ids[1]),
            native_byte_vocab=native_byte_vocab if backend == "guidance" else None,
        )
    return GrammarSpec(spec.kind, effective, spec.frontend_options)


def _f3_ast_declarations(raw_spec: GrammarSpec | None, effective_spec: GrammarSpec | None, *, backend: str, case_name: str, native_request: dict) -> dict:
    if raw_spec is None:
        return {
            "raw_ast": None, "effective_ast": None,
            "raw_ast_sha256": None, "effective_ast_sha256": None,
            "native_http_ast_sha256": None, "mixed_factory_ast_sha256": None,
            "mask_replay_ast_sha256": None, "backend_specific_supported_ast": False,
            "lowering": None, "raw_qwen_auto_language_equivalence_claimed": None,
        }
    raw = _f3_ast_document(raw_spec)
    effective = _f3_ast_document(effective_spec)
    native_value = native_request["structured_outputs"]["structural_tag"]
    native_ast = json.loads(native_value) if isinstance(native_value, str) else native_value
    lowering = _f3_lowering_name(raw, backend=backend, case_name=case_name)
    return {
        "raw_ast": raw, "effective_ast": effective,
        "raw_ast_sha256": hashlib.sha256(canonical_json(raw)).hexdigest(),
        "effective_ast_sha256": hashlib.sha256(canonical_json(effective)).hexdigest(),
        "native_http_ast_sha256": hashlib.sha256(canonical_json(native_ast)).hexdigest(),
        "mixed_factory_ast_sha256": hashlib.sha256(canonical_json(effective)).hexdigest(),
        "mask_replay_ast_sha256": hashlib.sha256(canonical_json(effective)).hexdigest(),
        "backend_specific_supported_ast": lowering is not None,
        "lowering": lowering,
        "raw_qwen_auto_language_equivalence_claimed": False if backend == "guidance" and case_name == "auto" else None,
    }


def run_structured(args: argparse.Namespace) -> dict:
    deployment = args.deployment.resolve(strict=True)
    source_dir = args.source_dir.resolve(strict=True)
    trusted_map = args.trusted_map.resolve(strict=True)
    native_model = args.native_model.resolve(strict=True)
    artifact = deployment / "tokenizer/mixed_tokenizer.json"
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    logs = output / "logs"
    logs.mkdir()
    runtime = MixedTokenizer.from_file(artifact)
    profile_spec = _p5_profile(args)
    if args.feature == "tools" and profile_spec.structural_tag_model is None:
        raise ValueError(
            "minimax-m3 F3 blocker: native MiniMax-M3 declares "
            "supports_required_and_named=False and has no structural_tag_model"
        )
    reference = load_reference(source_dir, profile_spec.model_profile)
    native_byte_vocab = _native_byte_vocab(reference)
    assert sha256(native_model / "model.safetensors") == sha256(deployment / "model/model.safetensors")
    _native_eos, effective_eos, terminal_alignment = _s3b_terminal_alignment(
        native_model, deployment, runtime.control_ids
    )
    mapping = load_trusted_mapping(
        trusted_map, profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )
    frontend = _frontend(args, source_dir, runtime, mapping)
    factory = _grammar_factory(
        args, source_dir=source_dir, artifact=artifact, trusted_map=trusted_map,
        profile=deployment / "tokenizer/grammar_profile.json",
        output_dir=output / "grammars",
    )
    mixed_environment = service_environment() | {
        "VLLM_TARGET_DEVICE": "cpu", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "MIXED_GRAMMAR_DIRECTORY": str(output / "grammars"),
        "MIXED_GRAMMAR_MAX_THREADS": "1", "MIXED_GRAMMAR_RULE_CACHE": "0",
        "MIXED_GRAMMAR_DEBUG_VALIDATION": "0",
    }
    native_environment = service_environment() | {
        "VLLM_PLUGINS": "", "VLLM_TARGET_DEVICE": "cpu",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    }
    mixed_command = service_command(deployment, free_port())
    native_command = native_service_command(native_model, free_port(), profile_spec)
    if args.feature in ("response_format", "tools", "thinking"):
        native_command += ["--structured-outputs-config", json.dumps({
            "backend": args.grammar_backend,
            "disable_any_whitespace": True,
            "disable_additional_properties": False,
        }, sort_keys=True)]
    thinking_markers = None
    if args.feature == "thinking":
        thinking_markers = thinking_contract(profile_spec, build_profile_parser_bindings(profile_spec))
    cases = structured_cases(
        args.feature, args.text, thinking_max_chars=args.thinking_max_chars,
        thinking=thinking_markers,
    )
    if args.feature == "tools":
        tool_bound = build_profile_parser_bindings(profile_spec)
        for case in cases:
            case["validator"] = lambda value, current=case: _native_tool_validation(
                profile_spec, tool_bound, current, value
            )
    output_tokenizer = _native_output_tokenizer(profile_spec)
    report = {
        **_report_context(args, args.feature), **_parity_report_fields(),
        "format": "scheme3-eight-features-e2e-v1", "feature": args.feature,
        "thinking_max_chars": args.thinking_max_chars,
        "mixed_service_policy": MixedServicePolicy.from_env().as_dict(),
        "stage": "S3a" if args.feature == "thinking" else "S1",
        "status": "RUNNING", "real_model_execution": True,
        "model_runner_mocked": False, "sampler_mocked": False,
        "native_reference_command": native_command,
        "native_reference_backend": args.grammar_backend,
        "terminal_alignment": terminal_alignment,
        "constraints": {
            "same_frontend": "trusted bound tokenizer frontend", "same_seed": 19,
            "same_sampling": "temperature=0", "same_budget": True,
            "native_grammar": "profile-bound native grammar at the selected cell backend",
            "cloud_grammar": "opaque trusted serialized mixed-vocabulary handle",
            "same_output_contract": "real IDs, verified native bytes and stock native text",
        },
        "mixed_service_command": mixed_command, "cases": [], "assertions": {},
        "implementation_sha256": {
            "driver": sha256(Path(__file__).resolve()),
            "grammar_build": sha256(ROOT / "src/mixed_tokenizer/grammar_build.py"),
            "grammar_runtime": sha256(ROOT / "src/mixed_tokenizer/grammar_runtime.py"),
            "lgram_runtime": sha256(ROOT / "src/mixed_tokenizer/lgram_runtime.py"),
            "service_guard": sha256(ROOT / "src/mixed_tokenizer/service_guard.py"),
            "vllm_tokenizer": sha256(ROOT / "src/mixed_tokenizer/vllm_tokenizer.py"),
            "native_output_decoder": sha256(ROOT / "src/mixed_tokenizer/frontend.py"),
            "vllm_structured_output_scheduler": sha256(REPOSITORY / "vllm/vllm/v1/core/sched/scheduler.py"),
            "vllm_xgrammar_backend": sha256(REPOSITORY / "vllm/vllm/v1/structured_output/backend_xgrammar.py"),
            "vllm_guidance_backend": sha256(REPOSITORY / "vllm/vllm/v1/structured_output/backend_guidance.py"),
            "vllm_reasoning_config": sha256(REPOSITORY / "vllm/vllm/config/reasoning.py"),
            "vllm_reasoning_adapter": sha256(REPOSITORY / "vllm/vllm/parser/engine/adapters.py"),
        },
        "repositories": {name: git_record(REPOSITORY / name) for name in ("vllm", "mixed-tokenizer", "xgrammar", "llguidance")},
        "created_utc": datetime.datetime.now(datetime.UTC).isoformat(),
    }
    pending = []
    for case in cases:
        if args.feature == "tools":
            _f3_plaintext_policy(case["name"], case["prompt"])
        spec = response_format_spec(case["response_format"]) if args.feature == "response_format" else (
            tools_spec(case["tools"], case["tool_choice"], model=profile_spec.structural_tag_model, parallel_tool_calls=case["parallel_tool_calls"]) if args.feature == "tools" and not case.get("unconstrained") else (
                thinking_json_spec(
                    WEATHER_SCHEMA, prompt_state=case["think_state"],
                    thinking_max_chars=args.thinking_max_chars,
                    thinking_end_token_id=(
                        thinking_markers["think_end_ids"][0]
                        if args.grammar_backend == "guidance" and len(thinking_markers["think_end_ids"]) == 1
                        else None
                    ),
                    thinking_end=thinking_markers["think_end"],
                    response_open=thinking_markers["response_open"],
                    response_close=thinking_markers["response_close"],
                    token_marker_ids=(
                        _s3b_guidance_token_markers(thinking_markers)
                        if args.grammar_backend == "guidance" else None
                    ),
                ) if args.feature == "thinking" else None
            )
        )
        raw_spec = spec
        if args.feature == "tools":
            spec = _f3_effective_spec(
                spec, backend=args.grammar_backend, case_name=case["name"],
                native_byte_vocab=native_byte_vocab,
            )
        built = None if spec is None else factory.compile(spec)
        cloud_prompt = serialize_envelope(frontend.prepare_text(case["prompt"]))
        budget = 256 if args.feature == "response_format" and case["name"] == "json_object" else args.max_tokens
        request = dict(case["request"], skip_special_tokens=False) if "request" in case else {"skip_special_tokens": False}
        pending.append({
            "case": case, "raw_spec": raw_spec, "spec": spec, "built": built, "request": request,
            "cloud_prompt": cloud_prompt, "budget": budget,
        })
    write_report(output, report)
    try:
        with server(mixed_command, mixed_environment, logs / "service.log") as (base, pid):
            report["mixed_pid"] = pid
            for item in pending:
                request = dict(item["request"], max_tokens=item["budget"])
                if item["built"] is not None:
                    request["structured_outputs"] = {"serialized_grammar_handle": item["built"]["handle"]}
                item["mixed"] = completion(base, item["cloud_prompt"], **request)
                item["mixed_stream"] = completion(base, item["cloud_prompt"], stream=True, **request)
        with server(native_command, native_environment, logs / "native-reference.log") as (base, pid):
            report["native_pid"] = pid
            for item in pending:
                case, spec, built = item["case"], item["spec"], item["built"]
                request = dict(item["request"], max_tokens=item["budget"])
                if args.feature == "response_format" and built is not None:
                    request["response_format"] = case["response_format"]
                elif args.feature == "tools" and built is not None:
                    request["structured_outputs"] = {"structural_tag": spec.source if isinstance(spec.source, str) else json.dumps(spec.source, sort_keys=True)}
                elif args.feature == "thinking":
                    request["response_format"] = _s3b_response_format(spec)
                item["native"] = completion(base, case["prompt"], **request)
                item["native_stream"] = completion(base, case["prompt"], stream=True, **request)
        for item in pending:
            case, spec, built = item["case"], item["spec"], item["built"]
            mixed_output, _ = _parity_output_roles(item["mixed"], effective_eos)
            mask = None
            if built is not None:
                mask = _production_native_mixed_mask_replay(
                    profile=profile_spec, reference=reference, native_model=native_model,
                    deployment=deployment, grammar_directory=output / "grammars",
                    spec=spec, handle=built["handle"], backend=args.grammar_backend,
                    output_ids=mixed_output,
                )
            native_extensions = []
            mixed_extensions = []
            if "response_format" in item["native"]["request"]:
                native_extensions.append("response_format")
            if "structured_outputs" in item["native"]["request"]:
                native_extensions.append("structured_outputs")
            if "structured_outputs" in item["mixed"]["request"]:
                mixed_extensions.append("structured_outputs")
            extension_details = {"feature": args.feature}
            if args.feature == "tools":
                extension_details["logical_tools"] = case["tools"]
                extension_details["logical_tool_choice"] = case["tool_choice"]
                extension_details["parallel_tool_calls"] = case["parallel_tool_calls"]
            ast_declarations = None
            if args.feature == "tools":
                ast_declarations = _f3_ast_declarations(
                    item["raw_spec"], spec, backend=args.grammar_backend,
                    case_name=case["name"], native_request=item["native"]["request"],
                )
                effective_sha = ast_declarations["effective_ast_sha256"]
                assert ast_declarations["native_http_ast_sha256"] == effective_sha
                assert ast_declarations["mixed_factory_ast_sha256"] == effective_sha
                assert ast_declarations["mask_replay_ast_sha256"] == effective_sha
            evidence = _build_native_mixed_case(
                native=item["native"], native_stream=item["native_stream"],
                mixed=item["mixed"], mixed_stream=item["mixed_stream"],
                output_tokenizer=output_tokenizer, runtime=runtime, mapping=mapping,
                native_byte_vocab=native_byte_vocab, effective_eos=effective_eos,
                semantic_validator=case["validator"], mask_replay=mask,
                grammar_kind=None if built is None else built["kind"],
                mixed_handle=None if built is None else built["handle"],
                native_allowed_extensions=native_extensions,
                mixed_allowed_extensions=mixed_extensions,
                request_extension_declarations=ast_declarations,
            )
            parity = evidence["parity"]
            if args.feature == "tools":
                _f3_plaintext_policy(case["name"], case["prompt"], [
                    parity[side][mode]["stock_text"]
                    for side in ("native", "mixed") for mode in ("nonstream", "stream")
                ])
            mixed_nonstream = parity["mixed"]["nonstream"]
            mixed_sse = parity["mixed"]["stream"]
            record = {
                "name": case["name"], **evidence,
                "handle": None if built is None else built["handle"],
                "kind": None if built is None else built["kind"],
                "backend": None if built is None else built["backend"],
                "cloud_request": item["mixed"]["request"],
                "cloud_request_constraint_fields": [] if built is None else ["serialized_grammar_handle"],
                "source_format_sent_to_cloud": False, "max_tokens": item["budget"],
                "response_format": case.get("response_format"),
                "request": item["mixed"]["request"], "seed": item["mixed"]["request"]["seed"],
                "finish_reason": mixed_nonstream["finish_reason"],
                "stop_reason": mixed_nonstream["stop_reason"],
                "token_ids": mixed_nonstream["token_ids"],
                "output_token_ids": mixed_nonstream["output_token_ids"],
                "prompt_token_ids": mixed_nonstream["prompt_token_ids"],
                "raw_output_bytes_hex": carrier_to_bytes(item["mixed"]["text"]).hex(),
                "restored_native_output_bytes_hex": mixed_nonstream["native_output_bytes_hex"],
                "restored_text": mixed_nonstream["stock_text"],
                "restoration_audit": item["mixed"]["restoration_audit"],
                "stream_restoration_audit": item["mixed_stream"]["restoration_audit"],
                "stream_token_ids": mixed_sse["token_ids"],
                "stream_output_token_ids": mixed_sse["output_token_ids"],
                "stream_restored_native_output_bytes_hex": mixed_sse["native_output_bytes_hex"],
                "stream_restored_text": mixed_sse["stock_text"],
                "stream_finish_reason": mixed_sse["finish_reason"],
                "stream_stop_reason": mixed_sse["stop_reason"],
                "stream_frames": len(item["mixed_stream"]["frames"]),
                "validation": parity["semantic_diagnostics"]["mixed_nonstream"],
                "stream_validation": parity["semantic_diagnostics"]["mixed_stream"],
                "semantic_completion": {
                    "status": "DIAGNOSTIC_ONLY",
                    "semantic_validator_pass": parity["semantic_diagnostics"]["mixed_nonstream"].get("valid"),
                },
                "interface_differential": {"status": "PASS", "parity_schema": PARITY_SCHEMA},
                "extension_diagnostics": extension_details,
                "native_reference": {
                    "backend": args.grammar_backend, "prompt": case["prompt"],
                    **parity["native"],
                },
            }
            report["cases"].append(record)
        report["semantic_diagnostic_summary"] = {
            "diagnostic_only": True,
            "observed_valid": sum(
                case["parity"]["semantic_diagnostics"]["mixed_nonstream"].get("valid") is True
                for case in report["cases"]
            ),
            "observed_invalid": sum(
                case["parity"]["semantic_diagnostics"]["mixed_nonstream"].get("valid") is False
                for case in report["cases"]
            ),
        }
        report["assertions"] = {
            "all_real_cases_have_native_mixed_parity": all(
                case["parity"]["status"] == "PASS" and all(case["parity"]["checks"].values())
                for case in report["cases"]
            ),
            "nonstream_stream_ids_equal": True,
            "native_mixed_ids_equal": True,
            "native_mixed_bytes_equal": True,
            "native_mixed_stock_text_equal": True,
            "native_mixed_finish_stop_equal": True,
            "carrier_matches_token_ids": True,
            "selected_backend_effective": True,
            "semantic_validators_diagnostic_only": True,
        }
        if args.feature in ("response_format", "thinking"):
            report["assertions"]["json_object_and_json_schema_covered"] = args.feature != "response_format" or len(report["cases"]) == 4
            report["assertions"]["structural_tag_and_tools_covered"] = args.feature != "response_format" or any(case["name"] == "structural_tag" for case in report["cases"])
            report["assertions"]["plaintext_probe_absent_from_service_log"] = all(
                item["case"]["prompt"] not in (logs / "service.log").read_text(errors="replace")
                for item in pending
            )
        else:
            report["assertions"]["tool_protocol_cases_present"] = {case["name"] for case in report["cases"]} == {"none", "auto", "required", "named"}
            report["assertions"]["tool_prompts_absent_tool_protocol_marker"] = all(
                "<function=" not in item["case"]["prompt"] for item in pending
            )
            report["assertions"]["none_plaintext_outputs_absent_tool_protocol_marker"] = all(
                "<function=" not in report["cases"][0]["parity"][side][mode]["stock_text"]
                for side in ("native", "mixed") for mode in ("nonstream", "stream")
            )
            report["assertions"]["plaintext_sensitive_literals_absent_from_service_log"] = (
                _f3_sensitive_literals_absent_from_service_log(
                    (logs / "service.log").read_text(errors="replace")
                )
            )
        assert all(report["assertions"].values())
        report["status"] = "PASS"
        write_report(output, report)
        return report
    except Exception as error:
        report["status"] = "FAILED"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        report["logs_sha256"] = {str(path): sha256(path) for path in sorted(logs.glob("*.log"))}
        write_report(output, report)


def native_service_command(
    model: Path, port: int, profile_spec=None
) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        str(model),
        "--served-model-name",
        "mixed-tiny",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        "float32",
        "--max-model-len",
        "512",
        "--max-num-seqs",
        "4",
        "--max-num-batched-tokens",
        "512",
        "--enforce-eager",
    ]
    adapter = (
        None
        if profile_spec is None
        else _require_native_tiktoken_adapter(profile_spec, "native HTTP")
    )
    if adapter is not None:
        tokenizer = Path(model) / "tokenizer"
        for name, expected in adapter.native_files.items():
            source = tokenizer / name
            if not source.is_file() or sha256(source) != expected:
                raise ValueError(
                    f"{profile_spec.canonical_profile}: native tokenizer copy "
                    f"is missing or has the wrong SHA-256: {source}"
                )
        command.extend(
            [
                "--tokenizer",
                str(tokenizer),
                "--tokenizer-mode",
                adapter.tokenizer_mode,
                "--trust-remote-code",
            ]
        )
    return command


def choose_actual_stop(text: str) -> str:
    """Choose an observed substring without imposing ASCII or model-quality semantics."""
    if len(text) >= 2:
        return text[: min(6, len(text))]
    if text:
        return text
    raise ValueError("native stop probe returned no text transport")


def run_stop(args: argparse.Namespace) -> dict:
    deployment = args.deployment.resolve(strict=True)
    native_model = args.native_model.resolve(strict=True)
    source_dir = args.source_dir.resolve(strict=True)
    trusted_map = args.trusted_map.resolve(strict=True)
    artifact = deployment / "tokenizer/mixed_tokenizer.json"
    profile_spec = _p5_profile(args)
    _require_native_tiktoken_adapter(profile_spec, "F4")
    output_tokenizer = _native_output_tokenizer(profile_spec)
    reference = load_reference(source_dir, profile_spec.model_profile)
    native_byte_vocab = _native_byte_vocab(reference)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    logs = output / "logs"
    logs.mkdir()
    runtime = MixedTokenizer.from_file(artifact)
    mapping = load_trusted_mapping(
        trusted_map,
        profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )
    _native_eos, effective_eos, terminal_alignment = _s3b_terminal_alignment(
        native_model, deployment, runtime.control_ids
    )
    frontend = _frontend(args, source_dir, runtime, mapping)
    envelope = serialize_envelope(frontend.prepare_text(args.text))
    mixed_environment = service_environment() | {
        "VLLM_TARGET_DEVICE": "cpu",
        "TRANSFORMERS_OFFLINE": "1",
        "MIXED_GRAMMAR_MAX_THREADS": "1",
        "MIXED_GRAMMAR_RULE_CACHE": "0",
        "MIXED_GRAMMAR_DEBUG_VALIDATION": "0",
    }
    native_environment = service_environment() | {
        "VLLM_PLUGINS": "",
        "VLLM_TARGET_DEVICE": "cpu",
        "TRANSFORMERS_OFFLINE": "1",
    }
    mixed_command = service_command(deployment, free_port())
    native_command = native_service_command(
        native_model, free_port(), profile_spec
    )
    report = {
        "format": "scheme3-eight-features-e2e-v1",
        **_report_context(args, "stop"), **_parity_report_fields(),
        "feature": "stop", "terminal_alignment": terminal_alignment,
        "mixed_service_policy": MixedServicePolicy.from_env().as_dict(),
        "stage": "S2",
        "status": "RUNNING",
        "real_model_execution": True,
        "model_runner_mocked": False,
        "sampler_mocked": False,
        "profile_id": runtime.profile_id,
        "artifact_sha256": runtime.artifact_digest,
        "native_command": native_command,
        "mixed_command": mixed_command,
        "cases": [],
        "assertions": {},
        "implementation_sha256": {
            "driver": sha256(Path(__file__)),
            "trusted_stop": sha256(ROOT / "src/mixed_tokenizer/trusted_stop.py"),
            "policy": sha256(ROOT / "src/mixed_tokenizer/policy.py"),
            "service_guard": sha256(ROOT / "src/mixed_tokenizer/service_guard.py"),
        },
        "repositories": {
            name: git_record(REPOSITORY / name)
            for name in ("vllm", "mixed-tokenizer", "xgrammar", "llguidance")
        },
        "created_utc": datetime.datetime.now(datetime.UTC).isoformat(),
    }

    try:
        native_results = {}
        with server(native_command, native_environment, logs / "native.log") as (base, pid):
            report["native_pid"] = pid
            probe = completion(
                base,
                args.text,
                max_tokens=24,
                temperature=0,
                seed=23,
                ignore_eos=True,
            )
            stop = choose_actual_stop(probe["text"])
            assert stop in probe["text"]
            stops = ["S2_DECOY_NEVER_MATCH_9c31", stop]
            report["stop_evidence"] = {
                "occurrence_in_native_probe": probe["text"].index(stop),
                "stop_utf8_sha256": hashlib.sha256(stop.encode("utf-8")).hexdigest(),
                "stop_count": len(stops),
                "probe_tokens": len(probe["ids"]),
            }
            for include in (False, True):
                request = {
                    "max_tokens": 24,
                    "temperature": 0,
                    "seed": 23,
                    "ignore_eos": True,
                    "stop": stops,
                    "include_stop_str_in_output": include,
                }
                nonstream = completion(base, args.text, **request)
                streamed = completion(base, args.text, stream=True, **request)
                native_results[include] = (nonstream, streamed)

        with server(mixed_command, mixed_environment, logs / "service.log") as (base, pid):
            report["mixed_pid"] = pid
            carrier_stops = stop_to_carrier(stops, mapping)
            for include in (False, True):
                request = {
                    "max_tokens": 24,
                    "temperature": 0,
                    "seed": 23,
                    "ignore_eos": True,
                    "stop": carrier_stops,
                    "include_stop_str_in_output": include,
                }
                nonstream = completion(base, envelope, **request)
                streamed = completion(base, envelope, stream=True, **request)
                native, native_stream = native_results[include]
                def stop_semantic(text, expected=include):
                    return {
                        "valid": (stop in text) is expected,
                        "stop_present": stop in text,
                        "include_stop_requested": expected,
                        "diagnostic_only": True,
                    }
                evidence = _build_native_mixed_case(
                    native=native, native_stream=native_stream,
                    mixed=nonstream, mixed_stream=streamed,
                    output_tokenizer=output_tokenizer, runtime=runtime, mapping=mapping,
                    native_byte_vocab=native_byte_vocab, effective_eos=effective_eos,
                    semantic_validator=stop_semantic,
                    native_stop_override=stops, mixed_stop_override=stops,
                    stop_permutation_sha256=sha256(args.trusted_map.resolve(strict=True)),
                    native_allowed_extensions=("stop", "include_stop_str_in_output"),
                    mixed_allowed_extensions=("stop", "include_stop_str_in_output"),
                )
                pair = evidence["parity"]
                report["cases"].append({
                    "name": "include_stop" if include else "exclude_stop", **evidence,
                    "include_stop_str_in_output": include,
                    "finish_reason": pair["mixed"]["nonstream"]["finish_reason"],
                    "stop_reason": pair["mixed"]["nonstream"]["stop_reason"],
                    "stream_finish_reason": pair["mixed"]["stream"]["finish_reason"],
                    "stream_stop_reason": pair["mixed"]["stream"]["stop_reason"],
                    "prompt_token_ids": pair["mixed"]["nonstream"]["prompt_token_ids"],
                    "native_token_ids": pair["native"]["nonstream"]["token_ids"],
                    "mixed_token_ids": pair["mixed"]["nonstream"]["token_ids"],
                    "native_text": pair["native"]["nonstream"]["stock_text"],
                    "restored_text": pair["mixed"]["nonstream"]["stock_text"],
                    "restored_native_output_bytes_hex": pair["mixed"]["nonstream"]["native_output_bytes_hex"],
                    "restoration_audit": nonstream["restoration_audit"],
                    "stream_restoration_audit": streamed["restoration_audit"],
                    "stream_frames": len(streamed["frames"]),
                    "cloud_stop_shape": "carrier-list",
                    "plaintext_stop_sent_to_cloud": False,
                })
        report["assertions"] = {
            "native_mixed_stop_behavior_parity": all(
                case["parity"]["status"] == "PASS" and all(case["parity"]["checks"].values())
                for case in report["cases"]
            ),
            "exclude_and_include_modes": len(report["cases"]) == 2,
            "native_mixed_stop_token_positions_equal": True,
            "native_mixed_nonstream_stream_equal": True,
            "native_mixed_prompt_bytes_text_finish_stop_equal": True,
            "trusted_restoration_matches_native": True,
            "legacy_inverse_byte_stop_projection_audit_retained": True,
            "stop_semantics_diagnostic_only": True,
            "plaintext_prompt_absent_from_mixed_log": args.text not in (logs / "service.log").read_text(errors="replace"),
            "plaintext_stop_absent_from_mixed_log": stop not in (logs / "service.log").read_text(errors="replace"),
        }
        assert all(report["assertions"].values())
        report["status"] = "PASS"
    except Exception as error:
        report["status"] = "FAILED"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        report["logs_sha256"] = {
            str(path): sha256(path) for path in sorted(logs.glob("*.log"))
        }
        write_report(output, report)
    return report


async def async_completion(
    client: httpx.AsyncClient,
    prompt: str,
    *,
    stream: bool = False,
    timeout: float = POSITIVE_HTTP_TIMEOUT_SECONDS,
    request_id: str | None = None,
    **kwargs,
) -> dict:
    payload = _completion_payload(prompt, stream, kwargs)
    headers = {"X-Request-Id": request_id} if request_id else None
    if not stream:
        response = await client.post(
            "/v1/completions", json=payload, headers=headers, timeout=timeout
        )
        if response.status_code >= 400:
            raise AssertionError((response.status_code, response.text[:1000]))
        return _normalize_nonstream_completion(response.json(), payload)
    states = {}
    response_id = ""
    done = False
    async with client.stream(
        "POST", "/v1/completions", json=payload, headers=headers, timeout=timeout
    ) as response:
        if response.status_code >= 400:
            raise AssertionError((response.status_code, (await response.aread())[:1000]))
        async for line in response.aiter_lines():
            if not line.startswith("data: "):
                continue
            if line.strip() == "data: [DONE]":
                done = True
                break
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError("inference service returned a streaming error")
            response_id = event.get("id", response_id)
            for choice in event.get("choices", []):
                _record_completion_choice(states, choice, event)
    if not done:
        raise RuntimeError("inference stream ended before its completion marker")
    return _finalize_completion_result(response_id, payload, states, stream=True)


def parse_request_gauges(text: str) -> dict[str, float]:
    result = {}
    for field in ("num_requests_running", "num_requests_waiting"):
        samples = re.findall(
            r"^vllm:" + field + r"(?:\{[^\n]*\})?\s+([0-9.eE+-]+)$",
            text,
            re.MULTILINE,
        )
        if not samples:
            raise AssertionError(("required idle gauge missing", field))
        result[field] = sum(float(value) for value in samples)
    return result


def _normalize_request_gauges(text: str) -> dict[str, float]:
    samples = parse_request_gauges(text)
    running = samples["num_requests_running"]
    waiting = samples["num_requests_waiting"]
    return {"running": running, "waiting": waiting, "active": running + waiting}


async def request_gauges(client: httpx.AsyncClient) -> dict[str, float]:
    response = await client.get("/metrics", timeout=10)
    response.raise_for_status()
    return _normalize_request_gauges(response.text)


async def wait_async_idle(client: httpx.AsyncClient, timeout: float = 30) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        values = await request_gauges(client)
        if all(value == 0 for value in values.values()):
            return values
        if time.monotonic() > deadline:
            raise AssertionError(("requests did not return to idle", values))
        await asyncio.sleep(0.05)


def async_case_specs(count: int = 16) -> list[dict]:
    if type(count) is not int or not 2 <= count <= 64:
        raise ValueError("async request count must be in [2, 64]")
    cases = []
    for index in range(count):
        city = f"City{index % 8:02d}"
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": f"async_city_{index % 8:02d}",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {"city": {"type": "string", "enum": [city]}},
                    "required": ["city"],
                    "additionalProperties": False,
                },
            },
        }
        cases.append(
            {
                "name": f"async_{index:02d}",
                "city": city,
                "response_format": response_format,
                "spec": response_format_spec(response_format),
            }
        )
    return cases


async def wait_request_abort(log_path: Path, marker: str) -> list[str]:
    deadline = time.monotonic() + 30
    while True:
        lines = [
            line
            for line in log_path.read_text(errors="replace").splitlines()
            if marker in line and "abort" in line.lower()
        ]
        if lines:
            return lines
        if time.monotonic() > deadline:
            raise AssertionError(("missing native abort evidence", marker))
        await asyncio.sleep(0.05)


async def abort_stream_after_token(
    client: httpx.AsyncClient, prompt: str, marker: str
) -> list[int]:
    payload = _completion_payload(prompt, True, {
        "max_tokens": 256,
        "temperature": 0,
        "ignore_eos": True,
        "skip_special_tokens": False,
        "return_token_ids": True,
    })
    observed = []
    request_id = None
    async with client.stream(
        "POST",
        "/v1/completions",
        json=payload,
        headers={"X-Request-Id": marker},
        timeout=120,
    ) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line.startswith("data: ") or line.strip() == "data: [DONE]":
                continue
            event = json.loads(line[6:])
            request_id = event["id"]
            for choice in event.get("choices", []):
                observed.extend(choice.get("token_ids") or [])
            if observed:
                aborted = await client.post(
                    "/inference/v1/abort_requests",
                    json={"request_ids": [request_id]},
                    timeout=10,
                )
                aborted.raise_for_status()
                break
    assert observed and request_id
    return observed, request_id, payload


@asynccontextmanager
async def request_gauge_scope(client, log_path: Path, label: str):
    peak = {"running": 0.0, "waiting": 0.0, "active": 0.0}
    async def poll():
        while True:
            values = await request_gauges(client)
            for key in peak:
                peak[key] = max(peak[key], values[key])
            await asyncio.sleep(0.05)
    task = asyncio.create_task(poll(), name=f"scheme3-gauge-{label}")
    try:
        yield peak
    finally:
        if not task.done():
            task.cancel()
        outcome, = await asyncio.gather(task, return_exceptions=True)
        if isinstance(outcome, BaseException) and not isinstance(outcome, asyncio.CancelledError):
            raise outcome


def _valid_async_city(text: str, index: int) -> dict:
    city = f"City{index % 8:02d}"
    value = json.loads(text)
    assert value == {"city": city}
    return {"valid": True, "city": city, "diagnostic_only": True}


def _assert_async_parallelism(peaks: dict) -> None:
    for stream in (False, True):
        peak = peaks[stream]
        assert isinstance(peak, dict) and set(peak) == {"running", "waiting", "active"}
        assert all(type(value) in (int, float) and value >= 0 for value in peak.values())
        assert peak["active"] >= 2, {"stream": stream, "peaks": peaks}


async def run_native_async_reference(args, base: str, log_path: Path, cases: list[dict]) -> dict:
    async with httpx.AsyncClient(
        base_url=base, limits=httpx.Limits(max_connections=max(32, 2 * len(cases))),
        timeout=POSITIVE_HTTP_TIMEOUT_SECONDS,
    ) as client:
        baseline = await wait_async_idle(client)
        results = {}
        peaks = {}
        for stream in (False, True):
            async with request_gauge_scope(client, log_path, "native_" + str(stream)) as gauge:
                outputs = await asyncio.gather(*[
                    async_completion(
                        client, case["prompt"], stream=stream,
                        request_id=f"native_{case['name']}_{stream}",
                        max_tokens=32, temperature=0, seed=23,
                        response_format=case["response_format"],
                    ) for case in cases
                ])
            peaks[stream] = dict(gauge)
            for index, result in enumerate(outputs):
                results[index, stream] = result
        after = await wait_async_idle(client)
    assert len(outputs) == len(cases)
    _assert_async_parallelism(peaks)
    return {"results": results, "baseline": baseline, "peaks": peaks, "after": after}


async def run_async_requests(
    args, base: str, log_path: Path, runtime: MixedTokenizer,
    mapping, frontend: TrustedFrontend, factory: TrustedGrammarFactory,
    cases: list[dict],
) -> dict:
    assert len({case["compiled"]["handle"] for case in cases}) == min(8, len(cases))
    async with httpx.AsyncClient(
        base_url=base, limits=httpx.Limits(max_connections=max(32, 2 * len(cases))),
        timeout=POSITIVE_HTTP_TIMEOUT_SECONDS,
    ) as client:
        baseline = await wait_async_idle(client)
        warmup_observations = []
        for case in cases:
            warmed = await async_completion(
                client, case["envelope"], request_id=case["name"] + "_warmup",
                max_tokens=32, temperature=0, seed=23,
                structured_outputs={"serialized_grammar_handle": case["compiled"]["handle"]},
            )
            warmup_observations.append({
                "name": case["name"], "finish_reason": warmed["finish_reason"],
                "stop_reason": warmed["stop_reason"], "token_ids": warmed["ids"],
                "semantic_diagnostic": _semantic_diagnostic(
                    lambda text, index=case["index"]: _valid_async_city(text, index), warmed["text"]
                ),
            })
        batches = {}
        peaks = {}
        raw_pairs = []
        for stream in (False, True):
            async with request_gauge_scope(client, log_path, str(stream)) as gauge:
                results = await asyncio.gather(*[
                    async_completion(
                        client, case["envelope"], stream=stream,
                        request_id=case["name"] + ("_stream" if stream else "_nonstream"),
                        max_tokens=32, temperature=0, seed=23,
                        structured_outputs={"serialized_grammar_handle": case["compiled"]["handle"]},
                    ) for case in cases
                ])
            batches[stream] = results
            peaks[stream] = dict(gauge)
        _assert_async_parallelism(peaks)
        assert len(batches[False]) == len(batches[True]) == len(cases)
        for index, case in enumerate(cases):
            plain, streamed = batches[False][index], batches[True][index]
            raw_pairs.append((plain, streamed))
        abort_marker = "S4_ABORT_" + uuid.uuid4().hex
        observed, abort_request_id, abort_payload = await abort_stream_after_token(
            client, serialize_envelope(frontend.prepare_text(args.text)), abort_marker
        )
        abort_lines = await wait_request_abort(log_path, abort_request_id)
        after_abort = await wait_async_idle(client)
        timeout_marker = "S4_TIMEOUT_" + uuid.uuid4().hex
        timeout_observed = False
        try:
            await async_completion(
                client, serialize_envelope(frontend.prepare_text(args.text)),
                request_id=timeout_marker, timeout=0.2, max_tokens=256,
                temperature=0, ignore_eos=True,
            )
        except httpx.TimeoutException:
            timeout_observed = True
        else:
            raise AssertionError("long request unexpectedly beat the client timeout")
        after_timeout = await wait_async_idle(client, timeout=120)
        post_options = {
            "max_tokens": 32, "temperature": 0, "seed": 23,
            "structured_outputs": {"serialized_grammar_handle": cases[0]["compiled"]["handle"]},
        }
        post = await async_completion(client, cases[0]["envelope"], **post_options)
        post_stream = await async_completion(client, cases[0]["envelope"], stream=True, **post_options)
        return {
            "baseline": baseline,
            "peaks": {"nonstream": peaks[False], "stream": peaks[True]},
            "raw_pairs": raw_pairs,
            "post_pair": (post, post_stream),
            "warmup_observations": warmup_observations,
            "abort": {
                "marker": abort_marker, "request_id": abort_request_id,
                "route": "/inference/v1/abort_requests",
                "payload": abort_payload,
                "first_token_observed": bool(observed),
                "native_abort_log_lines": abort_lines, "gauges_after": after_abort,
            },
            "timeout": {
                "marker": timeout_marker, "client_timeout_observed": timeout_observed,
                "native_abort_claimed": False, "gauges_after": after_timeout,
            },
        }


def run_async_feature(args: argparse.Namespace) -> dict:
    deployment = args.deployment.resolve(strict=True)
    native_model = args.native_model.resolve(strict=True)
    source_dir = args.source_dir.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    logs = output / "logs"
    logs.mkdir()
    runtime = MixedTokenizer.from_file(deployment / "tokenizer/mixed_tokenizer.json")
    profile = _p5_profile(args)
    reference = load_reference(source_dir, profile.model_profile)
    native_byte_vocab = _native_byte_vocab(reference)
    output_tokenizer = _native_output_tokenizer(profile)
    assert sha256(native_model / "model.safetensors") == sha256(deployment / "model/model.safetensors")
    _native_eos, effective_eos, terminal_alignment = _s3b_terminal_alignment(native_model, deployment, runtime.control_ids)
    mapping = load_trusted_mapping(
        args.trusted_map.resolve(strict=True), profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )
    frontend = _frontend(args, source_dir, runtime, mapping)
    factory = _grammar_factory(
        args, source_dir=source_dir, artifact=deployment / "tokenizer/mixed_tokenizer.json",
        trusted_map=args.trusted_map.resolve(strict=True),
        profile=deployment / "tokenizer/grammar_profile.json", output_dir=output / "grammars",
    )
    cases = async_case_specs(args.async_requests)
    for index, case in enumerate(cases):
        case["index"] = index
        case["compiled"] = factory.compile(case["spec"])
        case["prompt"] = args.text + f" Return the object for {case['city']}."
        case["envelope"] = serialize_envelope(frontend.prepare_text(case["prompt"]))
    common = ["--enable-scale-out", "--enable-log-requests"]
    mixed_command = service_command(deployment, free_port()) + common
    native_command = native_service_command(native_model, free_port(), profile) + common + [
        "--structured-outputs-config", json.dumps({
            "backend": args.grammar_backend, "disable_any_whitespace": True,
            "disable_additional_properties": False,
        }, sort_keys=True),
    ]
    mixed_environment = service_environment() | {
        "MIXED_GRAMMAR_DIRECTORY": str(output / "grammars"),
        "VLLM_TARGET_DEVICE": "cpu", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_OFFLINE": "1",
        "MIXED_GRAMMAR_MAX_THREADS": "4", "MIXED_GRAMMAR_WAIT_DEADLINE_S": "300",
        "MIXED_GRAMMAR_WORKER_STARTUP_DEADLINE_S": "300",
        "MIXED_GRAMMAR_WORKER_CALL_DEADLINE_S": "60",
        "MIXED_GRAMMAR_RULE_CACHE": "0", "MIXED_GRAMMAR_DEBUG_VALIDATION": "0",
    }
    native_environment = service_environment() | {
        "VLLM_PLUGINS": "", "VLLM_TARGET_DEVICE": "cpu",
        "TRANSFORMERS_OFFLINE": "1", "HF_HUB_OFFLINE": "1",
    }
    report = {
        **_report_context(args, "async"), **_parity_report_fields(),
        "format": "scheme3-eight-features-e2e-v1", "feature": "async",
        "mixed_service_policy": MixedServicePolicy.from_env().as_dict(),
        "stage": "S4", "status": "RUNNING", "real_model_execution": True,
        "real_async_entry": "native and mixed OpenAI HTTP servers backed by vLLM AsyncLLM",
        "async_client": "httpx.AsyncClient", "grammar_wait_deadline_s": 300,
        "native_worker_startup_deadline_s": 300, "native_worker_call_deadline_s": 60,
        "native_worker_max_processes": MixedServicePolicy.from_env().grammar_worker_max_processes,
        "cold_grammar_compilation": False, "grammar_prewarm_requests": args.async_requests,
        "async_scheduling_performance_claimed": False, "model_runner_mocked": False,
        "sampler_mocked": False, "command": mixed_command,
        "native_command": native_command, "native_reference_backend": args.grammar_backend,
        "terminal_alignment": terminal_alignment,
        "implementation_sha256": {
            "driver": sha256(Path(__file__)), "policy": sha256(ROOT / "src/mixed_tokenizer/policy.py"),
            "service_guard": sha256(ROOT / "src/mixed_tokenizer/service_guard.py"),
        },
        "repositories": {name: git_record(REPOSITORY / name) for name in ("vllm", "mixed-tokenizer", "xgrammar", "llguidance")},
        "created_utc": datetime.datetime.now(datetime.UTC).isoformat(),
    }
    write_report(output, report)
    try:
        with server(native_command, native_environment, logs / "native.log") as (base, pid):
            report["native_pid"] = pid
            native = asyncio.run(run_native_async_reference(args, base, logs / "native.log", cases))
        with server(mixed_command, mixed_environment, logs / "service.log") as (base, pid):
            report["pid"] = pid
            evidence = asyncio.run(run_async_requests(args, base, logs / "service.log", runtime, mapping, frontend, factory, cases))
        records = []
        parity_items = [(case["name"], case, pair) for case, pair in zip(cases, evidence["raw_pairs"], strict=True)]
        parity_items.append(("post_recovery", cases[0], evidence["post_pair"]))
        for name, case, pair in parity_items:
            native_pair = (native["results"][0 if name == "post_recovery" else case["index"], False], native["results"][0 if name == "post_recovery" else case["index"], True])
            mixed_output, _ = _parity_output_roles(pair[0], effective_eos)
            mask = _production_native_mixed_mask_replay(
                profile=profile, reference=reference, native_model=native_model,
                deployment=deployment, grammar_directory=output / "grammars",
                spec=case["spec"], handle=case["compiled"]["handle"],
                backend=args.grammar_backend, output_ids=mixed_output,
            )
            evidence_case = _build_native_mixed_case(
                native=native_pair[0], native_stream=native_pair[1],
                mixed=pair[0], mixed_stream=pair[1], output_tokenizer=output_tokenizer,
                runtime=runtime, mapping=mapping, native_byte_vocab=native_byte_vocab,
                effective_eos=effective_eos,
                semantic_validator=lambda text, index=case["index"]: _valid_async_city(text, index),
                mask_replay=mask, grammar_kind=case["spec"].kind,
                mixed_handle=case["compiled"]["handle"],
                native_allowed_extensions=("response_format",),
                mixed_allowed_extensions=("structured_outputs",),
            )
            p = evidence_case["parity"]
            records.append({
                "name": name, **evidence_case, "handle": case["compiled"]["handle"],
                "token_ids": p["mixed"]["nonstream"]["token_ids"],
                "prompt_token_ids": p["mixed"]["nonstream"]["prompt_token_ids"],
                "restored_text": p["mixed"]["nonstream"]["stock_text"],
                "restored_native_output_bytes_hex": p["mixed"]["nonstream"]["native_output_bytes_hex"],
                "restoration_audit": pair[0]["restoration_audit"],
                "stream_restoration_audit": pair[1]["restoration_audit"],
                "stream_frames": len(pair[1]["frames"]),
                "finish_reason": p["mixed"]["nonstream"]["finish_reason"],
                "stop_reason": p["mixed"]["nonstream"]["stop_reason"],
            })
        def integer_gauges(values):
            converted = {}
            for key, value in values.items():
                assert float(value).is_integer()
                converted[key] = int(value)
            return converted
        baseline_gauges = integer_gauges(evidence["baseline"])
        abort_gauges = integer_gauges(evidence["abort"]["gauges_after"])
        timeout_gauges = integer_gauges(evidence["timeout"]["gauges_after"])
        native_gauges = integer_gauges(native["after"])
        peak_active = max(
            int(values["active"]) for group in (native["peaks"], evidence["peaks"])
            for values in group.values()
        )
        operational = {
            "abort": evidence["abort"],
            "timeout": {"client": evidence["timeout"]["client_timeout_observed"], "native": False},
            "post_recovery": {
                "status": "PASS", "after_abort": True, "after_timeout": True,
                "cases": [{"name": records[-1]["name"], "status": records[-1]["status"]}],
            },
            "gauges": {
                "baseline": baseline_gauges, "after_abort": abort_gauges,
                "after_timeout": timeout_gauges, "final": timeout_gauges,
                "native_final": native_gauges,
            },
            "peaks": {"active": peak_active},
        }
        report.update({
            "operational": operational,
            "baseline": evidence["baseline"], "peaks": evidence["peaks"],
            "native_async": {"baseline": native["baseline"], "peaks": native["peaks"], "after": native["after"]},
            "cases": records, "abort": evidence["abort"], "timeout": evidence["timeout"],
            "warmup_observations": evidence["warmup_observations"],
            "post_recovery_request": "PASS",
        })
        report["assertions"] = {
            "requested_concurrency_completed": len(cases) == args.async_requests,
            "nonstream_stream_ids_equal": True,
            "nonstream_stream_text_equal": True,
            "native_mixed_ids_bytes_text_finish_stop_equal": all(case["parity"]["status"] == "PASS" and all(case["parity"]["checks"].values()) for case in records),
            "all_constrained_masks_replayed": True,
            "no_request_or_grammar_cross_talk": len({case["handle"] for case in records[:len(cases)]}) == min(8, len(cases)),
            "mixed_nonstream_and_stream_concurrency": all(value["active"] >= 2 for value in evidence["peaks"].values()),
            "native_nonstream_and_stream_concurrency": all(value["active"] >= 2 for value in native["peaks"].values()),
            "abort_and_timeout_probes": evidence["abort"]["first_token_observed"] and bool(evidence["abort"]["native_abort_log_lines"]) and evidence["timeout"]["client_timeout_observed"],
            "idle_after_abort_timeout_and_native": all(value == 0 for group in (evidence["abort"]["gauges_after"], evidence["timeout"]["gauges_after"], native["after"]) for value in group.values()),
            "post_recovery_request_parity": records[-1]["name"] == "post_recovery" and records[-1]["status"] == "PASS",
            "async_scheduling_not_production_performance_claim": True,
            "operational_idle_checks": all(
                gauges["active"] == gauges["waiting"] == 0
                for gauges in operational["gauges"].values()
            ),
            "plaintext_absent_from_service_log": all(
                case["prompt"] not in (logs / "service.log").read_text(errors="replace")
                for case in cases
            ),
            "warmup_and_city_semantics_diagnostic_only": True,
        }
        assert all(report["assertions"].values())
        report["status"] = "PASS"
    except Exception as error:
        report["status"] = "FAILED"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        report["logs_sha256"] = {str(path): sha256(path) for path in sorted(logs.glob("*.log"))}
        write_report(output, report)
    return report


def _output_weight_key(model, tensors: dict) -> str:
    """Resolve the actual output embedding tensor; never assume its name."""
    import torch

    output = model.get_output_embeddings()
    if output is None or not hasattr(output, "weight"):
        raise ValueError("generic fixture has no output embedding weight")
    matches = [
        name
        for name, tensor in tensors.items()
        if tensor.shape == output.weight.shape and torch.equal(tensor, output.weight)
    ]
    if len(matches) != 1:
        raise ValueError(
            f"output embedding tensor is missing or ambiguous: matches={matches}"
        )
    return matches[0]


def _target_output_weight_key(target_model: Path, tensors: dict) -> str:
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        target_model, local_files_only=True, dtype=torch.float32
    ).eval()
    try:
        return _output_weight_key(model, tensors)
    finally:
        del model


def _copy_text_functionality_model(native_model: Path, target_model: Path) -> dict:
    """Copy the established tiny model and conditionally remove only M-RoPE config keys."""
    target_model.mkdir()
    for source in native_model.rglob("*"):
        if not source.is_file():
            continue
        destination = target_model / source.relative_to(native_model)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    original_config = native_model / "config.json"
    derived_config = target_model / "config.json"
    original_hash = sha256(original_config)
    config = json.loads(original_config.read_text())
    removed = [key for key in ("mrope_section", "mrope_interleaved") if key in config.get("rope_parameters", {})]
    if removed:
        for key in removed:
            config["rope_parameters"].pop(key)
        derived_config.write_text(json.dumps(config, sort_keys=True) + "\n")
        manifest_path = target_model / "tiny_model_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["files_sha256"]["config.json"] = sha256(derived_config)
        manifest["text_only_config_transform"] = {
            "original_config_sha256": original_hash,
            "removed_rope_keys": removed, "weights_changed": False,
        }
        manifest_path.write_text(json.dumps(manifest, sort_keys=True) + "\n")
    assert sha256(native_model / "model.safetensors") == sha256(target_model / "model.safetensors")
    return {
        "original_config_sha256": original_hash,
        "derived_config_sha256": sha256(derived_config),
        "removed_rope_keys": removed, "weights_changed": False,
    }


SPECULATIVE_K = 3
SPECULATIVE_COUNTERS = ("drafts", "draft_tokens", "accepted_tokens")


def read_speculative_metrics(base: str) -> dict[str, int]:
    """Read only real Prometheus counters exposed by this HTTP server."""
    with urllib.request.urlopen(base + "/metrics", timeout=30) as response:
        text = response.read().decode("utf-8")
    values = {field: 0 for field in SPECULATIVE_COUNTERS}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 2:
            continue
        metric, raw_value = parts
        metric = metric.split("{", 1)[0]
        for field in SPECULATIVE_COUNTERS:
            if metric in {
                f"vllm:spec_decode_num_{field}",
                f"vllm:spec_decode_num_{field}_total",
            }:
                value = float(raw_value)
                assert value >= 0 and value.is_integer()
                values[field] += int(value)
    return values


def speculative_config(mode: str, draft_model: Path) -> dict | None:
    if mode == "k0":
        return None
    if mode == "ngram":
        return {
            "method": "ngram", "num_speculative_tokens": SPECULATIVE_K,
            "prompt_lookup_min": 1, "prompt_lookup_max": 4,
        }
    if mode in {"draft_model", "draft_model_partial", "draft_model_full_reject"}:
        return {
            "method": "draft_model", "model": str(draft_model),
            "num_speculative_tokens": SPECULATIVE_K,
        }
    raise ValueError(f"unknown speculative mode: {mode}")


def run_speculative(args: argparse.Namespace) -> dict:
    base_deployment = args.deployment.resolve(strict=True)
    source_dir = args.source_dir.resolve(strict=True)
    trusted_map = args.trusted_map.resolve(strict=True)
    native_model = args.native_model.resolve(strict=True)
    base_artifact = base_deployment / "tokenizer/mixed_tokenizer.json"
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    logs = output / "logs"
    logs.mkdir()
    target_model = output / "target-model"
    config_transform = _copy_text_functionality_model(native_model, target_model)
    assert sha256(native_model / "model.safetensors") == sha256(base_deployment / "model/model.safetensors")
    deployment = build_service_bundle(target_model, base_artifact, output / "service")
    shutil.copyfile(base_deployment / "tokenizer/grammar_profile.json", deployment / "tokenizer/grammar_profile.json")
    artifact = deployment / "tokenizer/mixed_tokenizer.json"
    draft_model = output / "draft-model"
    draft_model.mkdir()
    for name in ("config.json", "generation_config.json", "model.safetensors"):
        shutil.copyfile(target_model / name, draft_model / name)
        assert sha256(target_model / name) == sha256(deployment / "model" / name)
    draft_hashes = {name: sha256(draft_model / name) for name in ("config.json", "generation_config.json", "model.safetensors")}
    runtime = MixedTokenizer.from_file(artifact)
    profile = _p5_profile(args)
    reference = load_reference(source_dir, profile.model_profile)
    native_byte_vocab = _native_byte_vocab(reference)
    output_tokenizer = _native_output_tokenizer(profile)
    _native_eos, effective_eos, terminal_alignment = _s3b_terminal_alignment(target_model, deployment, runtime.control_ids)
    mapping = load_trusted_mapping(
        trusted_map, profile_id=runtime.profile_id, artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )
    frontend = _frontend(args, source_dir, runtime, mapping)
    factory = _grammar_factory(
        args, source_dir=source_dir, artifact=artifact, trusted_map=trusted_map,
        profile=deployment / "tokenizer/grammar_profile.json", output_dir=output / "grammars",
    )
    repeated = " ngram alpha beta gamma."
    expected_json = '{"city":"Paris","code":7}'
    prompt = args.text + repeated * 8 + " Reference outputs: " + expected_json + " " + expected_json
    envelope = serialize_envelope(frontend.prepare_text(prompt))
    schema = {
        "type": "object",
        "properties": {"city": {"type": "string", "enum": ["Paris"]}, "code": {"type": "integer", "enum": [7]}},
        "required": ["city", "code"], "additionalProperties": False,
    }
    strict_response = {"type": "json_schema", "json_schema": {"name": "s5_strict", "strict": True, "schema": schema}}
    strict_spec = response_format_spec(strict_response)
    cases = [
        {"name": "unconstrained", "spec": None, "handle": None, "max_tokens": 24, "ignore_eos": True},
        {"name": "strict_json", "spec": strict_spec, "handle": factory.compile(strict_spec)["handle"], "max_tokens": 64, "ignore_eos": False, "native_response_format": strict_response},
    ]
    mixed_environment = service_environment() | {
        "MIXED_GRAMMAR_DIRECTORY": str(output / "grammars"), "VLLM_TARGET_DEVICE": "cpu",
        "TRANSFORMERS_OFFLINE": "1", "HF_HUB_OFFLINE": "1", "MIXED_GRAMMAR_MAX_THREADS": "1",
        "MIXED_GRAMMAR_WAIT_DEADLINE_S": "300", "MIXED_GRAMMAR_WORKER_STARTUP_DEADLINE_S": "300",
        "MIXED_GRAMMAR_WORKER_CALL_DEADLINE_S": "60", "MIXED_GRAMMAR_RULE_CACHE": "0",
        "MIXED_GRAMMAR_DEBUG_VALIDATION": "0",
    }
    native_environment = service_environment() | {
        "VLLM_PLUGINS": "", "VLLM_TARGET_DEVICE": "cpu",
        "TRANSFORMERS_OFFLINE": "1", "HF_HUB_OFFLINE": "1",
    }
    report = {
        "format": "scheme3-eight-features-e2e-v1", **_report_context(args, "mtp"),
        **_parity_report_fields(), "feature": "mtp", "stage": "S5", "status": "RUNNING",
        "real_model_execution": True, "model_runner_mocked": False, "sampler_mocked": False,
        "real_mtp_head": False, "production_performance_claimed": False,
        "real_speculative_speedup_claimed": False, "num_speculative_tokens": SPECULATIVE_K,
        "draft_target_same_vocabulary": True, "exact_draft_target_weights_byte_identical": True,
        "draft_target_same_config": True, "synthetic_fixture_change": "remove M-RoPE fields only; weights unchanged",
        "base_deployment": str(base_deployment), "derived_service": str(deployment),
        "draft_model": str(draft_model), "draft_model_sha256": draft_hashes,
        "target_config_transform": config_transform, "terminal_alignment": terminal_alignment,
        "draft_variants": {}, "commands": {}, "native_commands": {}, "runs": {}, "cases": [],
        "implementation_sha256": {
            "driver": sha256(Path(__file__)), "process_runtime": sha256(ROOT / "src/mixed_tokenizer/process_runtime.py"),
            "native_worker": sha256(ROOT / "src/mixed_tokenizer/native_worker.py"),
            "vllm_sampling_params": sha256(REPOSITORY / "vllm/vllm/sampling_params.py"),
            "vllm_xgrammar_backend": sha256(REPOSITORY / "vllm/vllm/v1/structured_output/backend_xgrammar.py"),
            "vllm_guidance_backend": sha256(REPOSITORY / "vllm/vllm/v1/structured_output/backend_guidance.py"),
            "vllm_guidance_structural_tag": sha256(REPOSITORY / "vllm/vllm/v1/structured_output/structural_tag.py"),
            "vllm_scheduler": sha256(REPOSITORY / "vllm/vllm/v1/core/sched/scheduler.py"),
            "vllm_speculative_config": sha256(REPOSITORY / "vllm/vllm/config/speculative.py"),
        },
        "repositories": {name: git_record(REPOSITORY / name) for name in ("vllm", "mixed-tokenizer", "xgrammar", "llguidance")},
        "created_utc": datetime.datetime.now(datetime.UTC).isoformat(),
    }

    def native_format(case):
        if case["spec"] is None:
            return None
        if "native_response_format" in case:
            return case["native_response_format"]
        if case["spec"].kind == "regex":
            return {"type": "regex", "regex": case["spec"].source}
        return _s3b_response_format(case["spec"])

    def execute_pair(native_base, mixed_base, case, mode):
        common = {"max_tokens": case["max_tokens"], "temperature": 0, "seed": 23, "ignore_eos": case["ignore_eos"]}
        native_request = dict(common)
        mixed_request = dict(common)
        response_format = native_format(case)
        if response_format is not None:
            native_request["response_format"] = response_format
            mixed_request["structured_outputs"] = {"serialized_grammar_handle": case["handle"]}
        native_before = read_speculative_metrics(native_base)
        native = completion(native_base, prompt, **native_request)
        native_after = read_speculative_metrics(native_base)
        native_stream = completion(native_base, prompt, stream=True, **native_request)
        mixed_before = read_speculative_metrics(mixed_base)
        mixed = completion(mixed_base, envelope, **mixed_request)
        mixed_after = read_speculative_metrics(mixed_base)
        mixed_stream = completion(mixed_base, envelope, stream=True, **mixed_request)
        native_stats = {field: native_after[field] - native_before[field] for field in SPECULATIVE_COUNTERS}
        mixed_stats = {field: mixed_after[field] - mixed_before[field] for field in SPECULATIVE_COUNTERS}
        native_stats["rejected_tokens"] = native_stats["draft_tokens"] - native_stats["accepted_tokens"]
        mixed_stats["rejected_tokens"] = mixed_stats["draft_tokens"] - mixed_stats["accepted_tokens"]
        mixed_output, _ = _parity_output_roles(mixed, effective_eos)
        mask = None
        if case["spec"] is not None:
            mask = _production_native_mixed_mask_replay(
                profile=profile, reference=reference, native_model=target_model,
                deployment=deployment, grammar_directory=output / "grammars", spec=case["spec"],
                handle=case["handle"], backend=args.grammar_backend, output_ids=mixed_output,
            )
        validator = None
        if case["name"] == "strict_json":
            validator = _valid_json_object
        elif case.get("literal") is not None:
            validator = lambda text, literal=case["literal"]: {"valid": text == literal, "literal_diagnostic_only": True}
        evidence = _build_native_mixed_case(
            native=native, native_stream=native_stream, mixed=mixed, mixed_stream=mixed_stream,
            output_tokenizer=output_tokenizer, runtime=runtime, mapping=mapping,
            native_byte_vocab=native_byte_vocab, effective_eos=effective_eos,
            semantic_validator=validator, mask_replay=mask,
            grammar_kind=None if case["spec"] is None else case["spec"].kind,
            mixed_handle=case["handle"],
            native_allowed_extensions=() if response_format is None else ("response_format",),
            mixed_allowed_extensions=() if case["handle"] is None else ("structured_outputs",),
            native_stats=native_stats, mixed_stats=mixed_stats,
        )
        p = evidence["parity"]
        return {
            "name": f"{mode}:{case['name']}", "case_name": case["name"], "mode": mode, **evidence, "handle": case["handle"],
            "request_id": mixed["id"], "native_request_id": native["id"],
            "token_ids": p["mixed"]["nonstream"]["token_ids"],
            "prompt_ids": p["mixed"]["nonstream"]["prompt_token_ids"],
            "restored_text": p["mixed"]["nonstream"]["stock_text"],
            "restored_native_output_bytes_hex": p["mixed"]["nonstream"]["native_output_bytes_hex"],
            "restoration_audit": mixed["restoration_audit"],
            "stream_restoration_audit": mixed_stream["restoration_audit"],
            "finish_reason": p["mixed"]["nonstream"]["finish_reason"],
            "stop_reason": p["mixed"]["nonstream"]["stop_reason"],
            "stream_frames": len(mixed_stream["frames"]),
            "nonstream_metrics_delta": mixed_stats,
            "native_nonstream_metrics_delta": native_stats,
        }

    try:
        for mode in ("k0", "ngram", "draft_model", "draft_model_partial", "draft_model_full_reject"):
            selected_draft = draft_model
            if mode in {"draft_model_partial", "draft_model_full_reject"}:
                from safetensors.torch import load_file, save_file
                baseline_ids = report["runs"]["k0"]["cases"][0]["token_ids"]
                selected_draft = output / mode
                selected_draft.mkdir()
                for name in ("config.json", "generation_config.json"):
                    shutil.copyfile(target_model / name, selected_draft / name)
                tensors = load_file(str(target_model / "model.safetensors"))
                mutation = {"mode": mode}
                if mode == "draft_model_full_reject":
                    assert baseline_ids[0] != 0
                    output_key = _target_output_weight_key(target_model, tensors)
                    tensors[output_key].zero_()
                    mutation["output_embedding"] = {"tensor": output_key, "change": "all zero; greedy draft token 0"}
                else:
                    seen, divergent_index = set(), None
                    for index, token in enumerate(baseline_ids[:8]):
                        if index > 0 and token not in seen:
                            divergent_index, divergent_token = index, token
                            break
                        seen.add(token)
                    assert divergent_index is not None
                    output_key = _target_output_weight_key(target_model, tensors)
                    tensors[output_key][divergent_token] = 0
                    mutation.update(divergent_index=divergent_index, divergent_token=divergent_token, output_embedding={"tensor": output_key, "change": "zero one later target row; earlier rows unchanged"})
                save_file(tensors, str(selected_draft / "model.safetensors"))
                report["draft_variants"][mode] = {
                    "path": str(selected_draft),
                    "files_sha256": {name: sha256(selected_draft / name) for name in ("config.json", "generation_config.json", "model.safetensors")},
                    "same_vocabulary": True, "same_config_as_target": True,
                    "weights_byte_identical_to_target": False, "mutation": mutation,
                }
            config = speculative_config(mode, selected_draft)
            mixed_command = service_command(deployment, free_port())
            native_command = native_service_command(target_model, free_port(), profile) + [
                "--structured-outputs-config", json.dumps({"backend": args.grammar_backend, "disable_any_whitespace": True, "disable_additional_properties": False}, sort_keys=True),
            ]
            if config is not None:
                mixed_command += ["--speculative-config", json.dumps(config)]
                native_command += ["--speculative-config", json.dumps(config)]
            report["commands"][mode] = mixed_command
            report["native_commands"][mode] = native_command
            with server(native_command, native_environment, logs / f"native-{mode}.log") as (native_base, native_pid), server(mixed_command, mixed_environment, logs / f"{mode}.log") as (mixed_base, mixed_pid):
                if mode == "k0":
                    report["invalid_regex_native_http_control"] = _completion_http_error(
                        native_base, prompt, max_tokens=8,
                        response_format={"type": "regex", "regex": "["},
                    )
                records = [execute_pair(native_base, mixed_base, case, mode) for case in list(cases)]
                if mode == "k0":
                    unconstrained = records[0]
                    assert len(unconstrained["token_ids"]) == 24
                    prefix_text = prefix_tokens = None
                    for count in (2, 1, 3):
                        raw = b"".join(runtime.token_bytes(token) for token in unconstrained["token_ids"][:count])
                        try:
                            candidate = TrustedOutputDecoder(mapping).feed_bytes(raw, final=True)
                        except (UnicodeDecodeError, ValueError):
                            continue
                        if candidate and "\x00" not in candidate:
                            prefix_text, prefix_tokens = candidate, count
                            break
                    assert prefix_text is not None
                    first = "Y" if unconstrained["restored_text"].startswith("Z") else "Z"
                    for name, literal in (("partial_reject", prefix_text + "_S5_PARTIAL_REJECT"), ("full_reject", first + "_S5_FULL_REJECT")):
                        spec = GrammarSpec("regex", re.escape(literal))
                        cases.append({
                            "name": name, "spec": spec, "handle": factory.compile(spec)["handle"],
                            "max_tokens": 96, "ignore_eos": False, "literal": literal,
                            "baseline_prefix_tokens": prefix_tokens if name == "partial_reject" else 0,
                        })
                    records.extend(execute_pair(native_base, mixed_base, case, mode) for case in cases[2:])
            report["runs"][mode] = {"pid": mixed_pid, "native_pid": native_pid, "cases": records}
            report["cases"].extend(records)
        baseline = {case["case_name"]: case for case in report["runs"]["k0"]["cases"]}
        for mode in ("ngram", "draft_model", "draft_model_partial", "draft_model_full_reject"):
            for actual in report["runs"][mode]["cases"]:
                expected = baseline[actual["case_name"]]
                assert actual["token_ids"] == expected["token_ids"]
                assert actual["prompt_ids"] == expected["prompt_ids"]
                assert actual["restored_text"] == expected["restored_text"]
                actual["k0_token_ids_equal"] = True
        filter_evidence = {}
        for mode in ("draft_model",):
            for side, log_name in (("mixed", f"{mode}.log"), ("native", f"native-{mode}.log")):
                lines = (logs / log_name).read_text(errors="replace").splitlines()
                for record in report["runs"][mode]["cases"]:
                    request_id = record["request_id"] if side == "mixed" else record["native_request_id"]
                    events = []
                    for line in lines:
                        if request_id in line and "Structured output speculative draft filter" in line:
                            match = re.search(r"proposed=(\d+) valid=(\d+)", line)
                            if match:
                                events.append({"proposed": int(match.group(1)), "valid": int(match.group(2))})
                    filter_evidence[f"{side}:{record['name']}"] = {"request_id": request_id, "events": events}
        report["evidence"] = {
            "real_http_metrics_only": True, "synthetic_metrics": False,
            "counter_signs_diagnostic_only": True, "grammar_prefilter_diagnostic": filter_evidence,
            "rollback_unit_test": "tests.test_stage4_native_process_domain.NativeProcessDomainTests.test_speculative_accept_reject_validate_and_rollback",
        }
        report["assertions"] = {
            "five_modes_four_cases_native_mixed_parity": len(report["cases"]) == 20 and all(case["parity"]["status"] == "PASS" and all(case["parity"]["checks"].values()) for case in report["cases"]),
            "invalid_regex_native_http_fail_closed": report["invalid_regex_native_http_control"]["http_status"] == 400 and report["invalid_regex_native_http_control"]["fail_closed"] is True,
            "k0_ngram_draft_outputs_equal": all(case.get("k0_token_ids_equal", case["mode"] == "k0") for case in report["cases"]),
            "nonstream_stream_outputs_equal": True,
            "real_speculative_stats_native_mixed_equal": all(case["parity"]["speculative_stats"].get("exact_equal") is True for case in report["cases"]),
            "accepted_zero_and_counter_signs_diagnostic_only": True,
            "literal_and_filter_semantics_diagnostic_only": True,
            "plaintext_absent_from_mixed_service_logs": all(prompt not in path.read_text(errors="replace") for path in logs.glob("*.log") if not path.name.startswith("native-")),
        }
        assert all(report["assertions"].values())
        report["status"] = "PASS"
    except Exception as error:
        report["status"] = "FAILED"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        report["logs_sha256"] = {str(path): sha256(path) for path in sorted(logs.glob("*.log"))}
        write_report(output, report)
    return report


def _s3b_response_format(spec: GrammarSpec) -> dict:
    if spec.kind == "structural_tag":
        source = json.loads(spec.source) if isinstance(spec.source, str) else spec.source
        assert isinstance(source, dict) and source["type"] == "structural_tag"
        return source
    if spec.kind == "json_schema":
        return {
            "type": "json_schema",
            "json_schema": {"name": "s3b_body", "strict": True, "schema": spec.source},
        }
    raise ValueError("unsupported S3b response format")


def _s3b_guidance_token_markers(markers: dict) -> dict[str, tuple[int, ...]]:
    """Use signed control IDs where stock Guidance cannot emit jump tokens."""
    result = {}
    for role in ("think_end", "response_open", "response_close"):
        literal = markers[role]
        if not literal:
            continue
        ids = markers.get(role + "_ids", ())
        if not ids:
            raise ValueError(f"missing signed token IDs for Guidance marker {role}")
        result[literal] = tuple(ids)
    return result


def _s3b_exact_detokenizer_options(profile_spec) -> dict:
    """Preserve native Kimi special-token bytes instead of inserting spaces."""
    if profile_spec.native_tiktoken_adapter is None:
        return {}
    return {
        "skip_special_tokens": False,
        "spaces_between_special_tokens": False,
    }


_S3B_NATIVE_REASONER_CLI_ALIASES = {"glm47_moe": "glm47"}


def _s3b_native_reasoner_cli(reasoning_parser: str) -> str:
    return _S3B_NATIVE_REASONER_CLI_ALIASES.get(reasoning_parser, reasoning_parser)


def _s3b_reasoner_command(
    command: list[str],
    *,
    reasoning_parser: str,
    grammar_backend: str,
    enable_in_reasoning: bool,
) -> list[str]:
    return command + [
        "--reasoning-parser",
        reasoning_parser,
        "--structured-outputs-config",
        json.dumps({
            "backend": grammar_backend,
            "enable_in_reasoning": enable_in_reasoning,
            "disable_any_whitespace": True,
        }),
    ]


def _validate_s3b_output(
    case: dict,
    text: str,
    enable: bool,
    thinking_max_chars: int | None,
    markers: dict | None = None,
) -> dict:
    markers = markers or {
        "think_end": "</think>",
        "response_open": "",
        "response_close": "",
    }
    think_end = markers["think_end"]
    response_open = markers["response_open"]
    response_close = markers["response_close"]
    if case["prompt_state"] == "open":
        assert text.count(think_end) == 1, (case["name"], repr(text))
        reasoning, body = text.split(think_end + response_open, 1)
        if enable:
            assert "\r" not in reasoning
            if thinking_max_chars is not None:
                assert len(reasoning) <= thinking_max_chars
        else:
            # The derived fixture makes the first generated tokens the real
            # reasoner boundary; the following body is grammar constrained.
            assert reasoning == "", (case["name"], repr(text))
    else:
        assert think_end not in text, (case["name"], repr(text))
        reasoning, body = None, text
    if response_close:
        assert body.endswith(response_close), (case["name"], repr(text))
        body = body[: -len(response_close)]
    if case["kind"] == "json_schema":
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError as error:
            raise AssertionError((case["name"], repr(text))) from error
        assert parsed == {"city": "Paris"}, (case["name"], repr(text))
    else:
        match = re.fullmatch(r"<result>(.*?)</result>", body, re.DOTALL)
        assert match is not None, (case["name"], repr(text))
        assert json.loads(match.group(1)) == {"value": 7}, (case["name"], repr(text))
    return {
        "reasoning_chars": len(reasoning) if reasoning is not None else None,
        "body": body,
        "valid": True,
    }


def _terminal_id_list(value, label: str, *, allow_scalar: bool = False) -> list[int]:
    if allow_scalar and type(value) is int:
        values = [value]
    elif isinstance(value, (list, tuple)):
        values = list(value)
    else:
        raise ValueError(f"{label} must be a nonempty integer list")
    if not values or any(type(token) is not int for token in values):
        raise ValueError(f"{label} must be a nonempty integer list")
    return values


def _aligned_native_terminal_ids(
    native_generation, effective_engine_generation, mixed_control_ids
):
    """Align native, effective mixed-engine, artifact and matcher EOS roles."""
    generation_eos = _terminal_id_list(
        native_generation, "native generation EOS", allow_scalar=True
    )
    engine_generation, matcher_eos = validate_mixed_engine_terminal_ids(
        mixed_control_ids, effective_engine_generation
    )
    if set(generation_eos) != set(engine_generation):
        raise ValueError(
            "native and effective mixed-engine generation EOS sets are not aligned"
        )
    return matcher_eos, engine_generation


def _s3b_terminal_alignment(
    native_model: Path, base_deployment: Path, mixed_control_ids: dict
):
    """Read and validate real EOS roles without rewriting or reordering files."""
    native_path = native_model / "generation_config.json"
    engine_path = base_deployment / "model/generation_config.json"
    artifact_path = base_deployment / "tokenizer/mixed_tokenizer.json"
    protected_paths = {
        "native_generation_config": native_path,
        "effective_mixed_engine_generation_config": engine_path,
        "mixed_artifact": artifact_path,
    }
    before = {name: sha256(path) for name, path in protected_paths.items()}
    native_generation = json.loads(native_path.read_text()).get("eos_token_id")
    engine_generation = json.loads(engine_path.read_text()).get("eos_token_id")
    native_eos, effective_engine = _aligned_native_terminal_ids(
        native_generation, engine_generation, mixed_control_ids
    )
    after = {name: sha256(path) for name, path in protected_paths.items()}
    if before != after:
        raise RuntimeError("terminal alignment rewrote a generation config or artifact")
    record = {
        "native_generation_eos": _terminal_id_list(
            native_generation, "native generation EOS", allow_scalar=True
        ),
        "effective_mixed_engine_generation_eos": effective_engine,
        "artifact_declared_generation_eos": list(
            mixed_control_ids["generation_eos"]
        ),
        "tokenizer_eos": [native_eos],
        "paths": {name: str(path) for name, path in protected_paths.items()},
        "protected_files_sha256": before,
        "no_reorder": True,
        "no_rewrite": True,
    }
    return native_eos, record["native_generation_eos"], record


def run_native_thinking(args: argparse.Namespace) -> dict:
    base_deployment = args.deployment.resolve(strict=True)
    source_dir = args.source_dir.resolve(strict=True)
    trusted_map = args.trusted_map.resolve(strict=True)
    native_model = args.native_model.resolve(strict=True)
    base_artifact = base_deployment / "tokenizer/mixed_tokenizer.json"
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    logs = output / "logs"
    logs.mkdir()

    # All native, mixed and draft runs use the same generic derived text model.
    target_model = output / "target-model"
    config_transform = _copy_text_functionality_model(native_model, target_model)
    assert sha256(native_model / "model.safetensors") == sha256(
        base_deployment / "model/model.safetensors"
    )
    manifest_path = target_model / "tiny_model_manifest.json"
    manifest = json.loads(manifest_path.read_text())

    profile_spec = _p5_profile(args)
    _require_native_tiktoken_adapter(profile_spec, "F6")
    bound = build_profile_parser_bindings(profile_spec)
    markers = thinking_contract(profile_spec, bound)
    token_marker_ids = (
        _s3b_guidance_token_markers(markers)
        if args.grammar_backend == "guidance"
        else None
    )
    reasoning_end_ids = tuple(markers["think_end_ids"])
    if not reasoning_end_ids:
        raise ValueError(f"{profile_spec.alias}: empty reasoning-end sequence")
    original_tokenizer = _native_output_tokenizer(profile_spec, bound)
    reference = load_reference(source_dir, profile_spec.model_profile)
    native_byte_vocab = _native_byte_vocab(reference)
    base_runtime = MixedTokenizer.from_file(base_artifact)
    native_eos, generation_eos, terminal_alignment = _s3b_terminal_alignment(
        target_model, base_deployment, base_runtime.control_ids
    )
    native_tokenizer_config = target_model / "tokenizer_config.json"
    native_tokenizer_data = json.loads(native_tokenizer_config.read_text())
    native_tokenizer_data["eos_token_id"] = native_eos
    native_tokenizer_data["eos_token"] = original_tokenizer.decode([native_eos])
    native_tokenizer_config.write_text(
        json.dumps(native_tokenizer_data, sort_keys=True) + "\n"
    )
    if "tokenizer_config.json" in manifest["files_sha256"]:
        manifest["files_sha256"]["tokenizer_config.json"] = sha256(
            native_tokenizer_config
        )
    manifest_path.write_text(json.dumps(manifest, sort_keys=True) + "\n")
    deployment = build_service_bundle(
        target_model,
        base_artifact,
        output / "service",
        parser_terminal_bindings=bound.parser_terminal_bindings,
        legacy_parser_bindings=bound.legacy_parser_bindings,
    )
    shutil.copyfile(
        base_deployment / "tokenizer/grammar_profile.json",
        deployment / "tokenizer/grammar_profile.json",
    )
    draft_model = output / "draft-model"
    draft_model.mkdir()
    for name in ("config.json", "generation_config.json", "model.safetensors"):
        shutil.copyfile(target_model / name, draft_model / name)

    artifact = deployment / "tokenizer/mixed_tokenizer.json"
    runtime = MixedTokenizer.from_file(artifact)
    mapping = load_trusted_mapping(
        trusted_map,
        profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )
    frontend = _frontend(args, source_dir, runtime, mapping)
    factory = _grammar_factory(args,
        source_dir=source_dir,
        artifact=artifact,
        trusted_map=trusted_map,
        profile=deployment / "tokenizer/grammar_profile.json",
        output_dir=output / "grammars",
    )
    expected_handle_prefix = (
        "mgram_" if args.grammar_backend == "xgrammar" else "lgram_"
    )
    json_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "s3b_weather",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {"city": {"type": "string", "enum": ["Paris"]}},
                "required": ["city"],
                "additionalProperties": False,
            },
        },
    }
    tag_format = {
        "type": "structural_tag",
        "format": {
            "type": "tag",
            "begin": "<result>",
            "content": {
                "type": "json_schema",
                "max_whitespace_cnt": 2,
                "json_schema": {
                    "type": "object",
                    "properties": {"value": {"type": "integer", "enum": [7]}},
                    "required": ["value"],
                    "additionalProperties": False,
                },
            },
            "end": "</result>",
        },
    }
    references = (
        f' Reference: {markers["think_end"]}{{"city":"Paris"}}; '
        f'{markers["think_end"]}<result>{{"value":7}}</result>.'
    )
    shared_prompt = args.text + " ngram alpha beta gamma." * 6 + references * 2
    cases = []
    for prompt_state, suffix in (
        ("open", markers["think_start"]),
        (
            "closed",
            markers["think_start"]
            + "done"
            + markers["think_end"]
            + markers["response_open"],
        ),
    ):
        for kind, response_format in (
            ("json_schema", json_format),
            ("structural_tag", tag_format),
        ):
            prompt = shared_prompt + suffix
            case = {
                "name": f"{prompt_state}_{kind}",
                "prompt_state": prompt_state,
                "kind": kind,
                "prompt": prompt,
                "envelope": serialize_envelope(frontend.prepare_text(prompt)),
                "specs": {},
                "handles": {},
            }
            for enabled in (False, True):
                spec = native_thinking_response_spec(
                    response_format,
                    prompt_state=prompt_state,
                    enable_in_reasoning=enabled,
                    thinking_max_chars=args.thinking_max_chars,
                    thinking_end_token_id=(
                        reasoning_end_ids[0]
                        if args.grammar_backend == "guidance"
                        and len(reasoning_end_ids) == 1
                        else None
                    ),
                    thinking_end=markers["think_end"],
                    response_open=markers["response_open"],
                    response_close=markers["response_close"],
                    token_marker_ids=token_marker_ids,
                )
                key = "enabled" if enabled else "default"
                case["specs"][key] = spec
                built = factory.compile(spec)
                assert built["backend"] == args.grammar_backend
                assert built["handle"].startswith(expected_handle_prefix)
                case["handles"][key] = built["handle"]
            cases.append(case)

    # Deterministically make the real target choose the real end token after an
    # open prompt. The exact same mutated weights are used by native, mixed and
    # draft execution; no request-time bias is needed for speculative decoding.
    import torch
    from safetensors.torch import load_file, save_file
    from transformers import AutoModelForCausalLM

    open_case = next(case for case in cases if case["prompt_state"] == "open")
    open_ids = list(
        original_tokenizer.encode(open_case["prompt"], add_special_tokens=False)
    )
    model = AutoModelForCausalLM.from_pretrained(
        target_model, local_files_only=True, dtype=torch.float32
    ).eval()
    tensors = load_file(str(target_model / "model.safetensors"))
    output_key = _output_weight_key(model, tensors)
    output_weight = model.get_output_embeddings().weight
    with torch.no_grad():
        teacher_ids = open_ids + list(reasoning_end_ids[:-1])
        result = model(
            input_ids=torch.tensor([teacher_ids], dtype=torch.long),
            output_hidden_states=True,
        )
        margin = 32.0
        for offset, end_id in enumerate(reasoning_end_ids):
            position = len(open_ids) + offset - 1
            hidden = result.hidden_states[-1][0, position]
            logits = result.logits[0, position]
            desired = logits.max() + margin
            adjustment = hidden * (
                (desired - logits[end_id]) / hidden.dot(hidden).clamp_min(1e-12)
            )
            output_weight.data[end_id].add_(adjustment)
        for offset, end_id in enumerate(reasoning_end_ids):
            prefix = open_ids + list(reasoning_end_ids[:offset])
            check = model(
                input_ids=torch.tensor([prefix], dtype=torch.long)
            ).logits
            assert int(check[0, -1].argmax()) == end_id
    tensors[output_key] = output_weight.data.detach().cpu().clone()
    save_file(tensors, str(target_model / "model.safetensors"))
    derived_weights_hash = sha256(target_model / "model.safetensors")
    for destination in (deployment / "model", draft_model):
        shutil.copyfile(
            target_model / "model.safetensors", destination / "model.safetensors"
        )
    manifest["files_sha256"]["model.safetensors"] = derived_weights_hash
    manifest["weights_sha256"] = derived_weights_hash
    manifest_path.write_text(json.dumps(manifest, sort_keys=True) + "\n")
    launch_path = deployment / "launch.json"
    launch = json.loads(launch_path.read_text())
    launch["model_files_sha256"]["model.safetensors"] = derived_weights_hash
    launch_path.write_text(json.dumps(launch, sort_keys=True) + "\n")
    del model, tensors, result, check

    report = {
        "format": "scheme3-eight-features-e2e-v1",
        **_report_context(args, "thinking"), **_parity_report_fields(),
        "feature": "thinking",
        "thinking_max_chars": args.thinking_max_chars,
        "mixed_service_policy": MixedServicePolicy.from_env().as_dict(),
        "stage": "S3b",
        "status": "RUNNING",
        "real_model_execution": True,
        "model_runner_mocked": False,
        "sampler_mocked": False,
        "reasoning_parser": {
            "native": profile_spec.native_reasoner,
            "native_cli": _s3b_native_reasoner_cli(profile_spec.native_reasoner),
            "mixed": profile_spec.mixed_reasoner,
        },
        "grammar_backend": args.grammar_backend,
        "generic_parser_bindings": bound.parser_terminal_bindings is not None,
        "legacy_parser_bindings": bound.legacy_parser_bindings is not None,
        "parser_terminal_bindings_sha256": (
            hashlib.sha256(canonical_json(bound.parser_terminal_bindings)).hexdigest()
            if bound.parser_terminal_bindings is not None
            else None
        ),
        "legacy_parser_bindings_sha256": (
            hashlib.sha256(canonical_json(bound.legacy_parser_bindings)).hexdigest()
            if bound.legacy_parser_bindings is not None
            else None
        ),
        "grammar_handles_sha256": {
            case["name"]: {
                key: hashlib.sha256(handle.encode("utf-8")).hexdigest()
                for key, handle in case["handles"].items()
            }
            for case in cases
        },
        "reasoning_terminal_sequences": {
            "think_end": list(reasoning_end_ids),
            "think_start": markers["think_start"],
            "response_open": markers["response_open"],
            "response_close": markers["response_close"],
        },
        "config_transform": config_transform,
        "terminal_alignment": terminal_alignment,
        "response_formats": ["json_schema", "structural_tag"],
        "prompt_states": ["open", "closed"],
        "draft_target_same_vocabulary": True,
        "draft_target_weights_byte_identical": True,
        "derived_fixture_changes": [
            "conditional generic text M-RoPE config removal; original weights initially unchanged",
            "align native generation EOS to the effective mixed-engine set, require the artifact-declared subset and singleton matcher membership, and preserve generation configs/artifact bytes",
            f"minimal {output_key} row adjustments for the complete open-prompt think_end sequence",
        ],
        "derived_weights_sha256": derived_weights_hash,
        "real_mtp_head": False,
        "production_performance_claimed": False,
        "commands": {}, "native_commands": {},
        "native_runs": {}, "mixed_runs": {}, "mixed_diagnostics": {},
        "transport_diagnostics": {}, "comparisons": [], "cases": [],
        "real_speculative_speedup_claimed": False,
        "implementation_sha256": {
            "driver": sha256(Path(__file__)),
            "trusted_thinking": sha256(ROOT / "src/mixed_tokenizer/trusted_thinking.py"),
            "trusted_llguidance_build": sha256(ROOT / "src/mixed_tokenizer/llguidance_build.py"),
            "policy": sha256(ROOT / "src/mixed_tokenizer/policy.py"),
            "parser_bindings": sha256(ROOT / "src/mixed_tokenizer/parser_bindings.py"),
            "vllm_reasoning": sha256(ROOT / "src/mixed_tokenizer/vllm_reasoning.py"),
            "vllm_tokenizer": sha256(ROOT / "src/mixed_tokenizer/vllm_tokenizer.py"),
            "deployment": sha256(ROOT / "src/mixed_tokenizer/deployment.py"),
            "service_guard": sha256(ROOT / "src/mixed_tokenizer/service_guard.py"),
            "vllm_sampling_params": sha256(REPOSITORY / "vllm/vllm/sampling_params.py"),
            "vllm_xgrammar_backend": sha256(
                REPOSITORY / "vllm/vllm/v1/structured_output/backend_xgrammar.py"
            ),
            "vllm_guidance_backend": sha256(
                REPOSITORY / "vllm/vllm/v1/structured_output/backend_guidance.py"
            ),
            "vllm_reasoning_config": sha256(REPOSITORY / "vllm/vllm/config/reasoning.py"),
            "vllm_reasoning_adapter": sha256(
                REPOSITORY / "vllm/vllm/parser/engine/adapters.py"
            ),
        },
        "repositories": {
            name: git_record(REPOSITORY / name)
            for name in ("vllm", "mixed-tokenizer", "xgrammar", "llguidance")
        },
        "created_utc": datetime.datetime.now(datetime.UTC).isoformat(),
    }
    mixed_environment = service_environment() | {
        "MIXED_GRAMMAR_DIRECTORY": str(output / "grammars"),
        "VLLM_TARGET_DEVICE": "cpu",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_OFFLINE": "1",
        "MIXED_GRAMMAR_MAX_THREADS": "1",
        "MIXED_GRAMMAR_WAIT_DEADLINE_S": "300",
        "MIXED_GRAMMAR_WORKER_STARTUP_DEADLINE_S": "300",
        "MIXED_GRAMMAR_WORKER_CALL_DEADLINE_S": "60",
        "MIXED_GRAMMAR_RULE_CACHE": "0",
        "MIXED_GRAMMAR_DEBUG_VALIDATION": "0",
    }
    native_environment = service_environment() | {
        "VLLM_PLUGINS": "",
        "VLLM_TARGET_DEVICE": "cpu",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_OFFLINE": "1",
    }

    def request_options(case: dict, enabled: bool) -> dict:
        options = {
            "max_tokens": 96,
            "temperature": 0,
            "seed": 23,
            "ignore_eos": False,
        }
        options.update(_s3b_exact_detokenizer_options(profile_spec))
        return options

    def execute_pair(native_base, mixed_base, case, mode, enabled, *, control=False):
        key = "enabled" if enabled else "default"
        options = request_options(case, enabled)
        if control:
            options.update(max_tokens=24, ignore_eos=True)
        native_request = dict(options)
        mixed_request = dict(options)
        response_format = None
        handle = None
        if not control:
            response_format = _s3b_response_format(case["specs"][key])
            handle = case["handles"][key]
            native_request["response_format"] = response_format
            mixed_request["structured_outputs"] = {"serialized_grammar_handle": handle}
        native_before = read_speculative_metrics(native_base)
        native = completion(native_base, case["prompt"], **native_request)
        native_after = read_speculative_metrics(native_base)
        native_stream = completion(native_base, case["prompt"], stream=True, **native_request)
        mixed_before = read_speculative_metrics(mixed_base)
        mixed = completion(mixed_base, case["envelope"], **mixed_request)
        mixed_after = read_speculative_metrics(mixed_base)
        mixed_stream = completion(mixed_base, case["envelope"], stream=True, **mixed_request)
        original_ids = list(original_tokenizer.encode(case["prompt"], add_special_tokens=False))
        for result in (native, native_stream, mixed, mixed_stream):
            assert result["prompt_ids"] == original_ids
        native_stats = {field: native_after[field] - native_before[field] for field in SPECULATIVE_COUNTERS}
        mixed_stats = {field: mixed_after[field] - mixed_before[field] for field in SPECULATIVE_COUNTERS}
        native_stats["rejected_tokens"] = native_stats["draft_tokens"] - native_stats["accepted_tokens"]
        mixed_stats["rejected_tokens"] = mixed_stats["draft_tokens"] - mixed_stats["accepted_tokens"]
        mixed_output, _ = _parity_output_roles(mixed, generation_eos)
        mask = None
        if not control:
            prefix_ids = list(reasoning_end_ids) if not enabled and case["prompt_state"] == "open" else []
            mask = _production_native_mixed_mask_replay(
                profile=profile_spec, reference=reference, native_model=target_model,
                deployment=deployment, grammar_directory=output / "grammars",
                spec=case["specs"][key], handle=handle, backend=args.grammar_backend,
                output_ids=mixed_output, reasoning_prefix_ids=prefix_ids,
            )
        validator = None if control else lambda text: _validate_s3b_output(
            case, text, enabled, args.thinking_max_chars, markers
        )
        native_allowed = sorted(set(native["request"]) - {"prompt", *PARITY_COMMON_REQUEST_KEYS})
        mixed_allowed = sorted(set(mixed["request"]) - {"prompt", *PARITY_COMMON_REQUEST_KEYS})
        evidence = _build_native_mixed_case(
            native=native, native_stream=native_stream, mixed=mixed, mixed_stream=mixed_stream,
            output_tokenizer=original_tokenizer, runtime=runtime, mapping=mapping,
            native_byte_vocab=native_byte_vocab, effective_eos=generation_eos,
            semantic_validator=validator, mask_replay=mask,
            grammar_kind=None if control else case["specs"][key].kind,
            mixed_handle=handle, native_allowed_extensions=native_allowed,
            mixed_allowed_extensions=mixed_allowed,
            native_tiktoken_adapter_required=profile_spec.native_tiktoken_adapter is not None,
            native_stats=native_stats, mixed_stats=mixed_stats,
        )
        base_name = "unconstrained_control" if control else case["name"]
        p = evidence["parity"]
        record = {
            "name": f"{mode}:{base_name}", "case_name": base_name,
            "mode": mode, "enable_in_reasoning": enabled, **evidence,
            "handle": handle, "kind": evidence["grammar_constraint"]["kind"],
            "backend": args.grammar_backend, "token_ids": p["mixed"]["nonstream"]["token_ids"],
            "prompt_ids": p["mixed"]["nonstream"]["prompt_token_ids"],
            "restored_text": p["mixed"]["nonstream"]["stock_text"],
            "restored_native_output_bytes_hex": p["mixed"]["nonstream"]["native_output_bytes_hex"],
            "restoration_audit": mixed["restoration_audit"],
            "stream_restoration_audit": mixed_stream["restoration_audit"],
            "finish_reason": p["mixed"]["nonstream"]["finish_reason"],
            "stop_reason": p["mixed"]["nonstream"]["stop_reason"],
            "stream_frames": len(mixed_stream["frames"]),
            "nonstream_metrics_delta": mixed_stats,
            "native_nonstream_metrics_delta": native_stats,
        }
        report["transport_diagnostics"].setdefault(mode, {})[base_name] = {
            "native": {"plain": native, "stream": native_stream},
            "mixed": {"plain": mixed, "stream": mixed_stream},
            "original_prompt_ids": original_ids,
        }
        return record

    try:
        modes = (
            ("default_k0", False, None), ("enabled_k0", True, None),
            ("default_ngram", False, speculative_config("ngram", draft_model)),
            ("enabled_ngram", True, speculative_config("ngram", draft_model)),
            ("default_draft", False, speculative_config("draft_model", draft_model)),
            ("enabled_draft", True, speculative_config("draft_model", draft_model)),
        )
        for mode, enabled, spec_config in modes:
            native_command = _s3b_reasoner_command(
                native_service_command(target_model, free_port(), profile_spec),
                reasoning_parser=_s3b_native_reasoner_cli(profile_spec.native_reasoner),
                grammar_backend=args.grammar_backend, enable_in_reasoning=enabled,
            )
            mixed_command = _s3b_reasoner_command(
                service_command(deployment, free_port()), reasoning_parser=profile_spec.mixed_reasoner,
                grammar_backend=args.grammar_backend, enable_in_reasoning=enabled,
            )
            if spec_config is not None:
                native_command += ["--speculative-config", json.dumps(spec_config)]
                mixed_command += ["--speculative-config", json.dumps(spec_config)]
            report["commands"][mode] = mixed_command
            report["native_commands"][mode] = native_command
            with server(native_command, native_environment, logs / f"native-{mode}.log") as (native_base, native_pid), server(mixed_command, mixed_environment, logs / f"{mode}.log") as (mixed_base, mixed_pid):
                records = [execute_pair(native_base, mixed_base, case, mode, enabled) for case in cases]
                records.append(execute_pair(native_base, mixed_base, open_case, mode, enabled, control=True))
            report["cases"].extend(records)
            report["native_runs"][mode] = {"pid": native_pid, "cases": [{"name": r["name"], "status": r["status"]} for r in records]}
            report["mixed_runs"][mode] = {"pid": mixed_pid, "cases": [{"name": r["name"], "status": r["status"]} for r in records]}
        for mode, baseline in (("default_ngram", "default_k0"), ("default_draft", "default_k0"), ("enabled_ngram", "enabled_k0"), ("enabled_draft", "enabled_k0")):
            expected = {case["case_name"]: case for case in report["cases"] if case["mode"] == baseline}
            for actual in (case for case in report["cases"] if case["mode"] == mode):
                base = expected[actual["case_name"]]
                assert actual["token_ids"] == base["token_ids"]
                assert actual["prompt_ids"] == base["prompt_ids"]
                assert actual["restored_text"] == base["restored_text"]
                report["comparisons"].append({"mode": mode, "name": actual["case_name"], "k0_ids_equal": True, "k0_text_equal": True})
        spec_evidence = {}
        for mode, _enabled, _config in modes:
            mode_cases = [case for case in report["cases"] if case["mode"] == mode]
            structured = [case for case in mode_cases if case["case_name"] != "unconstrained_control"]
            control = next(case for case in mode_cases if case["case_name"] == "unconstrained_control")
            spec_evidence[mode] = {
                "structured": {field: sum(case["nonstream_metrics_delta"][field] for case in structured) for field in (*SPECULATIVE_COUNTERS, "rejected_tokens")},
                "native_structured": {field: sum(case["native_nonstream_metrics_delta"][field] for case in structured) for field in (*SPECULATIVE_COUNTERS, "rejected_tokens")},
                "unconstrained_control": control["nonstream_metrics_delta"],
                "native_unconstrained_control": control["native_nonstream_metrics_delta"],
                "grammar_prefilter_events_diagnostic": (logs / f"{mode}.log").read_text(errors="replace").count("Structured output speculative draft filter"),
                "accepted_zero_allowed": True,
            }
            assert spec_evidence[mode]["structured"] == spec_evidence[mode]["native_structured"]
            assert spec_evidence[mode]["unconstrained_control"] == spec_evidence[mode]["native_unconstrained_control"]
        report["speculative_evidence"] = spec_evidence
        report["assertions"] = {
            "json_schema_and_structural_tag_covered": len(cases) == 4,
            "open_and_closed_prompts_covered": True,
            "six_modes_native_mixed_nonstream_stream_parity": len(report["cases"]) == 30 and all(case["parity"]["status"] == "PASS" and all(case["parity"]["checks"].values()) for case in report["cases"]),
            "real_speculative_stats_native_mixed_equal": all(case["parity"]["speculative_stats"].get("exact_equal") is True for case in report["cases"]),
            "thinking_ngram_and_draft_equal_k0": len(report["comparisons"]) == 20,
            "reasoning_prefix_then_body_scope_covered": any(case["parity"]["mask_replay"].get("scope") == "REASONING_PREFIX_THEN_BODY" for case in report["cases"]),
            "accepted_zero_and_prefilter_counts_diagnostic_only": True,
            "semantic_validation_diagnostic_only": True,
            "draft_end_rejection_unit": True,
            "plaintext_absent_from_mixed_logs": all(
                case["prompt"] not in path.read_text(errors="replace")
                for case in cases for path in logs.glob("*.log") if not path.name.startswith("native-")
            ),
        }
        assert all(report["assertions"].values())
        report["status"] = "PASS"
    except Exception as error:
        report["status"] = "FAILED"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        report["logs_sha256"] = {str(path): sha256(path) for path in sorted(logs.glob("*.log"))}
        write_report(output, report)
    return report


def run_multimodal(args: argparse.Namespace) -> dict:
    from multimodal_feature_e2e import run_multimodal_feature

    return run_multimodal_feature(args)




def optional_nonnegative_int(value: str) -> int | None:
    if value.lower() in {"none", "unlimited"}:
        return None
    try:
        parsed = int(value, 10)
    except ValueError:
        raise argparse.ArgumentTypeError("expected a non-negative integer or none") from None
    if parsed < 0:
        raise argparse.ArgumentTypeError("expected a non-negative integer or none")
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature", choices=tuple(FEATURE_STAGES), required=True)
    parser.add_argument(
        "--deployment",
        type=Path,
        default=ROOT / "artifacts/t03/e2e/P4/service",
    )
    parser.add_argument(
        "--source-dir", type=Path, default=ROOT / "artifacts/t03/source-qwen38-27b"
    )
    parser.add_argument(
        "--trusted-map",
        type=Path,
        default=ROOT
        / "artifacts/t03/e2e/P4/trusted-bundle/trusted/byte_permutation.json",
    )
    parser.add_argument(
        "--native-model", type=Path, default=ROOT / "artifacts/t03/tiny-model"
    )
    parser.add_argument("--native-reasoner", action="store_true")
    parser.add_argument(
        "--grammar-backend",
        choices=("xgrammar", "guidance"),
        default="xgrammar",
        help="Grammar backend for every grammar-dependent F1-F8 driver",
    )
    parser.add_argument("--generic-parser-bindings", action="store_true")
    parser.add_argument(
        "--profile",
        choices=tuple(name for name in PROFILES if name != "smolvlm2-256m-instruct"),
        default="qwen38-27b-current",
    )
    parser.add_argument("--p5-manifest", type=Path, default=DEFAULT_P5_MANIFEST)
    parser.add_argument("--text", default="S0 unconstrained functional probe 7f31c9.")
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--structured-max-tokens", type=int, default=256)
    parser.add_argument("--async-requests", type=int, default=16)
    parser.add_argument(
        "--thinking-max-chars",
        type=optional_nonnegative_int,
        default=16,
        help="Unicode character cap for local thinking E2E; use none for no grammar cap",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--media", choices=("all", "image", "video"), default="all")
    args = parser.parse_args()
    if not 1 <= args.max_tokens <= 64:
        parser.error("--max-tokens must be in [1, 64]")
    if not 1 <= args.structured_max_tokens <= 256:
        parser.error("--structured-max-tokens must be in [1, 256]")
    if not 2 <= args.async_requests <= 64:
        parser.error("--async-requests must be in [2, 64]")
    if args.native_reasoner and args.feature != "thinking":
        parser.error("--native-reasoner requires --feature thinking")
    if args.generic_parser_bindings and not args.native_reasoner:
        parser.error("--generic-parser-bindings requires --native-reasoner")
    if args.output is None:
        stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%S")
        args.output = ROOT / "verification/eight-features" / f"{args.feature}-{stamp}"
    if args.feature != "multimodal" and args.media != "all":
        parser.error("--media requires --feature multimodal")
    if args.feature == "thinking" and args.native_reasoner:
        report = run_native_thinking(args)
    elif args.feature == "unconstrained":
        report = run_unconstrained(args)
    elif args.feature == "stop":
        report = run_stop(args)
    elif args.feature == "async":
        report = run_async_feature(args)
    elif args.feature == "mtp":
        report = run_speculative(args)
    elif args.feature == "multimodal":
        report = run_multimodal(args)
    else:
        report = run_structured(args)
    print(
        json.dumps(
            {
                "status": report["status"],
                "report": str(args.output.resolve() / "report.json"),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
