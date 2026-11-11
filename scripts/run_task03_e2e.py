"""Replay real tiny-model vLLM output against native and mixed XGrammar masks.

Run with --manifest, --logs and --report. The manifest contains source_dir,
native_model, profiles (P4/P6: deployment, grammar_directory, trusted_map,
diagnostic_handle), cases (fixture, source_kind, source, handles, prompts),
unconstrained_prompts (four strings), and optional max_tokens (1..256).
Paths may be absolute or relative to the manifest. F05/F07/F11/F12 each need
three prompts; an additional F01 case demonstrates finite-language completion.

Only text or a prepared mixed-text envelope is submitted to vLLM. Native prompt
IDs are an independent assertion, never an input shortcut. Model execution,
sampling, HTTP, and streaming are real. This is a CPU random-weight test, not
trained Qwen3.8-27B/910B3 validation or a performance benchmark.
"""

from __future__ import annotations

import argparse
import codecs
import concurrent.futures
import datetime
import hashlib
import importlib.metadata
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

from run_task02_e2e import completion, free_port, request_json, server
from task03_fixtures import grammar_fixture, semantic_oracle, test_permutation

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.codec import load_json
from mixed_tokenizer.frontend import (
    TrustedFrontend,
    TrustedOutputDecoder,
    serialize_envelope,
)
from mixed_tokenizer.grammar_ir import COMPILE_OPTIONS, XGRAMMAR_COMMIT
from mixed_tokenizer.grammar_runtime import MixedGrammarCompiler
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.service import service_command, service_environment
from mixed_tokenizer.tiny_model import VLLM_COMMIT, verify_tiny_model
from mixed_tokenizer.transport import carrier_to_bytes
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer

_CORE_FIXTURES = ("F05", "F07", "F11", "F12")
_PROFILES = ("P4", "P6")
_SEED = 20261110
_VLLM_PATCH = {
    "vllm/utils/cpu_triton_utils.py",
    "vllm/sampling_params.py",
    "vllm/v1/structured_output/backend_types.py",
    "vllm/v1/structured_output/request.py",
    "vllm/v1/structured_output/backend_xgrammar.py",
}
_XGRAMMAR_PATCH = {
    "cpp/grammar_compiler.cc",
    "cpp/tvm_ffi/tvm_ffi.cc",
    "include/xgrammar/compiler.h",
    "python/xgrammar/compiler.py",
}
_XGRAMMAR_ADDITIONS = {"cpp/byte_compilation_plan.cc", "cpp/byte_compilation_plan.h"}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def engine_evidence() -> dict:
    """Pin the T03 bridges explicitly; T02's one-file allowlist is too narrow."""
    import vllm
    import xgrammar

    vllm_dir = Path(vllm.__file__).resolve().parents[1]
    xgrammar_dir = Path(xgrammar.__file__).resolve().parents[2]
    result = {}
    for name, checkout, commit, allowed, additions in (
        ("vllm", vllm_dir, VLLM_COMMIT, _VLLM_PATCH, set()),
        (
            "xgrammar",
            xgrammar_dir,
            XGRAMMAR_COMMIT,
            _XGRAMMAR_PATCH,
            _XGRAMMAR_ADDITIONS,
        ),
    ):
        actual_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=checkout, text=True
        ).strip()
        changed = set(
            subprocess.check_output(
                ["git", "diff", "--name-only", "HEAD"], cwd=checkout, text=True
            ).splitlines()
        )
        if actual_commit != commit or changed != allowed:
            raise RuntimeError(
                f"unexpected {name} source commit or tracked patch scope"
            )
        if not all((checkout / filename).is_file() for filename in additions):
            raise RuntimeError(f"missing {name} adapter source")
        result[name] = {
            "commit": commit,
            "checkout": str(checkout),
            "source_sha256": {
                filename: _sha(checkout / filename)
                for filename in sorted(allowed | additions)
            },
        }
    result["versions"] = {
        name: importlib.metadata.version(name)
        for name in ("vllm", "xgrammar", "torch", "transformers", "tokenizers")
    }
    return result


def _source_evidence() -> dict:
    # Freeze only the code this run consumes, so unrelated test/report additions
    # do not invalidate a long server run. Every imported demo module is bound.
    paths = [*sorted((ROOT / "src/mixed_tokenizer").glob("*.py"))]
    paths.extend(
        [
            Path(__file__),
            ROOT / "scripts/run_task02_e2e.py",
            ROOT / "tests/task03_fixtures.py",
            ROOT / "tests/fixtures.py",
        ]
    )
    return {str(path.relative_to(ROOT)): _sha(path) for path in paths}


def _load_manifest(path: Path) -> dict:
    manifest = load_json(path)
    if not isinstance(manifest, dict):
        raise TypeError("manifest must be an object")
    required = {
        "source_dir",
        "native_model",
        "profiles",
        "cases",
        "unconstrained_prompts",
    }
    if manifest.keys() - (required | {"max_tokens"}) or not required <= manifest.keys():
        raise ValueError("unexpected manifest fields")
    if set(manifest["profiles"]) != set(_PROFILES):
        raise ValueError("the E2E matrix requires P4 and P6")
    for key in ("source_dir", "native_model"):
        manifest[key] = str((path.parent / manifest[key]).resolve())
    for profile in manifest["profiles"].values():
        if set(profile) != {
            "deployment",
            "grammar_directory",
            "trusted_map",
            "diagnostic_handle",
        }:
            raise ValueError("unexpected profile configuration")
        for key in ("deployment", "grammar_directory", "trusted_map"):
            profile[key] = str((path.parent / profile[key]).resolve())
    maximum = manifest.setdefault("max_tokens", 128)
    if type(maximum) is not int or not 1 <= maximum <= 256:
        raise ValueError("max_tokens must be in [1, 256]")
    unconstrained = manifest["unconstrained_prompts"]
    if (
        not isinstance(unconstrained, list)
        or len(unconstrained) != 4
        or not all(isinstance(text, str) and text for text in unconstrained)
    ):
        raise ValueError("exactly four nonempty unconstrained prompts are required")
    by_id = {}
    for case in manifest["cases"]:
        if set(case) != {"fixture", "source_kind", "source", "handles", "prompts"}:
            raise ValueError("unexpected case fields")
        fixture = grammar_fixture(case["fixture"])
        if case["fixture"] in by_id or fixture["scope"] == "DIAGNOSTIC_ONLY":
            raise ValueError("duplicate or diagnostic positive fixture")
        if (
            case["source_kind"] != fixture["format"]
            or case["source"] != fixture["source"]
        ):
            raise ValueError("case source differs from the approved S3 fixture")
        if set(case["handles"]) != set(_PROFILES):
            raise ValueError("each case requires handles for both profiles")
        prompts = case["prompts"]
        if (
            not isinstance(prompts, list)
            or not prompts
            or not all(isinstance(text, str) and text for text in prompts)
        ):
            raise ValueError("case prompts must be nonempty strings")
        if case["fixture"] in _CORE_FIXTURES and len(prompts) != 3:
            raise ValueError("each core fixture requires three prompts")
        by_id[case["fixture"]] = case
    if not {*_CORE_FIXTURES, "F01"} <= by_id.keys():
        raise ValueError("F05/F07/F11/F12 and finite completion F01 are required")
    return manifest


@dataclass(frozen=True)
class RequestCase:
    request_id: str
    fixture: str | None
    prompt: str
    mode: str
    stream: bool = False


def _matrix(manifest: dict) -> list[RequestCase]:
    by_id = {case["fixture"]: case for case in manifest["cases"]}
    result = []
    # The first four are different grammars, submitted concurrently to detect
    # request/bitmap row mix-ups, not just repeated instances of one grammar.
    for prompt_index in range(3):
        for mode in ("greedy", "sampling"):
            for fixture in _CORE_FIXTURES:
                result.append(
                    RequestCase(
                        f"{fixture}/p{prompt_index}/{mode}",
                        fixture,
                        by_id[fixture]["prompts"][prompt_index],
                        mode,
                    )
                )
    for case in manifest["cases"]:
        if case["fixture"] not in _CORE_FIXTURES:
            for index, prompt in enumerate(case["prompts"]):
                result.append(
                    RequestCase(
                        f"{case['fixture']}/finite{index}/greedy",
                        case["fixture"],
                        prompt,
                        "greedy",
                    )
                )
    for index, prompt in enumerate(manifest["unconstrained_prompts"]):
        for mode in ("greedy", "sampling"):
            result.append(RequestCase(f"NONE/p{index}/{mode}", None, prompt, mode))
    # Additional streaming requests do not inflate the RT20 base-matrix count.
    result.extend(
        [
            RequestCase(
                "F01/stream/greedy", "F01", by_id["F01"]["prompts"][0], "greedy", True
            ),
            RequestCase(
                "NONE/stream/greedy",
                None,
                manifest["unconstrained_prompts"][0],
                "greedy",
                True,
            ),
        ]
    )
    return result


def _constraint(case: dict, profile: str | None) -> dict:
    if profile is not None:
        return {"serialized_grammar_handle": case["handles"][profile]}
    return {
        {"regex": "regex", "ebnf": "grammar", "json_schema": "json"}[
            case["source_kind"]
        ]: case["source"]
    }


def _native_command(model: str, port: int) -> list[str]:
    return [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model,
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


def _structured_config(command: list[str]) -> list[str]:
    return command + [
        "--structured-outputs-config",
        json.dumps(
            {
                "backend": "xgrammar",
                "disable_any_whitespace": True,
            }
        ),
    ]


def _running_requests(base: str) -> float | None:
    try:
        with urllib.request.urlopen(base + "/metrics", timeout=3) as response:
            text = response.read().decode("utf-8")
        values = re.findall(
            r"^vllm:num_requests_running(?:\{[^\n]*\})?\s+([0-9.eE+-]+)$",
            text,
            flags=re.MULTILINE,
        )
        return sum(float(value) for value in values) if values else None
    except (OSError, ValueError):
        return None


def _execute_requests(
    base: str, requests: list[RequestCase], send, progress
) -> tuple[dict, dict]:
    results = {}
    barrier = threading.Barrier(4)

    def simultaneous(item):
        barrier.wait(timeout=20)
        return send(item)

    peak = None
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(simultaneous, item): item for item in requests[:4]}
        while not all(future.done() for future in futures):
            value = _running_requests(base)
            if value is not None:
                peak = value if peak is None else max(peak, value)
            time.sleep(0.05)
        for future, item in futures.items():
            results[item.request_id] = future.result()
            progress(item, results[item.request_id])
    for item in requests[4:]:
        results[item.request_id] = send(item)
        progress(item, results[item.request_id])
    return results, {
        "request_ids": [item.request_id for item in requests[:4]],
        "synchronized_HTTP_submissions": 4,
        "engine_max_num_seqs": 4,
        "observed_metrics_running_peak": peak,
        "device_batch_concurrency_instrumented": False,
    }


class ReplayOracle:
    """Independent original HF TI and native compiler; mixed contexts stay separate."""

    def __init__(self, source: Path, cases: list[dict], vocab_size: int):
        import xgrammar as xgr
        from transformers import AutoTokenizer

        self.xgr = xgr
        self.tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
        self.tokenizer_info = xgr.TokenizerInfo.from_huggingface(
            self.tokenizer, vocab_size=vocab_size
        )
        compiler = xgr.GrammarCompiler(self.tokenizer_info, **COMPILE_OPTIONS)
        self.native = {}
        for case in cases:
            if case["source_kind"] == "regex":
                ctx = compiler.compile_regex(case["source"])
            elif case["source_kind"] == "ebnf":
                ctx = compiler.compile_grammar(case["source"])
            else:
                ctx = compiler.compile_json_schema(
                    case["source"], any_whitespace=False, separators=(",", ":")
                )
            self.native[case["fixture"]] = ctx
        self.vocab_size = vocab_size
        self.raw_vocab = self.tokenizer_info.decoded_vocab

    def prompt_ids(self, prompt: str) -> list[int]:
        return self.tokenizer.encode(prompt, add_special_tokens=False)

    def replay(
        self, fixture: str, ids: list[int], candidate: Any, stops: list[int]
    ) -> dict:
        import torch

        left = self.xgr.GrammarMatcher(
            self.native[fixture], override_stop_tokens=stops, max_rollback_tokens=0
        )
        right = self.xgr.GrammarMatcher(
            candidate, override_stop_tokens=stops, max_rollback_tokens=0
        )
        mask_a = self.xgr.allocate_token_bitmask(1, self.vocab_size)
        mask_b = self.xgr.allocate_token_bitmask(1, self.vocab_size)
        checkpoints = []
        for position, token_id in enumerate(ids):
            if left.is_terminated() or right.is_terminated():
                raise AssertionError(
                    "response contains a token after grammar termination"
                )
            apply_a = left.fill_next_token_bitmask(mask_a)
            apply_b = right.fill_next_token_bitmask(mask_b)
            if apply_a != apply_b or not torch.equal(mask_a, mask_b):
                differing = torch.nonzero(mask_a != mask_b).tolist()
                raise AssertionError(
                    f"A/B full mask differs at token {position}, words {differing[:4]}"
                )
            if type(token_id) is not int or not 0 <= token_id < self.vocab_size:
                raise AssertionError("sampled ID is outside the full model vocabulary")
            if not (int(mask_a[0, token_id // 32]) & (1 << (token_id % 32))):
                raise AssertionError(
                    "real sampler returned an ID excluded by the replay mask"
                )
            before = left.is_completed()
            if not left.accept_token(token_id) or not right.accept_token(token_id):
                raise AssertionError("a real sampled ID was rejected by a Matcher")
            if (
                left.is_completed() != right.is_completed()
                or left.is_terminated() != right.is_terminated()
            ):
                raise AssertionError("A/B completion or termination differs")
            checkpoints.append(
                {
                    "position": position,
                    "token_id": token_id,
                    "mask_sha256": hashlib.sha256(mask_a.numpy().tobytes()).hexdigest(),
                    "need_apply": apply_a,
                    "completed_before": before,
                    "completed_after": left.is_completed(),
                    "terminated_after": left.is_terminated(),
                }
            )
        # Verify the next decode bitmap even when max_tokens ended this request.
        next_mask = None
        if not left.is_terminated():
            apply_a = left.fill_next_token_bitmask(mask_a)
            apply_b = right.fill_next_token_bitmask(mask_b)
            if apply_a != apply_b or not torch.equal(mask_a, mask_b):
                raise AssertionError("A/B post-output next-token bitmap differs")
            next_mask = hashlib.sha256(mask_a.numpy().tobytes()).hexdigest()
        return {
            "full_mask_comparisons": len(checkpoints) + (next_mask is not None),
            "mask_width": self.vocab_size,
            "mask_words": mask_a.shape[1],
            "token_checkpoints": checkpoints,
            "next_mask_sha256": next_mask,
            "completed": left.is_completed(),
            "terminated": left.is_terminated(),
        }


def _restoration(
    result: dict, runtime: MixedTokenizer, mapping, oracle: ReplayOracle, *, mixed: bool
) -> dict:
    ids = result["ids"]
    if not isinstance(ids, list):
        raise AssertionError("return_token_ids response did not contain IDs")  # noqa: TRY004 -- failed test assertion
    stops = set(runtime.control_ids["generation_eos"])
    visible = (
        ids
        if result["request_payload"]["ignore_eos"]
        else [token_id for token_id in ids if token_id not in stops]
    )
    expected_mixed = b"".join(runtime.token_bytes(token_id) for token_id in visible)
    original_bytes = b"".join(oracle.raw_vocab[token_id] for token_id in visible)
    if mapping.restore(expected_mixed) != original_bytes:
        raise AssertionError("per-ID output inverse bytes differ from original HF TI")
    restored = original_bytes.decode("utf-8", errors="replace")
    if mixed:
        actual_mixed = carrier_to_bytes(result["text"])
        if actual_mixed != expected_mixed:
            raise AssertionError(
                "mixed HTTP output does not preserve generated token bytes"
            )
        decoder = TrustedOutputDecoder(mapping)
        restored_frames = [
            decoder.feed_bytes(carrier_to_bytes(frame)) for frame in result["frames"]
        ]
        restored_frames.append(decoder.finish())
        if "".join(restored_frames) != restored:
            raise AssertionError("streaming inverse-byte UTF-8 reconstruction differs")
    else:
        if result["text"] != restored:
            decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            committed = decoder.decode(original_bytes, final=False)
            pending = decoder.getstate()[0]
            if not pending or result["text"] != committed:
                raise AssertionError("unexplained native text/output-byte difference")
    return {
        "original_bytes_hex": original_bytes.hex(),
        "restored_text": restored,
        "byte_count": len(original_bytes),
        "stream_frame_count": len(result["frames"]),
    }


def _negative_requests(
    base: str, envelope: str, handle: str, diagnostic: str, stop_id: int
) -> list[dict]:
    common = {
        "model": "mixed-tiny",
        "prompt": envelope,
        "max_tokens": 2,
        "structured_outputs": {"serialized_grammar_handle": handle},
    }
    variants = {
        "unknown_handle": {
            "structured_outputs": {"serialized_grammar_handle": "mgram_" + "0" * 64}
        },
        "path_as_handle": {
            "structured_outputs": {"serialized_grammar_handle": "../grammar.json"}
        },
        "handle_and_raw_schema": {
            "structured_outputs": {"serialized_grammar_handle": handle, "regex": "a"}
        },
        "raw_schema_without_handle": {"structured_outputs": {"regex": "a"}},
        "diagnostic_artifact": {
            "structured_outputs": {"serialized_grammar_handle": diagnostic}
        },
        "text_stop": {"stop": "SECRET_STOP"},
        "additional_stop_id": {"stop_token_ids": [stop_id]},
        "ignore_eos": {"ignore_eos": True},
        "minimum_output_length": {"min_tokens": 1},
        "raw_prompt": {"prompt": "REJECTED_PLAINTEXT_PROMPT"},
        "prompt_ID_bypass": {"prompt": [1, 2, 3]},
    }
    records = []
    for name, changes in variants.items():
        started = time.monotonic()
        try:
            request_json(base, "/v1/completions", common | changes)
        except urllib.error.HTTPError as error:
            body = error.read().decode("utf-8", errors="replace")
            if error.code != 400:
                raise AssertionError(
                    f"{name} returned HTTP {error.code}, expected 400"
                ) from error
            if "REJECTED_PLAINTEXT_PROMPT" in body or "SECRET_STOP" in body:
                raise AssertionError(
                    "error response disclosed rejected source text"
                ) from error
            records.append(
                {
                    "case": name,
                    "result": "REJECTED_AS_EXPECTED",
                    "http_status": error.code,
                    "response": body,
                    "elapsed_seconds": time.monotonic() - started,
                }
            )
        else:
            raise AssertionError(f"unsupported request {name} was accepted")
    return records


def run(args) -> None:
    if not __debug__:
        raise RuntimeError("E2E must run with assertions enabled")
    manifest = _load_manifest(args.manifest.resolve())
    requests = _matrix(manifest)
    cases = {case["fixture"]: case for case in manifest["cases"]}
    args.logs.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "task": "T03_REAL_VLLM_E2E",
        "status": "RUNNING",
        "created_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "manifest": manifest,
        "manifest_sha256": _sha(args.manifest),
        "engine": engine_evidence(),
        "source_sha256": _source_evidence(),
        "records": [],
        "server_runs": [],
        "negative_cases": [],
        "model_runner_mocked": False,
        "sampler_mocked": False,
        "prompt_IDs_sent": False,
        "training_weights_used": False,
        "target_27B_NPU_verified": False,
        "MTP_enabled": False,
        "profile_execution": "separate single-profile server lifetimes",
        "cross_request_ID_equality_is_the_constraint_oracle": False,
    }

    def persist():
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    persist()
    try:
        model = verify_tiny_model(Path(manifest["native_model"]))
        report["model_manifest"] = model
        loaded = {}
        for name, config in manifest["profiles"].items():
            deployment = Path(config["deployment"])
            for filename in (
                "config.json",
                "generation_config.json",
                "model.safetensors",
            ):
                if _sha(Path(manifest["native_model"]) / filename) != _sha(
                    deployment / "model" / filename
                ):
                    raise AssertionError("native and mixed model assets differ")
            runtime = MixedTokenizer.from_file(
                deployment / "tokenizer/mixed_tokenizer.json"
            )
            mapping = load_trusted_mapping(
                Path(config["trusted_map"]),
                profile_id=runtime.profile_id,
                artifact_digest=runtime.artifact_digest,
                permutation_commitment=runtime.permutation_commitment,
            )
            if mapping.table != test_permutation(name).table:
                raise AssertionError(
                    "deployment permutation differs from approved named profile"
                )
            frontend = TrustedFrontend(
                Path(manifest["source_dir"]),
                mapping,
                profile_id=runtime.profile_id,
                artifact_digest=runtime.artifact_digest,
                permutation_commitment=runtime.permutation_commitment,
            )
            loaded[name] = (runtime, mapping, frontend)
        runtime, _, _ = loaded["P4"]
        oracle = ReplayOracle(
            Path(manifest["source_dir"]), manifest["cases"], runtime.model_vocab_size
        )
        expected_prompt_ids = {
            item.request_id: oracle.prompt_ids(item.prompt) for item in requests
        }
        if any(
            len(ids) + manifest["max_tokens"] > 512
            for ids in expected_prompt_ids.values()
        ):
            raise ValueError(
                "a prompt plus max_tokens exceeds the fixed 512-token tiny context"
            )
        native_results = {}

        # One native server supplies the ordinary reference for both byte maps.
        # Mixed requests are still separately executed on both real servers.
        for label in ("native", *_PROFILES):
            profile = "P4" if label == "native" else label
            config = manifest["profiles"][profile]
            runtime, mapping, frontend = loaded[profile]
            os.environ["MIXED_GRAMMAR_DIRECTORY"] = config["grammar_directory"]
            adapter = MixedVllmTokenizer(Path(config["deployment"]) / "tokenizer")
            candidate_compiler = MixedGrammarCompiler(adapter, runtime.model_vocab_size)
            candidate = {
                fixture: candidate_compiler.compile_handle(case["handles"][profile])
                for fixture, case in cases.items()
            }
            environment = service_environment()
            if label == "native":
                command = _structured_config(
                    _native_command(manifest["native_model"], free_port())
                )
                environment.update(VLLM_PLUGINS="", MIXED_GRAMMAR_REFERENCE="1")
                environment.pop("MIXED_GRAMMAR_DIRECTORY", None)
            else:
                command = _structured_config(
                    service_command(Path(config["deployment"]), free_port())
                )
                environment.update(MIXED_GRAMMAR_DIRECTORY=config["grammar_directory"])
                environment.pop("MIXED_GRAMMAR_REFERENCE", None)
            run_record = {
                "label": label,
                "command": command,
                "profile": profile if label != "native" else None,
            }
            report["server_runs"].append(run_record)
            logfile = args.logs / f"{label}.log"
            print(f"START {label}: {logfile}", flush=True)
            with server(command, environment, logfile) as (base, pid):
                run_record["pid"] = pid
                prepared_prompts = {}
                for item in requests:
                    prompt = (
                        item.prompt
                        if label == "native"
                        else serialize_envelope(frontend.prepare_text(item.prompt))
                    )
                    tokenized = request_json(
                        base,
                        "/tokenize",
                        {
                            "model": "mixed-tiny",
                            "prompt": prompt,
                            "add_special_tokens": False,
                        },
                    )
                    if tokenized["tokens"] != expected_prompt_ids[item.request_id]:
                        raise AssertionError(
                            "service tokenization differs before inference"
                        )
                    prepared_prompts[item.request_id] = prompt
                run_record["tokenize_preflight_requests"] = len(prepared_prompts)

                def send(
                    item,
                    *,
                    label=label,
                    profile=profile,
                    base=base,
                    prepared_prompts=prepared_prompts,
                ):
                    prompt = prepared_prompts[item.request_id]
                    options = {
                        "max_tokens": manifest["max_tokens"]
                        if item.fixture
                        else min(16, manifest["max_tokens"]),
                        "temperature": 0 if item.mode == "greedy" else 0.7,
                        "top_p": 1.0,
                        "seed": _SEED,
                        "ignore_eos": item.fixture is None,
                        "skip_special_tokens": False,
                        "return_token_ids": True,
                    }
                    if item.fixture:
                        options["structured_outputs"] = _constraint(
                            cases[item.fixture], None if label == "native" else profile
                        )
                    started = time.monotonic()
                    try:
                        response = completion(
                            base, prompt, stream=item.stream, **options
                        )
                    except urllib.error.HTTPError as error:
                        body = error.read(16384).decode("utf-8", errors="replace")
                        raise RuntimeError(
                            f"{label} {item.request_id}: HTTP {error.code}: {body}"
                        ) from error
                    response["elapsed_seconds"] = time.monotonic() - started
                    response["request_payload"] = {
                        "model": "mixed-tiny",
                        "prompt": prompt,
                        "stream": item.stream,
                        **options,
                    }
                    return response

                def progress(
                    item,
                    result,
                    *,
                    label=label,
                    runtime=runtime,
                    mapping=mapping,
                    candidate=candidate,
                    native_results=native_results,
                    record_alias=None,
                ):
                    if result["prompt_ids"] != expected_prompt_ids[item.request_id]:
                        raise AssertionError(
                            f"{label} {item.request_id}: full prompt token IDs differ"
                        )
                    restoration = _restoration(
                        result, runtime, mapping, oracle, mixed=label != "native"
                    )
                    record = {
                        "server": label,
                        **asdict(item),
                        "request_payload": result["request_payload"],
                        "prompt_ids": result["prompt_ids"],
                        "generated_ids": result["ids"],
                        "finish_reason": result["finish_reason"],
                        "request_elapsed_seconds": result["elapsed_seconds"],
                        **restoration,
                    }
                    if item.fixture:
                        replay = oracle.replay(
                            item.fixture,
                            result["ids"],
                            candidate[item.fixture],
                            list(runtime.control_ids["generation_eos"]),
                        )
                        semantic = semantic_oracle(
                            item.fixture,
                            bytes.fromhex(restoration["original_bytes_hex"]),
                        )
                        record.update(replay=replay, semantic_oracle=asdict(semantic))
                        if result["finish_reason"] == "stop":
                            if not replay["completed"] or not semantic.complete_member:
                                raise AssertionError(
                                    "stopped output does not satisfy the complete schema"
                                )
                            record["result"] = "SCHEMA_SUCCESS"
                            record["schema_success"] = True
                        elif result["finish_reason"] == "length":
                            if (
                                replay["terminated"]
                                or semantic.prefix_possible is False
                            ):
                                raise AssertionError(
                                    "truncated output is not a viable constraint prefix"
                                )
                            record["result"] = "VALID_PREFIX_TRUNCATED"
                            record["schema_success"] = False
                            record["prefix_validation_basis"] = (
                                "full A/B token masks; independent byte-prefix oracle when defined, JSON oracle checks complete values only"
                            )
                        else:
                            raise AssertionError(
                                "unexpected structured-output finish reason"
                            )
                    else:
                        record["result"] = "UNCONSTRAINED_SUCCESS"
                        if (
                            label != "native"
                            and result["ids"] != native_results[item.request_id]["ids"]
                        ):
                            raise AssertionError(
                                "unconstrained native/mixed generated IDs differ"
                            )
                    if label != "native":
                        record["independently_sampled_IDs_equal_native"] = (
                            result["ids"] == native_results[item.request_id]["ids"]
                        )
                    if record_alias is not None:
                        record["request_id"] = record_alias
                    report["records"].append(record)
                    persist()
                    print(
                        f"{label} {item.request_id}: {record['result']} ({len(result['ids'])} IDs)",
                        flush=True,
                    )

                results, concurrency = _execute_requests(base, requests, send, progress)
                run_record["concurrency"] = concurrency
                if label == "native":
                    native_results = results
                    try:
                        request_json(
                            base,
                            "/v1/completions",
                            {
                                "model": "mixed-tiny",
                                "prompt": requests[0].prompt,
                                "max_tokens": 2,
                                "structured_outputs": {
                                    "serialized_grammar_handle": cases["F05"][
                                        "handles"
                                    ]["P4"]
                                },
                            },
                        )
                    except urllib.error.HTTPError as error:
                        if error.code != 400:
                            raise AssertionError(
                                "native service did not reject a mixed handle with HTTP 400"
                            ) from error
                        report["negative_cases"].append(
                            {
                                "profile": "native",
                                "case": "mixed_handle_on_native_service",
                                "http_status": 400,
                                "result": "REJECTED_AS_EXPECTED",
                            }
                        )
                    else:
                        raise AssertionError(
                            "native service accepted a mixed Grammar handle"
                        )
                else:
                    envelope = serialize_envelope(
                        frontend.prepare_text(requests[0].prompt)
                    )
                    negatives = _negative_requests(
                        base,
                        envelope,
                        cases["F05"]["handles"][profile],
                        config["diagnostic_handle"],
                        runtime.control_ids["generation_eos"][0],
                    )
                    report["negative_cases"].extend(
                        {"profile": profile, **negative} for negative in negatives
                    )
                    # Invalid requests must not poison subsequent ordinary work.
                    healthy = send(requests[0])
                    progress(
                        requests[0], healthy, record_alias="F05/post-rejection/greedy"
                    )
            persist()
        if (
            engine_evidence() != report["engine"]
            or _source_evidence() != report["source_sha256"]
        ):
            raise RuntimeError("executed implementation changed during E2E")
        counts = Counter(
            record["result"]
            for record in report["records"]
            if record["server"] != "native"
        )
        core = [
            record
            for record in report["records"]
            if record["server"] != "native"
            and record["fixture"] in _CORE_FIXTURES
            and "/p" in record["request_id"]
            and "post-rejection" not in record["request_id"]
        ]
        unconstrained = [
            record
            for record in report["records"]
            if record["server"] != "native"
            and record["fixture"] is None
            and not record["stream"]
        ]
        if len(core) != 48 or len(unconstrained) != 16:
            raise AssertionError("RT20 core request matrix is incomplete")
        for profile in _PROFILES:
            finite = [
                record
                for record in report["records"]
                if record["server"] == profile and record["fixture"] == "F01"
            ]
            if not finite or any(
                record["result"] != "SCHEMA_SUCCESS" for record in finite
            ):
                raise AssertionError(
                    "finite-language completion demonstration did not finish"
                )
        report.update(
            status="PASS_WITH_TRUNCATED_OUTPUTS"
            if counts["VALID_PREFIX_TRUNCATED"]
            else "PASS",
            functional_consistency="PASS",
            schema_completion_status="INCOMPLETE"
            if counts["VALID_PREFIX_TRUNCATED"]
            else "PASS",
            full_RT20_27B_NPU_acceptance="NOT_CLAIMED",
            counts=dict(counts),
            core_constrained_requests=len(core),
            core_unconstrained_requests=len(unconstrained),
            concurrently_submitted_core_requests=8,
            request_submission_concurrency=4,
            note="Valid prefixes at max_tokens demonstrate mask consistency but are not complete schema-success records; the 27B/NPU acceptance remains T04.",
        )
    except Exception as error:
        report.update(status="FAILED", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        report["logs_sha256"] = {
            str(path): _sha(path) for path in sorted(args.logs.glob("*.log"))
        }
        persist()
        print(f"{report['status']}: {args.report}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--logs", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
