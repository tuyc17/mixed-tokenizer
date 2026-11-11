"""Real tiny-vLLM regression for T03 validation optimization.

Every mode uses identical fixed model weights and complete target vocabulary.
The baseline server imports a preserved source snapshot through PYTHONPATH;
minimal/debug servers import the current implementation. All constrained calls
use the standard streaming completions API, and every returned token is replayed
against independently compiled native and mixed Matchers with full-mask checks.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

from run_task02_e2e import completion, free_port, request_json, server
from run_task03_e2e import (
    ReplayOracle,
    _load_manifest,
    _restoration,
    _structured_config,
    engine_evidence,
)
from task03_fixtures import semantic_oracle

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.codec import canonical_json, digest_json
from mixed_tokenizer.frontend import TrustedFrontend, serialize_envelope
from mixed_tokenizer.grammar_runtime import MixedGrammarCompiler
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.service import service_command, service_environment
from mixed_tokenizer.tiny_model import verify_tiny_model
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def streaming_completion(base, payload):
    """Measure client-observed first generated token, ignoring empty SSE frames."""
    result = {
        "text": "",
        "ids": [],
        "prompt_ids": None,
        "finish_reason": None,
        "frames": [],
        "ttft_seconds": None,
    }
    request = urllib.request.Request(
        base + "/v1/completions",
        data=canonical_json(payload),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    done = False
    with urllib.request.urlopen(request, timeout=120) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                done = True
                break
            chunk = json.loads(line[6:])
            if "error" in chunk:
                raise AssertionError("server returned SSE error")
            for choice in chunk.get("choices", []):
                ids = choice.get("token_ids") or []
                if ids and result["ttft_seconds"] is None:
                    result["ttft_seconds"] = time.perf_counter() - started
                result["ids"].extend(ids)
                result["text"] += choice["text"]
                result["frames"].append(choice["text"])
                result["prompt_ids"] = (
                    choice.get("prompt_token_ids") or result["prompt_ids"]
                )
                result["finish_reason"] = (
                    choice.get("finish_reason") or result["finish_reason"]
                )
    if not done or result["finish_reason"] is None or result["ttft_seconds"] is None:
        raise AssertionError("incomplete SSE result")
    result["elapsed_seconds"] = time.perf_counter() - started
    result["request_payload"] = payload
    return result


def publish_inputs(config, output, primary_handle):
    """Copy immutable fixtures and publish new, correctly digested negative IDs."""
    output.mkdir(parents=True, exist_ok=True)
    for path in Path(config["grammar_directory"]).glob("mgram_*.json"):
        shutil.copyfile(path, output / path.name)
    original = output / (primary_handle + ".json")
    envelope = json.loads(original.read_text())
    negatives = {}
    for name, field, value in (
        ("wrong_profile", "profile_id", "00000000-0000-4000-8000-000000000000"),
        ("wrong_serializer", "serializer_version", "future-version"),
    ):
        document = copy.deepcopy(envelope)
        document["payload"][field] = value
        document["sha256"] = digest_json(document["payload"])
        handle = "mgram_" + document["sha256"]
        (output / (handle + ".json")).write_bytes(canonical_json(document))
        negatives[name] = handle
    negatives["invalid_handle"] = "../grammar.json"
    invalid_plan = copy.deepcopy(envelope)
    invalid_plan["payload"]["plan_json"]["intervals"].pop()
    invalid_plan["sha256"] = digest_json(invalid_plan["payload"])
    invalid_plan_handle = "mgram_" + invalid_plan["sha256"]
    (output / (invalid_plan_handle + ".json")).write_bytes(canonical_json(invalid_plan))
    return negatives, invalid_plan_handle


def executed_runtime(environment):
    """Resolve actual server imports, not the driver's current source directory."""
    output = subprocess.check_output(
        [
            sys.executable,
            "-c",
            "import hashlib,json; import mixed_tokenizer.grammar_runtime as m; from pathlib import Path; p=Path(m.__file__); print(json.dumps({'path':str(p.resolve()),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}))",
        ],
        env=environment,
        cwd=ROOT,
        text=True,
    )
    return json.loads(output.strip().splitlines()[-1])


def run(args):
    manifest = _load_manifest(args.manifest.resolve())
    cases = [
        case
        for case in manifest["cases"]
        if case["fixture"] in ("F05", "F07", "F11", "F12")
    ]
    cases.sort(key=lambda case: case["fixture"])
    args.logs.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    baseline_fixture = ROOT / "tests/baselines/task03_validation_runtime.py"
    if "baseline" in args.modes and args.baseline_src is None:
        # Clean-checkout reproduction does not require an ignored historical
        # workspace. All unchanged modules come from this revision, and only
        # the validation runtime is replaced by the exact historical fixture.
        args.baseline_src = args.logs.parent / "baseline-src"
        shutil.copytree(
            ROOT / "src/mixed_tokenizer",
            args.baseline_src / "mixed_tokenizer",
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        shutil.copyfile(
            baseline_fixture, args.baseline_src / "mixed_tokenizer/grammar_runtime.py"
        )
    source_hashes = {
        str(path): sha(path)
        for path in sorted((ROOT / "src/mixed_tokenizer").glob("*.py"))
    }
    source_hashes[str(Path(__file__))] = sha(__file__)
    source_hashes[str(baseline_fixture)] = sha(baseline_fixture)
    report = {
        "task": "T03_VALIDATION_OPTIMIZATION_REAL_VLLM_E2E",
        "status": "RUNNING",
        "created_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "engine": engine_evidence(),
        "driver_and_current_source_sha256": source_hashes,
        "baseline_overlay_source_sha256": {
            str(path): sha(path)
            for path in sorted((args.baseline_src / "mixed_tokenizer").glob("*.py"))
        }
        if "baseline" in args.modes
        else {},
        "model": verify_tiny_model(Path(manifest["native_model"])),
        "manifest_sha256": sha(args.manifest),
        "model_or_sampler_mocked": False,
        "native_grammar_or_matcher_mocked": False,
        "MTP_enabled": False,
        "target_27B_or_910B_verified": False,
        "performance_scope": "client-observed local CPU HTTP SSE; one model warmup then first/repeated Grammar requests, not a throughput or 910B acceptance benchmark",
        "server_runs": [],
        "positive_records": [],
        "negative_records": [],
        "cross_mode_comparisons": [],
    }

    def persist():
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    persist()
    expected_results = {}
    try:
        oracle = None
        for profile in args.profiles:
            config = manifest["profiles"][profile]
            deployment = Path(config["deployment"])
            runtime = MixedTokenizer.from_file(
                deployment / "tokenizer/mixed_tokenizer.json"
            )
            for filename in (
                "config.json",
                "generation_config.json",
                "model.safetensors",
            ):
                if sha(Path(manifest["native_model"]) / filename) != sha(
                    deployment / "model" / filename
                ):
                    raise AssertionError(
                        "fixed model weights/config differ across modes"
                    )
            mapping = load_trusted_mapping(
                Path(config["trusted_map"]),
                profile_id=runtime.profile_id,
                artifact_digest=runtime.artifact_digest,
                permutation_commitment=runtime.permutation_commitment,
            )
            frontend = TrustedFrontend(
                Path(manifest["source_dir"]),
                mapping,
                profile_id=runtime.profile_id,
                artifact_digest=runtime.artifact_digest,
                permutation_commitment=runtime.permutation_commitment,
            )
            if oracle is None:
                oracle = ReplayOracle(
                    Path(manifest["source_dir"]), cases, runtime.model_vocab_size
                )
            publications = (args.logs.parent / "publications" / profile).resolve()
            negatives, invalid_plan = publish_inputs(
                config, publications, cases[0]["handles"][profile]
            )
            os.environ["MIXED_GRAMMAR_DIRECTORY"] = str(publications)
            os.environ["MIXED_GRAMMAR_DEBUG_VALIDATION"] = "0"
            candidate_compiler = MixedGrammarCompiler(
                MixedVllmTokenizer(deployment / "tokenizer"), runtime.model_vocab_size
            )
            candidates = {
                case["fixture"]: candidate_compiler.compile_handle(
                    case["handles"][profile]
                )
                for case in cases
            }
            for mode in args.modes:
                command = _structured_config(service_command(deployment, free_port()))
                environment = service_environment()
                environment["MIXED_GRAMMAR_DIRECTORY"] = str(publications)
                environment["MIXED_GRAMMAR_DEBUG_VALIDATION"] = (
                    "1" if mode == "debug" else "0"
                )
                environment.pop("MIXED_GRAMMAR_REFERENCE", None)
                if mode == "baseline":
                    environment["PYTHONPATH"] = (
                        str(args.baseline_src.resolve())
                        + os.pathsep
                        + environment.get("PYTHONPATH", "")
                    )
                import_evidence = executed_runtime(environment)
                expected_path = (
                    (args.baseline_src if mode == "baseline" else ROOT / "src")
                    / "mixed_tokenizer/grammar_runtime.py"
                ).resolve()
                if Path(import_evidence["path"]) != expected_path:
                    raise AssertionError(
                        "server would import the wrong runtime implementation"
                    )
                run_record = {
                    "profile": profile,
                    "mode": mode,
                    "runtime_import": import_evidence,
                    "command": command,
                    "debug_env": environment["MIXED_GRAMMAR_DEBUG_VALIDATION"],
                }
                report["server_runs"].append(run_record)
                print(f"START {profile} {mode}", flush=True)
                with server(
                    command, environment, args.logs / f"{profile}-{mode}.log"
                ) as (base, pid):
                    run_record["pid"] = pid
                    warm_prompt = serialize_envelope(
                        frontend.prepare_text(cases[0]["prompts"][0])
                    )
                    warmup = completion(
                        base, warm_prompt, max_tokens=1, ignore_eos=True, temperature=0
                    )
                    run_record["model_warmup_generated_ids"] = warmup["ids"]
                    for case in cases:
                        prompt = case["prompts"][0]
                        envelope = serialize_envelope(frontend.prepare_text(prompt))
                        tokenized = request_json(
                            base,
                            "/tokenize",
                            {
                                "model": "mixed-tiny",
                                "prompt": envelope,
                                "add_special_tokens": False,
                            },
                        )
                        expected_prompt = oracle.prompt_ids(prompt)
                        if tokenized["tokens"] != expected_prompt:
                            raise AssertionError("prompt Token IDs changed")
                        for temperature in ("first", "repeated"):
                            payload = {
                                "model": "mixed-tiny",
                                "prompt": envelope,
                                "stream": True,
                                "max_tokens": args.max_tokens,
                                "temperature": 0,
                                "top_p": 1.0,
                                "seed": 20261110,
                                "ignore_eos": False,
                                "skip_special_tokens": False,
                                "return_token_ids": True,
                                "structured_outputs": {
                                    "serialized_grammar_handle": case["handles"][
                                        profile
                                    ]
                                },
                            }
                            result = streaming_completion(base, payload)
                            if result["prompt_ids"] != expected_prompt:
                                raise AssertionError("completion prompt IDs changed")
                            restoration = _restoration(
                                result, runtime, mapping, oracle, mixed=True
                            )
                            replay = oracle.replay(
                                case["fixture"],
                                result["ids"],
                                candidates[case["fixture"]],
                                list(runtime.control_ids["generation_eos"]),
                            )
                            semantic = semantic_oracle(
                                case["fixture"],
                                bytes.fromhex(restoration["original_bytes_hex"]),
                            )
                            if result["finish_reason"] == "stop":
                                if (
                                    not replay["completed"]
                                    or not semantic.complete_member
                                ):
                                    raise AssertionError(
                                        "completed output violates the constraint"
                                    )
                                outcome = "SCHEMA_SUCCESS"
                            elif (
                                result["finish_reason"] == "length"
                                and not replay["terminated"]
                                and semantic.prefix_possible is not False
                            ):
                                outcome = "VALID_PREFIX_TRUNCATED"
                            else:
                                raise AssertionError("invalid output lifecycle")
                            key = (profile, case["fixture"])
                            identity = {
                                "ids": result["ids"],
                                "finish_reason": result["finish_reason"],
                                "text": restoration["restored_text"],
                            }
                            if (
                                key in expected_results
                                and identity != expected_results[key]
                            ):
                                raise AssertionError(
                                    "cold/warm or validation-mode output differs"
                                )
                            if key in expected_results:
                                report["cross_mode_comparisons"].append(
                                    {
                                        "profile": profile,
                                        "fixture": case["fixture"],
                                        "mode": mode,
                                        "temperature": temperature,
                                        "identical": True,
                                    }
                                )
                            else:
                                expected_results[key] = identity
                            report["positive_records"].append(
                                {
                                    "profile": profile,
                                    "mode": mode,
                                    "fixture": case["fixture"],
                                    "grammar_request": temperature,
                                    "outcome": outcome,
                                    "generated_ids": result["ids"],
                                    "prompt_ids": result["prompt_ids"],
                                    "finish_reason": result["finish_reason"],
                                    "ttft_seconds": result["ttft_seconds"],
                                    "elapsed_seconds": result["elapsed_seconds"],
                                    "replay": replay,
                                    **restoration,
                                }
                            )
                            persist()
                            print(
                                f"{profile} {mode} {case['fixture']} {temperature}: {outcome}, ttft={result['ttft_seconds']:.3f}s",
                                flush=True,
                            )
                    if profile == "P4":
                        # Cover the non-streaming OpenAI response path once
                        # per mode, using the exact same schema and prompt.
                        case = next(
                            value for value in cases if value["fixture"] == "F07"
                        )
                        envelope = serialize_envelope(
                            frontend.prepare_text(case["prompts"][0])
                        )
                        options = {
                            "max_tokens": args.max_tokens,
                            "temperature": 0,
                            "seed": 20261110,
                            "ignore_eos": False,
                            "skip_special_tokens": False,
                            "return_token_ids": True,
                            "structured_outputs": {
                                "serialized_grammar_handle": case["handles"][profile]
                            },
                        }
                        started = time.perf_counter()
                        response = completion(base, envelope, stream=False, **options)
                        elapsed = time.perf_counter() - started
                        response["request_payload"] = {
                            "model": "mixed-tiny",
                            "prompt": envelope,
                            "stream": False,
                            **options,
                        }
                        restoration = _restoration(
                            response, runtime, mapping, oracle, mixed=True
                        )
                        identity = {
                            "ids": response["ids"],
                            "finish_reason": response["finish_reason"],
                            "text": restoration["restored_text"],
                        }
                        if identity != expected_results[(profile, "F07")]:
                            raise AssertionError(
                                "non-streaming result differs from streaming"
                            )
                        replay = oracle.replay(
                            "F07",
                            response["ids"],
                            candidates["F07"],
                            list(runtime.control_ids["generation_eos"]),
                        )
                        report["positive_records"].append(
                            {
                                "profile": profile,
                                "mode": mode,
                                "fixture": "F07",
                                "grammar_request": "repeated_nonstream",
                                "outcome": "SCHEMA_SUCCESS"
                                if replay["completed"]
                                else "VALID_PREFIX_TRUNCATED",
                                "generated_ids": response["ids"],
                                "prompt_ids": response["prompt_ids"],
                                "finish_reason": response["finish_reason"],
                                "ttft_seconds": None,
                                "elapsed_seconds": elapsed,
                                "replay": replay,
                                **restoration,
                            }
                        )
                        persist()
                    for name, handle in negatives.items():
                        payload = {
                            "model": "mixed-tiny",
                            "prompt": warm_prompt,
                            "max_tokens": 2,
                            "structured_outputs": {"serialized_grammar_handle": handle},
                        }
                        try:
                            request_json(base, "/v1/completions", payload)
                        except urllib.error.HTTPError as error:
                            message = error.read().decode("utf-8", errors="replace")
                            if error.code != 400:
                                raise AssertionError(
                                    f"{name} returned {error.code}, expected 400"
                                ) from error
                            report["negative_records"].append(
                                {
                                    "profile": profile,
                                    "mode": mode,
                                    "case": name,
                                    "http_status": error.code,
                                    "response": message,
                                }
                            )
                        else:
                            raise AssertionError(f"{name} was unexpectedly accepted")
                    # Minimal mode delegates this duplicate Python deep check
                    # to the actual native compiler. Its asynchronous Future
                    # must fail only this request, leaving the engine healthy.
                    payload = {
                        "model": "mixed-tiny",
                        "prompt": warm_prompt,
                        "max_tokens": 2,
                        "structured_outputs": {
                            "serialized_grammar_handle": invalid_plan
                        },
                    }
                    try:
                        response = request_json(base, "/v1/completions", payload)
                    except urllib.error.HTTPError as error:
                        if error.code not in (400, 500):
                            raise AssertionError(
                                f"invalid plan returned unexpected HTTP {error.code}"
                            ) from error
                        failure = {
                            "http_status": error.code,
                            "response": error.read().decode("utf-8", errors="replace"),
                        }
                    else:
                        if not response.get("error") and not any(
                            choice.get("finish_reason") == "error"
                            for choice in response.get("choices", [])
                        ):
                            raise AssertionError(
                                "invalid plan unexpectedly produced a successful completion"
                            )
                        failure = {"http_status": 200, "response": response}
                    report["negative_records"].append(
                        {
                            "profile": profile,
                            "mode": mode,
                            "case": "native_plan_missing_interval",
                            **failure,
                        }
                    )
                    payload = {
                        "model": "mixed-tiny",
                        "prompt": warm_prompt,
                        "stream": True,
                        "max_tokens": 1,
                        "temperature": 0,
                        "seed": 20261110,
                        "ignore_eos": False,
                        "skip_special_tokens": False,
                        "return_token_ids": True,
                        "structured_outputs": {
                            "serialized_grammar_handle": cases[0]["handles"][profile]
                        },
                    }
                    recovered = streaming_completion(base, payload)
                    recovered_replay = oracle.replay(
                        cases[0]["fixture"],
                        recovered["ids"],
                        candidates[cases[0]["fixture"]],
                        list(runtime.control_ids["generation_eos"]),
                    )
                    report.setdefault("recovery_records", []).append(
                        {
                            "profile": profile,
                            "mode": mode,
                            "generated_ids": recovered["ids"],
                            "finish_reason": recovered["finish_reason"],
                            "replay": recovered_replay,
                            "result": "PASS_AFTER_REJECTED_PLAN",
                        }
                    )
                if sha(expected_path) != import_evidence["sha256"]:
                    raise AssertionError(
                        "server runtime source changed during execution"
                    )
                persist()
        if any(sha(path) != digest for path, digest in source_hashes.items()):
            raise AssertionError("current source changed during E2E run")
        report.update(
            status="PASS",
            positive_requests=len(report["positive_records"]),
            negative_requests=len(report["negative_records"]),
            recovery_requests=len(report.get("recovery_records", [])),
            full_mask_comparisons=sum(
                row["replay"]["full_mask_comparisons"]
                for row in report["positive_records"]
                + report.get("recovery_records", [])
            ),
        )
    except Exception as error:
        report.update(status="FAILED", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        report["logs_sha256"] = {
            str(path): sha(path) for path in args.logs.glob("*.log")
        }
        persist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "artifacts/t03/e2e-inputs/e2e-manifest.json",
    )
    parser.add_argument(
        "--baseline-src",
        type=Path,
        help="Optional existing baseline package directory; otherwise build an output overlay from the checked-in historical fixture",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("baseline", "minimal", "debug"),
        default=["baseline", "minimal", "debug"],
    )
    parser.add_argument(
        "--profiles", nargs="+", choices=("P4", "P6"), default=["P4", "P6"]
    )
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    run(parser.parse_args())
