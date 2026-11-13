"""Run the T04-C real CPU functional matrix and full-mask output replays.

Native and mixed services use identical random model weights and the complete
target ID space. HTTP, model forward and sampling are real. Output-token mask
comparison is a separate replay on each actual ID history, not a replacement
sampler and not an interception of the server's online bitmap.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import hashlib
import json
import os
import re
import sys
import threading
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

import run_task03_e2e as legacy
from benchmark_task03_rule_cache import actual_native_library
from run_task02_e2e import completion, free_port, request_json, server
from task03_fixtures import semantic_oracle

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.codec import canonical_json
from mixed_tokenizer.frontend import TrustedFrontend, serialize_envelope
from mixed_tokenizer.grammar_runtime import MixedGrammarCompiler
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.service import service_command, service_environment
from mixed_tokenizer.tiny_model import verify_tiny_model
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def matrix(manifest: dict, profile: str) -> list[dict]:
    cases = {case["fixture"]: case for case in manifest["cases"]}
    result = []
    for prompt_index in range(3):
        for mode in ("greedy", "sampling"):
            for fixture in ("F05", "F07", "F11", "F12"):
                result.append(
                    {
                        "id": f"base/{fixture}/{prompt_index}/{mode}",
                        "group": "base",
                        "fixture": fixture,
                        "prompt": cases[fixture]["prompts"][prompt_index],
                        "mode": mode,
                        "max_tokens": 128,
                    }
                )
    for index, prompt in enumerate(manifest["unconstrained_prompts"]):
        for mode in ("greedy", "sampling"):
            result.append(
                {
                    "id": f"base/none/{index}/{mode}",
                    "group": "base",
                    "fixture": None,
                    "prompt": prompt,
                    "mode": mode,
                    "max_tokens": 16,
                }
            )
    for fixture in ("W01", "W02", "W03", "W04", "SHORT"):
        result.append(
            {
                "id": f"complete/{fixture}",
                "group": "short_control" if fixture == "SHORT" else "complete",
                "fixture": fixture,
                "prompt": "Return the constrained tool result.",
                "mode": "sampling",
                "max_tokens": 96,
                "must_complete": True,
            }
        )
    for fixture in ("F01", None):
        result.append(
            {
                "id": f"stream/{fixture}",
                "group": "stream",
                "fixture": fixture,
                "prompt": "中文 e\u0301 😀 stream result",
                "mode": "greedy",
                "max_tokens": 16,
                "stream": True,
            }
        )
    for repeat in range(3 if profile == "P4" else 1):
        result.append(
            {
                "id": f"prefill/{repeat}",
                "group": "long_prefill",
                "fixture": "LONG",
                "prompt": " a" * 3500,
                "mode": "greedy",
                "max_tokens": 1,
                "exact_prompt_tokens": 3500,
                "exact_output_tokens": 1,
                "stream": True,
            }
        )
    # Four real requests remain active through 1000 sampler steps. They also
    # satisfy the >=3 P4 and >=1 P6 long-decode quotas, with explicit extras.
    for repeat in range(4):
        result.append(
            {
                "id": f"decode1000/{repeat}",
                "group": "long_decode",
                "fixture": "LONG",
                "prompt": " a" * 3500,
                "mode": "greedy",
                "max_tokens": 1000,
                "exact_prompt_tokens": 3500,
                "exact_output_tokens": 1000,
                "stream": True,
            }
        )
    return result


def semantic(case: dict, raw: bytes) -> dict:
    """Independent byte/JSON membership check, separate from both compilers."""
    if case["fixture"].startswith("F"):
        return asdict(semantic_oracle(case["fixture"], raw))
    if case["source_kind"] == "json_schema":
        from jsonschema import Draft202012Validator

        try:
            value = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return {"complete_member": False, "prefix_possible": None}
        return {
            "complete_member": Draft202012Validator(case["source"]).is_valid(value),
            "prefix_possible": None,
        }
    import regex

    match = regex.fullmatch(case["source"].encode(), raw, partial=True)
    return {
        "complete_member": match is not None and not match.partial,
        "prefix_possible": match is not None,
    }


def constraint_payload(case: dict, profile: str | None) -> dict:
    result = legacy._constraint(case, profile)
    if profile is None and case["source_kind"] == "json_schema":
        # The generic HTTP helper canonicalizes JSON object keys. Send the
        # schema in the native supported string form, preserving properties
        # declaration order required by the pinned any_order=False compiler.
        result["json"] = json.dumps(case["source"], ensure_ascii=False)
    return result


def run(args) -> None:
    if sys.platform != "darwin" or not __debug__:
        raise RuntimeError(
            "This local runner requires macOS loader evidence and assertions"
        )
    import xgrammar  # noqa: F401 -- load the native library for attestation

    legacy._XGRAMMAR_PATCH |= {
        "cpp/grammar_functor.cc",
        "cpp/grammar_functor.h",
        "cpp/support/container.h",
    }
    engine = legacy.engine_evidence()
    library = actual_native_library()
    manifest = json.loads(args.manifest.read_text())
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    paths = [
        Path(__file__),
        ROOT / "scripts/prepare_task04c_inputs.py",
        ROOT / "scripts/run_task03_e2e.py",
        ROOT / "scripts/run_task02_e2e.py",
        ROOT / "scripts/benchmark_task03_rule_cache.py",
        ROOT / "tests/task03_fixtures.py",
        ROOT / "tests/fixtures.py",
        *sorted((ROOT / "src/mixed_tokenizer").glob("*.py")),
    ]
    source_hashes = {str(path): sha(path) for path in paths}
    artifact_hashes = {}
    for config in manifest["profiles"].values():
        for directory in (
            Path(config["deployment"]) / "tokenizer",
            Path(config["grammar_directory"]),
        ):
            artifact_hashes.update(
                {
                    str(path): sha(path)
                    for path in directory.rglob("*")
                    if path.is_file()
                }
            )
    report = {
        "task": "T04-C_REAL_FUNCTIONAL",
        "status": "RUNNING",
        "created_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "engine": engine,
        "actual_native_library": library,
        "source_sha256": source_hashes,
        "artifact_sha256": artifact_hashes,
        "manifest_sha256": sha(args.manifest),
        "model": verify_tiny_model(Path(manifest["native_model"])),
        "long_decode_proof": manifest["long_decode_proof"],
        "model_or_sampler_mocked": False,
        "prompt_IDs_submitted": False,
        "async_inference_enabled": False,
        "MTP_enabled": False,
        "services": [],
        "records": [],
        "comparisons": [],
    }

    def persist():
        (output / "summary.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        )

    persist()
    try:
        cases = {case["fixture"]: case for case in manifest["cases"]}
        oracle = legacy.ReplayOracle(
            Path(manifest["source_dir"]), manifest["cases"], 248320
        )
        native_results = {}
        for mode, profile in (
            ("native", "P4"),
            ("native", "P6"),
            ("mixed", "P4"),
            ("mixed", "P6"),
        ):
            mixed = mode == "mixed"
            config = manifest["profiles"][profile]
            deployment = Path(config["deployment"])
            runtime = MixedTokenizer.from_file(
                deployment / "tokenizer/mixed_tokenizer.json"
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
            settings = {
                "MIXED_GRAMMAR_DIRECTORY": config["grammar_directory"],
                "MIXED_GRAMMAR_MAX_THREADS": "8",
                "MIXED_GRAMMAR_RULE_CACHE": "0",
                "MIXED_GRAMMAR_DEBUG_VALIDATION": "0",
                "MIXED_GRAMMAR_CACHE_DIAGNOSTICS": "0",
            }
            os.environ.update(settings)
            compiler = MixedGrammarCompiler(
                MixedVllmTokenizer(deployment / "tokenizer"), 248320
            )
            candidates = {
                key: compiler.compile_handle(case["handles"][profile])
                for key, case in cases.items()
            }
            env = service_environment() | settings | {"DYLD_PRINT_LIBRARIES": "1"}
            port = free_port()
            if mixed:
                env.pop("MIXED_GRAMMAR_REFERENCE", None)
                command = service_command(
                    deployment,
                    port,
                    max_model_len=8192,
                    max_num_batched_tokens=512,
                    max_num_seqs=4,
                )
            else:
                env["MIXED_GRAMMAR_REFERENCE"] = "1"
                command = legacy._native_command(manifest["native_model"], port)
                command[command.index("--max-model-len") + 1] = "8192"
            command = legacy._structured_config(command)
            logfile = output / f"{mode}-{profile}.log"
            service_record = {
                "mode": mode,
                "profile": profile,
                "command": command,
                "log": str(logfile),
            }
            report["services"].append(service_record)
            print(f"START {mode}/{profile}", flush=True)
            with server(command, env, logfile) as (url, pid):
                service_record["pid"] = pid
                metadata = request_json(url, "/v1/models")
                assert metadata["data"][0]["max_model_len"] == 8192
                service_record["models"] = metadata
                requests = matrix(manifest, profile)
                prepared = {}
                for case in requests:
                    ids = oracle.prompt_ids(case["prompt"])
                    if "exact_prompt_tokens" in case:
                        assert len(ids) == case["exact_prompt_tokens"]
                    submitted = (
                        serialize_envelope(frontend.prepare_text(case["prompt"]))
                        if mixed
                        else case["prompt"]
                    )
                    prepared[case["id"]] = (ids, submitted)

                def send(
                    case, *, prepared=prepared, profile=profile, mixed=mixed, url=url
                ):
                    ids, submitted = prepared[case["id"]]
                    options = {
                        "max_tokens": case["max_tokens"],
                        "temperature": 0 if case["mode"] == "greedy" else 0.7,
                        "top_p": 1.0,
                        "seed": 20261110,
                        "ignore_eos": case["fixture"] is None,
                        "skip_special_tokens": False,
                        "return_token_ids": True,
                    }
                    if case["fixture"]:
                        options["structured_outputs"] = constraint_payload(
                            cases[case["fixture"]], profile if mixed else None
                        )
                    started = time.perf_counter()
                    result = completion(
                        url, submitted, stream=case.get("stream", False), **options
                    )
                    result["elapsed_seconds"] = time.perf_counter() - started
                    result["request_payload"] = {"ignore_eos": options["ignore_eos"]}
                    assert result["prompt_ids"] == ids, (
                        "actual engine prompt IDs differ"
                    )
                    return result

                def record(
                    case,
                    result,
                    *,
                    runtime=runtime,
                    mapping=mapping,
                    mixed=mixed,
                    mode=mode,
                    profile=profile,
                    candidates=candidates,
                ):
                    restored = legacy._restoration(
                        result, runtime, mapping, oracle, mixed=mixed
                    )
                    item = {
                        # Keep service identity separate from case['mode'],
                        # which denotes greedy versus stochastic sampling.
                        "service_mode": mode,
                        "profile": profile,
                        **case,
                        "actual_input_tokens": len(result["prompt_ids"]),
                        "prompt_ids_sha256": hashlib.sha256(
                            canonical_json(result["prompt_ids"])
                        ).hexdigest(),
                        "full_prompt_ids_compared": True,
                        "output_ids": result["ids"],
                        "output_tokens": len(result["ids"]),
                        "finish_reason": result["finish_reason"],
                        "request_elapsed_seconds": result["elapsed_seconds"],
                        "restoration": restored,
                    }
                    if "exact_output_tokens" in case:
                        assert len(result["ids"]) == case["exact_output_tokens"]
                        assert result["finish_reason"] == "length"
                    if case["fixture"]:
                        replay = oracle.replay(
                            case["fixture"],
                            result["ids"],
                            candidates[case["fixture"]],
                            runtime.control_ids["generation_eos"],
                        )
                        observation = semantic(
                            cases[case["fixture"]],
                            bytes.fromhex(restored["original_bytes_hex"]),
                        )
                        item.update(replay=replay, semantic=observation)
                        if result["finish_reason"] == "stop":
                            assert (
                                replay["completed"]
                                and replay["terminated"]
                                and observation["complete_member"]
                            )
                            item["result"] = "SCHEMA_SUCCESS"
                        else:
                            assert (
                                result["finish_reason"] == "length"
                                and not replay["terminated"]
                            )
                            assert observation["prefix_possible"] is not False
                            item["result"] = "VALID_PREFIX_TRUNCATED"
                        if case.get("must_complete"):
                            assert item["result"] == "SCHEMA_SUCCESS"
                        if case["group"] == "long_decode":
                            assert not replay["completed"] and restored[
                                "original_bytes_hex"
                            ] == ("30" * 1000)
                    else:
                        item["result"] = "UNCONSTRAINED_SUCCESS"
                    comparison = {
                        "ids": result["ids"],
                        "bytes": restored["original_bytes_hex"],
                        "finish_reason": result["finish_reason"],
                    }
                    key = (profile, case["id"])
                    if not mixed:
                        native_results[key] = comparison
                    else:
                        equal = comparison == native_results[key]
                        if case["mode"] == "greedy":
                            assert equal, (
                                "deterministic native/mixed output mismatch",
                                key,
                            )
                        report["comparisons"].append(
                            {
                                "profile": profile,
                                "id": case["id"],
                                "independent_samples_equal": equal,
                                "greedy_equality_required": case["mode"] == "greedy",
                            }
                        )
                    report["records"].append(item)
                    persist()
                    print(
                        f"{mode}/{profile} {case['id']}: {item['result']} {len(result['ids'])} tokens",
                        flush=True,
                    )

                # Sequential baseline keeps the independently sampled oracle
                # comparable. A separate four-request group proves concurrency.
                for case in [
                    item for item in requests if item["group"] != "long_decode"
                ]:
                    record(case, send(case))
                concurrent_cases = [
                    item for item in requests if item["group"] == "long_decode"
                ]
                barrier = threading.Barrier(4)

                def start_together(case, *, barrier=barrier, send=send):
                    barrier.wait(timeout=30)
                    return send(case)

                observations = []
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
                    pending = {
                        executor.submit(start_together, case): case
                        for case in concurrent_cases
                    }
                    while not all(future.done() for future in pending):
                        value = legacy._running_requests(url)
                        if value is not None:
                            observations.append(value)
                        time.sleep(0.05)
                    for future, case in pending.items():
                        record(case, future.result())
                peak = max(observations, default=0)
                service_record["concurrency"] = {
                    "request_ids": [case["id"] for case in concurrent_cases],
                    "observed_engine_running_peak": peak,
                    "metric_samples": len(observations),
                    "samples_at_four": sum(value == 4 for value in observations),
                }
                assert peak == 4, ("did not observe real engine concurrency four", peak)
            loads = [
                line
                for line in logfile.read_text(errors="replace").splitlines()
                if re.search(
                    r"dyld\[\d+\]: <[A-Fa-f0-9-]+> .+libxgrammar_bindings\.dylib\s*$",
                    line,
                )
            ]
            assert loads and all(library["path"] in line for line in loads)
            service_record.update(status="PASS", library_load_lines=loads)
            persist()
        for name, digest in (source_hashes | artifact_hashes).items():
            assert sha(Path(name)) == digest, ("frozen input changed", name)
        report.update(
            status="PASS",
            all_frozen_inputs_unchanged=True,
            request_count=len(report["records"]),
            result_counts=dict(Counter(row["result"] for row in report["records"])),
            group_counts=dict(Counter(row["group"] for row in report["records"])),
            full_mask_comparisons=sum(
                row.get("replay", {}).get("full_mask_comparisons", 0)
                for row in report["records"]
            ),
        )
    except Exception as error:
        report.update(status="FAIL", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        persist()
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "status",
                    "request_count",
                    "result_counts",
                    "group_counts",
                    "full_mask_comparisons",
                )
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "artifacts/t04c/inputs-v2/manifest.json"
    )
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args())
