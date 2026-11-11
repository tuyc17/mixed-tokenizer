"""Additional real four-request F11 concurrency witness; retain the main report.

Each profile runs a real one-token warm-up, then four ordinary HTTP requests
with max_tokens=256. No grammar, Matcher, logits, or model timing is modified.
The public running-request metric is observed; a peak below four is reported
as an observation limit rather than upgraded to a successful concurrency claim.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import json
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

from run_task02_e2e import completion, free_port, request_json, server
from run_task03_e2e import (
    ReplayOracle,
    _load_manifest,
    _restoration,
    _running_requests,
    _sha,
    _source_evidence,
    _structured_config,
    engine_evidence,
)
from task03_fixtures import semantic_oracle, test_permutation

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.frontend import TrustedFrontend, serialize_envelope
from mixed_tokenizer.grammar_runtime import MixedGrammarCompiler
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.service import service_command, service_environment
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer


def run(args):
    manifest = _load_manifest(args.manifest.resolve())
    case = next(value for value in manifest["cases"] if value["fixture"] == "F11")
    prompts = list(case["prompts"]) + [case["prompts"][0] + "\n这是第4个并发请求。"]
    args.logs.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "task": "T03_ADDITIONAL_REAL_CONCURRENCY",
        "status": "RUNNING",
        "created_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "manifest_sha256": _sha(args.manifest),
        "driver_sha256": _sha(Path(__file__)),
        "engine": engine_evidence(),
        "source_sha256": _source_evidence(),
        "server_runs": [],
        "records": [],
        "model_runner_mocked": False,
        "sampler_mocked": False,
        "matcher_delayed_or_modified": False,
        "grammar_modified_for_concurrency": False,
        "target_27B_NPU_verified": False,
        "MTP_enabled": False,
        "max_tokens": 256,
        "temperature": 0,
        "seed": 20261110,
        "note": "Separate supplement; neither replaces nor changes the main 107-request E2E report.",
    }

    def persist():
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    persist()
    try:
        oracle = None
        for profile in ("P4", "P6"):
            config = manifest["profiles"][profile]
            deployment = Path(config["deployment"])
            for filename in (
                "config.json",
                "generation_config.json",
                "model.safetensors",
            ):
                if _sha(Path(manifest["native_model"]) / filename) != _sha(
                    deployment / "model" / filename
                ):
                    raise AssertionError("native/mixed model assets differ")
            runtime = MixedTokenizer.from_file(
                deployment / "tokenizer/mixed_tokenizer.json"
            )
            mapping = load_trusted_mapping(
                Path(config["trusted_map"]),
                profile_id=runtime.profile_id,
                artifact_digest=runtime.artifact_digest,
                permutation_commitment=runtime.permutation_commitment,
            )
            if mapping.table != test_permutation(profile).table:
                raise AssertionError("wrong named test permutation")
            frontend = TrustedFrontend(
                Path(manifest["source_dir"]),
                mapping,
                profile_id=runtime.profile_id,
                artifact_digest=runtime.artifact_digest,
                permutation_commitment=runtime.permutation_commitment,
            )
            if oracle is None:
                oracle = ReplayOracle(
                    Path(manifest["source_dir"]), [case], runtime.model_vocab_size
                )
            os.environ["MIXED_GRAMMAR_DIRECTORY"] = config["grammar_directory"]
            compiler = MixedGrammarCompiler(
                MixedVllmTokenizer(deployment / "tokenizer"), runtime.model_vocab_size
            )
            candidate = compiler.compile_handle(case["handles"][profile])
            envelope_prompts = [
                serialize_envelope(frontend.prepare_text(prompt)) for prompt in prompts
            ]
            expected_ids = [oracle.prompt_ids(prompt) for prompt in prompts]
            if any(len(ids) + 256 > 512 for ids in expected_ids):
                raise ValueError("concurrency prompt exceeds tiny context budget")
            command = _structured_config(service_command(deployment, free_port()))
            environment = service_environment()
            environment["MIXED_GRAMMAR_DIRECTORY"] = config["grammar_directory"]
            environment.pop("MIXED_GRAMMAR_REFERENCE", None)
            run_record = {"profile": profile, "command": command, "metric_samples": []}
            report["server_runs"].append(run_record)
            print(f"START supplemental {profile}", flush=True)
            with server(command, environment, args.logs / f"{profile}.log") as (
                base,
                pid,
            ):
                run_record["pid"] = pid
                for envelope, ids in zip(envelope_prompts, expected_ids, strict=True):
                    response = request_json(
                        base,
                        "/tokenize",
                        {
                            "model": "mixed-tiny",
                            "prompt": envelope,
                            "add_special_tokens": False,
                        },
                    )
                    if response["tokens"] != ids:
                        raise AssertionError("pre-inference prompt IDs differ")
                barrier = threading.Barrier(4)

                def send(
                    index,
                    *,
                    maximum=256,
                    synchronized=False,
                    base=base,
                    envelope_prompts=envelope_prompts,
                    profile=profile,
                    barrier=barrier,
                ):
                    if synchronized:
                        barrier.wait(timeout=20)
                    options = {
                        "max_tokens": maximum,
                        "temperature": 0,
                        "top_p": 1.0,
                        "seed": 20261110,
                        "ignore_eos": False,
                        "skip_special_tokens": False,
                        "return_token_ids": True,
                        "structured_outputs": {
                            "serialized_grammar_handle": case["handles"][profile]
                        },
                    }
                    start = time.monotonic()
                    result = completion(base, envelope_prompts[index], **options)
                    result["request_payload"] = {
                        "model": "mixed-tiny",
                        "prompt": envelope_prompts[index],
                        **options,
                    }
                    result["elapsed_seconds"] = time.monotonic() - start
                    return result

                def verify(
                    index,
                    result,
                    *,
                    warmup=False,
                    runtime=runtime,
                    mapping=mapping,
                    candidate=candidate,
                    expected_ids=expected_ids,
                    profile=profile,
                    oracle=oracle,
                ):
                    if result["prompt_ids"] != expected_ids[index]:
                        raise AssertionError("completion prompt IDs differ")
                    restored = _restoration(
                        result, runtime, mapping, oracle, mixed=True
                    )
                    replay = oracle.replay(
                        "F11",
                        result["ids"],
                        candidate,
                        list(runtime.control_ids["generation_eos"]),
                    )
                    semantic = semantic_oracle(
                        "F11", bytes.fromhex(restored["original_bytes_hex"])
                    )
                    if result["finish_reason"] == "stop":
                        if not replay["completed"] or not semantic.complete_member:
                            raise AssertionError("completed output violates F11")
                        outcome = "SCHEMA_SUCCESS"
                    elif (
                        result["finish_reason"] == "length"
                        and not replay["terminated"]
                        and semantic.prefix_possible is not False
                    ):
                        outcome = "VALID_PREFIX_TRUNCATED"
                    else:
                        raise AssertionError("output violates constraint lifecycle")
                    report["records"].append(
                        {
                            "profile": profile,
                            "index": index,
                            "warmup": warmup,
                            "result": outcome,
                            "request_payload": result["request_payload"],
                            "prompt_ids": result["prompt_ids"],
                            "generated_ids": result["ids"],
                            "finish_reason": result["finish_reason"],
                            "elapsed_seconds": result["elapsed_seconds"],
                            "replay": replay,
                            "independent_complete_member": semantic.complete_member,
                            "independent_prefix_possible": semantic.prefix_possible,
                            **restored,
                        }
                    )
                    persist()
                    print(
                        f"{profile} {'warmup' if warmup else index}: {outcome}, {len(result['ids'])} IDs",
                        flush=True,
                    )

                # Normal inference warms the native server's complete context
                # cache. It is itself replayed; no synthetic state is inserted.
                verify(0, send(0, maximum=1), warmup=True)
                start = time.monotonic()
                peak = None
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                    futures = [
                        pool.submit(send, index, synchronized=True)
                        for index in range(4)
                    ]
                    while not all(future.done() for future in futures):
                        value = _running_requests(base)
                        if value is not None:
                            peak = value if peak is None else max(peak, value)
                            run_record["metric_samples"].append(
                                {
                                    "elapsed_seconds": time.monotonic() - start,
                                    "running_requests": value,
                                }
                            )
                        time.sleep(0.025)
                    for index, future in enumerate(futures):
                        verify(index, future.result())
                run_record.update(
                    synchronized_HTTP_submissions=4,
                    engine_max_num_seqs=4,
                    observed_running_peak=peak,
                    engine_concurrency_four_observed=peak is not None and peak >= 4,
                )
                print(f"{profile} engine running-request peak: {peak}", flush=True)
            persist()
        if (
            engine_evidence() != report["engine"]
            or _source_evidence() != report["source_sha256"]
            or _sha(Path(__file__)) != report["driver_sha256"]
        ):
            raise RuntimeError("executed source changed during concurrency supplement")
        observed = all(
            value["engine_concurrency_four_observed"] for value in report["server_runs"]
        )
        report.update(
            status="PASS_CONCURRENCY_4"
            if observed
            else "PASS_FUNCTIONAL_CONCURRENCY_4_NOT_OBSERVED",
            functional_consistency="PASS",
            engine_concurrency_four_observed_on_both_profiles=observed,
            concurrent_requests=8,
            warmup_requests=2,
            full_mask_comparisons=sum(
                value["replay"]["full_mask_comparisons"] for value in report["records"]
            ),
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--logs", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
