"""Real tiny-vLLM APIs with distinct Grammar handles and measured native rule hits.

The old fixtures stay read-only.  This driver publishes separate V3 fixtures,
including two different Grammars with a common rule and a worker-failing plan.
Cache diagnostics are enabled only to prove actual native activity in this test.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import shutil
import sys
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

import run_task03_e2e as legacy_e2e
from benchmark_task03_rule_cache import actual_native_library
from run_task02_e2e import completion, free_port, server
from run_task03_validation_e2e import (
    executed_runtime,
    publish_inputs,
    streaming_completion,
)
from task03_fixtures import semantic_oracle, test_permutation
from test_task03_rule_cache import SHARED_SOURCES, stats_delta

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.codec import canonical_json, digest_json
from mixed_tokenizer.frontend import TrustedFrontend, serialize_envelope
from mixed_tokenizer.grammar_build import build_grammar
from mixed_tokenizer.grammar_runtime import MixedGrammarCompiler
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.service import service_command, service_environment
from mixed_tokenizer.tiny_model import verify_tiny_model
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer

_NATIVE_V3_ADDITIONS = {
    "cpp/grammar_functor.cc",
    "cpp/grammar_functor.h",
    "cpp/support/container.h",
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare_inputs(manifest, output):
    """Only publish new V3 directories; never overwrite V2 artifacts/evidence."""
    result = copy.deepcopy(manifest)
    result["cases"] = [
        case
        for case in result["cases"]
        if case["fixture"] in ("F05", "F07", "F11", "F12")
    ]
    for name, source in SHARED_SOURCES.items():
        result["cases"].append(
            {
                "fixture": name,
                "source_kind": "ebnf",
                "source": source,
                "prompts": ["Return the coding agent path in the requested format."],
                "handles": {},
            }
        )
    result["negative_handles"] = {}
    fault_source = 'root ::= r tail\nr ::= "a" r | "a"\ntail ::= "bc"'
    for profile in ("P4", "P6"):
        original = manifest["profiles"][profile]
        config = result["profiles"][profile]
        directory = (output / "inputs" / profile).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        source = Path(manifest["source_dir"])
        deployment = Path(config["deployment"]) / "tokenizer"
        artifact = deployment / "mixed_tokenizer.json"
        trusted_map = Path(config["trusted_map"])
        profile_path = deployment / "grammar_profile.json"
        for path in Path(original["grammar_directory"]).glob("mgram_*.json"):
            shutil.copyfile(path, directory / path.name)
        for name, grammar in SHARED_SOURCES.items():
            evidence = build_grammar(
                source, artifact, trusted_map, profile_path, "ebnf", grammar, directory
            )
            next(case for case in result["cases"] if case["fixture"] == name)[
                "handles"
            ][profile] = evidence["handle"]
        fault = build_grammar(
            source, artifact, trusted_map, profile_path, "ebnf", fault_source, directory
        )
        payload = json.loads(Path(fault["path"]).read_text())
        plan = payload["payload"]["plan_json"]
        byte = test_permutation(profile).table[ord("x")]
        removed = 0
        for observer in plan["observers"]:
            for node in observer["nodes"]:
                old = len(node["edges"])
                node["edges"] = [edge for edge in node["edges"] if edge != [byte, -1]]
                removed += old - len(node["edges"])
        if not removed:
            raise AssertionError(
                "worker-failure witness has no removable rejected x edge"
            )
        payload["sha256"] = digest_json(payload["payload"])
        bad_handle = "mgram_" + payload["sha256"]
        (directory / (bad_handle + ".json")).write_bytes(canonical_json(payload))
        negatives, _ = publish_inputs(
            original,
            output / "negative-publications" / profile,
            result["cases"][0]["handles"][profile],
        )
        for path in (output / "negative-publications" / profile).glob("mgram_*.json"):
            shutil.copyfile(path, directory / path.name)
        result["negative_handles"][profile] = {
            **negatives,
            "worker_failure": bad_handle,
        }
        config["grammar_directory"] = str(directory)
    (output / "e2e-manifest.json").write_bytes(canonical_json(result))
    return result


def semantic_result(fixture, raw):
    if not fixture.startswith("RC_"):
        result = semantic_oracle(fixture, raw)
        return result.complete_member, result.prefix_possible
    import regex

    letter = fixture[-1]
    end = "?" if letter == "C" else "!"
    pattern = re.escape(letter + ":") + r"[a-z_]+" + re.escape(end)
    text = raw.decode("ascii")
    return bool(regex.fullmatch(pattern, text)), regex.fullmatch(
        pattern, text, partial=True
    ) is not None


def run(args):
    if sys.platform != "darwin":
        raise RuntimeError(
            "this local CPU E2E harness attests actual service dyld loads on macOS; port service loader evidence before running on another platform"
        )
    import xgrammar  # noqa: F401 -- load actual library before loader attestation

    args.output.mkdir(parents=True, exist_ok=True)
    # Extend this driver's strict tracked-patch allowlist, not the old fixture
    # files.  V3 adds exact-key storage and node release to these native files.
    legacy_e2e._XGRAMMAR_PATCH |= _NATIVE_V3_ADDITIONS
    engine = legacy_e2e.engine_evidence()
    library = actual_native_library()
    base_manifest = json.loads(args.manifest.read_text())
    manifest = prepare_inputs(base_manifest, args.output)
    frozen_paths = [
        Path(__file__),
        ROOT / "scripts/benchmark_task03_rule_cache.py",
        ROOT / "tests/test_task03_rule_cache.py",
        Path(library["path"]),
        *sorted((ROOT / "src/mixed_tokenizer").glob("*.py")),
    ]
    frozen = {str(path): sha(path) for path in frozen_paths}
    report = {
        "status": "RUNNING",
        "engine": engine,
        "actual_native_library": library,
        "source_sha256": frozen,
        "model": verify_tiny_model(Path(manifest["native_model"])),
        "model_or_native_compiler_mocked": False,
        "MTP_enabled": False,
        "target_27B_or_910B_verified": False,
        "cache_diagnostics": True,
        "debug_validation": False,
        "runs": [],
        "positive_records": [],
        "negative_records": [],
        "recovery_records": [],
        "comparisons": [],
    }

    def persist():
        (args.output / "summary.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        )

    persist()
    expected = {}
    cases = {case["fixture"]: case for case in manifest["cases"]}
    normal_names = ("F05", "F07", "F11", "F12", "RC_A", "RC_B")
    oracle = None
    try:
        for profile in ("P4", "P6"):
            config = manifest["profiles"][profile]
            deployment = Path(config["deployment"])
            for filename in (
                "config.json",
                "generation_config.json",
                "model.safetensors",
            ):
                if sha(deployment / "model" / filename) != sha(
                    Path(manifest["native_model"]) / filename
                ):
                    raise AssertionError(
                        "deployed model differs from the fixed verified tiny model"
                    )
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
            if oracle is None:
                oracle = legacy_e2e.ReplayOracle(
                    Path(manifest["source_dir"]),
                    list(cases.values()),
                    runtime.model_vocab_size,
                )
            os.environ.update(
                MIXED_GRAMMAR_DIRECTORY=config["grammar_directory"],
                MIXED_GRAMMAR_DEBUG_VALIDATION="0",
                MIXED_GRAMMAR_RULE_CACHE="0",
                MIXED_GRAMMAR_CACHE_DIAGNOSTICS="0",
                MIXED_GRAMMAR_CACHE_LIMIT_BYTES="67108864",
            )
            driver = MixedGrammarCompiler(
                MixedVllmTokenizer(deployment / "tokenizer"), runtime.model_vocab_size
            )
            candidates = {
                name: driver.compile_handle(case["handles"][profile])
                for name, case in cases.items()
            }
            for threads in (1, 8):
                for enabled in (False, True):
                    mode = "on" if enabled else "off"
                    run_dir = args.output / f"{profile}-t{threads}-{mode}"
                    run_dir.mkdir(parents=True, exist_ok=True)
                    command = legacy_e2e._structured_config(
                        service_command(deployment, free_port())
                    )
                    environment = service_environment()
                    environment.update(
                        MIXED_GRAMMAR_DIRECTORY=config["grammar_directory"],
                        MIXED_GRAMMAR_DEBUG_VALIDATION="0",
                        MIXED_GRAMMAR_RULE_CACHE=str(int(enabled)),
                        MIXED_GRAMMAR_MAX_THREADS=str(threads),
                        MIXED_GRAMMAR_CACHE_LIMIT_BYTES="67108864",
                        MIXED_GRAMMAR_CACHE_DIAGNOSTICS="1",
                        DYLD_PRINT_LIBRARIES="1",
                    )
                    environment.pop("MIXED_GRAMMAR_REFERENCE", None)
                    record = {
                        "profile": profile,
                        "threads": threads,
                        "cache_enabled": enabled,
                        "runtime_import": executed_runtime(environment),
                        "command": command,
                        "log": str(run_dir / "server.log"),
                    }
                    expected_runtime = (
                        ROOT / "src/mixed_tokenizer/grammar_runtime.py"
                    ).resolve()
                    if Path(
                        record["runtime_import"]["path"]
                    ) != expected_runtime or record["runtime_import"]["sha256"] != sha(
                        expected_runtime
                    ):
                        raise AssertionError(
                            "service would import another runtime implementation"
                        )
                    report["runs"].append(record)
                    print(f"START {profile} threads={threads} cache={mode}", flush=True)
                    with server(command, environment, run_dir / "server.log") as (
                        base,
                        pid,
                    ):
                        record["pid"] = pid
                        warm = serialize_envelope(frontend.prepare_text("Model warmup"))
                        completion(base, warm, max_tokens=1, ignore_eos=True)

                        def positive(
                            name,
                            label,
                            *,
                            stream=True,
                            frontend=frontend,
                            profile=profile,
                            oracle=oracle,
                            runtime=runtime,
                            mapping=mapping,
                            candidates=candidates,
                            threads=threads,
                            enabled=enabled,
                            base=base,
                        ):
                            case = cases[name]
                            prompt = case["prompts"][0]
                            envelope = serialize_envelope(frontend.prepare_text(prompt))
                            payload = {
                                "model": "mixed-tiny",
                                "prompt": envelope,
                                "stream": stream,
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
                            result = (
                                streaming_completion(base, payload)
                                if stream
                                else completion(
                                    base,
                                    envelope,
                                    **{
                                        key: value
                                        for key, value in payload.items()
                                        if key not in ("model", "prompt")
                                    },
                                )
                            )
                            result["request_payload"] = payload
                            if result["prompt_ids"] != oracle.prompt_ids(prompt):
                                raise AssertionError("prompt IDs changed")
                            restoration = legacy_e2e._restoration(
                                result, runtime, mapping, oracle, mixed=True
                            )
                            replay = oracle.replay(
                                name,
                                result["ids"],
                                candidates[name],
                                list(runtime.control_ids["generation_eos"]),
                            )
                            complete, prefix = semantic_result(
                                name, bytes.fromhex(restoration["original_bytes_hex"])
                            )
                            if (
                                result["finish_reason"] == "stop"
                                and replay["completed"]
                                and complete
                            ):
                                outcome = "SCHEMA_SUCCESS"
                            elif (
                                result["finish_reason"] == "length"
                                and not replay["terminated"]
                                and prefix is not False
                            ):
                                outcome = "VALID_PREFIX_TRUNCATED"
                            else:
                                raise AssertionError((name, "invalid output lifecycle"))
                            identity = {
                                "ids": result["ids"],
                                "finish_reason": result["finish_reason"],
                                "restored_text": restoration["restored_text"],
                                "outcome": outcome,
                            }
                            key = (profile, name)
                            if key in expected:
                                if expected[key] != identity:
                                    raise AssertionError(
                                        (
                                            profile,
                                            name,
                                            threads,
                                            enabled,
                                            "output changed with cache or threads",
                                        )
                                    )
                                report["comparisons"].append(
                                    {
                                        "profile": profile,
                                        "fixture": name,
                                        "threads": threads,
                                        "cache_enabled": enabled,
                                        "label": label,
                                        "equal": True,
                                    }
                                )
                            else:
                                expected[key] = identity
                            row = {
                                "profile": profile,
                                "threads": threads,
                                "cache_enabled": enabled,
                                "fixture": name,
                                "handle": case["handles"][profile],
                                "label": label,
                                "outcome": outcome,
                                "generated_ids": result["ids"],
                                "finish_reason": result["finish_reason"],
                                "replay": replay,
                                **restoration,
                            }
                            return row

                        for name in normal_names:
                            for label in ("first_new_handle", "repeat_LRU"):
                                report["positive_records"].append(positive(name, label))
                                persist()
                        if profile == "P4":
                            report["positive_records"].append(
                                positive("F07", "repeat_nonstream", stream=False)
                            )
                        for name, handle in manifest["negative_handles"][
                            profile
                        ].items():
                            try:
                                completion(
                                    base,
                                    warm,
                                    max_tokens=1,
                                    ignore_eos=False,
                                    structured_outputs={
                                        "serialized_grammar_handle": handle
                                    },
                                )
                            except urllib.error.HTTPError as error:
                                error_body = error.read().decode(
                                    "utf-8", errors="replace"
                                )
                                expected_code = 500 if name == "worker_failure" else 400
                                if error.code != expected_code:
                                    raise AssertionError(
                                        (
                                            name,
                                            error.code,
                                            expected_code,
                                            error_body[:1000],
                                        )
                                    ) from error
                                report["negative_records"].append(
                                    {
                                        "profile": profile,
                                        "threads": threads,
                                        "cache_enabled": enabled,
                                        "case": name,
                                        "HTTP_status": error.code,
                                        "error_body": error_body,
                                    }
                                )
                            else:
                                raise AssertionError(
                                    (name, "negative artifact accepted")
                                )
                        report["recovery_records"].append(
                            positive("RC_A", "old_handle_after_worker_failure")
                        )
                        report["recovery_records"].append(
                            positive("RC_C", "new_handle_after_worker_failure")
                        )
                    log = (run_dir / "server.log").read_text(errors="replace")
                    configs = re.findall(
                        r"Initialized mixed Grammar compiler max_threads=(\d+) cache_enabled=(True|False) profile=([^\s]+) cache_limit_bytes=(\d+)",
                        log,
                    )
                    if not configs or any(
                        int(n) != threads
                        or (flag == "True") != enabled
                        or int(budget) != 67108864
                        for n, flag, _, budget in configs
                    ):
                        raise AssertionError(
                            ("actual service configuration missing/wrong", configs)
                        )
                    loads = [
                        line
                        for line in log.splitlines()
                        if re.search(
                            r"dyld\[\d+\]: <[A-Fa-f0-9-]+> .+libxgrammar_bindings\.dylib\s*$",
                            line,
                        )
                    ]
                    if not loads or any(library["path"] not in line for line in loads):
                        raise AssertionError(
                            "actual service loaded another native library"
                        )
                    builds = [
                        (handle, json.loads(raw))
                        for handle, raw in re.findall(
                            r"Mixed Grammar compiled handle=(mgram_[a-f0-9]+) rule_cache_stats=(\{[^\n]+\})",
                            log,
                        )
                    ]
                    by_handle = {}
                    for handle, observation in builds:
                        by_handle.setdefault(handle, []).append(observation)
                    expected_handles = {
                        cases[name]["handles"][profile]
                        for name in (*normal_names, "RC_C")
                    }
                    if set(by_handle) != expected_handles or any(
                        len(rows) != 1 for rows in by_handle.values()
                    ):
                        raise AssertionError(
                            (
                                "distinct native builds vs LRU counts differ",
                                {key: len(value) for key, value in by_handle.items()},
                            )
                        )
                    shared = stats_delta(
                        **{
                            key: by_handle[cases["RC_B"]["handles"][profile]][0][key]
                            for key in ("before", "after")
                        }
                    )
                    if enabled and (shared["hits"] <= 0 or shared["misses"] <= 0):
                        raise AssertionError(
                            (
                                "new RC_B handle did not reuse public rule and build changed root",
                                shared,
                            )
                        )
                    if not enabled and any(
                        value["after"]["lookups"] for _, value in builds
                    ):
                        raise AssertionError("cache-off service reported rule lookups")
                    if "outside the exported suffix domain" not in log:
                        raise AssertionError(
                            "negative request did not reach the intended native worker failure"
                        )
                    record.update(
                        actual_compiler_configurations=configs,
                        actual_library_load_records=loads,
                        native_compile_observations=[
                            {
                                "handle": handle,
                                **value,
                                "delta": stats_delta(value["before"], value["after"]),
                            }
                            for handle, value in builds
                        ],
                        distinct_native_builds=len(builds),
                        new_RC_B_delta=shared,
                        log_sha256=sha(run_dir / "server.log"),
                    )
                    persist()
        if {
            path: sha(path) for path in frozen
        } != frozen or legacy_e2e.engine_evidence() != engine:
            raise AssertionError("runtime/native/driver source changed during E2E")
        report.update(
            status="PASS",
            positive_requests=len(report["positive_records"]),
            negative_requests=len(report["negative_records"]),
            recovery_requests=len(report["recovery_records"]),
            full_mask_comparisons=sum(
                row["replay"]["full_mask_comparisons"]
                for row in report["positive_records"] + report["recovery_records"]
            ),
            distinct_native_builds=sum(
                run["distinct_native_builds"] for run in report["runs"]
            ),
        )
    except BaseException as error:
        report["status"] = "FAIL"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        persist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "artifacts/t03/e2e-inputs/e2e-manifest.json",
    )
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/t03/rule-cache/e2e"
    )
    run(parser.parse_args())
