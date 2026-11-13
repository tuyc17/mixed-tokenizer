"""Real CPU vLLM acceptance for context-independent tokenizer deployments.

One immutable tokenizer directory is reused at three engine context lengths.
The native and mixed services load the same fixed random weight bytes and model
configuration. Requests contain text/envelopes, never precomputed prompt IDs.
Boundary failures and output-budget clamping are checked against the pinned
native HTTP behavior. Old Grammar files are reused without rebuilding them.

This is T04-A only: short generation exercises length admission and restoration;
the 1000-step decode, async simulations and load benchmarks belong to later
checkpoints. Existing T03 assets are read-only. Run in the established .venv-t03.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import shutil
import sys
import time
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

import run_task03_e2e as legacy
from benchmark_task03_rule_cache import actual_native_library
from run_task02_e2e import completion, free_port, request_json, server

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.codec import canonical_json
from mixed_tokenizer.frontend import TrustedFrontend, serialize_envelope
from mixed_tokenizer.grammar_runtime import MixedGrammarCompiler
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.service import (
    build_service_bundle,
    service_command,
    service_environment,
)
from mixed_tokenizer.tiny_model import build_tiny_model, verify_tiny_model
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree_hashes(directory: Path) -> dict[str, str]:
    return {
        str(path.relative_to(directory)): sha(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def prepare(base: dict, output: Path) -> dict:
    """Build new wrappers/configs; preserve previous assets and all weight IDs."""
    model = output / "tiny-8192"
    old_model = verify_tiny_model(Path(base["native_model"]))
    build_tiny_model(
        Path(base["source_dir"]),
        model,
        seed=old_model["seed"],
        max_position_embeddings=8192,
    )
    info = verify_tiny_model(model)
    if info["weights_sha256"] != old_model["weights_sha256"]:
        raise AssertionError("position configuration unexpectedly changed weights")
    profiles = {}
    for profile in ("P4", "P6"):
        old = base["profiles"][profile]
        old_tokenizer = Path(old["deployment"]) / "tokenizer"
        deployment = output / profile / "service"
        build_service_bundle(
            model,
            old_tokenizer / "mixed_tokenizer.json",
            deployment,
            max_model_len=8192,
            max_num_batched_tokens=512,
            max_num_seqs=4,
        )
        # The Grammar profile binds the unchanged underlying BPE artifact, not
        # the wrapper's old context metadata. Reuse its exact bytes as evidence.
        shutil.copyfile(
            old_tokenizer / "grammar_profile.json",
            deployment / "tokenizer/grammar_profile.json",
        )
        profiles[profile] = old | {"deployment": str(deployment)}
    legacy_deployment = output / "P4-legacy" / "service"
    shutil.copytree(
        Path(profiles["P4"]["deployment"]) / "model", legacy_deployment / "model"
    )
    shutil.copyfile(
        Path(profiles["P4"]["deployment"]) / "launch.json",
        legacy_deployment / "launch.json",
    )
    shutil.copytree(
        Path(base["profiles"]["P4"]["deployment"]) / "tokenizer",
        legacy_deployment / "tokenizer",
    )
    result = base | {
        "native_model": str(model),
        "profiles": profiles,
        "legacy_deployment": str(legacy_deployment),
    }
    (output / "inputs.json").write_bytes(canonical_json(result))
    return result


def request_cases(length: int) -> list[dict]:
    """Each exact-size prompt is checked by the original tokenizer before use."""
    cases = [
        {
            "name": "unicode_sse",
            "prompt": "中文 😀 e\u0301\nReturn a result.",
            "max_tokens": 8,
            "stream": True,
        },
        {
            "name": "clamp_one",
            "tokens": length - 1,
            "max_tokens": 8,
            "expected_output_count": 1,
        },
        {
            "name": "clamp_two",
            "tokens": length - 2,
            "max_tokens": 8,
            "expected_output_count": 2,
        },
        {
            "name": "no_output_space",
            "tokens": length,
            "max_tokens": 1,
            "expected_status": 400,
        },
        {
            "name": "over_context_one",
            "tokens": length + 1,
            "max_tokens": 1,
            "expected_status": 400,
        },
        {
            "name": "over_context_many",
            "tokens": length + 129,
            "max_tokens": 1,
            "expected_status": 400,
        },
        {
            "name": "over_output_budget",
            "tokens": 8,
            "max_tokens": length + 1,
            "expected_status": 400,
        },
        {
            "name": "cross_512",
            "tokens": 513,
            "max_tokens": 2,
            "expected_status": 400 if length == 512 else 200,
        },
        {
            "name": "cross_1000",
            "tokens": 1000,
            "max_tokens": 2,
            "expected_status": 400 if length == 512 else 200,
        },
        {
            "name": "old_F01",
            "tokens": 32,
            "max_tokens": 16,
            "fixture": "F01",
            "stream": True,
        },
        {"name": "old_F07", "tokens": 32, "max_tokens": 48, "fixture": "F07"},
        {
            "name": "old_F05",
            "tokens": min(1000, length - 32),
            "max_tokens": 16,
            "fixture": "F05",
        },
    ]
    if length == 8192:
        cases.extend(
            [
                {"name": "long3500", "tokens": 3500, "max_tokens": 8, "stream": True},
                {
                    "name": "long3500_old_grammar",
                    "tokens": 3500,
                    "max_tokens": 16,
                    "fixture": "F01",
                },
            ]
        )
    return cases


def run(args) -> None:
    if sys.platform != "darwin" or not __debug__:
        raise RuntimeError(
            "this local harness requires macOS loader evidence and assertions"
        )
    import xgrammar  # noqa: F401 -- actual library must be loaded for attestation

    # V3 changed three additional existing native files. Do not weaken the
    # historical runner or alter any vendor source to accommodate this run.
    legacy._XGRAMMAR_PATCH |= {
        "cpp/grammar_functor.cc",
        "cpp/grammar_functor.h",
        "cpp/support/container.h",
    }
    engine = legacy.engine_evidence()
    library = actual_native_library()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    base = legacy._load_manifest(args.manifest.resolve())
    original_hashes = {}
    for config in base["profiles"].values():
        for directory in (
            Path(config["deployment"]) / "tokenizer",
            Path(config["grammar_directory"]),
        ):
            original_hashes.update(
                {
                    str(directory / name): digest
                    for name, digest in tree_hashes(directory).items()
                }
            )
    frozen_paths = [
        Path(__file__),
        *sorted((ROOT / "src/mixed_tokenizer").glob("*.py")),
    ]
    frozen_paths += [
        ROOT / "scripts" / name
        for name in (
            "run_task02_e2e.py",
            "run_task03_e2e.py",
            "benchmark_task03_rule_cache.py",
        )
    ]
    frozen_paths += [
        ROOT / "tests" / name for name in ("task03_fixtures.py", "fixtures.py")
    ]
    frozen = {str(path): sha(path) for path in frozen_paths}
    report = {
        "task": "T04-A_CONTEXT_INDEPENDENT_TOKENIZER",
        "status": "RUNNING",
        "created_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "engine": engine,
        "actual_native_library": library,
        "source_sha256": frozen,
        "input_manifest_sha256": sha(args.manifest),
        "original_artifacts_sha256": original_hashes,
        "model_sampler_or_http_mocked": False,
        "precomputed_prompt_ids_submitted": False,
        "async_inference_enabled": False,
        "MTP_enabled": False,
        "services": [],
        "records": [],
        "comparisons": [],
        "scope": "CPU random model length acceptance; not T04-C 1000-step decode, async E2E, 27B or 910B acceptance",
    }

    def persist():
        (output / "summary.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        )

    persist()
    try:
        manifest = prepare(base, output)
        report["model"] = verify_tiny_model(Path(manifest["native_model"]))
        report["same_weights_as_T03"] = True
        grammar_cases = [
            case
            for case in manifest["cases"]
            if case["fixture"] in ("F01", "F05", "F07")
        ]
        by_fixture = {case["fixture"]: case for case in grammar_cases}
        oracle = legacy.ReplayOracle(
            Path(manifest["source_dir"]), grammar_cases, 248320
        )
        contexts = {}
        for profile in ("P4", "P6"):
            config = manifest["profiles"][profile]
            tokenizer_dir = Path(config["deployment"]) / "tokenizer"
            runtime = MixedTokenizer.from_file(tokenizer_dir / "mixed_tokenizer.json")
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
            os.environ.update(
                MIXED_GRAMMAR_DIRECTORY=config["grammar_directory"],
                MIXED_GRAMMAR_DEBUG_VALIDATION="0",
                MIXED_GRAMMAR_RULE_CACHE="0",
                MIXED_GRAMMAR_CACHE_DIAGNOSTICS="0",
                MIXED_GRAMMAR_MAX_THREADS="8",
            )
            compiler = MixedGrammarCompiler(MixedVllmTokenizer(tokenizer_dir), 248320)
            contexts[profile] = {
                "runtime": runtime,
                "mapping": mapping,
                "frontend": frontend,
                "compiled": {
                    key: compiler.compile_handle(case["handles"][profile])
                    for key, case in by_fixture.items()
                },
            }
        # Three native references, six mixed v2 services, a legacy-v1 service,
        # and one repeated v2 cold start. Each profile's tokenizer path is fixed.
        runs = [("native", "P4", length) for length in (512, 2048, 8192)]
        runs += [
            ("mixed", profile, length)
            for profile in ("P4", "P6")
            for length in (512, 2048, 8192)
        ]
        runs += [("legacy_v1", "P4", 8192), ("restart", "P4", 8192)]
        expected = {}
        for mode, profile, length in runs:
            state = contexts[profile]
            mixed = mode != "native"
            config = manifest["profiles"][profile]
            directory = Path(
                manifest["legacy_deployment"]
                if mode == "legacy_v1"
                else config["deployment"]
            )
            run_dir = output / "logs" / f"{mode}-{profile}-{length}"
            run_dir.mkdir(parents=True)
            env = service_environment()
            env.update(
                MIXED_GRAMMAR_DIRECTORY=config["grammar_directory"],
                MIXED_GRAMMAR_DEBUG_VALIDATION="0",
                MIXED_GRAMMAR_RULE_CACHE="0",
                MIXED_GRAMMAR_CACHE_DIAGNOSTICS="0",
                MIXED_GRAMMAR_MAX_THREADS="8",
                DYLD_PRINT_LIBRARIES="1",
            )
            port = free_port()
            if mixed:
                env.pop("MIXED_GRAMMAR_REFERENCE", None)
                command = service_command(
                    directory,
                    port,
                    max_model_len=length,
                    max_num_batched_tokens=512,
                    max_num_seqs=4,
                )
            else:
                env["MIXED_GRAMMAR_REFERENCE"] = "1"
                command = legacy._native_command(manifest["native_model"], port)
                command[command.index("--max-model-len") + 1] = str(length)
            command = legacy._structured_config(command)
            tokenizer_hashes = tree_hashes(directory / "tokenizer") if mixed else None
            record = {
                "mode": mode,
                "profile": profile,
                "max_model_len": length,
                "command": command,
                "log": str(run_dir / "server.log"),
                "tokenizer_directory": str(directory / "tokenizer")
                if mixed
                else manifest["native_model"],
                "tokenizer_files_sha256": tokenizer_hashes,
            }
            report["services"].append(record)
            print(f"START {mode} {profile} L={length}", flush=True)
            with server(command, env, run_dir / "server.log") as (url, pid):
                record["pid"] = pid
                models = request_json(url, "/v1/models")
                record["model_metadata"] = models
                actual_length = models["data"][0].get("max_model_len")
                if actual_length != length:
                    raise AssertionError(
                        ("actual engine context differs", actual_length, length)
                    )
                for case in request_cases(length):
                    prompt = case.get("prompt", " a" * case.get("tokens", 0))
                    prompt_ids = oracle.prompt_ids(prompt)
                    if "tokens" in case and len(prompt_ids) != case["tokens"]:
                        raise AssertionError("exact-length fixture was not exact")
                    submitted = (
                        serialize_envelope(state["frontend"].prepare_text(prompt))
                        if mixed
                        else prompt
                    )
                    fixture = case.get("fixture")
                    options = {
                        "max_tokens": case["max_tokens"],
                        "ignore_eos": fixture is None,
                        "stream": case.get("stream", False),
                    }
                    if fixture:
                        options["structured_outputs"] = legacy._constraint(
                            by_fixture[fixture], profile if mixed else None
                        )
                    item = {
                        "mode": mode,
                        "profile": profile,
                        "max_model_len": length,
                        "case": case["name"],
                        "input_tokens": len(prompt_ids),
                        "input_recipe": {
                            "text": case.get("prompt"),
                            "repeat": " a" if "tokens" in case else None,
                            "count": case.get("tokens"),
                        },
                        "requested_max_tokens": case["max_tokens"],
                        "stream": options["stream"],
                        "fixture": fixture,
                        "grammar_handle": by_fixture[fixture]["handles"][profile]
                        if fixture and mixed
                        else None,
                    }
                    started = time.perf_counter()
                    try:
                        result = completion(url, submitted, **options)
                    except urllib.error.HTTPError as error:
                        item.update(
                            http_status=error.code, error=json.loads(error.read())
                        )
                        if error.code != case.get("expected_status", 200):
                            raise AssertionError(
                                (case["name"], "unexpected rejection", item)
                            ) from error
                        comparison = {"http_status": error.code, "error": item["error"]}
                    else:
                        if case.get("expected_status", 200) != 200:
                            raise AssertionError(
                                (case["name"], "expected native rejection")
                            )
                        if result["prompt_ids"] != prompt_ids:
                            raise AssertionError(
                                "actual engine input IDs differ from native full tokenization"
                            )
                        result["request_payload"] = {"ignore_eos": fixture is None}
                        restored = legacy._restoration(
                            result,
                            state["runtime"],
                            state["mapping"],
                            oracle,
                            mixed=mixed,
                        )
                        item.update(
                            http_status=200,
                            prompt_id_count=len(result["prompt_ids"]),
                            prompt_ids_sha256=hashlib.sha256(
                                canonical_json(result["prompt_ids"])
                            ).hexdigest(),
                            full_prompt_id_comparison=True,
                            output_ids=result["ids"],
                            output_token_count=len(result["ids"]),
                            finish_reason=result["finish_reason"],
                            restoration=restored,
                        )
                        if (
                            "expected_output_count" in case
                            and len(result["ids"]) != case["expected_output_count"]
                        ):
                            raise AssertionError(
                                "native remaining output budget was not preserved"
                            )
                        if fixture:
                            item["replay"] = oracle.replay(
                                fixture,
                                result["ids"],
                                state["compiled"][fixture],
                                state["runtime"].control_ids["generation_eos"],
                            )
                        comparison = {
                            "http_status": 200,
                            "prompt_ids": result["prompt_ids"],
                            "output_ids": result["ids"],
                            "original_bytes_hex": restored["original_bytes_hex"],
                            "finish_reason": result["finish_reason"],
                        }
                    item["elapsed_seconds"] = time.perf_counter() - started
                    key = (length, case["name"])
                    if not mixed:
                        expected[key] = comparison
                    elif comparison != expected[key]:
                        raise AssertionError(
                            (
                                "native/mixed response mismatch",
                                key,
                                comparison,
                                expected[key],
                            )
                        )
                    else:
                        report["comparisons"].append(
                            {
                                "mode": mode,
                                "profile": profile,
                                "max_model_len": length,
                                "case": case["name"],
                                "status": "PASS",
                            }
                        )
                    report["records"].append(item)
                    persist()
            log = (run_dir / "server.log").read_text(errors="replace")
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
                    "actual service loaded another native library or has no loader evidence"
                )
            record["library_load_lines"] = loads
            record["library_load_verified"] = True
            if mixed and tree_hashes(directory / "tokenizer") != tokenizer_hashes:
                raise AssertionError("starting services mutated the tokenizer artifact")
            record["tokenizer_unchanged"] = True
            record["status"] = "PASS"
            persist()
        for path, digest in original_hashes.items():
            if sha(Path(path)) != digest:
                raise AssertionError("a frozen T03 artifact was mutated")
        for path, digest in frozen.items():
            if sha(Path(path)) != digest:
                raise AssertionError("executed source changed during the matrix")
        report.update(
            status="PASS",
            all_frozen_inputs_unchanged=True,
            full_mask_comparisons=sum(
                row.get("replay", {}).get("full_mask_comparisons", 0)
                for row in report["records"]
            ),
            positive_requests=sum(
                row["http_status"] == 200 for row in report["records"]
            ),
            expected_rejections=sum(
                row["http_status"] == 400 for row in report["records"]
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
                    "positive_requests",
                    "expected_rejections",
                    "full_mask_comparisons",
                )
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "artifacts/t03/e2e-inputs/e2e-manifest.json",
    )
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args())
