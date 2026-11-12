"""Measure native/mixed cold cache construction and warm handle reuse.

TokenizerInfo deserialization is outside cold-build timings.  Frontend, plan
export and Python translation/serialization are measured separately, because
adding cache-construction workers cannot parallelize those stages.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

from benchmark_task03_validation import measured, summary
from task03_fixtures import fixed_compile_options, test_permutation
from test_task03_grammar import normalized_cache

from mixed_tokenizer.grammar_ir import (
    translate_compilation_plan,
    translate_optimized_grammar,
    translate_tokenizer_info,
)
from mixed_tokenizer.grammar_runtime import MixedGrammarCompiler
from mixed_tokenizer.runtime import MixedTokenizer

THREADS = (1, 2, 4, 8)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def coding_agent_schema():
    """A synthetic but concrete multi-file validation report, with general loops.

    Paths and explanatory text are unbounded regular languages.  The fields
    represent common coding-agent checks, not a finite enumeration of results.
    """
    checks = (
        "syntax",
        "imports",
        "typing",
        "unit_tests",
        "integration_tests",
        "lint",
        "formatting",
        "security",
        "dependencies",
        "compatibility",
        "documentation",
        "performance",
        "coverage",
        "api_contract",
        "resource_limits",
        "error_handling",
    )
    status = {"type": "string", "enum": ["pass", "fail", "skip"]}
    return {
        "type": "object",
        "properties": {
            "files": {
                "type": "array",
                "minItems": 1,
                "maxItems": 16,
                "items": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "pattern": "^[a-zA-Z0-9_/.-]+$"},
                        "action": {
                            "type": "string",
                            "enum": ["edit", "create", "delete", "review"],
                        },
                        "checks": {
                            "type": "object",
                            "properties": dict.fromkeys(checks, status),
                            "required": list(checks),
                            "additionalProperties": False,
                        },
                        "note": {"type": "string", "pattern": "^[a-zA-Z0-9 .,;:_/-]*$"},
                    },
                    "required": ["path", "action", "checks", "note"],
                    "additionalProperties": False,
                },
            },
            "decision": {
                "type": "string",
                "enum": ["ready", "changes_required", "blocked"],
            },
        },
        "required": ["files", "decision"],
        "additionalProperties": False,
    }


def run(args):
    import xgrammar as xgr

    native_ti = xgr.TokenizerInfo.deserialize_json(args.tokenizer_info.read_text())
    ti_payload = json.loads(native_ti.serialize_json())
    mixed_tis = {
        profile: xgr.TokenizerInfo.deserialize_json(
            json.dumps(translate_tokenizer_info(ti_payload, test_permutation(profile)))
        )
        for profile in ("P4", "P6")
    }
    manifest = json.loads(args.manifest.read_text())
    library = (
        ROOT
        / "artifacts/t03/vendor/xgrammar/build/install/platlib/xgrammar/libxgrammar_bindings.dylib"
    )
    # Verify the library already loaded by this benchmark process.  A hash of
    # an expected file alone would not rule out another installed XGrammar.
    if sys.platform == "darwin":
        dyld = ctypes.CDLL(None)
        dyld._dyld_image_count.restype = ctypes.c_uint32
        dyld._dyld_get_image_name.argtypes = [ctypes.c_uint32]
        dyld._dyld_get_image_name.restype = ctypes.c_char_p
        loaded_libraries = [
            dyld._dyld_get_image_name(index).decode()
            for index in range(dyld._dyld_image_count())
            if b"libxgrammar_bindings" in dyld._dyld_get_image_name(index)
        ]
    else:
        raise RuntimeError(
            "port actual loaded-library evidence before using this local macOS benchmark elsewhere"
        )
    if loaded_libraries != [str(library.resolve())]:
        raise AssertionError(("unexpected actual XGrammar library", loaded_libraries))
    sources = [
        Path(__file__),
        ROOT / "src/mixed_tokenizer/grammar_runtime.py",
        ROOT / "artifacts/t03/vendor/xgrammar/cpp/grammar_compiler.cc",
        library,
    ]
    frozen = {str(path): sha(path) for path in sources}
    report = {
        "status": "RUNNING",
        "cache_enabled": False,
        "trials": args.trials,
        "native_compilation_mocked": False,
        "tokenizer_info_reloaded_in_timed_build": False,
        "not_an_HTTP_TTFT_or_target_910B_benchmark": True,
        "measurement_boundary": {
            "frontend": "original JSON Schema/EBNF to Grammar; serial",
            "prepare": "optimized byte Grammar plus reference observation plan export; serial",
            "translate": "parse prepared JSON, translate bytes, serialize mixed Grammar/plan; serial",
            "cold_build": "fresh GrammarCompiler compile_grammar or compile_optimized_byte_grammar; constructor and TokenizerInfo load excluded; no cross-rule cache",
            "constructor": "fresh GrammarCompiler only, with already loaded TokenizerInfo",
            "warm_handle": "minimal validation, same compiler and previously built immutable handle; per-call aggregate timing",
        },
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "logical_cpus": os.cpu_count(),
            "loadavg_start": os.getloadavg(),
        },
        "source_sha256": frozen,
        "actual_loaded_native_libraries": [
            {"path": path, "sha256": sha(path)} for path in loaded_libraries
        ],
        "phases": [],
        "rows": [],
        "warm_handle": [],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)

    def persist():
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    persist()
    options = fixed_compile_options()
    json_options = {
        key: options[key]
        for key in (
            "any_whitespace",
            "indent",
            "separators",
            "strict_mode",
            "max_whitespace_cnt",
            "print_converted_ebnf",
            "any_order",
        )
    }
    cases = [
        ("small_loop_F05", "ebnf", 'root ::= ("ab" | "ac")* "d"\n'),
        ("coding_agent_16_files_16_checks", "json", coding_agent_schema()),
    ]
    try:
        for name, kind, source in cases:
            (args.report.parent / (name + ".source.json")).write_text(
                json.dumps(
                    {"kind": kind, "source": source}, ensure_ascii=False, indent=2
                )
                + "\n"
            )
            frontend_samples, prepare_samples = [], []
            prepare_compiler = xgr.GrammarCompiler(
                native_ti, max_threads=1, cache_enabled=False
            )
            for _ in range(args.trials):
                timing, grammar = (
                    measured(xgr.Grammar.from_ebnf, source)
                    if kind == "ebnf"
                    else measured(
                        xgr.Grammar.from_json_schema, json.dumps(source), **json_options
                    )
                )
                frontend_samples.append(timing)
                timing, prepared_raw = measured(
                    prepare_compiler.prepare_byte_grammar, grammar
                )
                prepare_samples.append(timing)
            prepared = json.loads(prepared_raw)
            original = json.loads(prepared["grammar_json"])
            graph_nodes = sum(
                len(row[0][0]["edges"]["indptr_"]) - 1
                for row in original["per_rule_fsms"]
            )
            phase = {
                "case": name,
                "frontend": summary(frontend_samples),
                "prepare": summary(prepare_samples),
                "per_rule_graph_states": graph_nodes,
                "rules": len(original["per_rule_fsms"]),
                "prepared_utf8_bytes": len(prepared_raw.encode()),
                "translation": {},
            }
            builds = [("native", native_ti, grammar, None)]
            for profile in ("P4", "P6"):
                permutation = test_permutation(profile)

                def translate(prepared_raw=prepared_raw, permutation=permutation):
                    payload = json.loads(prepared_raw)
                    mixed_grammar = translate_optimized_grammar(
                        json.loads(payload["grammar_json"]), permutation
                    )
                    mixed_plan = translate_compilation_plan(
                        json.loads(payload["plan_json"]), permutation
                    )
                    return json.dumps(mixed_grammar), json.dumps(mixed_plan)

                samples = []
                for _ in range(args.trials):
                    timing, (grammar_json, plan_json) = measured(translate)
                    samples.append(timing)
                phase["translation"][profile] = summary(samples)
                phase["translation"][profile]["grammar_json_bytes"] = len(
                    grammar_json.encode()
                )
                phase["translation"][profile]["plan_json_bytes"] = len(
                    plan_json.encode()
                )
                builds.append(
                    (
                        profile,
                        mixed_tis[profile],
                        xgr.Grammar.deserialize_json(grammar_json),
                        plan_json,
                    )
                )
            report["phases"].append(phase)
            # All reference/cache comparisons are outside timing.  Counterbalance
            # thread/domain order across trials to reduce warm-machine bias.
            reference = None
            samples_by_key = {
                (domain, threads): {"constructor": [], "cold_build": []}
                for domain, *_ in builds
                for threads in THREADS
            }
            for trial in range(args.trials):
                order = [(build, threads) for build in builds for threads in THREADS]
                offset = trial * 5 % len(order)
                order = order[offset:] + order[:offset]
                if trial % 2:
                    order.reverse()
                for (domain, ti, build_grammar, plan), threads in order:
                    constructor, compiler = measured(
                        xgr.GrammarCompiler,
                        ti,
                        max_threads=threads,
                        cache_enabled=False,
                    )
                    timing, compiled = (
                        measured(compiler.compile_grammar, build_grammar)
                        if plan is None
                        else measured(
                            compiler.compile_optimized_byte_grammar, build_grammar, plan
                        )
                    )
                    cache = normalized_cache(compiled)
                    if reference is None:
                        reference = cache
                    elif cache != reference:
                        raise AssertionError((name, domain, threads, "cache mismatch"))
                    samples_by_key[domain, threads]["constructor"].append(constructor)
                    samples_by_key[domain, threads]["cold_build"].append(timing)
                    print(
                        f"{name} trial={trial + 1} {domain} threads={threads}: {timing['wall_ms']:.3f}ms",
                        flush=True,
                    )
            for domain, *_ in builds:
                baseline = summary(samples_by_key[domain, 1]["cold_build"])["median_ms"]
                for threads in THREADS:
                    samples = samples_by_key[domain, threads]
                    result = summary(samples["cold_build"])
                    report["rows"].append(
                        {
                            "case": name,
                            "domain": domain,
                            "threads": threads,
                            "constructor": summary(samples["constructor"]),
                            "cold_build": result,
                            "speedup_vs_same_domain_1thread": baseline
                            / result["median_ms"],
                            "normalized_cache_entries": len(reference),
                        }
                    )
            persist()
        for profile in ("P4", "P6"):
            config = manifest["profiles"][profile]
            mixed = MixedTokenizer.from_file(
                Path(config["deployment"]) / "tokenizer/mixed_tokenizer.json"
            )
            os.environ.update(
                MIXED_GRAMMAR_DIRECTORY=config["grammar_directory"],
                MIXED_GRAMMAR_DEBUG_VALIDATION="0",
                # This historical V2 benchmark measures uncached construction.
                MIXED_GRAMMAR_RULE_CACHE="0",
            )
            for threads in THREADS:
                os.environ["MIXED_GRAMMAR_MAX_THREADS"] = str(threads)
                for fixture in ("F05", "F11"):
                    handle = next(
                        case for case in manifest["cases"] if case["fixture"] == fixture
                    )["handles"][profile]
                    samples = []
                    for _ in range(args.trials):
                        adapter = SimpleNamespace(
                            mixed=mixed,
                            deployment_directory=Path(config["deployment"])
                            / "tokenizer",
                        )
                        compiler = MixedGrammarCompiler(adapter, mixed.model_vocab_size)
                        expected = compiler.compile_handle(handle)

                        def warm_loop(
                            compiler=compiler, handle=handle, expected=expected
                        ):
                            for _ in range(args.warm_iterations):
                                if compiler.compile_handle(handle) is not expected:
                                    raise AssertionError(
                                        "warm handle did not reuse context"
                                    )

                        timing, _ = measured(warm_loop)
                        samples.append(
                            {
                                key: value / args.warm_iterations
                                for key, value in timing.items()
                            }
                        )
                    report["warm_handle"].append(
                        {
                            "profile": profile,
                            "fixture": fixture,
                            "threads": threads,
                            "iterations_per_trial": args.warm_iterations,
                            **summary(samples),
                        }
                    )
        if {path: sha(path) for path in frozen} != frozen:
            raise AssertionError(
                "benchmark source or binary changed during measurements"
            )
        report["environment"]["loadavg_end"] = os.getloadavg()
        report["status"] = "PASS"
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
    parser.add_argument(
        "--tokenizer-info",
        type=Path,
        default=ROOT / "artifacts/t03/reference_tokenizer_info.json",
    )
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--warm-iterations", type=int, default=1000)
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / "artifacts/t03/multithreading/benchmark.json",
    )
    run(parser.parse_args())
