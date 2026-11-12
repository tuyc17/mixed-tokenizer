"""Measure V3 full native work: off/cold/warm-rule/different-Grammar/LRU.

All worker-cache timings include plan loading, exact-key construction, lookup,
computation and insertion.  Only already-loaded TokenizerInfo, Grammar parsing,
compiler construction and statistics observation are outside those timings.
"""

from __future__ import annotations

import argparse
import copy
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

from benchmark_task03_threads import coding_agent_schema
from benchmark_task03_validation import measured, summary
from task03_fixtures import fixed_compile_options, test_permutation
from test_task03_grammar import normalized_cache
from test_task03_rule_cache import (
    SHARED_SOURCES,
    cache_stats,
    new_compiler,
    prepare_case,
    stats_delta,
)

from mixed_tokenizer.grammar_ir import translate_tokenizer_info
from mixed_tokenizer.grammar_runtime import MixedGrammarCompiler
from mixed_tokenizer.runtime import MixedTokenizer


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def actual_native_library():
    """Read this process's loader evidence before any measured region."""
    if sys.platform == "darwin":
        dyld = ctypes.CDLL(None)
        dyld._dyld_image_count.restype = ctypes.c_uint32
        dyld._dyld_get_image_name.argtypes = [ctypes.c_uint32]
        dyld._dyld_get_image_name.restype = ctypes.c_char_p
        paths = [
            dyld._dyld_get_image_name(index).decode()
            for index in range(dyld._dyld_image_count())
            if b"libxgrammar_bindings" in dyld._dyld_get_image_name(index)
        ]
    elif sys.platform.startswith("linux"):
        paths = sorted(
            {
                line.split()[-1]
                for line in Path("/proc/self/maps").read_text().splitlines()
                if "libxgrammar_bindings" in line
            }
        )
    else:
        raise RuntimeError(
            "actual loaded-library evidence is implemented for macOS/Linux"
        )
    if len(paths) != 1:
        raise AssertionError(("unexpected native library load set", paths))
    expected = (
        ROOT
        / "artifacts/t03/vendor/xgrammar/build/install/platlib/xgrammar"
        / Path(paths[0]).name
    ).resolve()
    if Path(paths[0]).resolve() != expected:
        raise AssertionError(
            ("stale installed native library", paths[0], str(expected))
        )
    return {"path": str(expected), "sha256": sha(expected)}


def run(args):
    import xgrammar as xgr

    ti = xgr.TokenizerInfo.deserialize_json(args.tokenizer_info.read_text())
    mixed_tis = {
        profile: xgr.TokenizerInfo.deserialize_json(
            json.dumps(
                translate_tokenizer_info(
                    json.loads(ti.serialize_json()), test_permutation(profile)
                )
            )
        )
        for profile in ("P4", "P6")
    }
    library = actual_native_library()
    frozen_paths = [
        Path(__file__),
        ROOT / "tests/test_task03_rule_cache.py",
        ROOT / "src/mixed_tokenizer/grammar_runtime.py",
        Path(library["path"]),
    ]
    frozen_paths.extend(
        sorted((ROOT / "artifacts/t03/vendor/xgrammar/cpp").glob("*cache*.*"))
    )
    frozen_paths.extend(
        ROOT / "artifacts/t03/vendor/xgrammar" / name
        for name in (
            "cpp/grammar_compiler.cc",
            "cpp/grammar_functor.cc",
            "cpp/grammar_functor.h",
            "cpp/support/container.h",
            "cpp/tvm_ffi/tvm_ffi.cc",
            "cpp/byte_compilation_plan.cc",
            "cpp/byte_compilation_plan.h",
            "python/xgrammar/compiler.py",
            "include/xgrammar/compiler.h",
        )
    )
    frozen = {str(path): sha(path) for path in frozen_paths}
    report = {
        "status": "RUNNING",
        "trials": args.trials,
        "total_cache_limit_bytes": args.cache_limit_bytes,
        "native_compiler_mocked": False,
        "debug_validation": False,
        "cache_diagnostics_in_timing": False,
        "actual_native_library": library,
        "source_sha256": frozen,
        "not_an_HTTP_or_910B_performance_benchmark": True,
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "logical_cpus": os.cpu_count(),
            "loadavg_start": os.getloadavg(),
        },
        "boundaries": {
            "off": "new mixed C++ compilation of Grammar A with rule cache disabled",
            "off_new_schema": "independent cache-off compilation of Grammar B; denominator for different_schema_shared_rule",
            "cold_on": "new compiler, empty rule cache; includes key construction/insertion",
            "warm_rule_recompile": "same native compiler, same Grammar, new CompiledGrammar; whole-Grammar/Python LRU is bypassed by the optimized byte entry",
            "different_schema_shared_rule": "new Grammar B on same compiler after A; actual native rule hits required",
            "runtime_recompile": "compile_handle after only Python _contexts.clear(); retains validated snapshots and native rule cache",
            "lru_hot": "same compile_handle returns existing context; five batches of 1000 calls; this is not a native rule hit",
            "native_reference": "ordinary native compile_grammar, cache disabled; excludes TokenizerInfo load and compiler constructor",
        },
        "cases": [],
        "rows": [],
        "runtime": [],
    }
    args.output.mkdir(parents=True, exist_ok=True)

    def persist():
        (args.output / "benchmark.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        )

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
    large_a = coding_agent_schema()
    large_b = copy.deepcopy(large_a)
    large_b["properties"]["decision"]["enum"][0] = "ready_for_review"
    cases = [
        (
            "small_shared_path_loop",
            "ebnf",
            SHARED_SOURCES["RC_A"],
            SHARED_SOURCES["RC_B"],
        ),
        ("coding_agent_16_files_16_checks", "json_schema", large_a, large_b),
    ]
    try:
        for name, kind, source_a, source_b in cases:
            (args.output / (name + ".sources.json")).write_text(
                json.dumps(
                    {"kind": kind, "A": source_a, "B": source_b},
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n"
            )
            grammar_a, grammar_b = [
                xgr.Grammar.from_ebnf(source)
                if kind == "ebnf"
                else xgr.Grammar.from_json_schema(json.dumps(source), **json_options)
                for source in (source_a, source_b)
            ]
            native_references = [
                new_compiler(ti, enabled=False).compile_grammar(grammar)
                for grammar in (grammar_a, grammar_b)
            ]
            expected = [normalized_cache(value) for value in native_references]
            packs = {
                profile: [
                    prepare_case(grammar, ti, profile, mixed_ti=mixed_tis[profile])
                    for grammar in (grammar_a, grammar_b)
                ]
                for profile in ("P4", "P6")
            }
            report["cases"].append(
                {
                    "case": name,
                    "source_kind": kind,
                    "normalized_cache_entries_A": len(expected[0]),
                    "normalized_cache_entries_B": len(expected[1]),
                    "A_and_B_grammar_differ": packs["P4"][
                        0
                    ].mixed_grammar.serialize_json()
                    != packs["P4"][1].mixed_grammar.serialize_json(),
                }
            )
            measurements = {
                (profile, threads, stage): []
                for profile in ("P4", "P6")
                for threads in (1, 8)
                for stage in (
                    "off",
                    "off_new_schema",
                    "cold_on",
                    "warm_rule_recompile",
                    "different_schema_shared_rule",
                )
            }
            native_measurements = {threads: [] for threads in (1, 8)}
            observations = {key: [] for key in measurements}
            for trial in range(args.trials):
                order = [
                    (profile, threads) for profile in ("P4", "P6") for threads in (1, 8)
                ]
                if trial % 2:
                    order.reverse()
                for threads in (1, 8):
                    compiler = new_compiler(ti, enabled=False, threads=threads)
                    timing, _ = measured(compiler.compile_grammar, grammar_a)
                    native_measurements[threads].append(timing)
                for profile, threads in order:
                    pack_a, pack_b = packs[profile]
                    for stage, pack, index in (
                        ("off", pack_a, 0),
                        ("off_new_schema", pack_b, 1),
                    ):
                        compiler = new_compiler(
                            mixed_tis[profile],
                            enabled=False,
                            threads=threads,
                            limit=args.cache_limit_bytes,
                        )
                        timing, compiled = measured(pack.build, compiler)
                        off_key = (profile, threads, stage)
                        measurements[off_key].append(timing)
                        observations[off_key].append(cache_stats(compiler))
                        if normalized_cache(compiled) != expected[index]:
                            raise AssertionError("cache-off native/mixed mismatch")
                    compiler = new_compiler(
                        mixed_tis[profile],
                        enabled=True,
                        threads=threads,
                        limit=args.cache_limit_bytes,
                    )
                    previous = None
                    for stage, pack, index in (
                        ("cold_on", pack_a, 0),
                        ("warm_rule_recompile", pack_a, 0),
                        ("different_schema_shared_rule", pack_b, 1),
                    ):
                        before = cache_stats(compiler)
                        timing, compiled = measured(pack.build, compiler)
                        after = cache_stats(compiler)
                        delta = stats_delta(before, after)
                        if (
                            compiled is previous
                            or normalized_cache(compiled) != expected[index]
                        ):
                            raise AssertionError(
                                (
                                    name,
                                    profile,
                                    threads,
                                    stage,
                                    "not an independent equivalent rebuild",
                                )
                            )
                        if stage == "cold_on" and delta["hits"]:
                            raise AssertionError(
                                "an empty rule cache reported prior hits"
                            )
                        if stage != "cold_on" and not delta["hits"]:
                            raise AssertionError(
                                (name, stage, "no actual rule cache reuse")
                            )
                        key = (profile, threads, stage)
                        measurements[key].append(timing)
                        observations[key].append({"delta": delta, "after": after})
                        previous = compiled
                        print(
                            f"{name} {profile} threads={threads} trial={trial + 1} {stage}: {timing['wall_ms']:.3f}ms hit={delta['hits']} miss={delta['misses']}",
                            flush=True,
                        )
            for threads, samples in native_measurements.items():
                report["rows"].append(
                    {
                        "case": name,
                        "domain": "native_reference",
                        "threads": threads,
                        "stage": "off",
                        **summary(samples),
                    }
                )
            for (profile, threads, stage), samples in measurements.items():
                result = summary(samples)
                reference_stage = (
                    "off_new_schema"
                    if stage in ("different_schema_shared_rule", "off_new_schema")
                    else "off"
                )
                off = summary(measurements[profile, threads, reference_stage])[
                    "median_ms"
                ]
                report["rows"].append(
                    {
                        "case": name,
                        "domain": profile,
                        "threads": threads,
                        "stage": stage,
                        "speedup_vs_off_same_threads": off / result["median_ms"],
                        "reference_stage_same_target_grammar": reference_stage,
                        "native_statistics": observations[profile, threads, stage],
                        **result,
                    }
                )
            persist()
        manifest = json.loads(args.manifest.read_text())
        for profile in ("P4", "P6"):
            config = manifest["profiles"][profile]
            deployment = Path(config["deployment"]) / "tokenizer"
            mixed = MixedTokenizer.from_file(deployment / "mixed_tokenizer.json")
            for threads in (1, 8):
                for enabled in (False, True):
                    os.environ.update(
                        MIXED_GRAMMAR_DIRECTORY=config["grammar_directory"],
                        MIXED_GRAMMAR_MAX_THREADS=str(threads),
                        MIXED_GRAMMAR_RULE_CACHE=str(int(enabled)),
                        MIXED_GRAMMAR_CACHE_LIMIT_BYTES=str(args.cache_limit_bytes),
                        MIXED_GRAMMAR_CACHE_DIAGNOSTICS="0",
                        MIXED_GRAMMAR_DEBUG_VALIDATION="0",
                    )
                    for fixture in ("F05", "F11"):
                        handle = next(
                            case
                            for case in manifest["cases"]
                            if case["fixture"] == fixture
                        )["handles"][profile]
                        recompile, hot, statistics = [], [], []
                        for _ in range(args.trials):
                            compiler = MixedGrammarCompiler(
                                SimpleNamespace(
                                    mixed=mixed, deployment_directory=deployment
                                ),
                                mixed.model_vocab_size,
                            )
                            first = compiler.compile_handle(handle)
                            before = compiler.get_rule_cache_stats()
                            # Explicitly remove only the complete-context LRU.
                            # Native rule-cache and immutable snapshots survive.
                            compiler._contexts.clear()
                            timing, rebuilt = measured(compiler.compile_handle, handle)
                            if rebuilt is first or normalized_cache(
                                rebuilt
                            ) != normalized_cache(first):
                                raise AssertionError(
                                    "runtime recompile was not independent/equivalent"
                                )
                            recompile.append(timing)
                            after = compiler.get_rule_cache_stats()
                            statistics.append({"before": before, "after": after})

                            def warm(
                                compiler=compiler, handle=handle, expected=rebuilt
                            ):
                                for _ in range(args.warm_iterations):
                                    if compiler.compile_handle(handle) is not expected:
                                        raise AssertionError(
                                            "complete-context LRU missed"
                                        )

                            timing, _ = measured(warm)
                            hot.append(
                                {
                                    key: value / args.warm_iterations
                                    for key, value in timing.items()
                                }
                            )
                            if compiler.get_rule_cache_stats() != after:
                                raise AssertionError(
                                    "LRU hits unexpectedly invoked native rule compilation"
                                )
                        report["runtime"].append(
                            {
                                "profile": profile,
                                "threads": threads,
                                "rule_cache_enabled": enabled,
                                "fixture": fixture,
                                "runtime_recompile": summary(recompile),
                                "lru_hot_batch_mean_per_call": summary(hot),
                                "calls_per_hot_batch": args.warm_iterations,
                                "native_statistics": statistics,
                            }
                        )
        if {path: sha(path) for path in frozen} != frozen:
            raise AssertionError("benchmark source or native library changed")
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
    parser.add_argument("--cache-limit-bytes", type=int, default=67108864)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/t03/rule-cache/performance"
    )
    run(parser.parse_args())
