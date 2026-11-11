"""Compare T03 artifact-validation latency without mocking native compilation.

The baseline runtime is an explicit, preserved Python source file. The current
runtime is measured with minimal and debug validation. Model loading and HTTP
are deliberately outside this function-level benchmark; use the accompanying
E2E script to verify the service path.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

import mixed_tokenizer.grammar_runtime as current_runtime
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    left = int(position)
    right = min(left + 1, len(ordered) - 1)
    return ordered[left] + (ordered[right] - ordered[left]) * (position - left)


def summary(values: list[dict]) -> dict:
    wall = [value["wall_ms"] for value in values]
    cpu = [value["cpu_ms"] for value in values]
    return {
        "count": len(values),
        "mean_ms": statistics.mean(wall),
        "median_ms": statistics.median(wall),
        "p95_ms": percentile(wall, 0.95),
        "min_ms": min(wall),
        "max_ms": max(wall),
        "cpu_median_ms": statistics.median(cpu),
        "samples": values,
    }


def measured(call, *arguments, **options):
    cpu_started = time.process_time_ns()
    started = time.perf_counter_ns()
    value = call(*arguments, **options)
    elapsed = time.perf_counter_ns() - started
    cpu_elapsed = time.process_time_ns() - cpu_started
    return {"wall_ms": elapsed / 1e6, "cpu_ms": cpu_elapsed / 1e6}, value


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_baseline(path: Path):
    name = "mixed_tokenizer._validation_benchmark_baseline"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def run(args):
    manifest = json.loads(args.manifest.read_text())
    config = manifest["profiles"]["P4"]
    os.environ["MIXED_GRAMMAR_DIRECTORY"] = config["grammar_directory"]
    # Loading the actual facade once verifies the same production tokenizer
    # asset. A fresh adapter shell per trial isolates the registry; tokenizer
    # loading itself is not part of compile_handle or its validation cost.
    adapter = MixedVllmTokenizer(Path(config["deployment"]) / "tokenizer")
    baseline = (
        load_baseline(args.baseline_runtime) if "baseline" in args.modes else None
    )
    source_paths = [Path(__file__)]
    if any(mode != "baseline" for mode in args.modes):
        source_paths.append(Path(current_runtime.__file__))
    if baseline is not None:
        source_paths.append(args.baseline_runtime)
    frozen_hashes = {str(path): sha(path) for path in source_paths}
    report = {
        "task": "T03_VALIDATION_OPTIMIZATION_MICROBENCHMARK",
        "status": "RUNNING",
        "measurement_boundary": {
            "entry_cold": "first validate_mixed_handle on a fresh adapter registry",
            "constructor_after_entry": "compiler constructor after entry import; includes native TokenizerInfo deserialization",
            "compile_cold": "first compile_handle on that compiler; entry already imported the artifact",
            "native_build": "actual compile_optimized_byte_grammar call, including C++ plan loading and checks",
            "entry_warm": "validate_mixed_handle after successful import and compile",
            "compile_warm": "compile_handle returning an already built context",
        },
        "not_an_HTTP_or_TTFT_benchmark": True,
        "native_compilation_mocked": False,
        "tokenizer_asset": str(Path(config["deployment"]) / "tokenizer"),
        "manifest_sha256": sha(args.manifest),
        "source_sha256": frozen_hashes,
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "logical_cpus": os.cpu_count(),
            "loadavg_start": os.getloadavg(),
        },
        "trials": args.trials,
        "rows": [],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)

    def persist():
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    persist()
    try:
        for mode in args.modes:
            os.environ["MIXED_GRAMMAR_DEBUG_VALIDATION"] = (
                "1" if mode == "debug" else "0"
            )
            runtime = baseline if mode == "baseline" else current_runtime
            repetitions = (
                args.warm_iterations if mode == "minimal" else args.slow_warm_iterations
            )
            for fixture in ("F05", "F07", "F11"):
                case = next(
                    value for value in manifest["cases"] if value["fixture"] == fixture
                )
                handle = case["handles"]["P4"]
                samples = {
                    name: []
                    for name in (
                        "entry_cold",
                        "constructor_after_entry",
                        "compile_cold",
                        "native_build",
                        "entry_warm",
                        "compile_warm",
                    )
                }
                for _ in range(args.trials):
                    shell = SimpleNamespace(
                        mixed=adapter.mixed,
                        deployment_directory=adapter.deployment_directory,
                    )
                    elapsed, _ = measured(runtime.validate_mixed_handle, shell, handle)
                    samples["entry_cold"].append(elapsed)
                    elapsed, compiler = measured(
                        runtime.MixedGrammarCompiler,
                        shell,
                        adapter.mixed.model_vocab_size,
                    )
                    samples["constructor_after_entry"].append(elapsed)
                    native_calls = []
                    original = compiler._compiler.compile_optimized_byte_grammar

                    def observe_native(
                        *values, _native=original, _timings=native_calls, **options
                    ):
                        timing, compiled = measured(_native, *values, **options)
                        _timings.append(timing)
                        return compiled

                    # Timing observer only: same arguments and actual native
                    # result. The compiler, Grammar, masks and model are not mocked.
                    compiler._compiler.compile_optimized_byte_grammar = observe_native
                    elapsed, context = measured(compiler.compile_handle, handle)
                    samples["compile_cold"].append(elapsed)
                    for _ in range(repetitions):
                        elapsed, _ = measured(
                            runtime.validate_mixed_handle, shell, handle
                        )
                        samples["entry_warm"].append(elapsed)
                        elapsed, repeated = measured(compiler.compile_handle, handle)
                        samples["compile_warm"].append(elapsed)
                        if repeated is not context:
                            raise AssertionError(
                                "warm call did not reuse its compiled context"
                            )
                    if len(native_calls) != 1:
                        raise AssertionError(
                            "warm path unexpectedly invoked native compilation"
                        )
                    samples["native_build"].append(native_calls[0])
                    compiler._compiler.compile_optimized_byte_grammar = original
                    del compiler, context, repeated, original, shell
                    gc.collect()
                row = {
                    "mode": mode,
                    "fixture": fixture,
                    "handle": handle,
                    "warm_calls_per_trial": repetitions,
                    **{name: summary(values) for name, values in samples.items()},
                }
                report["rows"].append(row)
                persist()
                print(
                    json.dumps(
                        {
                            "mode": mode,
                            "fixture": fixture,
                            **{
                                name: value["median_ms"]
                                for name, value in row.items()
                                if isinstance(value, dict)
                            },
                        }
                    ),
                    flush=True,
                )
        if any(sha(Path(path)) != digest for path, digest in frozen_hashes.items()):
            raise RuntimeError("benchmark source changed during measurement")
        report["status"] = "PASS"
    except Exception as error:
        report.update(status="FAILED", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        report["environment"]["loadavg_end"] = os.getloadavg()
        persist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "artifacts/t03/e2e-inputs/e2e-manifest.json",
    )
    parser.add_argument(
        "--baseline-runtime",
        type=Path,
        default=ROOT / "tests/baselines/task03_validation_runtime.py",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("baseline", "minimal", "debug"),
        default=["baseline", "minimal", "debug"],
    )
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--warm-iterations", type=int, default=1000)
    parser.add_argument("--slow-warm-iterations", type=int, default=5)
    parser.add_argument("--report", type=Path, required=True)
    run(parser.parse_args())
