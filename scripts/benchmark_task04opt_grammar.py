"""Isolated before/after measurements of unchanged scheme-3 compiler inputs.

The driver never imports mixed_tokenizer. Each worker imports one selected
checkout in a separate process and uses the same frozen artifacts/native library.
Timed samples have no mock, deep oracle, JSON serialization of compiled outputs,
or nested probe. Event-gated ordering diagnostics are reported separately and
must not be read as HTTP/request latency or as representative service queueing.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_sha(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def timed(call):
    cpu = time.thread_time_ns()
    started = time.perf_counter_ns()
    value = call()
    elapsed = time.perf_counter_ns() - started
    return value, {
        "wall_ms": elapsed / 1e6,
        "thread_cpu_ms": (time.thread_time_ns() - cpu) / 1e6,
    }


def summary(samples):
    values = [row["wall_ms"] for row in samples]
    return {
        "count": len(values),
        "mean_ms": statistics.mean(values),
        "median_ms": statistics.median(values),
        "min_ms": min(values),
        "max_ms": max(values),
        "samples": samples,
    }


def actual_native_library():
    """Inspect the loaded image, rather than hashing an assumed build path."""
    if sys.platform == "darwin":
        dyld = ctypes.CDLL(None)
        dyld._dyld_image_count.restype = ctypes.c_uint32
        dyld._dyld_get_image_name.argtypes = [ctypes.c_uint32]
        dyld._dyld_get_image_name.restype = ctypes.c_char_p
        paths = {
            Path(dyld._dyld_get_image_name(index).decode()).resolve()
            for index in range(dyld._dyld_image_count())
            if b"libxgrammar_bindings" in dyld._dyld_get_image_name(index)
        }
    else:
        paths = {
            Path(line.split()[-1]).resolve()
            for line in Path("/proc/self/maps").read_text().splitlines()
            if "libxgrammar_bindings" in line
        }
    if len(paths) != 1:
        raise AssertionError(f"expected one loaded XGrammar library: {paths}")
    path = paths.pop()
    return {"path": str(path), "sha256": sha(path)}


def gate_diagnostic(runtime, factory, mixed, hot, cold, *, snapshot):
    """Pause one real cold operation; record whether a hot call bypasses it.

    The 30 ms observation window is artificial and disclosed. This diagnostic
    tests lock ordering, not the amount of delay in a real production request.
    The released operation always delegates to the real importer/native compiler.
    """
    shell = factory()
    owner = (
        runtime._artifact_registry(shell)
        if snapshot
        else runtime.MixedGrammarCompiler(shell, mixed.model_vocab_size)
    )
    operation = lambda handle: (
        owner.snapshot(shell, handle) if snapshot else owner.compile_handle(handle)
    )
    expected = operation(hot)
    target = runtime if snapshot else owner._compiler
    name = "_load_grammar" if snapshot else "compile_optimized_byte_grammar"
    original = getattr(target, name)
    entered, release, hot_started, hot_returned = [threading.Event() for _ in range(4)]
    observations = {}

    def pause_then_delegate(*args, **kwargs):
        observations["gate_enter_ns"] = time.perf_counter_ns()
        entered.set()
        if not release.wait(20):
            raise TimeoutError("diagnostic cold gate was not released")
        observations["gate_exit_ns"] = time.perf_counter_ns()
        return original(*args, **kwargs)

    def hot_call():
        hot_started.set()
        value, sample = timed(lambda: operation(hot))
        hot_returned.set()
        return value, sample

    with (
        patch.object(target, name, side_effect=pause_then_delegate),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        cold_future = pool.submit(operation, cold)
        try:
            if not entered.wait(20):
                raise TimeoutError("cold operation did not enter diagnostic gate")
            hot_future = pool.submit(hot_call)
            if not hot_started.wait(20):
                raise TimeoutError("hot caller did not start")
            before_release = hot_returned.wait(0.030)
        finally:
            release.set()
        cold_future.result(timeout=20)
        actual, sample = hot_future.result(timeout=20)
    if actual is not expected:
        raise AssertionError("hot identity changed during cold build")
    return {
        "kind": "snapshot" if snapshot else "compiled_context",
        "hot_returned_before_cold_release": before_release,
        "artificial_observation_window_ms": 30,
        "observed_gate_ms": (
            observations["gate_exit_ns"] - observations["gate_enter_ns"]
        )
        / 1e6,
        "diagnostic_hot_call": sample,
        "scope": "Artificial ordering experiment; not ordinary request latency.",
    }


def worker(args):
    selected = args.worker_root.resolve()
    sys.path.insert(0, str(selected / "src"))
    import xgrammar as xgr

    import mixed_tokenizer.grammar_runtime as runtime
    from mixed_tokenizer.runtime import MixedTokenizer

    runtime_path = Path(runtime.__file__).resolve()
    if runtime_path != selected / "src/mixed_tokenizer/grammar_runtime.py":
        raise AssertionError("worker imported the wrong checkout")
    inputs = json.loads(args.inputs.read_text())
    profile = inputs["profiles"]["P4"]
    directory = Path(profile["grammar_directory"])
    deployment = Path(profile["deployment"]) / "tokenizer"
    os.environ.update(
        MIXED_GRAMMAR_DIRECTORY=str(directory),
        MIXED_GRAMMAR_DEBUG_VALIDATION="0",
        MIXED_GRAMMAR_MAX_THREADS=str(args.threads),
        MIXED_GRAMMAR_RULE_CACHE="0",
        MIXED_GRAMMAR_CACHE_DIAGNOSTICS="0",
        MIXED_GRAMMAR_CACHE_LIMIT_BYTES="67108864",
    )
    mixed = MixedTokenizer.from_file(deployment / "mixed_tokenizer.json")
    factory = lambda: SimpleNamespace(mixed=mixed, deployment_directory=deployment)
    native = actual_native_library()
    files = [
        runtime_path,
        args.inputs,
        deployment / "mixed_tokenizer.json",
        deployment / "grammar_profile.json",
        Path(native["path"]),
    ]
    for case in inputs["cases"]:
        for handle in case["handles"]["P4"].values():
            files.append(directory / (handle + ".json"))
    frozen = {str(path): sha(path) for path in files}
    report = {
        "status": "RUNNING",
        "runtime": str(runtime_path),
        "runtime_sha256": sha(runtime_path),
        "python": sys.version,
        "platform": platform.platform(),
        "native_library": native,
        "frozen_files": frozen,
        "settings": {
            "debug": False,
            "rule_cache": False,
            "threads": args.threads,
            "trials": args.trials,
            "hot_iterations": args.hot_iterations,
        },
        "loadavg_start": os.getloadavg(),
        "cases": [],
    }
    for case in inputs["cases"]:
        handle = case["handles"]["P4"]["A"]
        samples = {"cold_snapshot": [], "cold_compile": [], "hot_compile": []}
        oracle = None
        for _ in range(args.trials):
            # New registry each trial; profile parsing and native startup are
            # outside the clock and explicitly excluded from these metrics.
            shell = factory()
            registry = runtime._artifact_registry(shell)
            snapshot, sample = timed(
                lambda registry=registry, shell=shell, handle=handle: registry.snapshot(
                    shell, handle
                )
            )
            samples["cold_snapshot"].append(sample)

            shell = factory()
            compiler = runtime.MixedGrammarCompiler(shell, mixed.model_vocab_size)
            compiled, sample = timed(
                lambda compiler=compiler, handle=handle: compiler.compile_handle(handle)
            )
            samples["cold_compile"].append(sample)

            def hot_batch(compiler=compiler, handle=handle):
                value = None
                for _ in range(args.hot_iterations):
                    value = compiler.compile_handle(handle)
                return value

            result, sample = timed(hot_batch)
            samples["hot_compile"].append(
                {key: value / args.hot_iterations for key, value in sample.items()}
            )
            if result is not compiled:
                raise AssertionError("hot complete context was not reused")

            # Comparison is deliberately outside all clocks. The serialization
            # is canonicalized only for evidence, never passed into production.
            compiled_json = json.dumps(
                json.loads(compiled.serialize_json()),
                ensure_ascii=True,
                sort_keys=True,
                separators=(",", ":"),
            )
            matcher = xgr.GrammarMatcher(compiled)
            mask = xgr.allocate_token_bitmask(1, mixed.model_vocab_size)
            matcher.fill_next_token_bitmask(mask)
            current = {
                "grammar_sha256": text_sha(snapshot.grammar_json),
                "plan_sha256": text_sha(snapshot.plan_json),
                "compiled_sha256": text_sha(compiled_json),
                "initial_full_mask_sha256": hashlib.sha256(
                    mask.numpy().tobytes()
                ).hexdigest(),
            }
            if oracle is not None and current != oracle:
                raise AssertionError("repeated cold compile output changed")
            oracle = current
        report["cases"].append(
            {
                "name": case["name"],
                "handle": handle,
                "artifact_bytes": (directory / (handle + ".json")).stat().st_size,
                "timings": {name: summary(values) for name, values in samples.items()},
                "oracle_outside_clock": oracle,
            }
        )
    hot = inputs["cases"][0]["handles"]["P4"]["A"]
    cold = inputs["cases"][-1]["handles"]["P4"]["A"]
    report["gated_ordering_only"] = [
        gate_diagnostic(runtime, factory, mixed, hot, cold, snapshot=value)
        for value in (True, False)
    ]
    if {path: sha(path) for path in frozen} != frozen:
        raise AssertionError("source/native library/frozen artifact changed during run")
    report["status"] = "PASS"
    report["loadavg_end"] = os.getloadavg()
    args.output.write_text(json.dumps(report, indent=2) + "\n")


def driver(args):
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    roots = {"baseline": args.baseline.resolve(), "candidate": ROOT}
    # ABBA balances one monotonic drift; it cannot remove thermal/OS noise.
    for index, label in enumerate(("baseline", "candidate", "candidate", "baseline")):
        path = args.output / f"{index}-{label}.json"
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            [
                str(roots[label] / "src"),
                str(ROOT / "artifacts/t03/vendor/xgrammar/python"),
            ]
        )
        env["DYLD_LIBRARY_PATH"] = str(
            ROOT / "artifacts/t03/vendor/xgrammar/build/install/platlib/xgrammar"
        )
        env["OMP_NUM_THREADS"] = "2"
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker-root",
            str(roots[label]),
            "--inputs",
            str(args.inputs),
            "--trials",
            str(args.trials),
            "--threads",
            str(args.threads),
            "--hot-iterations",
            str(args.hot_iterations),
            "--output",
            str(path),
        ]
        with (args.output / f"{index}-{label}.log").open("w") as stream:
            subprocess.run(command, env=env, check=True, stdout=stream, stderr=stream)
        result = json.loads(path.read_text())
        rows.append({"label": label, "result": result})
    first = rows[0]["result"]
    for row in rows[1:]:
        result = row["result"]
        if result["native_library"] != first["native_library"]:
            raise AssertionError("different actual native library")
        shared_files = {
            path: checksum
            for path, checksum in first["frozen_files"].items()
            if path != first["runtime"]
        }
        if any(
            result["frozen_files"].get(path) != checksum
            for path, checksum in shared_files.items()
        ):
            raise AssertionError("shared frozen inputs changed between workers")
        for before, after in zip(first["cases"], result["cases"], strict=True):
            if (before["name"], before["handle"]) != (after["name"], after["handle"]):
                raise AssertionError("case identity differs between workers")
            if before["oracle_outside_clock"] != after["oracle_outside_clock"]:
                raise AssertionError("baseline/candidate output differs")
    comparisons = []
    for case in first["cases"]:
        entry = {"case": case["name"], "metrics": {}}
        for metric in case["timings"]:
            values = {}
            for label in roots:
                samples = [
                    sample
                    for row in rows
                    if row["label"] == label
                    for item in row["result"]["cases"]
                    if item["name"] == case["name"]
                    for sample in item["timings"][metric]["samples"]
                ]
                values[label] = summary(samples)
            values["mean_reduction_percent"] = 100 * (
                1 - values["candidate"]["mean_ms"] / values["baseline"]["mean_ms"]
            )
            entry["metrics"][metric] = values
        comparisons.append(entry)
    report = {
        "status": "PASS",
        "order": [row["label"] for row in rows],
        "scope": (
            "Component-only. Registry/profile and native compiler initialization are "
            "outside clocks; cold_compile includes a fresh snapshot and real native build. "
            "hot_compile is per-call batch mean. Rule cache/debug off. Outputs and full "
            "initial masks compared outside clocks. No model, HTTP or TTFT claim."
        ),
        "comparison": comparisons,
        "workers": rows,
    }
    (args.output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": "PASS", "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline", type=Path, default=ROOT.parent / "worktrees/scheme3-perf-baseline"
    )
    parser.add_argument("--worker-root", type=Path)
    parser.add_argument(
        "--inputs", type=Path, default=ROOT / "artifacts/t04e/inputs/inputs.json"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/t04opt/cold/components"
    )
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--threads", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--hot-iterations", type=int, default=1000)
    args = parser.parse_args()
    if args.trials < 1 or args.hot_iterations < 1:
        parser.error("trials and hot-iterations must be positive")
    worker(args) if args.worker_root else driver(args)
