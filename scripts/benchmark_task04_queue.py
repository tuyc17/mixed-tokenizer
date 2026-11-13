"""Diagnose real same-compiler schema queueing without production changes.

This deliberately instrumented experiment wraps the existing compiler lock.
It reports queue wait, critical-section time, and caller latency separately;
these timings are not interchangeable with the uninstrumented pipeline/HTTP
benchmarks. The hot-behind-cold experiment additionally uses an explicit event
handoff while the cold caller owns that same lock. Its artificial handoff time
is disclosed separately and must not be presented as normal service latency.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests"), str(ROOT / "scripts")]


class LockProbe:
    """Delegate every acquisition to the original lock; observe, never replace it.

    Each caller owns its record through thread-local storage. There is no new
    shared recording mutex on the timed path. The optional two-event handshake
    ensures the hot request really reaches the original lock while cold owns
    it, rather than inferring contention from thread submission order.
    """

    def __init__(self, original):
        self.original = original
        self.local = threading.local()
        self.cold_acquired = threading.Event()
        self.hot_attempted = threading.Event()
        self.gated = False

    @contextmanager
    def observe(self, label):
        if getattr(self.local, "record", None) is not None:
            raise AssertionError("nested diagnostic calls are not supported")
        record = {"label": label}
        self.local.record = record
        try:
            yield record
        finally:
            self.local.record = None

    def __enter__(self):
        record = getattr(self.local, "record", None)
        if record is not None:
            record["attempt_ns"] = time.perf_counter_ns()
            if self.gated and record["label"] == "hot_behind_cold":
                self.hot_attempted.set()
        self.original.acquire()
        try:
            if record is not None:
                record["acquired_ns"] = time.perf_counter_ns()
                if self.gated and record["label"] == "blocking_cold":
                    self.cold_acquired.set()
                    if not self.hot_attempted.wait(30):
                        raise TimeoutError("hot caller did not reach the original lock")
                record["body_start_ns"] = time.perf_counter_ns()
            return self
        except BaseException:
            self.original.release()
            raise

    def __exit__(self, *exc):
        record = getattr(self.local, "record", None)
        if record is not None:
            # Timestamp immediately before releasing the actual original lock.
            record["body_end_ns"] = time.perf_counter_ns()
        self.original.release()
        if record is not None:
            record["released_ns"] = time.perf_counter_ns()


def write_report(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def distributions(values):
    values = list(values)
    return {
        "count": len(values),
        "mean_ms": statistics.mean(values),
        "median_ms": statistics.median(values),
        "minimum_ms": min(values),
        "maximum_ms": max(values),
        "raw_ms": values,
    }


def probe_calibration():
    """Five uncontended batches quantify the observer, not concurrent overhead."""
    samples = {"original_lock": [], "observed_lock": []}
    plain = threading.Lock()
    probe = LockProbe(threading.Lock())
    for batch in range(5):
        modes = ("original_lock", "observed_lock")
        if batch % 2:
            modes = tuple(reversed(modes))
        for mode in modes:
            start = time.perf_counter_ns()
            for _ in range(2000):
                if mode == "original_lock":
                    with plain:
                        pass
                else:
                    with probe.observe("calibration"), probe:
                        pass
            samples[mode].append((time.perf_counter_ns() - start) / 2000 / 1e6)
    return {
        "batches": 5,
        "acquisitions_per_batch": 2000,
        "original_lock_batch_mean": distributions(samples["original_lock"]),
        "observed_lock_batch_mean": distributions(samples["observed_lock"]),
        "median_increment_ms": statistics.median(samples["observed_lock"])
        - statistics.median(samples["original_lock"]),
        "scope": "Uncontended empty body; does not estimate contention/GIL/event cost.",
    }


def measured_call(runtime, probe, label, handle, barrier=None):
    if barrier is not None:
        barrier.wait(30)
    start = time.perf_counter_ns()
    with probe.observe(label) as record:
        compiled = runtime.compile_handle(handle)
    end = time.perf_counter_ns()
    record.update(
        handle=handle,
        call_start_ns=start,
        call_end_ns=end,
        caller_ms=(end - start) / 1e6,
        wait_ms=(record["acquired_ns"] - record["attempt_ns"]) / 1e6,
        locked_body_ms=(record["body_end_ns"] - record["body_start_ns"]) / 1e6,
        forced_handoff_and_enter_ms=(record["body_start_ns"] - record["acquired_ns"])
        / 1e6,
        lock_residence_ms=(record["body_end_ns"] - record["acquired_ns"]) / 1e6,
    )
    return compiled, record


def configure(directory, threads):
    os.environ.update(
        MIXED_GRAMMAR_DIRECTORY=str(directory),
        MIXED_GRAMMAR_MAX_THREADS=str(threads),
        MIXED_GRAMMAR_RULE_CACHE="0",
        MIXED_GRAMMAR_DEBUG_VALIDATION="0",
        MIXED_GRAMMAR_CACHE_DIAGNOSTICS="0",
        MIXED_GRAMMAR_CACHE_LIMIT_BYTES="67108864",
    )


def make_runtime(adapter):
    from mixed_tokenizer.grammar_runtime import MixedGrammarCompiler

    # A new shell gets a fresh registry: every trial starts with zero snapshots
    # and zero complete contexts. The immutable tokenizer asset remains shared.
    shell = SimpleNamespace(
        mixed=adapter.mixed, deployment_directory=adapter.deployment_directory
    )
    runtime = MixedGrammarCompiler(shell, adapter.mixed.model_vocab_size)
    assert not runtime.rule_cache_enabled
    assert not runtime._contexts and not runtime._registry._snapshots
    probe = LockProbe(runtime._lock)
    runtime._lock = probe
    return runtime, probe


def validate_contexts(runtime, cases, results, references):
    from test_task03_grammar import normalized_cache

    assert len({id(compiled) for compiled, _ in results}) == len(cases)
    for case, (compiled, _) in zip(cases, results, strict=True):
        handle = case["handle"]
        context = runtime._contexts[handle]
        assert context.compiled_grammar is compiled
        assert context.snapshot.handle == handle
        assert context.snapshot.profile_checksum == runtime._profile.checksum
        # Compare the actual adaptive token cache fields, not their checksums.
        # Validation runs only after all timed calls finish, avoiding an oracle
        # that competes with another caller's measured native compilation.
        assert normalized_cache(compiled) == references[case["name"]]


def build_references(selected, blocking):
    import xgrammar as xgr
    from test_task03_grammar import normalized_cache

    from mixed_tokenizer.grammar_build import source_grammar

    ti = xgr.TokenizerInfo.deserialize_json(
        (ROOT / "artifacts/t03/reference_tokenizer_info.json").read_text()
    )
    compiler = xgr.GrammarCompiler(ti, max_threads=1, cache_enabled=False)
    return {
        case["name"]: normalized_cache(
            compiler.compile_grammar(source_grammar(case["kind"], case["source"]))
        )
        for case in [*selected, blocking]
    }


def measure(args):
    import xgrammar as xgr
    from benchmark_task03_rule_cache import actual_native_library

    from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer

    inputs = json.loads(args.inputs.read_text())
    assert inputs["status"] == "PASS"
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"use a new report path: {output}")
    selected = [
        {
            "name": f"{case['name']}_{variant}",
            "kind": case["kind"],
            "source": case[variant],
            "handles": {
                profile: case["handles"][profile][variant] for profile in ("P4", "P6")
            },
        }
        for case in inputs["cases"][:2]
        for variant in ("A", "B")
    ]
    large = inputs["cases"][2]
    blocking = {
        "name": large["name"] + "_A",
        "kind": large["kind"],
        "source": large["A"],
        "handles": {
            profile: large["handles"][profile]["A"] for profile in ("P4", "P6")
        },
    }
    report = {
        "status": "RUNNING",
        "scope": "Instrumented real compiler queue diagnostic; no model/service/async platform.",
        "native_library": actual_native_library(),
        "xgrammar_module": str(Path(xgr.__file__).resolve()),
        "platform": platform.platform(),
        "python": sys.version,
        "rule_cache": False,
        "debug_validation": False,
        "trials_per_configuration": args.trials,
        "callers_per_cold_batch": 4,
        "probe_calibration": probe_calibration(),
        "source_sha256": {
            str(Path(__file__).relative_to(ROOT)): sha(__file__),
            "src/mixed_tokenizer/grammar_runtime.py": sha(
                ROOT / "src/mixed_tokenizer/grammar_runtime.py"
            ),
            str(args.inputs.resolve().relative_to(ROOT)): sha(args.inputs),
        },
        "configurations": [],
        "not_proven": [
            "No uninstrumented latency or throughput claim from lock-probe timings.",
            "No HTTP scheduler, asynchronous CPU, NPU, distributed or MTP test.",
            "Four simultaneous cold handles do not imply four simultaneous native compiles.",
            "Hot/cold handoff is controlled; its forced hold is not normal service work.",
        ],
    }
    write_report(output, report)
    try:
        references = build_references(selected, blocking)
        for profile in ("P4", "P6"):
            config = inputs["profiles"][profile]
            adapter = MixedVllmTokenizer(Path(config["deployment"]) / "tokenizer")
            cases = [dict(case, handle=case["handles"][profile]) for case in selected]
            cold_case = dict(blocking, handle=blocking["handles"][profile])
            assert len({case["handle"] for case in cases}) == 4
            for threads in (1, 8):
                configure(Path(config["grammar_directory"]), threads)
                cell = {"profile": profile, "threads": threads, "rounds": []}
                report["configurations"].append(cell)
                for trial in range(args.trials):
                    runtime, probe = make_runtime(adapter)
                    assert runtime.max_threads == threads
                    barrier = threading.Barrier(4)
                    with ThreadPoolExecutor(max_workers=4) as executor:
                        futures = [
                            executor.submit(
                                measured_call,
                                runtime,
                                probe,
                                case["name"],
                                case["handle"],
                                barrier,
                            )
                            for case in cases
                        ]
                        results = [future.result(timeout=120) for future in futures]
                    ordered = sorted(
                        (record for _, record in results),
                        key=lambda record: record["acquired_ns"],
                    )
                    for previous, current in pairwise(ordered):
                        assert previous["body_end_ns"] <= current["acquired_ns"]
                    validate_contexts(runtime, cases, results, references)
                    stats = runtime.get_rule_cache_stats()
                    hot_calls = []
                    for case, (expected, _) in zip(cases, results, strict=True):
                        compiled, record = measured_call(
                            runtime, probe, "hot_" + case["name"], case["handle"]
                        )
                        assert compiled is expected
                        hot_calls.append(record)
                    assert runtime.get_rule_cache_stats() == stats
                    assert len(runtime._contexts) == 4

                    # The warm case is already present; the larger fifth schema
                    # is absent. Cold takes the production lock first and only
                    # starts its body once hot has attempted that same lock.
                    assert cold_case["handle"] not in runtime._contexts
                    probe.gated = True
                    with ThreadPoolExecutor(max_workers=2) as executor:
                        cold_future = executor.submit(
                            measured_call,
                            runtime,
                            probe,
                            "blocking_cold",
                            cold_case["handle"],
                        )
                        if not probe.cold_acquired.wait(30):
                            raise TimeoutError(
                                "cold caller did not acquire original lock"
                            )
                        hot_future = executor.submit(
                            measured_call,
                            runtime,
                            probe,
                            "hot_behind_cold",
                            cases[0]["handle"],
                        )
                        cold_result = cold_future.result(timeout=120)
                        hot_result = hot_future.result(timeout=120)
                    probe.gated = False
                    cr, hr = cold_result[1], hot_result[1]
                    assert (
                        cr["acquired_ns"]
                        <= hr["attempt_ns"]
                        <= cr["body_start_ns"]
                        <= cr["body_end_ns"]
                        <= hr["acquired_ns"]
                    )
                    assert hot_result[0] is results[0][0]
                    validate_contexts(runtime, [cold_case], [cold_result], references)
                    round_result = {
                        "trial": trial,
                        "cold_calls": [record for _, record in results],
                        "acquisition_order": [record["label"] for record in ordered],
                        "critical_sections_overlap": False,
                        "contexts_after_cold_batch": 4,
                        "native_stats_after_cold_batch": stats,
                        "subsequent_hot_calls": hot_calls,
                        "hot_identity_preserved": True,
                        "hot_native_stats_unchanged": True,
                        "hot_behind_cold": {"cold": cr, "hot": hr},
                        "contexts_after_cold_and_hot": len(runtime._contexts),
                        "native_stats_after_cold_and_hot": runtime.get_rule_cache_stats(),
                        "native_adaptive_cache_field_comparisons": 5,
                    }
                    cell["rounds"].append(round_result)
                    print(
                        f"PASS {profile} threads={threads} round={trial + 1}: "
                        f"4 cold + 4 hot; queued hot wait={hr['wait_ms']:.3f} ms",
                        flush=True,
                    )
                    write_report(output, report)
                for field in ("caller_ms", "wait_ms", "locked_body_ms"):
                    cell["cold_" + field] = distributions(
                        record[field]
                        for row in cell["rounds"]
                        for record in row["cold_calls"]
                    )
                cell["hot_behind_cold_wait_ms"] = distributions(
                    row["hot_behind_cold"]["hot"]["wait_ms"] for row in cell["rounds"]
                )
                cell["uncontended_hot_caller_ms"] = distributions(
                    record["caller_ms"]
                    for row in cell["rounds"]
                    for record in row["subsequent_hot_calls"]
                )
        report["status"] = "PASS"
        report["cold_compiles"] = args.trials * 4 * 5
        report["hot_identity_checks"] = args.trials * 4 * 5
        report["native_adaptive_cache_field_comparisons"] = args.trials * 4 * 5
    except BaseException as exc:
        report["status"] = "FAIL"
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        write_report(output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs", type=Path, default=ROOT / "artifacts/t04e/inputs/inputs.json"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "docs/results/task04e/queue-summary.json"
    )
    parser.add_argument("--trials", type=int, default=5)
    args = parser.parse_args()
    if args.trials < 5:
        parser.error("the acceptance matrix requires at least five trials")
    measure(args)


if __name__ == "__main__":
    main()
