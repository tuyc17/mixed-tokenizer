"""Serial, uninstrumented HTTP matrices around the unchanged trace-runner CLI.

Only this driver and its isolated startup attestation run before/after each job.
The HTTP child always uses --trace off and no artificial delay. N/B/O mean the
baseline native tokenizer, baseline P4 and current P4 respectively. Actual server
library maps are not sampled during timing: preflight paths/library SHA are
cross-bound to the fixed environment and separate traced/E2E evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts/benchmark_task04opt_trace.py"
VENDOR = ROOT / "artifacts/t03/vendor"
LIBRARY = VENDOR / "xgrammar/build/install/platlib/xgrammar"
GROUPS = {
    "hot": {
        "order": "NBOOBN",
        "lengths": "64,3500",
        "concurrencies": "1,4",
        "patterns": "repeat,natural,distinct",
        "repeat": 4,
        "budget": 1,
        "prepare_mode": "inline",
        "scenario": "hot",
    },
    "tpot": {
        "order": "BOOB",
        "lengths": "3500",
        "concurrencies": "1,4",
        "patterns": "repeat",
        "repeat": 2,
        "budget": 1000,
        "prepare_mode": "inline",
        "scenario": "hot",
    },
    "cold": {
        "order": "NBOOBN",
        "lengths": "3500",
        "concurrencies": "4",
        "patterns": "repeat",
        "repeat": 3,
        "budget": 1,
        "prepare_mode": "prepared",
        "scenario": "cold_mix",
    },
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def environment(runtime):
    env = os.environ.copy()
    for name in (
        "T04OPT_TRACE_DIR",
        "T04_LATENCY_TRACE_DIR",
        "MIXED_GRAMMAR_REFERENCE",
    ):
        env.pop(name, None)
    env.update(
        PYTHONPATH=os.pathsep.join(
            map(
                str,
                [
                    runtime / "src",
                    runtime / "tests",
                    VENDOR / "vllm",
                    VENDOR / "xgrammar/python",
                ],
            )
        ),
        DYLD_LIBRARY_PATH=str(LIBRARY),
        OMP_NUM_THREADS="2",
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
    )
    return env


def preflight(runtime, output):
    """An isolated startup check, never a per-request timing probe."""
    runtime = runtime.resolve()
    sys.path[:0] = [
        str(runtime / "src"),
        str(VENDOR / "vllm"),
        str(VENDOR / "xgrammar/python"),
    ]
    import vllm
    import xgrammar
    from benchmark_task04opt_grammar import actual_native_library

    import mixed_tokenizer

    modules = {
        "mixed_tokenizer": str(Path(mixed_tokenizer.__file__).resolve()),
        "vllm": str(Path(vllm.__file__).resolve()),
        "xgrammar": str(Path(xgrammar.__file__).resolve()),
    }
    roots = {
        "mixed_tokenizer": runtime / "src",
        "vllm": VENDOR / "vllm",
        "xgrammar": VENDOR / "xgrammar/python",
    }
    for name, path in modules.items():
        require(Path(path).is_relative_to(roots[name]), f"wrong {name} import: {path}")
    native = actual_native_library()
    require(Path(native["path"]).is_relative_to(LIBRARY), "wrong native library")
    write(
        output,
        {
            "status": "PASS",
            "runtime_root": str(runtime),
            "modules": modules,
            "native_library": native,
            "python": sys.executable,
            "scope": "Separate preflight process; not server memory-map sampling.",
        },
    )


def make_jobs(args):
    group = GROUPS[args.group]
    roots = {"N": args.baseline.resolve(), "B": args.baseline.resolve(), "O": ROOT}
    jobs = []
    for index, label in enumerate(group["order"]):
        path = args.output.resolve() / f"{index:02}-{label}"
        command = [
            sys.executable,
            str(RUNNER),
            "--runtime-root",
            str(roots[label]),
            "--inputs",
            str(args.inputs.resolve()),
            "--output",
            str(path),
            "--domains",
            "native" if label == "N" else "P4",
            "--trace",
            "off",
        ]
        for name, value in group.items():
            if name != "order":
                command += ["--" + name.replace("_", "-"), str(value)]
        jobs.append(
            {
                "index": index,
                "label": label,
                "runtime": str(roots[label]),
                "output": str(path),
                "command": command,
            }
        )
    return jobs


def statistics_ms(values):
    require(bool(values), "empty measurement group")
    return {
        "count": len(values),
        "mean_ms": statistics.mean(values),
        "median_ms": statistics.median(values),
        "min_ms": min(values),
        "max_ms": max(values),
        "values_ms": values,
    }


def sample_metrics(sample, budget):
    """Validate complete SSE IDs before deriving request-level metrics."""
    ids = sample["output_ids"]
    events = sample["token_events"]
    require(bool(ids) and bool(events), "missing output IDs/events")
    require(all(type(value) is int and value >= 0 for value in ids), "invalid ID")
    require(
        all(type(event["tokens"]) is int and event["tokens"] > 0 for event in events),
        "invalid token-event width",
    )
    require(
        sum(event["tokens"] for event in events) == len(ids), "partial token events"
    )
    times = [event["at_ns"] for event in events]
    require(times == sorted(times), "unordered SSE arrivals")
    require(times[0] == sample["first_token_ns"], "first-token timestamp mismatch")
    if sample["item"] == "long":
        require(
            ids == [15] * budget and sample["finish_reason"] == "length",
            "fixed long grammar did not produce the complete expected ID sequence",
        )
    else:
        require(sample["finish_reason"] == "stop", "cold grammar did not terminate")
    metrics = {
        key: sample[key]
        for key in (
            "HTTP_TTFT_ms",
            "HTTP_wall_ms",
            "client_parse_ms",
            "client_restore_ms",
        )
    }
    metrics["client_preparation_ms"] = sample["preparation_wall_ns"] / 1e6
    if sample["trusted_TTFT_ms"] is not None:
        metrics["trusted_TTFT_ms"] = sample["trusted_TTFT_ms"]
    # ID count is the denominator, not SSE-message count; an SSE event can
    # contain several tokens. This is client-observed, not engine-only TPOT.
    if len(ids) > 1:
        metrics["client_TPOT_ms"] = (times[-1] - times[0]) / (len(ids) - 1) / 1e6
    return metrics


def validate_job(job, summary, manifest):
    require(summary["status"] == "PASS", "HTTP child did not pass")
    require(len(summary["services"]) == 1, "one service per ordered job is required")
    service = summary["services"][0]
    require(service.get("status") == "PASS", "service did not pass")
    args = summary["arguments"]
    expected = GROUPS[manifest["group"]]
    for name, value in expected.items():
        if name != "order":
            require(args[name] == value, f"unexpected runner option {name}")
    require(args["trace"] == "off" and args["delay_us"] == 0, "instrumented sample")
    require(
        args["domains"] == ("native" if job["label"] == "N" else "P4"),
        "wrong service domain",
    )
    require(
        Path(args["runtime_root"]).resolve() == Path(job["runtime"]),
        "wrong runtime root",
    )
    module = Path(summary["runtime_module"]).resolve()
    require(module.is_relative_to(Path(job["runtime"]) / "src"), "wrong runtime module")
    for path, digest in summary["source_sha256"].items():
        require(manifest["source_sha256"].get(path) == digest, f"source drift: {path}")
    command = service["command"]
    require(
        "t04opt_trace.RequestTraceMiddleware" not in command, "trace middleware loaded"
    )
    require(command[command.index("--max-model-len") + 1] == "8192", "context drift")
    require("--no-enable-prefix-caching" in command, "prefix cache changed")
    require(Path(service["log"]).is_file(), "missing service log")
    attest = json.loads(Path(job["attestation"]).read_text())
    require(attest["status"] == "PASS", "preflight did not pass")
    require(attest["runtime_root"] == job["runtime"], "preflight runtime mismatch")
    require(
        attest["native_library"] == manifest["native_library"],
        "native library mismatch",
    )


def summarize(output):
    manifest = json.loads((output / "matrix.json").read_text())
    require(manifest["status"] == "PASS", "matrix has unfinished/failed jobs")
    metrics = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    service_metrics = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    cold_id_oracles = {}
    per_service = []
    budget = GROUPS[manifest["group"]]["budget"]
    for job in manifest["jobs"]:
        report = json.loads((Path(job["output"]) / "summary.json").read_text())
        validate_job(job, report, manifest)
        measured = [phase for phase in report["phases"] if not phase["warmup"]]
        expected_group = GROUPS[manifest["group"]]
        expected_phases = (
            len(expected_group["lengths"].split(","))
            * len(expected_group["concurrencies"].split(","))
            * len(expected_group["patterns"].split(","))
            * expected_group["repeat"]
        )
        require(len(measured) == expected_phases, "partial matrix phases")
        expected_keys = set(
            product(
                expected_group["patterns"].split(","),
                map(int, expected_group["lengths"].split(",")),
                map(int, expected_group["concurrencies"].split(",")),
                range(expected_group["repeat"]),
            )
        )
        actual_keys = {
            (phase["pattern"], phase["length"], phase["concurrency"], phase["repeat"])
            for phase in measured
        }
        require(actual_keys == expected_keys, "missing/duplicate matrix cells")
        request_ids = set()
        for phase in measured:
            require(phase["mode"] == expected_group["scenario"], "wrong scenario")
            require(
                len(phase["samples"]) == phase["concurrency"],
                "partial concurrent batch",
            )
            if expected_group["scenario"] == "cold_mix":
                require(
                    sum(sample["item"] != "long" for sample in phase["samples"]) == 1,
                    "cold_mix must contain exactly one new cold grammar",
                )
            for sample in phase["samples"]:
                require(
                    sample["request_id"] not in request_ids, "duplicate request record"
                )
                request_ids.add(sample["request_id"])
                require(
                    sample["length"] == phase["length"], "prompt ID length mismatch"
                )
                kind = "hot" if sample["item"] == "long" else "cold"
                cell = (phase["pattern"], phase["length"], phase["concurrency"], kind)
                current = sample_metrics(sample, budget)
                if kind == "cold":
                    oracle_key = (phase["pattern"], phase["length"], sample["item"])
                    ids = sample["output_ids"]
                    require(
                        cold_id_oracles.setdefault(oracle_key, ids) == ids,
                        "cold-case complete output IDs differ between services",
                    )
                for metric, value in current.items():
                    metrics[cell][job["label"]][metric].append(value)
                    service_metrics[(job["index"], cell)][job["label"]][metric].append(
                        value
                    )
        per_service.append(
            {
                "index": job["index"],
                "label": job["label"],
                "samples": len(request_ids),
                "summary": str(Path(job["output"]) / "summary.json"),
            }
        )
    cells = []
    for cell, labels in sorted(metrics.items()):
        row = {
            "pattern": cell[0],
            "input_ids": cell[1],
            "concurrency": cell[2],
            "request_kind": cell[3],
            "implementations": {},
            "comparisons": {},
        }
        for label, values in labels.items():
            services = []
            for job in manifest["jobs"]:
                one = service_metrics.get((job["index"], cell), {}).get(label)
                if one:
                    services.append(
                        {
                            "index": job["index"],
                            "metrics": {
                                metric: statistics_ms(samples)
                                for metric, samples in one.items()
                            },
                        }
                    )
            drift = {}
            for metric in values:
                first, last = (
                    services[index]["metrics"][metric]["mean_ms"] for index in (0, -1)
                )
                drift[metric] = {
                    "last_minus_first_ms": last - first,
                    "last_vs_first_percent": 100 * (last / first - 1)
                    if first
                    else None,
                }
            row["implementations"][label] = {
                "metrics": {
                    metric: statistics_ms(samples) for metric, samples in values.items()
                },
                "services_in_order": services,
                "order_drift": drift,
            }
        for before, after in (("N", "B"), ("N", "O"), ("B", "O")):
            if before in labels and after in labels:
                pair = {}
                for metric in labels[before].keys() & labels[after].keys():
                    old, new = (
                        statistics.mean(labels[label][metric])
                        for label in (before, after)
                    )
                    pair[metric] = {
                        "after_minus_before_ms": new - old,
                        "after_vs_before_percent": 100 * (new / old - 1)
                        if old
                        else None,
                    }
                row["comparisons"][f"{after}_vs_{before}"] = pair
        cells.append(row)
    result = {
        "status": "PASS",
        "group": manifest["group"],
        "order": GROUPS[manifest["group"]]["order"],
        "cells": cells,
        "services": per_service,
        "correctness": "Child verifies complete prompt IDs and restored text; summarizer verifies full output IDs/events. Cold full-ID sequences match across all services.",
        "scope": "Request-weighted client observations. HTTP_TTFT excludes preparation; trusted_TTFT includes inline preparation. TPOT=(last token event-first token event)/(complete output ID count-1); not model-only time. Order drift is disclosed, not subtracted.",
        "library_evidence": "Same absolute environment and preflight actual loaded-library SHA; no per-job server memory-map observation during performance timing.",
    }
    write(output / "matrix-summary.json", result)
    return result


def run(args):
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = make_jobs(args)
    files = {
        RUNNER,
        Path(__file__).resolve(),
        ROOT / "scripts/t04opt_trace.py",
        ROOT / "scripts/benchmark_task04opt_grammar.py",
    }
    for runtime in {Path(job["runtime"]) for job in jobs}:
        files.update((runtime / "src/mixed_tokenizer").glob("*.py"))
    frozen = {str(path): sha(path) for path in sorted(files)}
    manifest = {
        "status": "RUNNING",
        "group": args.group,
        "jobs": jobs,
        "source_sha256": frozen,
        "inputs_sha256": sha(args.inputs),
        "native_library": None,
    }
    write(args.output / "matrix.json", manifest)
    try:
        for job in jobs:
            runtime = Path(job["runtime"])
            attest = args.output / f"{job['index']:02}-{job['label']}-attestation.json"
            job["attestation"] = str(attest)
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--preflight-root",
                str(runtime),
                "--output",
                str(attest),
            ]
            with (args.output / f"{job['index']:02}-{job['label']}-preflight.log").open(
                "w"
            ) as log:
                subprocess.run(
                    command,
                    env=environment(runtime),
                    check=True,
                    stdout=log,
                    stderr=log,
                )
            native = json.loads(attest.read_text())["native_library"]
            if manifest["native_library"] is None:
                manifest["native_library"] = native
            require(native == manifest["native_library"], "native library changed")
            print(f"START {args.group} job {job['index']} {job['label']}", flush=True)
            with (args.output / f"{job['index']:02}-{job['label']}-runner.log").open(
                "w"
            ) as log:
                subprocess.run(
                    job["command"],
                    env=environment(runtime),
                    check=True,
                    stdout=log,
                    stderr=log,
                )
            report = json.loads((Path(job["output"]) / "summary.json").read_text())
            validate_job(job, report, manifest)
            job["status"] = "PASS"
            write(args.output / "matrix.json", manifest)
        require(
            {path: sha(path) for path in frozen} == frozen,
            "runtime source changed during matrix",
        )
        require(
            sha(args.inputs) == manifest["inputs_sha256"], "inputs manifest changed"
        )
        require(
            sha(manifest["native_library"]["path"])
            == manifest["native_library"]["sha256"],
            "native library changed",
        )
        manifest["status"] = "PASS"
        write(args.output / "matrix.json", manifest)
        # A failed completeness/ID check is a failed run, even when every
        # server exited successfully. Do not leave a misleading PASS manifest.
        summarize(args.output)
    except BaseException as error:
        manifest.update(status="FAIL", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write(args.output / "matrix.json", manifest)
    print(f"PASS {args.output / 'matrix-summary.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=tuple(GROUPS), default="hot")
    parser.add_argument(
        "--baseline", type=Path, default=ROOT.parent / "worktrees/scheme3-perf-baseline"
    )
    parser.add_argument(
        "--inputs", type=Path, default=ROOT / "artifacts/t04e/inputs/inputs.json"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preflight-root", type=Path)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    if args.preflight_root:
        preflight(args.preflight_root, args.output)
    elif args.summarize_only:
        summarize(args.output.resolve())
    else:
        run(args)
