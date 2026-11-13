"""Native A -> pass-through BaseHTTPMiddleware B -> native A CPU control.

Only the B service adds the test middleware. Model, tokenizer, schema, request
path and sampler remain native and identical. Each cell explicitly prewarms the
same Grammar; four real requests then generate exactly 1000 ID-15 tokens. No
profiling hooks or periodic metrics probe run during a measured batch. Results
are local ABA observations, not the total cost of MixedRequestGuard or a target
device performance claim. Historical T04 measurements remain unchanged.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib.metadata
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "tests")]

import run_task03_e2e as legacy
from benchmark_task03_rule_cache import actual_native_library
from benchmark_task04_http import metrics
from benchmark_task04_latency_http import request_once, sha, write
from run_task02_e2e import free_port, request_json, server

from mixed_tokenizer.service import service_environment

CONTROL_CLASS = "t04_latency_controls.NativePassThroughBaseHTTPMiddleware"
CELLS = ((64, 1), (64, 4), (3500, 1), (3500, 4))


def _metric_mean_ms(deltas: dict, name: str, *, expected_count: int) -> float:
    """Reject stale/missing metric samples rather than returning a fake zero."""
    count = deltas[f"vllm:{name}_count"]
    if count != expected_count:
        raise AssertionError(f"{name}: expected {expected_count} observations, got {count}")
    return 1000 * deltas[f"vllm:{name}_sum"] / count


def _cell_summary(samples: list[dict], deltas: dict, elapsed_s: float) -> dict:
    decode_denominator = sum(row["output_tokens"] - 1 for row in samples)
    if decode_denominator != 4 * 999:
        raise AssertionError("control must execute four real 1000-token requests")
    decode_mean_ms = _metric_mean_ms(deltas, "request_decode_time_seconds", expected_count=4)
    return {
        "requests": len(samples),
        "HTTP_TTFT_mean_ms": statistics.mean(r["HTTP_TTFT_ms"] for r in samples),
        "HTTP_TPOT_mean_ms": statistics.mean(r["TPOT_ms"] for r in samples),
        "HTTP_latency_mean_ms": statistics.mean(r["HTTP_latency_ms"] for r in samples),
        "server_decode_TPOT_ms": decode_mean_ms / 999,
        "server_TTFT_mean_ms": _metric_mean_ms(deltas, "time_to_first_token_seconds", expected_count=4),
        "server_queue_mean_ms": _metric_mean_ms(deltas, "request_queue_time_seconds", expected_count=4),
        "server_prefill_mean_ms": _metric_mean_ms(deltas, "request_prefill_time_seconds", expected_count=4),
        "generated_token_per_s": sum(r["output_tokens"] for r in samples) / elapsed_s,
        "complete_schema_requests": 0,
        "complete_schema_per_s": 0,
    }


def _aba_comparisons(phases: list[dict]) -> list[dict]:
    """Keep both bracketing A values; no significance or full-guard inference."""
    rows = {(p["condition"], p["length"], p["concurrency"]): p for p in phases}
    comparisons = []
    for length, concurrency in CELLS:
        entry = {"length": length, "concurrency": concurrency}
        for field in ("HTTP_TTFT_mean_ms", "HTTP_TPOT_mean_ms", "server_decode_TPOT_ms"):
            a1 = rows[("A_before", length, concurrency)]["summary"][field]
            b = rows[("B_passthrough", length, concurrency)]["summary"][field]
            a2 = rows[("A_after", length, concurrency)]["summary"][field]
            baseline = (a1 + a2) / 2
            entry[field] = {"A_before": a1, "B_passthrough": b, "A_after": a2,
                            "A_bracket_mean": baseline,
                            "B_minus_A_bracket_mean": b - baseline,
                            "B_vs_A_bracket_percent": 100 * (b / baseline - 1),
                            "A_after_vs_A_before_percent": 100 * (a2 / a1 - 1)}
        comparisons.append(entry)
    return comparisons


def run(args) -> None:
    if not __debug__:
        raise RuntimeError("this diagnostic requires Python assertions")
    # Attest the same library as the real service; no altered compiler build.
    import xgrammar  # noqa: F401 -- triggers actual library loading for attestation

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    inputs = json.loads(args.inputs.read_text())
    if inputs.get("status") != "PASS":
        raise ValueError("inputs must be the completed T04-E preparation manifest")
    base = inputs["base"]
    long = next(item for item in inputs["http"] if item["name"] == "long")
    assert long["kind"] == "regex" and long["source"] == "0{1001}"
    legacy._XGRAMMAR_PATCH |= {
        "cpp/grammar_functor.cc", "cpp/grammar_functor.h", "cpp/support/container.h",
    }
    sources = [Path(__file__), ROOT / "scripts/t04_latency_controls.py",
               ROOT / "scripts/benchmark_task04_latency_http.py",
               ROOT / "scripts/benchmark_task04_http.py",
               ROOT / "scripts/run_task03_e2e.py", ROOT / "scripts/run_task02_e2e.py",
               ROOT / "src/mixed_tokenizer/service.py"]
    model = Path(base["native_model"])
    report = {
        "status": "RUNNING", "experiment": "native ABA BaseHTTPMiddleware control",
        "source_sha256": {str(p): sha(p) for p in sources},
        "inputs_sha256": sha(args.inputs), "engine": legacy.engine_evidence(),
        "native_library": actual_native_library(),
        "model_files_sha256": {name: sha(model / name) for name in (
            "config.json", "generation_config.json", "model.safetensors")},
        "middleware_versions": {name: importlib.metadata.version(name) for name in ("starlette", "anyio")},
        "order": ["A_before", "B_passthrough", "A_after"],
        "schema": {"kind": "regex", "source": "0{1001}"},
        "prefix_caching": False, "profiling_hooks": False,
        "periodic_metrics_probe": False,
        "model_max_length": 8192, "max_num_batched_tokens": 512, "max_num_seqs": 4,
        "compiler_policy": "native defaults; hot Grammar explicitly prewarmed per cell",
        "scope": "local CPU, synchronous engine, native tokenizer and one-layer random model",
        "not_measured": "full MixedRequestGuard validation/body parsing, mixed tokenizer, target device, network split",
        "clock_notes": {
            "HTTP_TPOT": "first-to-last token-event span divided by actual output token count minus one",
            "server_decode_TPOT": "finished-request decode histogram sum divided by sum of output token counts minus one; includes scheduling intervals",
            "metrics_collection": "before/after only; 300ms synchronization outside elapsed time; no background probe",
            "statistical_boundary": "one batch of four per cell, two bracketing A services; descriptive ratios, no confidence interval",
        },
        "services": [], "warmups": [], "phases": [],
    }
    persist = lambda: write(output / "summary.json", report)
    persist()
    try:
        for index, condition in enumerate(report["order"]):
            env = service_environment()
            for name in ("T04_LATENCY_TRACE_DIR", "MIXED_GRAMMAR_REFERENCE"):
                env.pop(name, None)
            # Explicitly remove the test bootstrap even if the parent shell
            # previously ran an instrumented command; B imports only controls.
            env["PYTHONPATH"] = os.pathsep.join([
                str(ROOT / "scripts"),
                *(p for p in env.get("PYTHONPATH", "").split(os.pathsep)
                  if p and Path(p).resolve() != ROOT / "scripts/t04_latency_hooks"),
            ])
            env["DYLD_PRINT_LIBRARIES"] = "1"
            command = legacy._native_command(str(model), free_port())
            command[command.index("--max-model-len") + 1] = "8192"
            command = legacy._structured_config(command)
            command.append("--no-enable-prefix-caching")
            if condition == "B_passthrough":
                command.extend(["--middleware", CONTROL_CLASS])
            log = output / f"service-{index}-{condition}.log"
            service_row = {"index": index, "condition": condition, "command": command,
                           "log": str(log), "extra_middleware": CONTROL_CLASS if index == 1 else None}
            report["services"].append(service_row)
            print(f"START {condition}", flush=True)
            started = time.perf_counter()
            with server(command, env, log) as (url, pid):
                service_row.update(pid=pid, startup_to_ready_ms=(time.perf_counter() - started) * 1000)
                assert request_json(url, "/v1/models")["data"][0]["max_model_len"] == 8192
                for length, concurrency in CELLS:
                    # Prewarm the exact schema and prompt length outside all
                    # measured batch clocks; preserve the actual warmup result.
                    warm = request_once(url, length=length, output_tokens=1, item=long,
                                        frontend=None, mapping=None, mixed=False)
                    report["warmups"].append({"condition": condition, "length": length,
                                              "concurrency": concurrency, "sample": warm})
                    time.sleep(0.3)
                    before = metrics(url)
                    batch_started = time.perf_counter()
                    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                        futures = [pool.submit(request_once, url, length=length,
                                               output_tokens=1000, item=long,
                                               frontend=None, mapping=None, mixed=False)
                                   for _ in range(4)]
                        samples = [future.result() for future in futures]
                    elapsed = time.perf_counter() - batch_started
                    assert all(r["output_ids"] == [15] * 1000 and not r["schema_complete"] for r in samples)
                    time.sleep(0.3)
                    after = metrics(url)
                    deltas = {key: value - before.get(key, 0) for key, value in after.items()
                              if key.endswith(("_sum", "_count"))}
                    phase = {"service_index": index, "condition": condition, "length": length,
                             "concurrency": concurrency, "samples": samples, "elapsed_s": elapsed,
                             "histogram_deltas": deltas, "summary": _cell_summary(samples, deltas, elapsed)}
                    report["phases"].append(phase)
                    persist()
                    print(f"{condition} L{length} c{concurrency}: "
                          f"HTTP TPOT={phase['summary']['HTTP_TPOT_mean_ms']:.6f} ms; "
                          f"server decode TPOT={phase['summary']['server_decode_TPOT_ms']:.6f} ms", flush=True)
                service_row["status"] = "PASS"
            # A main-process import alone cannot attest the child service.
            library_path = report["native_library"]["path"]
            assert library_path in log.read_text(errors="replace"), "service library path missing in dyld evidence"
            service_row["actual_library_verified"] = True
            service_row["log_sha256"] = sha(log)
            persist()
        assert len(report["phases"]) == 12 and len(report["warmups"]) == 12
        # The same actual prompt IDs must be observed across A/B/A and loads.
        for length in (64, 3500):
            assert len({r["prompt_ID_sha256"] for p in report["phases"] if p["length"] == length
                        for r in p["samples"]}) == 1
        assert all(sha(Path(path)) == value for path, value in report["source_sha256"].items())
        assert all(sha(model / name) == value for name, value in report["model_files_sha256"].items())
        report["ABA_comparisons"] = _aba_comparisons(report["phases"])
        report["main_requests"] = 48
        report["actual_generated_tokens"] = 48000
        report["status"] = "PASS"
    except BaseException as error:
        report.update(status="FAIL", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        persist()
    print("PASS: native ABA pass-through middleware control", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT / "artifacts/t04e/inputs/inputs.json")
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
