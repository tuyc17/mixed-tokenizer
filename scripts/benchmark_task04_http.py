"""Isolated CPU HTTP timings for T04, with per-token SSE observations.

Each domain/concurrency starts a fresh real vLLM service. Cold cases have unique
pre-registered sources and handles; hot cases are warmed explicitly. Timing
contains no native/mixed mask oracle. Results retain token event counts, queue
histogram deltas, process-tree CPU/RSS and probe cost, not just final averages.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import re
import statistics
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

import psutil
import run_task03_e2e as legacy
from benchmark_task03_rule_cache import actual_native_library
from benchmark_task03_validation import percentile
from benchmark_task04_pipeline import context, sha, write
from run_task02_e2e import free_port, request_json, server

from mixed_tokenizer.codec import canonical_json
from mixed_tokenizer.frontend import (
    TrustedFrontend,
    TrustedOutputDecoder,
    serialize_envelope,
)
from mixed_tokenizer.service import service_command, service_environment
from mixed_tokenizer.transport import carrier_to_bytes


def metrics(url):
    with urllib.request.urlopen(url + "/metrics", timeout=30) as response:
        text = response.read().decode()
    result = {}
    for line in text.splitlines():
        match = re.match(
            r"^(vllm:[a-zA-Z0-9_:]+)(?:\{[^\n]*\})?\s+([0-9.eE+\-]+)$", line
        )
        if match:
            key, value = match.groups()
            result[key] = result.get(key, 0.0) + float(value)
    return result


def process_tree(pid):
    parent = psutil.Process(pid)
    rows = []
    for process in [parent, *parent.children(recursive=True)]:
        try:
            cpu = process.cpu_times()
            rows.append(
                {
                    "pid": process.pid,
                    "rss": process.memory_info().rss,
                    "cpu_s": cpu.user + cpu.system,
                }
            )
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return rows


class Probe:
    """Read-only diagnostics; observation cost is retained and reported."""

    def __init__(self, url, pid):
        self.url, self.pid = url, pid
        self.stop = threading.Event()
        self.samples = []
        self.errors = []
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        while not self.stop.is_set():
            start = time.perf_counter()
            try:
                values = metrics(self.url)
                processes = process_tree(self.pid)
                self.samples.append(
                    {
                        "at": start,
                        "probe_ms": (time.perf_counter() - start) * 1000,
                        "running": values.get("vllm:num_requests_running", 0),
                        "waiting": values.get("vllm:num_requests_waiting", 0),
                        "processes": processes,
                    }
                )
            except Exception as error:  # noqa: BLE001 -- diagnostic failures are retained, never suppress request failures
                self.errors.append(type(error).__name__)
            self.stop.wait(0.05)


def completion(url, prompt, *, item, mixed, mapping, max_tokens=16, frontend=None):
    # The optional supplement starts before each trusted prompt conversion.
    # Its elapsed offset comes from this same request, rather than adding a
    # separately measured mean to HTTP TTFT. The main matrix excludes this work.
    trusted_start = time.perf_counter() if frontend is not None else None
    preparation_ms = None
    if frontend is not None:
        assert mixed
        prompt = serialize_envelope(frontend.prepare_text(prompt))
        preparation_ms = (time.perf_counter() - trusted_start) * 1000
    structured = None
    if item:
        structured = (
            {"serialized_grammar_handle": item["handle"]}
            if mixed
            else {{"ebnf": "grammar", "regex": "regex"}[item["kind"]]: item["source"]}
        )
    payload = {
        "model": "mixed-tiny",
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "seed": 19,
        "skip_special_tokens": False,
        "ignore_eos": item is None,
        "stream": True,
        "return_token_ids": True,
    }
    if structured:
        payload["structured_outputs"] = structured
    body = canonical_json(payload)
    request = urllib.request.Request(
        url + "/v1/completions", data=body, headers={"Content-Type": "application/json"}
    )
    decoder = TrustedOutputDecoder(mapping) if mixed else None
    events = []
    ids = []
    texts = []
    first_visible = None
    prompt_ids = None
    finish = None
    done = False
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=240) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            now = time.perf_counter()
            if line.strip() == b"data: [DONE]":
                done = True
                break
            part = json.loads(line[6:])
            if "error" in part:
                raise RuntimeError(part["error"])
            if not part.get("choices"):
                continue
            choice = part["choices"][0]
            chunk_ids = choice.get("token_ids") or []
            if chunk_ids:
                events.append(
                    {"elapsed_ms": (now - start) * 1000, "token_count": len(chunk_ids)}
                )
                ids.extend(chunk_ids)
            text = choice.get("text", "")
            restored = decoder.feed_bytes(carrier_to_bytes(text)) if mixed else text
            if restored and first_visible is None:
                first_visible = (time.perf_counter() - start) * 1000
            texts.append(restored)
            prompt_ids = choice.get("prompt_token_ids") or prompt_ids
            finish = choice.get("finish_reason") or finish
    if decoder:
        tail = decoder.finish()
        texts.append(tail)
        if tail and first_visible is None:
            first_visible = (time.perf_counter() - start) * 1000
    end = time.perf_counter()
    if not done or not finish or not ids:
        raise AssertionError("incomplete or empty real SSE result")
    text = "".join(texts)
    token_count = len(ids)
    # Multiple IDs can arrive in one transport event. Do not invent individual
    # arrival times: use token counts and report batching separately.
    tpot = (
        (events[-1]["elapsed_ms"] - events[0]["elapsed_ms"]) / (token_count - 1)
        if token_count > 1
        else None
    )
    schema_complete = None
    if item:
        if item["name"] == "long":
            assert token_count == 1000 and text == "0" * 1000 and finish == "length"
            schema_complete = False
        else:
            prefix = (
                "HOT:"
                if item["name"] == "hot"
                else f"P{int(item['name'].split('_')[1]):03}:"
            )
            assert text in (prefix + "ok", prefix + "no") and finish == "stop", (
                item["name"],
                text,
                finish,
            )
            schema_complete = True
    result = {
        "latency_ms": (end - start) * 1000,
        "TTFT_token_event_ms": events[0]["elapsed_ms"],
        "TTFT_visible_character_ms": first_visible,
        "TPOT_ms": tpot,
        "token_count": token_count,
        "event_count": len(events),
        "multi_token_events": sum(e["token_count"] > 1 for e in events),
        "token_events": events,
        "output_ids": ids,
        "prompt_tokens": len(prompt_ids or []),
        "finish_reason": finish,
        "schema_complete": schema_complete,
        "request_bytes": len(body),
        "output_text_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    if trusted_start is not None:
        dispatch_offset_ms = (start - trusted_start) * 1000
        result.update(
            trusted_input_preparation_ms=preparation_ms,
            trusted_start_to_HTTP_dispatch_ms=dispatch_offset_ms,
            trusted_e2e_TTFT_token_event_ms=dispatch_offset_ms
            + result["TTFT_token_event_ms"],
            trusted_e2e_TTFT_visible_character_ms=(
                dispatch_offset_ms + first_visible
                if first_visible is not None
                else None
            ),
            trusted_e2e_latency_ms=(end - trusted_start) * 1000,
        )
    return result


def run_batch(
    url,
    pid,
    submitted,
    items,
    mixed,
    mapping,
    max_tokens,
    concurrency,
    *,
    probe_enabled=True,
    frontend=None,
):
    """Always release the read-only probe, including HTTP/validation failures."""
    probe = Probe(url, pid)
    if probe_enabled:
        probe.thread.start()
    start = time.perf_counter()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [
                pool.submit(
                    completion,
                    url,
                    submitted,
                    item=item,
                    mixed=mixed,
                    mapping=mapping,
                    max_tokens=max_tokens,
                    frontend=frontend,
                )
                for item in items
            ]
            rows = [future.result() for future in futures]
        elapsed = time.perf_counter() - start
    finally:
        probe.stop.set()
        if probe_enabled:
            probe.thread.join(40)
    return rows, elapsed, probe


def aggregate(rows, seconds):
    def describe(key):
        values = [r[key] for r in rows if r[key] is not None]
        return (
            {
                "n": len(values),
                "mean": statistics.mean(values),
                "median": statistics.median(values),
                "p95_diagnostic": percentile(values, 0.95),
                "min": min(values),
                "max": max(values),
            }
            if values
            else None
        )

    return {
        "requests": len(rows),
        "elapsed_s": seconds,
        "token_per_s": sum(r["token_count"] for r in rows) / seconds,
        "finished_request_per_s": len(rows) / seconds,
        "complete_schema_per_s": sum(r["schema_complete"] is True for r in rows)
        / seconds,
        **{
            key: describe(key)
            for key in (
                "TTFT_token_event_ms",
                "TTFT_visible_character_ms",
                "TPOT_ms",
                "latency_ms",
            )
        },
    }


def run(args):
    import xgrammar  # noqa: F401 -- load the real library before attestation

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    inputs = json.loads(args.inputs.read_text())
    base = inputs["base"]
    legacy._XGRAMMAR_PATCH |= {
        "cpp/grammar_functor.cc",
        "cpp/grammar_functor.h",
        "cpp/support/container.h",
    }
    report = {
        "status": "RUNNING",
        "engine": legacy.engine_evidence(),
        "actual_library": actual_native_library(),
        "source_sha256": {
            str(p): sha(p)
            for p in [
                Path(__file__),
                ROOT / "scripts/benchmark_task04_pipeline.py",
                *sorted((ROOT / "src/mixed_tokenizer").glob("*.py")),
            ]
        },
        "inputs_sha256": sha(args.inputs),
        "scoped_to": "CPU synchronized centralized model; no 910B or distributed inference conclusion",
        "clock": "perf_counter; client local to service",
        "oracle_in_timing": False,
        "trusted_input_preparation_in_HTTP_TTFT": False,
        "metrics_RSS_probe_interval_s": 0.05,
        "services": [],
        "probe_calibration": [],
        "trusted_frontend_end_to_end": [],
        "prefix_caching": False,
        "compiler_policies": {
            "native": "default 8 threads; native caches enabled",
            "mixed": "8 threads; native rule cache disabled; complete handle LRU enabled",
        },
        "cold_schema_definition": "new complete-schema key/handle after service initialization; native cross-rule reuse may still occur",
        "phases": [],
        "loadavg_start": os.getloadavg(),
    }
    persist = lambda: write(output / "http.json", report)
    persist()
    contexts = {}
    for profile in ("P4", "P6"):
        _, ctx = context(base, profile)
        _, mixed, mapping, _, _ = ctx
        frontend = TrustedFrontend(
            Path(base["source_dir"]),
            mapping,
            profile_id=mixed.profile_id,
            artifact_digest=mixed.artifact_digest,
            permutation_commitment=mixed.permutation_commitment,
        )
        contexts[profile] = (frontend, mapping)
    try:
        for domain in ("native", "P4", "P6"):
            profile = "P4" if domain == "native" else domain
            frontend, mapping = contexts[profile]
            for concurrency in (1, 4):
                config = inputs["profiles"][profile]
                mixed = domain != "native"
                port = free_port()
                env = service_environment()
                env.update(
                    MIXED_GRAMMAR_DIRECTORY=config["grammar_directory"],
                    MIXED_GRAMMAR_MAX_THREADS="8",
                    MIXED_GRAMMAR_RULE_CACHE="0",
                    MIXED_GRAMMAR_DEBUG_VALIDATION="0",
                    MIXED_GRAMMAR_CACHE_DIAGNOSTICS="0",
                    DYLD_PRINT_LIBRARIES="1",
                )
                if mixed:
                    env.pop("MIXED_GRAMMAR_REFERENCE", None)
                    command = service_command(
                        Path(config["deployment"]),
                        port,
                        max_model_len=8192,
                        max_num_batched_tokens=512,
                        max_num_seqs=4,
                    )
                else:
                    # Performance baseline uses native defaults (8 threads,
                    # cache enabled). The 1-thread/cache-off reference switch
                    # belongs to correctness replay, not a hot-cache baseline.
                    env.pop("MIXED_GRAMMAR_REFERENCE", None)
                    command = legacy._native_command(base["native_model"], port)
                    command[command.index("--max-model-len") + 1] = "8192"
                command = legacy._structured_config(command)
                command.append("--no-enable-prefix-caching")
                log = output / f"{domain}-c{concurrency}.log"
                service_row = {
                    "domain": domain,
                    "concurrency": concurrency,
                    "command": command,
                    "log": str(log),
                }
                report["services"].append(service_row)
                print(
                    f"START performance {domain} concurrency={concurrency}", flush=True
                )
                launch_started = time.perf_counter()
                with server(command, env, log) as (url, pid):
                    assert (
                        request_json(url, "/v1/models")["data"][0]["max_model_len"]
                        == 8192
                    )
                    service_row["pid"] = pid
                    service_row["startup_to_ready_ms"] = (
                        time.perf_counter() - launch_started
                    ) * 1000
                    initial_prompt = (
                        serialize_envelope(frontend.prepare_text(" a" * 64))
                        if mixed
                        else " a" * 64
                    )
                    hot_item = next(r for r in inputs["http"] if r["name"] == "hot")
                    hot_item = hot_item | {"handle": hot_item["handles"][profile]}
                    service_row[
                        "first_grammar_request_including_profile_initialization"
                    ] = completion(
                        url, initial_prompt, item=hot_item, mixed=mixed, mapping=mapping
                    )
                    batches = 3 if domain != "P6" else 1
                    for mode in (
                        "cold_schema",
                        "hot_handle",
                        "unconstrained",
                        "long1000",
                    ):
                        count = 20 if mode != "long1000" else max(3, concurrency)
                        actual_batches = batches if mode != "long1000" else 1
                        prompt = " a" * (3500 if mode == "long1000" else 64)
                        prep_start = time.perf_counter()
                        submitted = (
                            serialize_envelope(frontend.prepare_text(prompt))
                            if mixed
                            else prompt
                        )
                        prep_ms = (time.perf_counter() - prep_start) * 1000

                        def item_for(index, mode=mode, profile=profile):
                            item = (
                                inputs["http"][index]
                                if mode == "cold_schema"
                                else next(
                                    r
                                    for r in inputs["http"]
                                    if r["name"]
                                    == ("long" if mode == "long1000" else "hot")
                                )
                            )
                            return (
                                item | {"handle": item["handles"][profile]}
                                if mode != "unconstrained"
                                else None
                            )

                        if mode == "hot_handle":
                            completion(
                                url,
                                submitted,
                                item=item_for(0),
                                mixed=mixed,
                                mapping=mapping,
                            )
                        for batch in range(actual_batches):
                            before = metrics(url)
                            before_processes = process_tree(pid)
                            rows, elapsed, probe = run_batch(
                                url,
                                pid,
                                submitted,
                                [item_for(batch * count + i) for i in range(count)],
                                mixed,
                                mapping,
                                1000
                                if mode == "long1000"
                                else (32 if mode == "unconstrained" else 16),
                                concurrency,
                            )
                            after = metrics(url)
                            after_processes = process_tree(pid)
                            assert all(
                                r["prompt_tokens"]
                                == (3500 if mode == "long1000" else 64)
                                for r in rows
                            )
                            phase = {
                                "domain": domain,
                                "concurrency": concurrency,
                                "mode": mode,
                                "batch": batch,
                                "input_prepare_ms_one_shared_prompt": prep_ms,
                                "samples": rows,
                                "summary": aggregate(rows, elapsed),
                                "histogram_deltas": {
                                    k: after.get(k, 0) - v
                                    for k, v in before.items()
                                    if k.endswith(("_sum", "_count"))
                                    and any(
                                        t in k
                                        for t in (
                                            "queue",
                                            "prefill",
                                            "decode",
                                            "first_token",
                                            "e2e",
                                            "inference",
                                            "it_token",
                                        )
                                    )
                                },
                                "processes_before": before_processes,
                                "processes_after": after_processes,
                                "probe_samples": probe.samples,
                                "probe_errors": probe.errors,
                                "observed_running_peak": max(
                                    (r["running"] for r in probe.samples), default=0
                                ),
                                "observed_waiting_peak": max(
                                    (r["waiting"] for r in probe.samples), default=0
                                ),
                                "observed_tree_RSS_peak_bytes": max(
                                    (
                                        sum(p["rss"] for p in r["processes"])
                                        for r in probe.samples
                                    ),
                                    default=0,
                                ),
                                "probe_total_ms": sum(
                                    r["probe_ms"] for r in probe.samples
                                ),
                            }
                            report["phases"].append(phase)
                            persist()
                            print(
                                f"{domain} c{concurrency} {mode} batch={batch} TTFTmean={phase['summary']['TTFT_token_event_ms']['mean']:.3f}ms",
                                flush=True,
                            )
                    if domain == "P4":
                        # Keep real per-request trusted preparation outside the
                        # primary HTTP-only comparison, and retain both clocks.
                        for prep_mode, prep_count, prep_length, prep_tokens in (
                            ("hot_handle", 20, 64, 16),
                            ("long1000", max(3, concurrency), 3500, 1000),
                        ):
                            prep_item = next(
                                r
                                for r in inputs["http"]
                                if r["name"]
                                == ("long" if prep_mode == "long1000" else "hot")
                            )
                            prep_item = prep_item | {
                                "handle": prep_item["handles"][profile]
                            }
                            rows, elapsed, _ = run_batch(
                                url,
                                pid,
                                " a" * prep_length,
                                [prep_item] * prep_count,
                                mixed,
                                mapping,
                                prep_tokens,
                                concurrency,
                                probe_enabled=False,
                                frontend=frontend,
                            )
                            assert all(r["prompt_tokens"] == prep_length for r in rows)
                            report["trusted_frontend_end_to_end"].append(
                                {
                                    "domain": domain,
                                    "concurrency": concurrency,
                                    "mode": prep_mode,
                                    "samples": rows,
                                    "summary_HTTP_clock": aggregate(rows, elapsed),
                                    "scope": "per-request prompt conversion + envelope/request serialization + HTTP + output restoration; initialized trusted frontend; excludes Grammar preparation and service startup",
                                }
                            )
                        persist()
                    if domain != "P6":
                        # Small paired observations disclose probe perturbation;
                        # they are diagnostic samples, not a causal estimator.
                        for cal_mode, cal_item in (
                            ("hot_handle", hot_item),
                            ("unconstrained", None),
                        ):
                            completion(
                                url,
                                initial_prompt,
                                item=cal_item,
                                mixed=mixed,
                                mapping=mapping,
                            )
                            for enabled in (
                                (False, True) if concurrency == 1 else (True, False)
                            ):
                                rows, elapsed, probe = run_batch(
                                    url,
                                    pid,
                                    initial_prompt,
                                    [cal_item] * 8,
                                    mixed,
                                    mapping,
                                    16 if cal_item else 32,
                                    concurrency,
                                    probe_enabled=enabled,
                                )
                                report["probe_calibration"].append(
                                    {
                                        "domain": domain,
                                        "concurrency": concurrency,
                                        "mode": cal_mode,
                                        "probe_enabled": enabled,
                                        "samples": rows,
                                        "summary": aggregate(rows, elapsed),
                                        "probe_total_ms": sum(
                                            r["probe_ms"] for r in probe.samples
                                        ),
                                    }
                                )
                        persist()
                loads = [
                    line
                    for line in log.read_text(errors="replace").splitlines()
                    if re.search(
                        r"dyld\[\d+\]: <[A-Fa-f0-9-]+> .+libxgrammar_bindings\.dylib\s*$",
                        line,
                    )
                ]
                assert loads and all(
                    report["actual_library"]["path"] in line for line in loads
                )
                service_row["actual_library_verified"] = True
                service_row["status"] = "PASS"
                persist()
        assert all(sha(p) == h for p, h in report["source_sha256"].items())
        report.update(status="PASS", loadavg_end=os.getloadavg())
    except BaseException as error:
        report.update(status="FAIL", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        persist()
    with (output / "request_samples.csv").open("w") as stream:
        fields = [
            "domain",
            "concurrency",
            "mode",
            "batch",
            "TTFT_token_event_ms",
            "TTFT_visible_character_ms",
            "TPOT_ms",
            "latency_ms",
            "token_count",
            "prompt_tokens",
            "schema_complete",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for phase in report["phases"]:
            for row in phase["samples"]:
                writer.writerow({k: phase.get(k, row.get(k)) for k in fields})
    print("PASS: HTTP timing matrix", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs", type=Path, default=ROOT / "artifacts/t04e/inputs/inputs.json"
    )
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args())
