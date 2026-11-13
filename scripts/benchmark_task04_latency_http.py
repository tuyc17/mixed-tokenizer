"""Controlled T04 latency follow-up: fixed Grammar, length, load and cache state.

Historical measurements remain immutable. The main run uses ABBA service order
without in-request diagnostic hooks. A separate instrumented run reports call
counts and nested timings, never treating overlapping CPU spans as TTFT shares.
All requests use real vLLM and the unchanged model/tokenizer/Grammar artifacts.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "tests")]

import run_task03_e2e as legacy
from benchmark_task03_rule_cache import actual_native_library
from benchmark_task04_http import metrics
from benchmark_task04_pipeline import context
from run_task02_e2e import free_port, server

from mixed_tokenizer.codec import canonical_json
from mixed_tokenizer.frontend import (
    TrustedFrontend,
    TrustedOutputDecoder,
    serialize_envelope,
)
from mixed_tokenizer.service import service_command, service_environment
from mixed_tokenizer.transport import carrier_to_bytes


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def read_probe(directory):
    totals = defaultdict(lambda: defaultdict(int))
    processes = []
    for path in directory.glob("trace-*.json"):
        record = json.loads(path.read_text())
        if record.get("error"):
            raise RuntimeError(record["error"])
        processes.append(record)
        for label, values in record["stats"].items():
            for key in ("count", "inclusive_ns", "exclusive_ns"):
                totals[label][key] += values.get(key, 0)
    errors = list(directory.glob("error*"))
    if errors:
        raise RuntimeError(f"profiling initialization failed: {errors}")
    return {"stats": dict(totals), "processes": processes}


def subtract_probe(after, before):
    result = {}
    for label, values in after["stats"].items():
        row = {
            k: v - before["stats"].get(label, {}).get(k, 0) for k, v in values.items()
        }
        if row["count"]:
            assert all(v >= 0 for v in row.values()), (label, row)
            result[label] = row
    return result


def request_once(url, *, length, output_tokens, item, frontend, mapping, mixed):
    # All clocks belong to this request. Executor admission before this point
    # is not counted; concurrent preparation after this point is counted.
    overall_start = time.perf_counter()
    plain = " a" * length
    submitted = serialize_envelope(frontend.prepare_text(plain)) if mixed else plain
    prepared = time.perf_counter()
    schema = (
        {"serialized_grammar_handle": item["handles"]["P4"]}
        if mixed
        else {{"ebnf": "grammar", "regex": "regex"}[item["kind"]]: item["source"]}
    )
    body = canonical_json(
        {
            "model": "mixed-tiny",
            "prompt": submitted,
            "max_tokens": output_tokens,
            "temperature": 0,
            "seed": 19,
            "skip_special_tokens": False,
            "stream": True,
            "return_token_ids": True,
            "structured_outputs": schema,
        }
    )
    request = urllib.request.Request(
        url + "/v1/completions", data=body, headers={"Content-Type": "application/json"}
    )
    decoder = TrustedOutputDecoder(mapping) if mixed else None
    ids, text, events = [], [], []
    first_visible = None
    parse_ns = restore_ns = 0
    prompt_ids = None
    finish = None
    done = False
    dispatch = time.perf_counter()
    with urllib.request.urlopen(request, timeout=240) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            arrived = time.perf_counter()
            if line.strip() == b"data: [DONE]":
                done = True
                break
            started = time.perf_counter_ns()
            payload = json.loads(line[6:])
            parse_ns += time.perf_counter_ns() - started
            if "error" in payload:
                raise RuntimeError(payload["error"])
            if not payload.get("choices"):
                continue
            choice = payload["choices"][0]
            new_ids = choice.get("token_ids") or []
            if new_ids:
                ids.extend(new_ids)
                events.append(
                    {"at_ms": (arrived - dispatch) * 1000, "tokens": len(new_ids)}
                )
            started = time.perf_counter_ns()
            chunk = choice.get("text", "")
            restored = decoder.feed_bytes(carrier_to_bytes(chunk)) if mixed else chunk
            restore_ns += time.perf_counter_ns() - started
            text.append(restored)
            if restored and first_visible is None:
                first_visible = time.perf_counter()
            prompt_ids = choice.get("prompt_token_ids") or prompt_ids
            finish = choice.get("finish_reason") or finish
    if decoder:
        started = time.perf_counter_ns()
        tail = decoder.finish()
        restore_ns += time.perf_counter_ns() - started
        text.append(tail)
        if tail and first_visible is None:
            first_visible = time.perf_counter()
    end = time.perf_counter()
    assert done and finish and ids and len(prompt_ids) == length
    output = "".join(text)
    if item["name"] == "long":
        assert ids == [15] * output_tokens and output == "0" * output_tokens
        assert finish == "length"
    else:
        prefix = f"P{int(item['name'].split('_')[1]):03}:"
        assert output in (prefix + "ok", prefix + "no") and finish == "stop"
    return {
        "length": length,
        "output_tokens": len(ids),
        "budget": output_tokens,
        "input_preparation_ms": (prepared - overall_start) * 1000,
        "request_setup_ms": (dispatch - prepared) * 1000,
        "HTTP_TTFT_ms": events[0]["at_ms"],
        "trusted_TTFT_ms": (dispatch - overall_start) * 1000 + events[0]["at_ms"],
        "trusted_first_visible_ms": (first_visible - overall_start) * 1000,
        "HTTP_latency_ms": (end - dispatch) * 1000,
        "TPOT_ms": (
            (events[-1]["at_ms"] - events[0]["at_ms"]) / (len(ids) - 1)
            if len(ids) > 1
            else None
        ),
        "client_SSE_json_ms": parse_ns / 1e6,
        "client_restore_ms": restore_ns / 1e6,
        "request_bytes": len(body),
        "envelope_chars": len(submitted),
        "token_events": events,
        "output_ids": ids,
        "prompt_ID_sha256": sha_bytes(canonical_json(prompt_ids)),
        "finish_reason": finish,
        "schema_complete": finish == "stop",
    }


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def run(args):
    import xgrammar  # noqa: F401 -- actual library attestation

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    inputs = json.loads(args.inputs.read_text())
    base, config = inputs["base"], inputs["profiles"]["P4"]
    _, (_, mixed_tokenizer, mapping, _, _) = context(base, "P4")
    frontend = TrustedFrontend(
        Path(base["source_dir"]),
        mapping,
        profile_id=mixed_tokenizer.profile_id,
        artifact_digest=mixed_tokenizer.artifact_digest,
        permutation_commitment=mixed_tokenizer.permutation_commitment,
    )
    long = next(item for item in inputs["http"] if item["name"] == "long")
    legacy._XGRAMMAR_PATCH |= {
        "cpp/grammar_functor.cc",
        "cpp/grammar_functor.h",
        "cpp/support/container.h",
    }
    tracked = [Path(__file__), *sorted((ROOT / "src/mixed_tokenizer").glob("*.py"))]
    if args.instrumented:
        tracked += [
            ROOT / "scripts/t04_latency_probe.py",
            ROOT / "scripts/t04_latency_hooks/sitecustomize.py",
        ]
    report = {
        "status": "RUNNING",
        "instrumented": args.instrumented,
        "source_sha256": {str(p): sha(p) for p in tracked},
        "inputs_sha256": sha(args.inputs),
        "engine": legacy.engine_evidence(),
        "native_library": actual_native_library(),
        "services": [],
        "phases": [],
        "scope": "unchanged centralized CPU; fixed schema 0{1001}; exact 64/512/3500/7000 input IDs; explicit prewarming; no polling probe",
        "prefix_caching": False,
        "all_assertions_enabled": __debug__,
    }
    assert __debug__
    persist = lambda: write(output / "summary.json", report)
    persist()
    domains = (
        ["native", "P4"] if args.instrumented else ["native", "P4", "P4", "native"]
    )
    try:
        for service_index, domain in enumerate(domains):
            mixed = domain == "P4"
            port = free_port()
            env = service_environment()
            env.update(
                MIXED_GRAMMAR_DIRECTORY=config["grammar_directory"],
                MIXED_GRAMMAR_MAX_THREADS="8",
                MIXED_GRAMMAR_RULE_CACHE="0",
                MIXED_GRAMMAR_DEBUG_VALIDATION="0",
                MIXED_GRAMMAR_CACHE_DIAGNOSTICS="0",
            )
            env.pop("MIXED_GRAMMAR_REFERENCE", None)
            traces = output / f"trace-{service_index}-{domain}"
            if args.instrumented:
                traces.mkdir()
                env["T04_LATENCY_TRACE_DIR"] = str(traces)
                env["PYTHONPATH"] = (
                    str(ROOT / "scripts/t04_latency_hooks")
                    + os.pathsep
                    + str(ROOT / "scripts")
                    + os.pathsep
                    + env["PYTHONPATH"]
                )
            else:
                env.pop("T04_LATENCY_TRACE_DIR", None)
            if mixed:
                command = service_command(
                    Path(config["deployment"]),
                    port,
                    max_model_len=8192,
                    max_num_batched_tokens=512,
                    max_num_seqs=4,
                )
            else:
                command = legacy._native_command(base["native_model"], port)
                command[command.index("--max-model-len") + 1] = "8192"
            command = legacy._structured_config(command)
            command.append("--no-enable-prefix-caching")
            log = output / f"service-{service_index}-{domain}.log"
            service_record = {
                "index": service_index,
                "domain": domain,
                "command": command,
                "log": str(log),
            }
            report["services"].append(service_record)
            print(
                f"START {service_index} {domain} instrumented={args.instrumented}",
                flush=True,
            )
            with server(command, env, log) as (url, pid):
                service_record["pid"] = pid
                # Initialize both model and Grammar before any measured hot cell.
                for _ in range(2):
                    request_once(
                        url,
                        length=64,
                        output_tokens=1,
                        item=long,
                        frontend=frontend,
                        mapping=mapping,
                        mixed=mixed,
                    )

                def batch(
                    mode,
                    length,
                    concurrency,
                    budget,
                    items,
                    batch_id,
                    *,
                    traces=traces,
                    mixed=mixed,
                    service_index=service_index,
                    domain=domain,
                    url=url,
                ):
                    if args.instrumented:
                        time.sleep(
                            0.3
                        )  # outside all sample clocks; await cumulative trace flush
                    before = metrics(url)
                    before_trace = read_probe(traces) if args.instrumented else None
                    started = time.perf_counter()
                    with concurrent.futures.ThreadPoolExecutor(
                        max_workers=concurrency
                    ) as pool:
                        rows = list(
                            pool.map(
                                lambda item: request_once(
                                    url,
                                    length=length,
                                    output_tokens=budget,
                                    item=item,
                                    frontend=frontend,
                                    mapping=mapping,
                                    mixed=mixed,
                                ),
                                items,
                            )
                        )
                    elapsed = time.perf_counter() - started
                    time.sleep(
                        0.3
                    )  # stats and trace synchronization, excluded from throughput
                    after = metrics(url)
                    phase = {
                        "service": service_index,
                        "domain": domain,
                        "mode": mode,
                        "length": length,
                        "concurrency": concurrency,
                        "budget": budget,
                        "batch": batch_id,
                        "samples": rows,
                        "elapsed_s": elapsed,
                        "histogram_deltas": {
                            key: value - before.get(key, 0)
                            for key, value in after.items()
                            if key.endswith(("_sum", "_count"))
                        },
                    }
                    if args.instrumented:
                        after_trace = read_probe(traces)
                        assert after_trace["processes"], (
                            "No actual probe process evidence"
                        )
                        phase["probe_delta"] = subtract_probe(after_trace, before_trace)
                    report["phases"].append(phase)
                    persist()
                    print(
                        f"{domain} {mode} L{length} c{concurrency} b{batch_id} meanTTFT={sum(r['HTTP_TTFT_ms'] for r in rows) / len(rows):.3f}",
                        flush=True,
                    )

                # Different prefix values have the same grammar shape and size;
                # sources/handles are first-seen in this service. They are not
                # compared with the fixed zero-language hot cells as a cache-only ablation.
                if args.instrumented:
                    for index, length in enumerate((64, 3500)):
                        batch(
                            "cold_schema",
                            length,
                            1,
                            16,
                            inputs["http"][index * 8 : index * 8 + 8],
                            0,
                        )
                lengths = (64, 3500) if args.instrumented else (64, 512, 3500, 7000)
                # Reverse traversal in the second ABBA pair to expose order effects.
                if service_index >= 2:
                    lengths = tuple(reversed(lengths))
                for length in lengths:
                    for concurrency in (1, 4):
                        # Cold matrix may evict long. Rewarm explicitly for every cell.
                        for _ in range(2):
                            request_once(
                                url,
                                length=length,
                                output_tokens=1,
                                item=long,
                                frontend=frontend,
                                mapping=mapping,
                                mixed=mixed,
                            )
                        for repetition in range(3 if args.instrumented else 5):
                            batch(
                                "hot_TTFT_one_token",
                                length,
                                concurrency,
                                1,
                                [long] * 4,
                                repetition,
                            )
                for length in (64, 3500):
                    for concurrency in (1, 4):
                        # Same schema and same actual generated IDs as TTFT cells.
                        request_once(
                            url,
                            length=length,
                            output_tokens=1,
                            item=long,
                            frontend=frontend,
                            mapping=mapping,
                            mixed=mixed,
                        )
                        batch(
                            "hot_decode_1000", length, concurrency, 1000, [long] * 4, 0
                        )
                service_record["status"] = "PASS"
                if args.instrumented:
                    time.sleep(0.3)
                    service_record["final_probe"] = read_probe(traces)
            persist()
        assert all(sha(p) == h for p, h in report["source_sha256"].items())
        report["status"] = "PASS"
    except BaseException as error:
        report.update(status="FAIL", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        persist()
    print("PASS latency follow-up", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs", type=Path, default=ROOT / "artifacts/t04e/inputs/inputs.json"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--instrumented", action="store_true")
    run(parser.parse_args())
