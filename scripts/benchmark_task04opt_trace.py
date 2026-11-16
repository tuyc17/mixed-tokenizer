"""Real HTTP diagnostics with selectable, attested runtime and client preparation.

The test hook is never a production dependency. `prepared` constructs all bodies
before a barrier and measures HTTP alone; `inline` includes the historical client
workload, whose Python preparation may contend with other SSE reader threads.
Both modes separately report HTTP TTFT and trusted-end-to-end TTFT. Native and
mixed requests are checked against the same original prompt IDs and output IDs.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import sys
import threading
import time
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def load_runtime(root):
    """Select helpers from the same checkout; helpers themselves prepend src."""
    root = root.resolve()
    vendor = ROOT / "artifacts/t03/vendor"
    os.environ.setdefault("DYLD_LIBRARY_PATH", str(vendor / "xgrammar/build/install/platlib/xgrammar"))
    sys.path[:0] = [str(root / sub) for sub in ("src", "scripts", "tests")] + [
        str(vendor / "vllm"), str(vendor / "xgrammar/python")]
    # Import the selected checkout's legacy helper first: it establishes the
    # same checkout's src/tests paths before the remaining runtime imports.
    import run_task03_e2e as legacy
    from benchmark_task04_http import metrics
    from benchmark_task04_pipeline import context
    from run_task02_e2e import free_port, server
    from transformers import AutoTokenizer

    import mixed_tokenizer
    from mixed_tokenizer.codec import canonical_json
    from mixed_tokenizer.frontend import (
        TrustedFrontend,
        TrustedOutputDecoder,
        serialize_envelope,
    )
    from mixed_tokenizer.service import service_command, service_environment
    from mixed_tokenizer.transport import carrier_to_bytes

    actual = Path(mixed_tokenizer.__file__).resolve()
    assert actual.is_relative_to(root / "src"), (root, actual)
    assert Path(legacy.__file__).resolve().is_relative_to(root / "scripts")
    return {
        "legacy": legacy,
        "mixed_tokenizer": mixed_tokenizer,
        "context": context,
        "metrics": metrics,
        "free_port": free_port,
        "server": server,
        "canonical_json": canonical_json,
        "TrustedFrontend": TrustedFrontend,
        "TrustedOutputDecoder": TrustedOutputDecoder,
        "serialize_envelope": serialize_envelope,
        "service_command": service_command,
        "service_environment": service_environment,
        "carrier_to_bytes": carrier_to_bytes,
        "AutoTokenizer": AutoTokenizer,
    }


def prompt_text(tokenizer, length, pattern, serial):
    if pattern == "repeat":
        text = " a" * length
    else:
        if pattern == "natural":
            unit = "请检查这个 Python 函数并修复边界情况。\ndef calculate_total(items):\n    return sum(item.price for item in items)\nRun unit tests and explain the result.\n"
        else:
            unit = "".join(f"file_{serial}_{i:04x}.py value={i * 73471 + serial}; 检查唯一字段{i}。\n" for i in range(512))
        large = unit * (length // 20 + 2)
        low, high = 0, len(large)
        while low < high:
            middle = (low + high + 1) // 2
            if len(tokenizer.encode(large[:middle], add_special_tokens=False)) <= length:
                low = middle
            else:
                high = middle - 1
        text = large[:low]
        # Preserve readable input and exact target ID count, without supplying
        # IDs to the API or relying on possibly lossy partial-token decoding.
        while len(tokenizer.encode(text, add_special_tokens=False)) < length:
            text += " a"
    ids = tokenizer.encode(text, add_special_tokens=False)
    assert len(ids) == length, (pattern, length, len(ids))
    return text, ids


def make_body(api, plain, budget, item, frontend, mixed):
    started, cpu = time.monotonic_ns(), time.thread_time_ns()
    prompt = api["serialize_envelope"](frontend.prepare_text(plain)) if mixed else plain
    schema = ({"serialized_grammar_handle": item["handles"]["P4"]} if mixed else
              {{"ebnf": "grammar", "regex": "regex"}[item["kind"]]: item["source"]})
    data = api["canonical_json"]({"model": "mixed-tiny", "prompt": prompt,
        "max_tokens": budget, "temperature": 0, "seed": 19, "skip_special_tokens": False,
        "stream": True, "return_token_ids": True, "structured_outputs": schema})
    return data, {"preparation_wall_ns": time.monotonic_ns() - started,
                  "preparation_cpu_ns": time.thread_time_ns() - cpu}


def request_once(api, url, *, prepared, barrier, plain, expected_ids, budget,
                 item, frontend, mapping, mixed, prepare_mode, tag, intervention=None):
    started, cpu = time.monotonic_ns(), time.thread_time_ns()
    if prepared is None:
        body, preparation = make_body(api, plain, budget, item, frontend, mixed)
    else:
        body, preparation = prepared
    request = urllib.request.Request(url + "/v1/completions", data=body,
        headers={"Content-Type": "application/json", "X-Request-Id": tag})
    if barrier is not None:
        barrier.wait(timeout=30)
    dispatch, dispatch_cpu = time.monotonic_ns(), time.thread_time_ns()
    decoder = api["TrustedOutputDecoder"](mapping) if mixed else None
    ids, text, events = [], [], []
    prompt_ids, finish, done = None, None, False
    parse_ns = restore_ns = 0
    with urllib.request.urlopen(request, timeout=240) as response:
        headers_at = time.monotonic_ns()
        for line in response:
            arrived, arrived_cpu = time.monotonic_ns(), time.thread_time_ns()
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                done = True
                break
            began = time.monotonic_ns()
            payload = json.loads(line[6:])
            parse_ns += time.monotonic_ns() - began
            assert "error" not in payload, payload
            if not payload.get("choices"):
                continue
            choice = payload["choices"][0]
            new_ids = choice.get("token_ids") or []
            if new_ids:
                ids.extend(new_ids)
                events.append({"at_ns": arrived, "thread_cpu_ns": arrived_cpu,
                               "tokens": len(new_ids)})
            began = time.monotonic_ns()
            chunk = choice.get("text", "")
            text.append(decoder.feed_bytes(api["carrier_to_bytes"](chunk)) if mixed else chunk)
            restore_ns += time.monotonic_ns() - began
            prompt_ids = choice.get("prompt_token_ids") or prompt_ids
            finish = choice.get("finish_reason") or finish
    if decoder:
        text.append(decoder.finish())
    ended = time.monotonic_ns()
    assert done and finish and ids and prompt_ids == expected_ids
    output = "".join(text)
    if item["name"] == "long":
        assert ids == [15] * budget and output == "0" * budget and finish == "length"
    else:
        prefix = f"P{int(item['name'].split('_')[1]):03}:"
        assert output in (prefix + "ok", prefix + "no") and finish == "stop", output
    return {"request_id": tag, "item": item["name"], "length": len(expected_ids),
        "prepare_mode": prepare_mode, "request_started_ns": started, "dispatch_ns": dispatch,
        "headers_ns": headers_at, "end_ns": ended, "first_token_ns": events[0]["at_ns"],
        "HTTP_TTFT_ms": (events[0]["at_ns"] - dispatch) / 1e6,
        "trusted_TTFT_ms": ((events[0]["at_ns"] - started) / 1e6 if prepare_mode == "inline" else None),
        "HTTP_wall_ms": (ended - dispatch) / 1e6,
        "HTTP_thread_cpu_ms": (time.thread_time_ns() - dispatch_cpu) / 1e6,
        "total_thread_cpu_ms": (time.thread_time_ns() - cpu) / 1e6,
        "request_bytes": len(body), "output_ids": ids, "finish_reason": finish,
        "client_parse_ms": parse_ns / 1e6, "client_restore_ms": restore_ns / 1e6,
        "token_events": events, "intervention": intervention, **preparation}


def run(args):
    api = load_runtime(args.runtime_root)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    inputs = json.loads(args.inputs.read_text())
    base, config = inputs["base"], inputs["profiles"]["P4"]
    _, (_, tokenizer, mapping, _, _) = api["context"](base, "P4")
    native_tokenizer = api["AutoTokenizer"].from_pretrained(base["source_dir"], local_files_only=True)
    frontend = api["TrustedFrontend"](Path(base["source_dir"]), mapping,
        profile_id=tokenizer.profile_id, artifact_digest=tokenizer.artifact_digest,
        permutation_commitment=tokenizer.permutation_commitment)
    long = next(item for item in inputs["http"] if item["name"] == "long")
    tracked = [*sorted((args.runtime_root / "src/mixed_tokenizer").glob("*.py")),
               Path(__file__), ROOT / "scripts/t04opt_trace.py"]
    report = {"status": "RUNNING", "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "runtime_module": str(api["mixed_tokenizer"].__file__),
        "source_sha256": {str(p): sha(p) for p in tracked}, "phases": [], "services": [],
        "clock": "monotonic_ns; local process clocks share host; thread CPU is not wall residual",
        "scope": "real CPU vLLM; no async-platform adaptation; prefix cache disabled"}
    def persist():
        write(output / "summary.json", report)
    if args.interleaved_delays:
        assert (args.domains, args.lengths, args.concurrencies, args.repeat, args.trace) == ("P4", "64", "1", 80, "on")
        intervention_order = [0, 1, 2, 3] * 20
        random.Random(20261113).shuffle(intervention_order)
        report["intervention_seed"] = 20261113
        report["intervention_order"] = intervention_order
        intervention_iterator = iter(intervention_order)
    persist()
    try:
        for domain in args.domains.split(","):
            mixed = domain == "P4"
            cold = iter(item for item in inputs["http"] if item["name"] != "long")
            port = api["free_port"]()
            env = api["service_environment"]()
            vendor = ROOT / "artifacts/t03/vendor"
            paths = [args.runtime_root / "src", args.runtime_root / "tests",
                     vendor / "vllm", vendor / "xgrammar/python"]
            env.update(MIXED_GRAMMAR_DIRECTORY=config["grammar_directory"],
                MIXED_GRAMMAR_MAX_THREADS="8", MIXED_GRAMMAR_RULE_CACHE="0",
                MIXED_GRAMMAR_DEBUG_VALIDATION="0", MIXED_GRAMMAR_CACHE_DIAGNOSTICS="0")
            for key in ("MIXED_GRAMMAR_REFERENCE", "T04_LATENCY_TRACE_DIR", "T04OPT_TRACE_DIR"):
                env.pop(key, None)
            traces = output / f"traces-{len(report['services'])}-{domain}"
            if args.trace == "on":
                traces.mkdir()
                paths = [ROOT / "scripts/t04opt_trace_hooks", ROOT / "scripts"] + paths
                env.update(T04OPT_TRACE_DIR=str(traces), T04OPT_GRAMMAR_DELAY_US=str(args.delay_us),
                           T04OPT_GRAMMAR_DELAY_MODE=args.delay_mode)
                if args.interleaved_delays:
                    env["T04OPT_INTERLEAVED_DELAYS"] = "1"
            else:
                assert args.delay_us == 0, "delay intervention requires trace on"
            env["PYTHONPATH"] = os.pathsep.join(map(str, paths))
            if mixed:
                command = api["service_command"](Path(config["deployment"]), port,
                    max_model_len=8192, max_num_batched_tokens=512, max_num_seqs=4)
            else:
                command = api["legacy"]._native_command(base["native_model"], port)
                command[command.index("--max-model-len") + 1] = "8192"
            command = api["legacy"]._structured_config(command)
            command.append("--no-enable-prefix-caching")
            if args.trace == "on":
                command += ["--middleware", "t04opt_trace.RequestTraceMiddleware"]
            log = output / f"service-{len(report['services'])}-{domain}.log"
            service = {"domain": domain, "command": command, "log": str(log), "trace_dir": str(traces)}
            report["services"].append(service)
            print(f"START {domain} runtime={args.runtime_root} trace={args.trace}", flush=True)
            with api["server"](command, env, log) as (url, pid):
                service["pid"] = pid
                serial = 0
                def batch(length, concurrency, pattern, mode, repetition, warmup=False,
                          *, cold=cold, mixed=mixed, domain=domain, url=url):
                    nonlocal serial
                    records = []
                    barrier = threading.Barrier(concurrency) if args.prepare_mode == "prepared" else None
                    for index in range(concurrency):
                        serial += 1
                        plain, expected = prompt_text(native_tokenizer, length, pattern, serial)
                        item = next(cold) if mode == "cold_mix" and index == 0 else long
                        budget = args.budget if item is long else 16
                        prepared = (make_body(api, plain, budget, item, frontend, mixed)
                                    if args.prepare_mode == "prepared" else None)
                        tag = "t04o" + uuid.uuid4().hex[:16]
                        intervention = None
                        if args.interleaved_delays:
                            case = 0 if warmup else next(intervention_iterator)
                            delay, delay_mode = ((0, "sleep"), (100, "sleep"), (1000, "sleep"), (1000, "busy"))[case]
                            tag = tag[:-1] + str(case)
                            intervention = {"case": case, "requested_us": delay, "mode": delay_mode}
                        records.append({"prepared": prepared, "barrier": barrier, "plain": plain,
                            "expected_ids": expected, "budget": budget, "item": item, "frontend": frontend,
                            "mapping": mapping, "mixed": mixed, "prepare_mode": args.prepare_mode,
                            "tag": tag, "intervention": intervention})
                    before = api["metrics"](url)
                    began = time.monotonic_ns()
                    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                        futures = [pool.submit(request_once, api, url, **record) for record in records]
                        samples = [future.result() for future in futures]
                    end = time.monotonic_ns()
                    time.sleep(.3)  # Metrics/trace settle outside sample clocks.
                    after = api["metrics"](url)
                    phase = {"domain": domain, "length": length, "concurrency": concurrency,
                        "pattern": pattern, "mode": mode, "repeat": repetition, "warmup": warmup,
                        "samples": samples, "elapsed_ms": (end - began) / 1e6,
                        "histogram_deltas": {k: v - before.get(k, 0) for k, v in after.items()
                                             if k.endswith(("_sum", "_count"))}}
                    report["phases"].append(phase)
                    persist()
                    print(f"{domain} {mode} {pattern} L{length} c{concurrency} warm={warmup} TTFT={sum(s['HTTP_TTFT_ms'] for s in samples)/len(samples):.3f}", flush=True)
                for _ in range(2):
                    batch(64, 1, "repeat", "hot", 0, True)
                for pattern in args.patterns.split(","):
                    for length in map(int, args.lengths.split(",")):
                        for concurrency in map(int, args.concurrencies.split(",")):
                            batch(length, concurrency, pattern, "hot", 0, True)
                            for repetition in range(args.repeat):
                                batch(length, concurrency, pattern, args.scenario, repetition)
                time.sleep(.5)
                if args.trace == "on":
                    errors = list(traces.glob("error*"))
                    assert not errors, errors
                    metadata = [json.loads(p.read_text()) for p in traces.glob("meta-*.json")]
                    installed = {k: v for meta in metadata for k, v in meta["installed"].items()}
                    assert any("EngineCore.step" in k for k in installed), installed
                    mixed_paths = [Path(v) for k, v in installed.items() if k.startswith("mixed_tokenizer.")]
                    assert (not mixed or mixed_paths) and all(p.is_relative_to(args.runtime_root / "src") for p in mixed_paths), mixed_paths
                    service["trace_metadata"] = metadata
                service["status"] = "PASS"
            persist()
        assert all(sha(p) == digest for p, digest in report["source_sha256"].items()), "runtime changed during benchmark"
        report["status"] = "PASS"
    except BaseException as error:
        report.update(status="FAIL", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        persist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, default=ROOT / "artifacts/t04e/inputs/inputs.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--domains", default="native,P4")
    parser.add_argument("--trace", choices=("on", "off"), default="on")
    parser.add_argument("--prepare-mode", choices=("inline", "prepared"), default="prepared")
    parser.add_argument("--lengths", default="64,3500")
    parser.add_argument("--concurrencies", default="1,4")
    parser.add_argument("--patterns", default="repeat")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--budget", type=int, default=1)
    parser.add_argument("--scenario", choices=("hot", "cold_mix"), default="hot")
    parser.add_argument("--delay-us", type=float, default=0)
    parser.add_argument("--delay-mode", choices=("sleep", "busy"), default="sleep")
    parser.add_argument("--interleaved-delays", action="store_true")
    arguments = parser.parse_args()
    arguments.runtime_root = arguments.runtime_root.resolve()
    run(arguments)
