"""Stage-4 real HTTP ABBA baseline for same-language mgram/lgram regex.

Owned loopback CPU services, real model execution and sampling. Fixed token
counts avoid conflating backend latency with random stopping behavior.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import hashlib
import json
import platform
import re
import statistics
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

import psutil
from run_task02_e2e import canonical_json, completion, free_port, server

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.frontend import (
    TrustedFrontend,
    TrustedOutputDecoder,
    serialize_envelope,
)
from mixed_tokenizer.grammar_build import build_grammar
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.service import service_command, service_environment

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_evidence():
    repositories = {}
    for name, path in (("mixed_tokenizer", ROOT), ("vllm", ROOT.parent / "vllm")):
        diff = subprocess.check_output(
            ["git", "diff", "--no-ext-diff", "--binary", "HEAD"], cwd=path
        )
        repositories[name] = {
            "head": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=path, text=True
            ).strip(),
            "tracked_diff_sha256": hashlib.sha256(diff).hexdigest(),
            "tracked_diff_bytes": len(diff),
        }
    return {
        "scope": "HEAD and tracked-diff digest; driver hashed separately; not supply-chain authentication",
        "repositories": repositories,
    }


def summarize(values):
    ordered = sorted(values)
    p95 = None
    method = "not-estimated-n<20"
    if len(ordered) >= 20:
        position = 0.95 * (len(ordered) - 1)
        lower = int(position)
        fraction = position - lower
        p95 = ordered[lower] + fraction * (ordered[lower + 1] - ordered[lower])
        method = "inclusive-linear"
    return {
        "count": len(values),
        "min_ms": min(values) * 1000,
        "median_ms": statistics.median(values) * 1000,
        "p95_ms": None if p95 is None else p95 * 1000,
        "p95_method": method,
        "mean_ms": statistics.mean(values) * 1000,
        "max_ms": max(values) * 1000,
    }


class HttpBaseline:
    def __init__(self, output, hot, concurrency, max_tokens):
        self.output = output
        self.grammars = output / "grammars"
        self.logs = output / "logs"
        self.grammars.mkdir(parents=True, exist_ok=True)
        self.logs.mkdir(parents=True, exist_ok=True)
        self.hot = hot
        self.concurrency = concurrency
        self.max_tokens = max_tokens
        bundle = ROOT / "artifacts/t03/e2e/P6"
        self.bundle = bundle
        self.deployment = bundle / "service"
        self.source = ROOT / "artifacts/t03/source-qwen38-27b"
        self.runtime = MixedTokenizer.from_file(
            self.deployment / "tokenizer/mixed_tokenizer.json"
        )
        self.mapping = load_trusted_mapping(
            bundle / "trusted-bundle/trusted/byte_permutation.json",
            profile_id=self.runtime.profile_id,
            artifact_digest=self.runtime.artifact_digest,
            permutation_commitment=self.runtime.permutation_commitment,
        )
        frontend = TrustedFrontend(
            self.source,
            self.mapping,
            profile_id=self.runtime.profile_id,
            artifact_digest=self.runtime.artifact_digest,
            permutation_commitment=self.runtime.permutation_commitment,
        )
        self.prompt = serialize_envelope(
            frontend.prepare_text(
                "Return a result conforming to the supplied constraint."
            )
        )
        self.environment = service_environment()
        self.environment.update(
            {
                "MIXED_GRAMMAR_DIRECTORY": str(self.grammars),
                "MIXED_GRAMMAR_DEBUG_VALIDATION": "0",
                "MIXED_GRAMMAR_MAX_THREADS": "1",
                "MIXED_GRAMMAR_RULE_CACHE": "0",
                "OMP_NUM_THREADS": "1",
                "RAYON_NUM_THREADS": "1",
            }
        )
        self.environment.pop("MIXED_GRAMMAR_REFERENCE", None)
        self.report = {
            "task": "SCHEME3_STAGE4_REAL_HTTP_ABBA",
            "status": "RUNNING",
            "created_utc": datetime.datetime.now(datetime.UTC).isoformat(),
            "performance_approval": False,
            "production_rollout_approval": False,
            "model_execution_mocked": False,
            "sampler_mocked": False,
            "platform": platform.platform(),
            "python": platform.python_version(),
            "model_sha256": sha256(self.deployment / "model/model.safetensors"),
            "driver_sha256": sha256(Path(__file__)),
            "provenance": source_evidence(),
            "hot_requests_per_service": hot,
            "concurrency": concurrency,
            "max_tokens_per_request": max_tokens,
            "fixed_prefix_regex": "a{1000,}",
            "ignore_eos_used_for_constraints": False,
            "ignore_eos_used_for_unconstrained_warmup": True,
            "services": [],
        }

    def build(self, backend):
        built = build_grammar(
            self.source,
            self.deployment / "tokenizer/mixed_tokenizer.json",
            self.bundle / "trusted-bundle/trusted/byte_permutation.json",
            self.deployment / "tokenizer/grammar_profile.json",
            "regex",
            "a{1000,}",
            self.grammars,
            backend=backend,
        )
        expected = "mgram_" if backend == "xgrammar" else "lgram_"
        assert built["handle"].startswith(expected)
        return built

    def command(self):
        return service_command(
            self.deployment,
            free_port(),
            max_model_len=512,
            max_num_batched_tokens=512,
            max_num_seqs=4,
        ) + ["--structured-outputs-config", json.dumps({"backend": "auto"})]

    def decode(self, ids):
        mixed = b"".join(self.runtime.token_bytes(token) for token in ids)
        return TrustedOutputDecoder(self.mapping, errors="strict").feed_bytes(
            mixed, final=True
        )

    def measure(self, base, handle, seed):
        payload = {
            "model": "mixed-tiny",
            "prompt": self.prompt,
            "max_tokens": self.max_tokens,
            "temperature": 0,
            "seed": seed,
            "skip_special_tokens": False,
            "return_token_ids": True,
            "stream": True,
            "structured_outputs": {"serialized_grammar_handle": handle},
        }
        request = urllib.request.Request(
            base + "/v1/completions",
            data=canonical_json(payload),
            headers={"Content-Type": "application/json"},
        )
        ids = []
        raw_chunks = []
        first_token = None
        start = time.perf_counter()
        finish_reason = None
        done = False
        with urllib.request.urlopen(request, timeout=120) as response:
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                if line.strip() == b"data: [DONE]":
                    done = True
                    break
                chunk = json.loads(line[6:])
                raw_chunks.append(chunk)
                if not chunk.get("choices"):
                    continue
                choice = chunk["choices"][0]
                new_ids = choice.get("token_ids") or []
                if (new_ids or choice.get("text")) and first_token is None:
                    first_token = time.perf_counter()
                ids.extend(new_ids)
                finish_reason = choice.get("finish_reason") or finish_reason
        end = time.perf_counter()
        assert done, "SSE stream did not terminate with [DONE]"
        assert finish_reason in (None, "length"), finish_reason
        assert len(ids) == self.max_tokens, (len(ids), raw_chunks[:5])
        assert first_token is not None
        assert re.fullmatch(r"a+", self.decode(ids)), self.decode(ids)
        return {
            "seed": seed,
            "token_count": len(ids),
            "finish_reason": finish_reason,
            "ttft_seconds": first_token - start,
            "total_seconds": end - start,
            "tpot_after_first_seconds": (end - first_token) / (len(ids) - 1)
            if len(ids) > 1
            else None,
            "tokens_per_second": len(ids) / (end - start),
        }

    def tree_sample(self, process, stop, samples):
        while not stop.is_set():
            rss = 0
            cpu = 0.0
            try:
                processes = [process, *process.children(recursive=True)]
                for child in processes:
                    try:
                        rss += child.memory_info().rss
                        cpu += child.cpu_percent(None)
                    except (psutil.NoSuchProcess, psutil.ZombieProcess):
                        pass
                samples.append(
                    {"time": time.perf_counter(), "rss_bytes": rss, "cpu_percent": cpu}
                )
            except psutil.NoSuchProcess:
                return
            stop.wait(0.05)

    def run_one(self, backend, built, cycle):
        log = self.logs / f"{backend}-{cycle}.log"
        start = time.perf_counter()
        with server(self.command(), self.environment, log) as (base, pid):
            startup = time.perf_counter() - start
            # Warm the model with one unconstrained token so cold refers to the
            # first grammar use, not initial model weight/arena allocation.
            completion(
                base,
                self.prompt,
                max_tokens=1,
                temperature=0,
                ignore_eos=True,
            )
            process = psutil.Process(pid)
            stop = threading.Event()
            samples = []
            sampler = threading.Thread(
                target=self.tree_sample, args=(process, stop, samples), daemon=True
            )
            sampler.start()
            try:
                cold = self.measure(base, built["handle"], 1000 + cycle)
                hot = [
                    self.measure(base, built["handle"], 2000 + cycle * 10 + index)
                    for index in range(self.hot)
                ]
                group_start = time.perf_counter()
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=self.concurrency
                ) as executor:
                    futures = [
                        executor.submit(
                            self.measure,
                            base,
                            built["handle"],
                            3000 + cycle * 10 + index,
                        )
                        for index in range(self.concurrency)
                    ]
                    parallel = [future.result() for future in futures]
                group_seconds = time.perf_counter() - group_start
            finally:
                stop.set()
                sampler.join(timeout=10)
        rss = [sample["rss_bytes"] for sample in samples if sample["rss_bytes"]]
        cpu = [sample["cpu_percent"] for sample in samples]
        log_bytes = log.read_bytes()
        assert log.is_file() and b"ENGINE_CORE_DEAD" not in log_bytes
        warning_counts = {"semaphore": 0, "shared_memory": 0}
        for match in re.finditer(
            rb"There appear to be (\d+) leaked (semaphore|shared_memory) objects",
            log_bytes,
        ):
            warning_counts[match.group(2).decode()] += int(match.group(1))
        return {
            "backend": backend,
            "handle": built["handle"],
            "cycle": cycle,
            "startup_seconds": startup,
            "cold": cold,
            "hot": hot,
            "concurrent": parallel,
            "concurrent_wall_seconds": group_seconds,
            "concurrent_tokens_per_second": self.concurrency
            * self.max_tokens
            / group_seconds,
            "process_tree": {
                "samples": len(samples),
                "rss_start_bytes": rss[0] if rss else None,
                "rss_max_bytes": max(rss, default=None),
                "rss_end_bytes": rss[-1] if rss else None,
                "cpu_percent_max": max(cpu, default=None),
            },
            "resource_tracker_leaked_objects": warning_counts,
            "resource_cleanup_clean": not any(warning_counts.values()),
            "log": str(log),
        }

    def run(self, pairs):
        handles = {backend: self.build(backend) for backend in ("xgrammar", "guidance")}
        sequence = [
            backend
            for cycle in range(pairs)
            for backend in (
                ("xgrammar", "guidance") if cycle % 2 == 0 else ("guidance", "xgrammar")
            )
        ]
        try:
            for cycle, backend in enumerate(sequence):
                result = self.run_one(backend, handles[backend], cycle)
                self.report["services"].append(result)
                (self.output / "http-results.json").write_text(
                    json.dumps(self.report, indent=2) + "\n"
                )
            for backend in ("xgrammar", "guidance"):
                services = [
                    service
                    for service in self.report["services"]
                    if service["backend"] == backend
                ]
                cold = [service["cold"] for service in services]
                hot = [request for service in services for request in service["hot"]]
                parallel = [
                    request for service in services for request in service["concurrent"]
                ]
                self.report[f"{backend}_summary"] = {
                    "startup_seconds": [
                        service["startup_seconds"] for service in services
                    ],
                    "cold_ttft": summarize(
                        [request["ttft_seconds"] for request in cold]
                    ),
                    "cold_tpot": summarize(
                        [request["tpot_after_first_seconds"] for request in cold]
                    ),
                    "cold_total": summarize(
                        [request["total_seconds"] for request in cold]
                    ),
                    "hot_ttft": summarize([request["ttft_seconds"] for request in hot]),
                    "hot_tpot": summarize(
                        [request["tpot_after_first_seconds"] for request in hot]
                    ),
                    "hot_total": summarize(
                        [request["total_seconds"] for request in hot]
                    ),
                    "concurrent_ttft": summarize(
                        [request["ttft_seconds"] for request in parallel]
                    ),
                    "concurrent_tpot": summarize(
                        [request["tpot_after_first_seconds"] for request in parallel]
                    ),
                    "concurrent_total": summarize(
                        [request["total_seconds"] for request in parallel]
                    ),
                    "concurrent_group_tokens_per_second": [
                        service["concurrent_tokens_per_second"] for service in services
                    ],
                }
            self.report["resource_cleanup_gate_open"] = any(
                not service["resource_cleanup_clean"]
                for service in self.report["services"]
            )
            status = (
                "PASS_WITH_OPEN_GATES"
                if self.report["resource_cleanup_gate_open"]
                else "PASS"
            )
            self.report["status"] = status
        except Exception as exc:
            self.report["status"] = "FAIL"
            self.report["error_type"] = type(exc).__name__
            (self.output / "http-results.json").write_text(
                json.dumps(self.report, indent=2) + "\n"
            )
            raise
        (self.output / "http-results.json").write_text(
            json.dumps(self.report, indent=2) + "\n"
        )
        print(
            json.dumps(
                {"status": status, "report": str(self.output / "http-results.json")}
            )
        )


def main():
    if not __debug__:
        raise RuntimeError("Stage-4 performance evidence requires assertions enabled")
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--hot", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts/t03/stage4-performance/http",
    )
    args = parser.parse_args()
    if min(args.pairs, args.hot, args.concurrency, args.max_tokens) < 1:
        raise ValueError("benchmark parameters must be positive")
    HttpBaseline(
        args.output.resolve(), args.hot, args.concurrency, args.max_tokens
    ).run(args.pairs)


if __name__ == "__main__":
    main()
