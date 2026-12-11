"""Stage-4 low-level LLGuidance performance and RSS baseline.

Measurements describe this process and fixture only. No production performance
or memory-approval claim is made. Trusted preparation is reported separately
from deployed operations that consume only mixed/prepared bytes.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path

from vllm.v1.structured_output.backend_guidance import Scheme3GuidanceGrammar

from mixed_tokenizer.grammar_build import build_grammar
from mixed_tokenizer.lgram_runtime import (
    MixedLLGuidanceCompiler,
    validate_lgram_handle,
)
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer

ROOT = Path(__file__).resolve().parents[1]
VOCAB_SIZE = 248320


def rss_bytes():
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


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


def stats(values):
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


def timed(samples, function, *args):
    start = time.perf_counter()
    result = function(*args)
    samples.append(time.perf_counter() - start)
    return result


def main():
    if not __debug__:
        raise RuntimeError("Stage-4 performance evidence requires assertions enabled")
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/t03/stage4-performance/low"
    )
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--cycles", type=int, default=20)
    args = parser.parse_args()
    if args.repeat < 2 or args.cycles < 2:
        raise ValueError("repeat and cycles must be at least two")
    output = args.output.resolve()
    grammars = output / "grammars"
    grammars.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        {
            "MIXED_GRAMMAR_DIRECTORY": str(grammars),
            "MIXED_GRAMMAR_DEBUG_VALIDATION": "0",
            "MIXED_GRAMMAR_MAX_THREADS": "1",
            "MIXED_GRAMMAR_RULE_CACHE": "0",
        }
    )
    bundle = ROOT / "artifacts/t03/e2e/P6"
    deployment = bundle / "service"
    source = ROOT / "artifacts/t03/source-qwen38-27b"
    artifact = deployment / "tokenizer/mixed_tokenizer.json"
    mapping = bundle / "trusted-bundle/trusted/byte_permutation.json"
    profile = deployment / "tokenizer/grammar_profile.json"
    report = {
        "task": "SCHEME3_STAGE4_LOW_LEVEL_BASELINE",
        "status": "RUNNING",
        "performance_approval": False,
        "memory_approval": False,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "llguidance": importlib.metadata.version("llguidance"),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "provenance": source_evidence(),
        "repeat": args.repeat,
        "cycles": args.cycles,
        "thread_environment": {
            key: os.environ.get(key)
            for key in (
                "OMP_NUM_THREADS",
                "RAYON_NUM_THREADS",
                "MIXED_GRAMMAR_MAX_THREADS",
            )
        },
        "prepare": [],
        "measurements": {},
        "rss": {},
    }
    try:
        handles = []
        for count in range(1, 13):
            built = build_grammar(
                source,
                artifact,
                mapping,
                profile,
                "regex",
                f"a{{{count},}}",
                grammars,
                backend="guidance",
            )
            handles.append(built["handle"])
            report["prepare"].append(
                {
                    "handle": built["handle"],
                    "prepare_and_export_seconds": built["prepare_and_export_seconds"],
                    **built["prepared"],
                }
            )
        report["measurements"]["trusted_prepare_and_export"] = stats(
            [entry["prepare_and_export_seconds"] for entry in report["prepare"]]
        )

        from llguidance import LLScheme3Env

        mixed_bytes = artifact.read_bytes()
        env_samples = []
        for _ in range(args.repeat):
            env = timed(env_samples, LLScheme3Env, mixed_bytes)
            del env
        report["measurements"]["LLScheme3Env_construct"] = stats(env_samples)

        adapter = MixedVllmTokenizer(deployment / "tokenizer")
        compiler_samples = []
        for _ in range(args.repeat):
            compiler = timed(
                compiler_samples, MixedLLGuidanceCompiler, adapter, VOCAB_SIZE
            )
            del compiler
        report["measurements"]["deployed_compiler_construct"] = stats(compiler_samples)
        compiler = MixedLLGuidanceCompiler(adapter, VOCAB_SIZE)

        cold_validate, cold_create, cold_total = [], [], []
        for handle in handles:
            total_start = time.perf_counter()
            timed(cold_validate, validate_lgram_handle, adapter, handle)
            matcher = timed(cold_create, compiler.create_matcher, handle)
            cold_total.append(time.perf_counter() - total_start)
            assert not matcher.is_error()
            del matcher
        report["measurements"]["cold_validate_prepared"] = stats(cold_validate)
        report["measurements"]["cold_create_matcher"] = stats(cold_create)
        report["measurements"]["cold_validate_and_create_total"] = stats(cold_total)

        hot_handle = handles[-1]
        validate_lgram_handle(adapter, hot_handle)
        hot_create = []
        for _ in range(args.repeat):
            matcher = timed(hot_create, compiler.create_matcher, hot_handle)
            del matcher
        report["measurements"]["hot_create_matcher"] = stats(hot_create)

        import tokenizers
        import torch

        token = (
            tokenizers.Tokenizer.from_file(str(source / "tokenizer.json"))
            .encode("a", add_special_tokens=False)
            .ids
        )
        assert len(token) == 1
        token = token[0]
        operations = {
            name: []
            for name in (
                "compute_full_bitmask",
                "adapter_fill_bitmask",
                "consume",
                "rollback",
                "reset",
            )
        }
        for _ in range(args.repeat):
            matcher = compiler.create_matcher(hot_handle)
            timed(operations["compute_full_bitmask"], matcher.compute_bitmask)
            grammar = Scheme3GuidanceGrammar(
                matcher, VOCAB_SIZE, compiler.eos_token_ids
            )
            bitmask = torch.zeros((1, VOCAB_SIZE // 32), dtype=torch.int32)
            timed(operations["adapter_fill_bitmask"], grammar.fill_bitmask, bitmask, 0)
            assert timed(operations["consume"], matcher.consume_tokens, [token])
            timed(operations["rollback"], matcher.rollback, 1)
            assert matcher.consume_tokens([token])
            timed(operations["reset"], matcher.reset)
            assert matcher.consume_tokens([token])
        report["measurements"].update(
            {name: stats(values) for name, values in operations.items()}
        )

        gc.collect()
        warm_rss = rss_bytes()
        samples = []
        object_samples = []
        for cycle in range(args.cycles):
            matchers = [compiler.create_matcher(handle) for handle in handles]
            for index, matcher in enumerate(matchers, start=1):
                matcher.compute_bitmask()
                assert matcher.consume_tokens([token] * index)
            del matchers
            gc.collect()
            samples.append({"cycle": cycle, "rss_bytes": rss_bytes()})
            object_samples.append(len(gc.get_objects()))
        end_rss = rss_bytes()
        report["rss"] = {
            "warm_bytes": warm_rss,
            "end_bytes": end_rss,
            "delta_bytes": None if warm_rss is None else end_rss - warm_rss,
            "max_observed_bytes": max(
                (
                    sample["rss_bytes"]
                    for sample in samples
                    if sample["rss_bytes"] is not None
                ),
                default=None,
            ),
            "samples": samples,
            "python_gc_objects_start": object_samples[0],
            "python_gc_objects_end": object_samples[-1],
            "note": "observational baseline only; allocator retention is not itself a leak proof",
        }
        report["status"] = "PASS"
    except Exception as exc:
        report["status"] = "FAIL"
        report["error_type"] = type(exc).__name__
        (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        raise
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": "PASS", "report": str(output / "results.json")}))


if __name__ == "__main__":
    main()
