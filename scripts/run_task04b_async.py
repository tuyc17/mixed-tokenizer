"""Run and record the AS01-AS09 host control-flow simulation evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

import test_task04_async_timing as cases
from benchmark_task03_rule_cache import actual_native_library


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    cases.TRACE.clear()
    cases.MASK_COMPARISONS = 0
    sources = [ROOT / "tests/test_task04_async_timing.py", Path(__file__)]
    vendor = ROOT / "artifacts/t03/vendor/vllm"
    sources += [
        vendor / name
        for name in (
            "vllm/v1/core/sched/async_scheduler.py",
            "vllm/v1/core/sched/scheduler.py",
            "vllm/v1/engine/core.py",
            "vllm/v1/structured_output/__init__.py",
            "vllm/v1/structured_output/request.py",
            "vllm/v1/structured_output/backend_xgrammar.py",
            "vllm/v1/executor/multiproc_executor.py",
            "vllm/distributed/device_communicators/shm_broadcast.py",
        )
    ]
    hashes = {str(path.relative_to(ROOT)): sha(path) for path in sources}
    start = time.perf_counter()
    with (output / "unit-console.log").open("w") as stream:
        result = unittest.TextTestRunner(stream=stream, verbosity=2).run(
            unittest.defaultTestLoader.loadTestsFromModule(cases)
        )
    elapsed = time.perf_counter() - start
    for path in sources:
        assert sha(path) == hashes[str(path.relative_to(ROOT))]
    report = {
        "task": "T04-B",
        "status": "PASS" if result.wasSuccessful() and not result.skipped else "FAIL",
        "baseline_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "profiles": ["P4", "P6"],
        "tests_run": result.testsRun,
        "errors": len(result.errors),
        "failures": len(result.failures),
        "skipped": len(result.skipped),
        "seconds": elapsed,
        "full_mask_comparisons": cases.MASK_COMPARISONS,
        "mask_width": 248320,
        "cpu_async_platform_adaptation": False,
        "actual_async_model_inference": False,
        "real_components": [
            "AsyncScheduler",
            "EngineCore.step_with_batch_queue",
            "StructuredOutputManager",
            "StructuredOutputRequest",
            "XgrammarBackend",
            "MixedGrammarCompiler",
            "GrammarMatcher",
            "MessageQueue.enqueue",
        ],
        "controlled_components": [
            "model forward and sample Futures with injected token IDs",
            "compile completion ordering in most cases",
            "local transport memory allocator/notification",
            "metrics-only EngineCore hooks",
        ],
        "actual_thread_pool_recovery": True,
        "AS06_context_limit": "test-only threshold 1 (production remains 8)",
        "AS09_boundary": "native synchronous inline serialization and local shared-buffer copy; no socket/GPU/remote-ZMQ completion claim",
        "source_sha256": hashes,
        "actual_native_library": actual_native_library(),
        "trace": [dict(sequence=i, **event) for i, event in enumerate(cases.TRACE)],
        "limitations": [
            "not accelerator events or data movement",
            "not MTP or reasoning/multimodal",
            "not a process crash recovery test",
            "not asynchronous throughput",
        ],
    }
    (output / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                k: report[k]
                for k in ("status", "tests_run", "full_mask_comparisons", "seconds")
            }
        )
    )
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output.resolve())
