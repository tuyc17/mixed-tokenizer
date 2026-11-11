"""Collect task-2 segmented evidence and retain the task-1 regression suite."""

import argparse
import datetime
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import time
import unittest
from pathlib import Path

from run_tests import REQUIRED_METRICS, EvidenceResult

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
REQUIRED_MODULES = {
    "test_primitives",
    "test_reference",
    "test_frontend",
    "test_tiny_model",
    "test_vllm_adapter",
    "test_service",
    "test_vllm_output",
    "test_cpu_platform_regression",
}
TASK02_REQUIRED_METRICS = {
    "test_frontend": {
        "full_text_native_comparisons": 2431,
        "full_chat_template_and_ID_comparisons": 3,
        "native_output_decode_split_comparisons": 3333,
    },
    "test_vllm_adapter": {
        "post_superclass_real_ID_lookup_checks": 248077,
        "HF_decode_skip_space_matrix_cases": 16,
        "native_DecodeStream_sequences": 16,
        "padding_carrier_rejections": 486,
        "incomplete_final_UTF8_display_boundary_cases": 12,
        "deployment_invalid_cases": 8,
    },
    "test_vllm_output": {
        "fast_detokenizer_matrix_cases": 108,
        "output_processor_matrix_cases": 192,
        "fast_stop_flag_cases": 32,
        "output_processor_stop_cases": 64,
        "output_processor_incomplete_final_UTF8_cases": 12,
        "output_processor_interleaved_requests": 2,
    },
}


def main():
    if not __debug__:
        raise RuntimeError("test evidence requires assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    os.environ["MIXED_TOKENIZER_SOURCE_DIR"] = str(args.source_dir.resolve())
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    started = time.perf_counter()
    result = unittest.TextTestRunner(verbosity=2, resultclass=EvidenceResult).run(suite)
    metrics = {
        name: getattr(sys.modules.get(name), "METRICS", {})
        for name in sorted(REQUIRED_MODULES)
    }
    modules_run = {row["test"].split(".")[0] for row in result.records}
    passed = (
        result.wasSuccessful()
        and result.testsRun >= 66
        and not result.skipped
        and not result.expectedFailures
        and REQUIRED_MODULES <= modules_run
        and len(result.records) == result.testsRun
        and all(row["result"] == "PASS" for row in result.records)
        and all(
            metrics["test_reference"].get(key) == value
            for key, value in REQUIRED_METRICS.items()
        )
        and all(
            metrics[module].get(key) == value
            for module, expected in TASK02_REQUIRED_METRICS.items()
            for key, value in expected.items()
        )
    )
    report = {
        "task": "T02_SEGMENTED_AND_T01_REGRESSION",
        "status": "PASS" if passed else "INCOMPLETE_OR_FAILED",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": sys.version,
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "tokenizers", "jinja2", "safetensors")
        },
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skips": len(result.skipped),
        "elapsed_seconds_not_performance": round(time.perf_counter() - started, 3),
        "test_results": result.records,
        "metrics": metrics,
        "source_sha256": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for directory in ("src", "tests", "scripts")
            for path in sorted((ROOT / directory).rglob("*.py"))
        },
        "real_vllm_service_in_this_report": False,
        "next_required_evidence": "run_task02_e2e.py cold-start real-vLLM report",
        "commit_created": False,
        "user_review_status": "AWAITING_USER_REVIEW",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"{report['status']}: {args.report}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
