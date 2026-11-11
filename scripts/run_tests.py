"""Run the task-1 tests and save reviewable, per-test evidence (not a benchmark)."""

import argparse
import datetime
import hashlib
import json
import os
import platform
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Freeze the required evidence, so missing discovery or a deleted full-vocab
# test cannot accidentally turn an empty/partial suite into a green report.
REQUIRED_METRICS = {
    "profiles": [f"P{index}" for index in range(11)],
    "full_vocabulary_native_bpe_comparisons": 248044 * 11,
    "raw_output_and_inverse_comparisons": 248077 * 11,
    "merge_record_comparisons": 247587 * 11,
    "padding_rejections": 243 * 11,
    "malformed_artifact_mutations_rejected": 13,
    "additional_native_segment_comparisons": 409 * 11,
}


def evidence_complete(result, metrics):
    """Expected failures, skipped checks and incomplete counts are not passes."""
    return (
        result.wasSuccessful()
        and result.testsRun >= 29
        and not result.skipped
        and not result.expectedFailures
        and len(result.records) == result.testsRun
        and len({row["test"] for row in result.records}) == result.testsRun
        and all(row["result"] == "PASS" for row in result.records)
        and all(metrics.get(key) == value for key, value in REQUIRED_METRICS.items())
    )


class EvidenceResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.records = []
        self.outcomes = {}

    def startTest(self, test):
        self.started = time.perf_counter()
        super().startTest(test)

    def addSuccess(self, test):
        self.outcomes[test.id()] = "PASS"
        super().addSuccess(test)

    def addFailure(self, test, error):
        self.outcomes[test.id()] = "FAIL"
        super().addFailure(test, error)

    def addError(self, test, error):
        self.outcomes[test.id()] = "ERROR"
        super().addError(test, error)

    def addSubTest(self, test, subtest, error):
        if error is not None:
            self.outcomes[test.id()] = "FAIL"
        super().addSubTest(test, subtest, error)

    def addSkip(self, test, reason):
        self.outcomes[test.id()] = "SKIP"
        super().addSkip(test, reason)

    def stopTest(self, test):
        self.records.append({"test": test.id(), "result": self.outcomes.get(test.id(), "ERROR"),
                             "elapsed_seconds": round(time.perf_counter() - self.started, 6)})
        super().stopTest(test)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    os.environ["MIXED_TOKENIZER_SOURCE_DIR"] = str(args.source_dir.resolve())
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    start = time.perf_counter()
    result = unittest.TextTestRunner(verbosity=2, resultclass=EvidenceResult).run(suite)
    source_hashes = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                     for directory in ("src", "tests", "scripts")
                     for path in sorted((ROOT / directory).rglob("*.py"))}
    import tokenizers
    metrics = getattr(sys.modules.get("test_reference"), "METRICS", {})
    report = {
        "task": "S4-T01_OFFLINE_TOKENIZER", "status": "PASS" if evidence_complete(result, metrics) else "INCOMPLETE_OR_FAILED",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "python": sys.version, "platform": platform.platform(), "tokenizers": tokenizers.__version__,
        "tests_run": result.testsRun, "failures": len(result.failures), "errors": len(result.errors), "skips": len(result.skipped),
        "elapsed_seconds_not_a_performance_benchmark": round(time.perf_counter() - start, 3),
        "test_results": result.records,
        "metrics": metrics,
        "source_sha256": source_hashes,
        "not_executed": ["full canonical text frontend/chat template", "model inference", "XGrammar TokenizerInfo layout", "Grammar/CompiledGrammar", "MTP", "distributed execution"],
        "user_review_status": "AWAITING_USER_REVIEW", "commit_created": False,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"Evidence written to {args.report}")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
