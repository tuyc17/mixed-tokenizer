"""Run the existing full correctness suites against the frozen optimized source.

This is a test orchestrator, not a service entry point. It records exact commands
and source hashes and reuses T04's real-model HTTP and lifecycle fixtures. It
does not combine functional timings with the separately isolated benchmarks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def source_hashes():
    paths = [
        *sorted((ROOT / "src").rglob("*.py")),
        *sorted((ROOT / "tests").rglob("*.py")),
    ]
    return {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths
    }


def run(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    environment = os.environ.copy()
    environment.update(
        PYTHONPATH=os.pathsep.join(
            str(ROOT / path)
            for path in (
                "src",
                "tests",
                "scripts",
                "artifacts/t03/vendor/vllm",
                "artifacts/t03/vendor/xgrammar/python",
            )
        ),
        DYLD_LIBRARY_PATH=str(
            ROOT / "artifacts/t03/vendor/xgrammar/build/install/platlib/xgrammar"
        ),
        MIXED_TOKENIZER_SOURCE_DIR=str(ROOT / "artifacts/handoff-source"),
        MIXED_GRAMMAR_TEST_INPUTS=str(ROOT / "artifacts/t03/e2e-inputs"),
        OMP_NUM_THREADS="2",
    )
    for name in ("PYTHONOPTIMIZE", "T04OPT_TRACE_DIR", "T04_LATENCY_TRACE_DIR"):
        environment.pop(name, None)
    cases = [
        ("unit", [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"]),
        (
            "functional",
            [
                sys.executable,
                "scripts/run_task04c_e2e.py",
                "--output",
                str(output / "functional"),
            ],
        ),
        (
            "lifecycle",
            [
                sys.executable,
                "scripts/run_task04d_lifecycle.py",
                "--output",
                str(output / "lifecycle"),
            ],
        ),
    ]
    report = {"status": "RUNNING", "source_sha256": source_hashes(), "steps": []}

    def persist():
        (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")

    persist()
    try:
        for name, command in cases:
            started = time.monotonic()
            log = output / (name + ".log")
            print("START", name, flush=True)
            with log.open("w") as stream:
                result = subprocess.run(
                    command,
                    cwd=ROOT,
                    env=environment,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            report["steps"].append(
                {
                    "name": name,
                    "command": command,
                    "log": str(log),
                    "exit_code": result.returncode,
                    "elapsed_seconds": time.monotonic() - started,
                }
            )
            persist()
            print(name, "exit", result.returncode, flush=True)
            if result.returncode:
                print(log.read_text()[-8000:], flush=True)
                raise RuntimeError(f"{name} failed; see {log}")
            if name != "unit":
                summary = json.loads((output / name / "summary.json").read_text())
                if summary["status"] != "PASS":
                    raise RuntimeError(f"{name} did not attest PASS")
            if source_hashes() != report["source_sha256"]:
                raise RuntimeError("source changed during correctness regression")
        report["status"] = "PASS"
    except BaseException as error:
        report.update(status="FAIL", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        persist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args())
