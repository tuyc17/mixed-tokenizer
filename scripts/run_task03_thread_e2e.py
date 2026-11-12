"""Real standard-API tiny-model runs at one and eight compiler workers.

Reuse the frozen V1 HTTP harness in minimal mode, including negative artifacts
and failed-compilation recovery.  This wrapper adds actual engine configuration
and loaded-binary evidence, then compares complete outputs across thread counts.
It starts real vLLM CPU processes; neither model execution nor APIs are mocked.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(args):
    library = (
        ROOT
        / "artifacts/t03/vendor/xgrammar/build/install/platlib/xgrammar/libxgrammar_bindings.dylib"
    )
    if sys.platform != "darwin":
        raise RuntimeError(
            "this local evidence harness currently verifies dyld load records on macOS; port loader evidence before running elsewhere"
        )
    sources = [
        Path(__file__),
        ROOT / "scripts/run_task03_validation_e2e.py",
        ROOT / "src/mixed_tokenizer/grammar_runtime.py",
        ROOT / "artifacts/t03/vendor/xgrammar/cpp/grammar_compiler.cc",
        library,
    ]
    frozen = {str(path): sha(path) for path in sources}
    report = {
        "status": "RUNNING",
        "native_compilation_mocked": False,
        "model_or_API_mocked": False,
        "thread_counts": [1, 8],
        "cache_enabled": False,
        "validation_mode": "minimal",
        "source_and_library_sha256": frozen,
        "runs": [],
        "cross_thread_comparisons": [],
    }
    args.output.mkdir(parents=True, exist_ok=True)

    def persist():
        (args.output / "summary.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        )

    persist()
    try:
        references = None
        for threads in (1, 8):
            directory = args.output / f"threads-{threads}"
            directory.mkdir(parents=True, exist_ok=True)
            command = [
                sys.executable,
                str(ROOT / "scripts/run_task03_validation_e2e.py"),
                "--modes",
                "minimal",
                "--profiles",
                "P4",
                "P6",
                "--manifest",
                str(args.manifest),
                "--max-tokens",
                str(args.max_tokens),
                "--logs",
                str(directory / "logs"),
                "--report",
                str(directory / "report.json"),
            ]
            environment = os.environ.copy()
            environment.update(
                MIXED_GRAMMAR_MAX_THREADS=str(threads),
                # Preserve this V2 harness's explicitly uncached comparison
                # when the current runtime also supports the V3 rule cache.
                MIXED_GRAMMAR_RULE_CACHE="0",
                DYLD_PRINT_LIBRARIES="1",
            )
            print(f"START real HTTP matrix threads={threads}", flush=True)
            with (directory / "driver.log").open("w") as log:
                subprocess.run(
                    command,
                    env=environment,
                    cwd=ROOT,
                    check=True,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            result = json.loads((directory / "report.json").read_text())
            if result["status"] != "PASS":
                raise AssertionError((threads, result["status"]))
            services = []
            for profile in ("P4", "P6"):
                path = directory / "logs" / f"{profile}-minimal.log"
                text = path.read_text(errors="replace")
                matches = re.findall(
                    r"Initialized mixed Grammar compiler max_threads=(\d+) cache_enabled=False profile=([^\s]+)",
                    text,
                )
                if not matches or any(int(count) != threads for count, _ in matches):
                    raise AssertionError(
                        (
                            profile,
                            threads,
                            "missing or wrong actual compiler configuration",
                            matches,
                        )
                    )
                # dyld records originate in the actual service/worker processes,
                # not merely an import probe in this driver.  An unexpected path
                # would mean we tested a stale installed native library.
                loads = [
                    line
                    for line in text.splitlines()
                    if re.search(
                        r"dyld\[\d+\]: <[A-Fa-f0-9-]+> .+libxgrammar_bindings\.dylib\s*$",
                        line,
                    )
                ]
                if not loads or any(
                    str(library.resolve()) not in line for line in loads
                ):
                    raise AssertionError(
                        (
                            profile,
                            threads,
                            "unexpected actual service XGrammar library",
                            loads,
                        )
                    )
                services.append(
                    {
                        "profile": profile,
                        "log": str(path),
                        "log_sha256": sha(path),
                        "actual_compiler_configurations": matches,
                        "actual_library_load_records": loads,
                        "actual_library_path": str(library.resolve()),
                        "actual_library_sha256": sha(library),
                    }
                )
            identities = {
                (row["profile"], row["fixture"], row["grammar_request"]): {
                    key: row[key]
                    for key in (
                        "generated_ids",
                        "prompt_ids",
                        "finish_reason",
                        "restored_text",
                        "outcome",
                    )
                }
                for row in result["positive_records"]
            }
            if len(identities) != 17:
                raise AssertionError(
                    "expected 16 SSE plus one non-streaming positive request"
                )
            if references is None:
                references = identities
            else:
                if identities.keys() != references.keys():
                    raise AssertionError("thread matrices differ")
                for key, actual in identities.items():
                    if actual != references[key]:
                        raise AssertionError(
                            (key, "generated output changed with compiler threads")
                        )
                    report["cross_thread_comparisons"].append(
                        {
                            "profile": key[0],
                            "fixture": key[1],
                            "grammar_request": key[2],
                            "complete_token_ids_restored_text_finish_and_outcome_equal": True,
                        }
                    )
            report["runs"].append(
                {
                    "threads": threads,
                    "report": str(directory / "report.json"),
                    "report_sha256": sha(directory / "report.json"),
                    "services": services,
                    **{
                        key: result[key]
                        for key in (
                            "engine",
                            "model",
                            "positive_requests",
                            "negative_requests",
                            "recovery_requests",
                            "full_mask_comparisons",
                        )
                    },
                }
            )
            persist()
        if {path: sha(path) for path in frozen} != frozen:
            raise AssertionError("source or binary changed during real HTTP validation")
        for key in (
            "positive_requests",
            "negative_requests",
            "recovery_requests",
            "full_mask_comparisons",
        ):
            report[key] = sum(row[key] for row in report["runs"])
        report["status"] = "PASS"
    except BaseException as error:
        report["status"] = "FAIL"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        persist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "artifacts/t03/e2e-inputs/e2e-manifest.json",
    )
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/t03/multithreading/e2e"
    )
    run(parser.parse_args())
