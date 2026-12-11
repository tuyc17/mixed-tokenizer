"""Controlled native/mixed shutdown attribution; diagnostic only, not a gate pass."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import psutil
from run_stage4_service import Stage4Driver
from run_task02_e2e import completion, free_port, server

from mixed_tokenizer.service import service_environment

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "artifacts/t03/source-qwen38-27b"
DEPLOYMENT = ROOT / "artifacts/t03/e2e/P6/service"
REFERENCE = ROOT / "artifacts/t03/stage4-service-final-v8"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def shm_snapshot():
    root = Path("/dev/shm")
    return {
        path.name: path.stat().st_size
        for path in root.iterdir()
        if path.name.startswith(("psm_", "sem.", "vllm_"))
    }


def warning_counts(path):
    content = path.read_bytes()
    result = {"semaphore": 0, "shared_memory": 0}
    for match in re.finditer(
        rb"There appear to be (\d+) leaked (semaphore|shared_memory) objects",
        content,
    ):
        result[match.group(2).decode()] += int(match.group(1))
    return result


def native_command(port, backend):
    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        str(DEPLOYMENT / "model"),
        "--tokenizer",
        str(SOURCE),
        "--served-model-name",
        "mixed-tiny",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        "float32",
        "--max-model-len",
        "512",
        "--max-num-batched-tokens",
        "512",
        "--max-num-seqs",
        "4",
        "--enforce-eager",
    ]
    if backend != "none":
        command += [
            "--structured-outputs-config",
            json.dumps({"backend": backend}),
        ]
    return command


def tree_stopped(tree):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        surviving = set()
        for pid in tree:
            try:
                if (
                    psutil.pid_exists(pid)
                    and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
                ):
                    surviving.add(pid)
            except psutil.NoSuchProcess:
                pass
        if not surviving:
            return True, []
        time.sleep(0.05)
    return False, sorted(surviving)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--cells",
        default="native-none,native-xgrammar,native-guidance,mixed-none,mixed-xgrammar,mixed-guidance",
    )
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("diagnostic assertions require non-optimized Python")
    output = args.output.resolve()
    logs = output / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    driver = Stage4Driver(output / "driver-state")
    reference_builds = json.loads((REFERENCE / "results.json").read_text())["builds"]
    report = {
        "task": "SCHEME3_STAGE4_CLEANUP_ATTRIBUTION",
        "status": "RUNNING",
        "diagnostic_only": True,
        "driver_sha256": sha256(Path(__file__)),
        "reference_results_sha256": sha256(REFERENCE / "results.json"),
        "cells": [],
    }

    def save():
        (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")

    for cell in args.cells.split(","):
        integration, backend = cell.split("-", 1)
        assert integration in ("native", "mixed")
        assert backend in ("none", "xgrammar", "guidance")
        log = logs / f"{cell}.log"
        before = shm_snapshot()
        request_record = {"attempted": backend != "none"}
        if integration == "native":
            command = native_command(free_port(), backend)
            environment = service_environment()
            for key in list(environment):
                if key.startswith("MIXED_GRAMMAR_"):
                    environment.pop(key)
        else:
            command = driver.command("auto" if backend == "none" else backend)
            environment = dict(driver.environment)
            environment["MIXED_GRAMMAR_DIRECTORY"] = str(REFERENCE / "grammars")
        tree = set()
        with server(command, environment, log) as (base, parent_pid):
            parent = psutil.Process(parent_pid)
            tree = {
                parent_pid,
                *(child.pid for child in parent.children(recursive=True)),
            }
            if backend != "none":
                try:
                    if integration == "native":
                        result = completion(
                            base,
                            "Return a number.",
                            max_tokens=4,
                            ignore_eos=False,
                            structured_outputs={"json": {"type": "number"}},
                        )
                    else:
                        case = (
                            "mgram_regex" if backend == "xgrammar" else "lgram_number"
                        )
                        result = completion(
                            base,
                            driver.prompt,
                            max_tokens=4,
                            ignore_eos=False,
                            structured_outputs={
                                "serialized_grammar_handle": reference_builds[case][
                                    "handle"
                                ]
                            },
                        )
                    request_record.update(
                        status="HTTP200",
                        token_count=len(result["ids"]),
                        finish_reason=result["finish_reason"],
                    )
                except Exception as exc:  # noqa: BLE001 -- record diagnostic and continue to shutdown
                    request_record.update(status=type(exc).__name__)
        stopped, surviving = tree_stopped(tree)
        after = shm_snapshot()
        counts = warning_counts(log)
        record = {
            "cell": cell,
            "parent_pid": parent_pid,
            "tree_pids": sorted(tree),
            "tree_stopped_or_zombie": stopped,
            "surviving_pids": surviving,
            "request": request_record,
            "resource_tracker_leaked_objects": counts,
            "resource_cleanup_clean": not any(counts.values()),
            "engine_dead_error_diagnostic": b"EngineDeadError" in log.read_bytes(),
            "shm_before": before,
            "shm_after": after,
            "shm_new_after": sorted(after.keys() - before.keys()),
            "shm_removed_during_cell": sorted(before.keys() - after.keys()),
            "log": str(log),
            "log_sha256": sha256(log),
        }
        report["cells"].append(record)
        save()
        print(cell, json.dumps({"request": request_record, "cleanup": counts}))
    report["status"] = "COMPLETE"
    save()
    print(
        json.dumps({"status": report["status"], "report": str(output / "results.json")})
    )


if __name__ == "__main__":
    main()
