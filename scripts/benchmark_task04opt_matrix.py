"""Run the diagnostic services serially; no concurrent performance jobs.

This is a convenience driver for the request-correlated trace runner. It keeps
the baseline checkout immutable and writes every command/result under a new
output directory. Final uninstrumented measurements remain a separate run.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = []
    if args.group in {"all", "hot"}:
        for runtime, domains, label in ((args.baseline, "native,P4", "baseline"),
                                        (ROOT, "P4", "optimized")):
            for preparation in ("prepared", "inline"):
                jobs.append((f"{label}-{preparation}", runtime,
                    ["--domains", domains, "--prepare-mode", preparation,
                     "--lengths", "64,3500", "--concurrencies", "1,4", "--repeat", str(args.repeat)]))
    if args.group in {"all", "delay"}:
        for delay, mode in ((0, "sleep"), (100, "sleep"), (1000, "sleep"), (1000, "busy")):
            jobs.append((f"delay-{delay}-{mode}", args.baseline,
                ["--domains", "P4", "--prepare-mode", "prepared", "--lengths", "64",
                 "--concurrencies", "1", "--repeat", "20", "--delay-us", str(delay), "--delay-mode", mode]))
    if args.group in {"all", "cold"}:
        for runtime, domains, label in ((args.baseline, "native,P4", "baseline"),
                                        (ROOT, "P4", "optimized")):
            jobs.append((f"{label}-cold-mix", runtime,
                ["--domains", domains, "--prepare-mode", "prepared", "--lengths", "3500",
                 "--concurrencies", "4", "--repeat", "3", "--scenario", "cold_mix"]))
    records = []
    for name, runtime, extra in jobs:
        command = [sys.executable, str(ROOT / "scripts/benchmark_task04opt_trace.py"),
            "--runtime-root", str(runtime), "--output", str(args.output / name), "--trace", "on", *extra]
        record = {"name": name, "command": command, "status": "RUNNING"}
        records.append(record)
        manifest = args.output / "matrix.json"
        manifest.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n")
        print("RUN", name, flush=True)
        with (args.output / (name + ".log")).open("w") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        record["returncode"] = result.returncode
        record["status"] = "PASS" if result.returncode == 0 else "FAIL"
        manifest.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n")
        assert result.returncode == 0, (name, "inspect log", args.output / (name + ".log"))
        subprocess.run([sys.executable, str(ROOT / "scripts/t04opt_trace_summary.py"),
                        str(args.output / name)], check=True)
        print("PASS", name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--group", choices=("hot", "delay", "cold", "all"), default="all")
    parser.add_argument("--repeat", type=int, default=4)
    main(parser.parse_args())
