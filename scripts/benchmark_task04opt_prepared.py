"""Repeat the key hot workload without client preparation during HTTP timing.

This follow-up addresses the difference between traced and untraced inline
results. It reuses the validated serial matrix driver with an explicit new
test-only configuration; no existing driver file or serving path is changed.
Prepared requests use the same barrier semantics as the original trace study.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import benchmark_task04opt_untraced as suite

suite.GROUPS["prepared"] = {
    "order": "NBOOBN",
    "lengths": "3500",
    "concurrencies": "4",
    "patterns": "repeat",
    "repeat": 8,
    "budget": 1,
    "prepare_mode": "prepared",
    "scenario": "hot",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline",
        type=Path,
        default=suite.ROOT.parent / "worktrees/scheme3-perf-baseline",
    )
    parser.add_argument(
        "--inputs", type=Path, default=suite.ROOT / "artifacts/t04e/inputs/inputs.json"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    args.group = "prepared"
    if args.summarize_only:
        suite.summarize(args.output.resolve())
        return
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    suite.run(args)
    assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest() == digest
    (args.output / "followup-definition.json").write_text(
        json.dumps(
            {
                "status": "PASS",
                "wrapper": str(Path(__file__).resolve()),
                "sha256": digest,
                "configuration": suite.GROUPS["prepared"],
                "reason": "Check the original prepared arrival mode without trace after inline repeated-segment gain failed to reproduce the traced magnitude.",
                "scope": "Compare B versus O within this matrix; prepared versus inline also changes arrival synchronization.",
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
