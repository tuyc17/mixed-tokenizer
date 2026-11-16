"""Check cross-clock consistency before using local HTTP samples for latency.

The native API metrics use wall-clock arrival times; the client uses a monotonic
clock. A completed ID comparison alone cannot validate timings across host clock
or suspension anomalies. Preserve every sample and flag inconsistent phases;
never repair their timestamps or remove them silently from a mean.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "artifacts/t04opt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RAW / "timing-audit.json")
    args = parser.parse_args()
    results = []
    groups = [(name, RAW / "untraced-v1" / name) for name in ("hot", "tpot", "cold")]
    groups += [
        ("prepared-v1", RAW / "untraced-v1/prepared"),
        ("prepared-v2", RAW / "untraced-v2/prepared"),
    ]
    tolerance_ms = 2.0
    for label, directory in groups:
        manifest = json.loads((directory / "matrix.json").read_text())
        assert manifest["status"] == "PASS"
        phases = []
        for job in manifest["jobs"]:
            report = json.loads((Path(job["output"]) / "summary.json").read_text())
            for phase in report["phases"]:
                if phase["warmup"]:
                    continue
                samples, deltas = phase["samples"], phase["histogram_deltas"]
                row = {
                    "job": job["index"],
                    "label": job["label"],
                    "pattern": phase["pattern"],
                    "length": phase["length"],
                    "concurrency": phase["concurrency"],
                    "repeat": phase["repeat"],
                    "observations": [],
                }
                for native, client in (
                    ("time_to_first_token_seconds", "HTTP_TTFT_ms"),
                    ("e2e_request_latency_seconds", "HTTP_wall_ms"),
                ):
                    count = deltas[f"vllm:{native}_count"]
                    assert count == len(samples), (label, row, count)
                    server_ms = deltas[f"vllm:{native}_sum"] / count * 1000
                    client_ms = statistics.mean(sample[client] for sample in samples)
                    row["observations"].append(
                        {
                            "native_metric": native,
                            "server_mean_ms": server_ms,
                            "client_metric": client,
                            "client_mean_ms": client_ms,
                            "server_minus_client_ms": server_ms - client_ms,
                            "consistent_upper_bound": server_ms >= 0
                            and server_ms <= client_ms + tolerance_ms,
                        }
                    )
                phases.append(row)
        inconsistent = [
            row
            for row in phases
            if not all(o["consistent_upper_bound"] for o in row["observations"])
        ]
        results.append(
            {
                "group": label,
                "functional_run_passed": True,
                "timing_consistent": not inconsistent,
                "measured_phases": len(phases),
                "inconsistent_phases": inconsistent,
                "all_phases": phases,
            }
        )
    # The known first prepared run remains archived as timing-anomalous evidence.
    # All matrices used for fresh latency comparisons must pass independently.
    accepted = all(
        row["timing_consistent"] for row in results if row["group"] != "prepared-v1"
    )
    output = {
        "status": "PASS" if accepted else "FAIL",
        "tolerance_ms": tolerance_ms,
        "meaning": "Necessary cross-clock upper-bound check, not a proof of a noise-free or idle host.",
        "excluded_from_latency_claims": ["prepared-v1"],
        "groups": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    for row in results:
        print(
            row["group"],
            "consistent=",
            row["timing_consistent"],
            "inconsistent_phases=",
            len(row["inconsistent_phases"]),
        )
    assert accepted, "Cross-clock timing anomalies remain in a comparison matrix"


if __name__ == "__main__":
    main()
