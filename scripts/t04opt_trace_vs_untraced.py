"""Read existing traced/untraced records without starting any service.

Histogram residuals identify boundaries only. In particular, server_other is
not CPU or compilation time, and a trace-on/off difference from separate runs
is not a controlled measurement of pure instrumentation cost.
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def collect(path, label, *, domain, pattern):
    report = json.loads(path.read_text())
    assert report["status"] == "PASS", path
    phases = [phase for phase in report["phases"] if not phase["warmup"]
              and phase["length"] == 3500 and phase["concurrency"] == 4
              and phase["domain"] == domain and phase["pattern"] == pattern]
    samples = [sample for phase in phases for sample in phase["samples"]]
    assert samples, path
    count = len(samples)

    def histogram_ms(name):
        key = "vllm:" + name + "_seconds"
        actual_count = sum(phase["histogram_deltas"][key + "_count"] for phase in phases)
        assert actual_count == count, (path, key, actual_count, count)
        return sum(phase["histogram_deltas"][key + "_sum"] for phase in phases) * 1000 / count

    http = statistics.mean(sample["HTTP_TTFT_ms"] for sample in samples)
    server = histogram_ms("time_to_first_token")
    queue = histogram_ms("request_queue_time")
    prefill = histogram_ms("request_prefill_time")
    values = {"HTTP_TTFT_ms": http, "server_TTFT_ms": server,
              "queue_ms": queue, "prefill_ms": prefill,
              "HTTP_minus_server_ms": http - server,
              "server_other_ms": server - queue - prefill,
              "client_preparation_wall_ms": statistics.mean(sample["preparation_wall_ns"] for sample in samples) / 1e6,
              "client_preparation_thread_cpu_ms": statistics.mean(sample["preparation_cpu_ns"] for sample in samples) / 1e6,
              "trusted_TTFT_ms": statistics.mean(sample["trusted_TTFT_ms"] for sample in samples),
              "dispatch_to_headers_ms": statistics.mean(sample["headers_ns"] - sample["dispatch_ns"] for sample in samples) / 1e6,
              "headers_to_first_token_ms": statistics.mean(sample["first_token_ns"] - sample["headers_ns"] for sample in samples) / 1e6,
              "batch_dispatch_spread_ms": statistics.mean(max(sample["dispatch_ns"] for sample in phase["samples"])
                  - min(sample["dispatch_ns"] for sample in phase["samples"]) for phase in phases) / 1e6}
    batch_means = [statistics.mean(sample["HTTP_TTFT_ms"] for sample in phase["samples"]) for phase in phases]
    assert abs(http - sum(values[name] for name in ("queue_ms", "prefill_ms", "HTTP_minus_server_ms", "server_other_ms"))) < 1e-9
    return {"source": str(path), "label": label, "pattern": pattern,
            "trace": report["arguments"]["trace"], "prepare_mode": report["arguments"]["prepare_mode"],
            "requests": count, "batches": len(phases), "means": values,
            "batch_HTTP_means_ms": batch_means,
            "request_bytes": sorted({sample["request_bytes"] for sample in samples})}


def summarize():
    records = []
    for path in sorted((ROOT / "artifacts/t04opt/untraced-v1/hot").glob("??-?/summary.json")):
        label = path.parent.name[-1]
        for pattern in ("repeat", "natural", "distinct"):
            records.append(collect(path, label, domain="native" if label == "N" else "P4", pattern=pattern))
    for directory, label, domain in (("baseline-inline", "N", "native"),
                                     ("baseline-inline", "B", "P4"),
                                     ("optimized-inline", "O", "P4")):
        records.append(collect(ROOT / "artifacts/t04opt/diagnostic-v1" / directory / "summary.json",
                               label, domain=domain, pattern="repeat"))
    grouped = defaultdict(list)
    for record in records:
        grouped[(record["trace"], record["label"], record["pattern"])].append(record)
    groups = []
    for (trace, label, pattern), members in grouped.items():
        count = sum(member["requests"] for member in members)
        values = {key: sum(member["means"][key] * member["requests"] for member in members) / count
                  for key in members[0]["means"]}
        groups.append({"trace": trace, "label": label, "pattern": pattern,
                       "requests": count, "means": values,
                       "service_HTTP_means_ms": [member["means"]["HTTP_TTFT_ms"] for member in members],
                       "batch_HTTP_means_ms": [value for member in members for value in member["batch_HTTP_means_ms"]]})
    differences = []
    for trace, pattern in (("off", "repeat"), ("off", "natural"), ("off", "distinct"), ("on", "repeat")):
        before = next(g for g in groups if (g["trace"], g["label"], g["pattern"]) == (trace, "B", pattern))
        after = next(g for g in groups if (g["trace"], g["label"], g["pattern"]) == (trace, "O", pattern))
        differences.append({"trace": trace, "pattern": pattern,
                            "O_minus_B_ms": {key: after["means"][key] - value for key, value in before["means"].items()},
                            "HTTP_change_percent": (after["means"]["HTTP_TTFT_ms"] / before["means"]["HTTP_TTFT_ms"] - 1) * 100})
    return {"status": "PASS", "scope": "Existing L3500/c4 inline runs only; no new services or probes.",
            "records": records, "groups": groups, "differences": differences,
            "notes": ["Traced B/O use one service each; untraced B/O use two services each in NBOOBN order.",
                      "server_other includes renderer and other API/IPC/output boundary intervals, not just compilation.",
                      "arrival_time is set before tokenization in BaseRenderer.render_cmpl_async and carried into InputProcessor.",
                      "HTTP-minus-server remains a boundary residual and cannot identify client GIL versus server/network work.",
                      "Separate trace-on/off runs confound instrumentation with service/model timing and arrival-shape drift.",
                      "Prepared trace-off repeat follow-up is pending and is not represented by these inline records."]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/t04opt/trace-vs-untraced.json")
    args = parser.parse_args()
    result = summarize()
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(args.output)
