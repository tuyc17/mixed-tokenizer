"""Offline cohort statistics without counting shared model work per request.

Renderer-overlap statistics are temporal evidence only. Overlap does not prove
that every wait was GIL contention; OS scheduling and event-loop work coexist.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path


def overlap(start, end, spans):
    clips = sorted((max(start, a), min(end, b)) for a, b in spans if a < end and b > start)
    merged = []
    for a, b in clips:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return sum(b - a for a, b in merged) / 1e6


def summarize(directory):
    raw = json.loads((directory / "summary.json").read_text())
    reduced = json.loads((directory / "trace-summary.json").read_text())
    requests = {row["request_id"]: row for row in reduced["requests"]}
    events = {}
    for service in raw["services"]:
        for path in Path(service["trace_dir"]).glob("events-*.jsonl"):
            for line in path.read_text().splitlines():
                event = json.loads(line)
                events[(event["pid"], event["tid"], event["start_ns"], event["label"])] = event
    rows = []
    for phase in raw["phases"]:
        if phase["warmup"] or phase["length"] != 3500 or phase["concurrency"] != 4:
            continue
        rids = {sample["request_id"] for sample in phase["samples"]}
        selected = [event for event in events.values() if rids.intersection(event["rids"])]
        labels = collections.defaultdict(list)
        for event in selected:
            labels[event["label"]].append(event)
        model = labels["CPUModelRunner.execute_model"]
        schedule = labels["Scheduler.schedule"]
        native_arrivals = [requests[rid]["points_ns"]["engine_received"] for rid in rids]
        api_arrivals = [requests[rid]["points_ns"]["api_received"] for rid in rids]
        row = {"domain": phase["domain"], "mode": phase["mode"], "repeat": phase["repeat"],
            "model_unique_steps": len(model),
            "model_unique_wall_ms": sum(e["end_ns"] - e["start_ns"] for e in model) / 1e6,
            "model_unique_thread_cpu_ms": sum(e["thread_cpu_ns"] for e in model) / 1e6,
            "model_OMP_worker_CPU_included": False,
            "scheduled_tokens_total": sum(e["scheduled_tokens"] for e in schedule),
            "scheduled_tokens_histogram": dict(collections.Counter(e["scheduled_tokens"] for e in schedule)),
            "requests_per_step_histogram": dict(collections.Counter(len(e["scheduled"]) for e in schedule)),
            "engine_arrival_spread_ms": (max(native_arrivals) - min(native_arrivals)) / 1e6,
            "api_arrival_spread_ms": (max(api_arrivals) - min(api_arrivals)) / 1e6,
            "request_details": []}
        for rid in sorted(rids):
            points = requests[rid]["points_ns"]
            other = [(e["start_ns"], e["end_ns"]) for e in labels["renderer_worker"] if rid not in e["rids"]]
            detail = {"request_id": rid}
            for left, right in (("api_received", "renderer_submit"),
                                ("renderer_worker_end", "renderer_await_resume"),
                                ("renderer_await_resume", "input_processor_start")):
                key = left + "__" + right
                detail[key] = {"wall_ms": (points[right] - points[left]) / 1e6,
                               "overlap_other_renderer_worker_ms": overlap(points[left], points[right], other)}
            row["request_details"].append(detail)
        rows.append(row)
    return {"source": str(directory), "unique_key": "pid,tid,start_ns,label", "cohorts": rows,
            "notes": "Overlap is not causal CPU attribution. Shared model events count once per cohort, not once per request."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    result = summarize(args.directory)
    path = args.directory / "trace-cohorts.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(path)
