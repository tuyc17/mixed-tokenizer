"""Offline HTTP-body and renderer overlaps before renderer submission.

Request.body/json durations are inclusive wall time, not CPU time. The JSON
method remainder removes its nested body-call intervals; it still includes
framework/Python/decoder work and any scheduling delays. Union coverage avoids
adding overlapping requests or nested calls to manufacture a decomposition.
"""
from __future__ import annotations

import argparse
import collections
import json
import statistics
from pathlib import Path


def merged(intervals):
    result = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if result and start <= result[-1][1]:
            result[-1][1] = max(result[-1][1], end)
        else:
            result.append([start, end])
    return result


def duration_ms(intervals):
    return sum(end - start for start, end in merged(intervals)) / 1e6


def intersections(left, right):
    return merged((max(a, c), min(b, d)) for a, b in left for c, d in right)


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
        cohort = [event for event in events.values() if rids.intersection(event["rids"])]
        for sample in phase["samples"]:
            rid = sample["request_id"]
            points = requests[rid]["points_ns"]
            left, right = points["api_received"], points["renderer_submit"]
            own = [event for event in cohort if rid in event["rids"]
                   and event["start_ns"] < right and event["end_ns"] > left]
            body = [event for event in own if event["label"] == "Request.body"]
            json_calls = [event for event in own if event["label"] == "Request.json"]
            other = [event for event in cohort if event["label"] == "renderer_worker"
                     and rid not in event["rids"]]

            def clipped(selected, *, left=left, right=right):
                return merged((max(left, event["start_ns"]), min(right, event["end_ns"]))
                              for event in selected)

            body_intervals = clipped(body)
            json_intervals = clipped(json_calls)
            other_intervals = clipped(other)
            nested_body = [event for event in body if any(
                parent["start_ns"] <= event["start_ns"] and event["end_ns"] <= parent["end_ns"]
                and parent["pid"] == event["pid"] and parent["tid"] == event["tid"]
                for parent in json_calls)]
            nested_intervals = clipped(nested_body)
            interval_ms = (right - left) / 1e6
            covered_ms = duration_ms(body_intervals + json_intervals + other_intervals)
            row = {"request_id": rid, "domain": phase["domain"], "repeat": phase["repeat"],
                   "mode": phase["mode"], "request_bytes": sample["request_bytes"],
                   "api_to_renderer_submit_ms": interval_ms,
                   "Request.body_calls": len(body), "Request.json_calls": len(json_calls),
                   "Request.body_inclusive_wall_ms": sum(min(right, event["end_ns"]) - max(left, event["start_ns"]) for event in body) / 1e6,
                   "Request.json_inclusive_wall_ms": sum(min(right, event["end_ns"]) - max(left, event["start_ns"]) for event in json_calls) / 1e6,
                   "Request.body_union_wall_ms": duration_ms(body_intervals),
                   "Request.json_union_wall_ms": duration_ms(json_intervals),
                   "nested_body_in_json_union_wall_ms": duration_ms(nested_intervals),
                   "json_method_without_nested_body_wall_ms": duration_ms(json_intervals) - duration_ms(nested_intervals),
                   "other_renderer_union_overlap_ms": duration_ms(other_intervals),
                   "body_overlap_other_renderer_ms": duration_ms(intersections(body_intervals, other_intervals)),
                   "json_overlap_other_renderer_ms": duration_ms(intersections(json_intervals, other_intervals)),
                   "body_wall_ms_by_call_order": [(event["end_ns"] - event["start_ns"]) / 1e6
                                                  for event in sorted(body, key=lambda e: e["start_ns"])],
                   "union_own_body_json_other_renderer_ms": covered_ms,
                   "interval_not_covered_by_these_spans_ms": interval_ms - covered_ms}
            assert row["json_method_without_nested_body_wall_ms"] >= -1e-12
            assert row["interval_not_covered_by_these_spans_ms"] >= -1e-12
            rows.append(row)
    groups = collections.defaultdict(list)
    for row in rows:
        groups[(row["domain"], row["mode"])].append(row)
    output_groups = []
    for (domain, mode), members in groups.items():
        body_call_counts = {len(row["body_wall_ms_by_call_order"]) for row in members}
        assert len(body_call_counts) == 1, "body call-order comparison requires the same call count"
        output_groups.append({"domain": domain, "mode": mode, "n": len(members),
            "means": {key: statistics.mean(row[key] for row in members)
                      for key in members[0] if key not in {"request_id", "domain", "repeat", "mode", "body_wall_ms_by_call_order"}},
            "body_wall_ms_by_call_order_means": [statistics.mean(row["body_wall_ms_by_call_order"][i] for row in members)
                                                for i in range(next(iter(body_call_counts)))]})
    return {"source": str(directory), "status": "PASS", "requests": rows, "groups": output_groups,
            "notes": ["Request.body/json report inclusive wall, never CPU.",
                      "JSON minus nested body is a method wall remainder, not pure JSON decoder CPU.",
                      "Other renderer overlap is temporal evidence, not exclusive GIL attribution.",
                      "Body/json/other-renderer fields overlap and must not be added; only their union defines coverage.",
                      "Uncovered interval remains unassigned; no attempt is made to force 100% CPU attribution."]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    result = summarize(args.directory)
    path = args.directory / "trace-api.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(path)
