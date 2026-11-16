"""Reduce request traces into mutually exclusive TTFT intervals and overlaps.

Intervals sum to HTTP TTFT. Auxiliary synchronous wall/CPU spans overlap these
intervals and must never be added again. A missing trace boundary is an error;
we do not rename an unmeasured residual as CPU or compilation time.
"""
from __future__ import annotations

import argparse
import collections
import json
import statistics
from itertools import pairwise
from pathlib import Path


def summarize(directory):
    report = json.loads((directory / "summary.json").read_text())
    traces = {}
    for service in report["services"]:
        events = [json.loads(line) for file in Path(service["trace_dir"]).glob("events-*.jsonl")
                  for line in file.read_text().splitlines()]
        for event in events:
            for rid in event["rids"]:
                traces.setdefault(rid, []).append(event)
    output = {"source": str(directory), "status": report["status"], "requests": [], "groups": [],
        "attribution_notes": [
            "The 15 intervals are exclusive and sum to each request's HTTP TTFT.",
            "Auxiliary spans are inclusive and may be shared across request IDs; never sum per-request CPU into process CPU.",
            "Auxiliary wall is clipped at HTTP TTFT; crossing-span CPU is kept unassigned, not estimated proportionally.",
            "grammar_init_to_worker includes submission overhead; it is not pure thread-pool queue time.",
            "grammar_wrapper_end_to_first_schedule measures boundaries, not Future publication; it can be negative.",
            "empty_statuses records the first captured status in each aggregated run, not every empty loop.",
        ]}
    groups = collections.defaultdict(list)
    for phase in report["phases"]:
        for sample in phase["samples"]:
            if phase["warmup"]:
                continue
            rid = sample["request_id"]
            events = sorted(traces[rid], key=lambda e: e["start_ns"])
            by_label = collections.defaultdict(list)
            for event in events:
                by_label[event["label"]].append(event)

            def first(label, *, by_label=by_label, rid=rid):
                assert by_label[label], (rid, "missing", label)
                return by_label[label][0]

            scheduled = [event for event in by_label["Scheduler.schedule"]
                         if any(rid in key and value for key, value in event["scheduled"].items())]
            generated = [event for event in by_label["Scheduler.update_from_output"]
                         if event["token_counts"].get(rid)]
            processed = [event for event in by_label["OutputProcessor.process_outputs"]
                         if event["token_counts"].get(rid)]
            assert scheduled and generated and processed, rid
            first_output, output_process = generated[0], processed[0]
            points = [
                ("client_dispatch", sample["dispatch_ns"]),
                ("api_received", first("api_received")["start_ns"]),
                ("renderer_submit", first("renderer_submit")["start_ns"]),
                ("renderer_worker_start", first("renderer_worker")["start_ns"]),
                ("renderer_worker_end", first("renderer_worker")["end_ns"]),
                ("renderer_await_resume", first("renderer_await")["end_ns"]),
                ("input_processor_start", first("InputProcessor.process_inputs")["start_ns"]),
                ("input_processor_end", first("InputProcessor.process_inputs")["end_ns"]),
                ("engine_received", first("EngineCore.preprocess_add_request")["start_ns"]),
                ("engine_preprocess_end", first("EngineCore.preprocess_add_request")["end_ns"]),
                ("first_schedule_start", scheduled[0]["start_ns"]),
                ("engine_first_output", first_output["end_ns"]),
                ("api_output_process_start", output_process["start_ns"]),
                ("api_output_process_end", output_process["end_ns"]),
                ("asgi_first_token_send", first("asgi_first_token_body")["start_ns"]),
                ("client_first_token", sample["first_token_ns"]),
            ]
            intervals = {}
            for (left, a), (right, b) in pairwise(points):
                assert b >= a, (rid, left, right, (b - a) / 1e6)
                intervals[left + "__" + right] = (b - a) / 1e6
            assert abs(sum(intervals.values()) - sample["HTTP_TTFT_ms"]) < 1e-8
            auxiliaries = {}
            for label, spans in by_label.items():
                selected = [event for event in spans if event["start_ns"] < sample["first_token_ns"]
                            and event["end_ns"] >= sample["dispatch_ns"]]
                complete = [event for event in selected if event["start_ns"] >= sample["dispatch_ns"]
                            and event["end_ns"] <= sample["first_token_ns"]]
                crossing = [event for event in selected if event not in complete]
                auxiliaries[label] = {
                    "calls": sum(e.get("count", 1) for e in selected),
                    "wall_ms": (sum(e.get("step_wall_ns", e["end_ns"] - e["start_ns"]) for e in complete)
                                + sum(min(e["end_ns"], sample["first_token_ns"]) - max(e["start_ns"], sample["dispatch_ns"])
                                      for e in crossing if "step_wall_ns" not in e)) / 1e6,
                    # CPU cannot be proportionally assigned across a boundary.
                    # Only fully contained spans contribute this CPU subtotal.
                    "thread_cpu_ms": sum(e.get("thread_cpu_ns", 0) for e in complete) / 1e6,
                    "crossing_spans": len(crossing),
                    "unassigned_crossing_thread_cpu_ms": sum(e.get("thread_cpu_ns", 0) for e in crossing) / 1e6,
                    "unassigned_crossing_aggregate_wall_ms": sum(e.get("step_wall_ns", 0) for e in crossing) / 1e6,
                    "has_thread_cpu": all("thread_cpu_ns" in e for e in selected),
                }
            grammar = first("StructuredOutputManager._create_grammar")
            admitted = first("StructuredOutputManager.grammar_init")
            row = {"request_id": rid, "domain": phase["domain"], "length": phase["length"],
                "concurrency": phase["concurrency"], "pattern": phase["pattern"],
                "mode": phase["mode"], "repeat": phase["repeat"], "item": sample["item"],
                "HTTP_TTFT_ms": sample["HTTP_TTFT_ms"], "intervals_ms": intervals,
                "auxiliary_overlapping_spans": auxiliaries,
                "grammar_init_to_worker_ms": (grammar["start_ns"] - admitted["start_ns"]) / 1e6,
                "grammar_worker_wall_ms": (grammar["end_ns"] - grammar["start_ns"]) / 1e6,
                "grammar_wrapper_end_to_first_schedule_ms": (scheduled[0]["start_ns"] - grammar["end_ns"]) / 1e6,
                "points_ns": dict(points),
                "intervention": sample.get("intervention"),
                "compile_handle_context_present": [e.get("context_present_at_entry") for e in by_label["MixedGrammarCompiler.compile_handle"]],
                "empty_statuses": [e.get("status_after") for e in by_label["empty_engine_steps"]]}
            output["requests"].append(row)
            groups[(row["domain"], row["length"], row["concurrency"], row["pattern"],
                    row["mode"], row["item"] != "long",
                    (row["intervention"] or {}).get("case"))].append(row)
    for key, rows in groups.items():
        auxiliary_labels = set.union(*(set(row["auxiliary_overlapping_spans"]) for row in rows))
        summary = {"domain": key[0], "length": key[1], "concurrency": key[2], "pattern": key[3],
            "mode": key[4], "cold_request": key[5], "intervention": rows[0]["intervention"], "n": len(rows),
            "mean_HTTP_TTFT_ms": statistics.mean(r["HTTP_TTFT_ms"] for r in rows),
            "mean_intervals_ms": {name: statistics.mean(r["intervals_ms"][name] for r in rows)
                                  for name in rows[0]["intervals_ms"]},
            "mean_auxiliary": {label: {stat: statistics.mean(r["auxiliary_overlapping_spans"].get(label, {}).get(stat, 0) for r in rows)
                                      for stat in ("calls", "wall_ms", "thread_cpu_ms", "crossing_spans",
                                                   "unassigned_crossing_thread_cpu_ms", "unassigned_crossing_aggregate_wall_ms")}
                               for label in sorted(auxiliary_labels)}}
        for name in ("grammar_init_to_worker_ms", "grammar_worker_wall_ms", "grammar_wrapper_end_to_first_schedule_ms"):
            summary["mean_" + name] = statistics.mean(r[name] for r in rows)
        output["groups"].append(summary)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    result = summarize(args.directory)
    path = args.directory / "trace-summary.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    for group in result["groups"]:
        print(group["domain"], group["pattern"], group["length"], group["concurrency"],
              group["mode"], "cold=" + str(group["cold_request"]),
              "n=" + str(group["n"]), "TTFT_ms=" + str(round(group["mean_HTTP_TTFT_ms"], 3)))
    print(path)
