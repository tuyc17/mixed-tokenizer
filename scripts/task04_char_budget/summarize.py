"""Summarize positive traces, extra boundaries and historical deltas separately."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def summarize(document):
    cases = document["cases"]
    populations = defaultdict(Counter)
    categories = defaultdict(Counter)
    profiles = defaultdict(Counter)
    differences = []
    for case in cases:
        populations[case.get("population", "unproved_native")][case["status"]] += 1
        categories[case["category"]][case["status"]] += 1
        for profile, row in case.get("profiles", {}).items():
            metrics = profiles[profile]
            metrics["attempted"] += 1
            metrics["compiled"] += bool(row.get("candidate_compiled"))
            compiled = row.get("compiled", {})
            metrics["serialized_equal"] += compiled.get("all_equal", False)
            metrics["cache_equal"] += compiled.get("cache", {}).get("equal", False)
            replay = row.get("replay", {})
            metrics["positive_mask_trace_equal"] += replay.get("equivalent_on_trace", False)
            metrics["positive_mask_comparisons"] += replay.get("full_mask_comparisons", 0)
            metrics["native_semantic_warning"] += bool(case.get("native_semantic_warning"))
            if row.get("status") not in ("COMPILED_ARTIFACT_EQUAL", "NATIVE_SEMANTIC_DEFECT"):
                differences.append({"id": case["id"], "profile": profile,
                                    "status": row.get("status"), "stage": row.get("stage"),
                                    "error": row.get("error"),
                                    "first_divergence": replay.get("first_divergence")})
            if "trace" in row:
                metrics["inspect_traces"] += 1
                metrics["inspect_trace_equal"] += row["trace"]["equal"]
                metrics["inspect_preserves_native_cache"] += row["inspect_does_not_change_native_cache"]["equal"]
                metrics["inspect_preserves_candidate_cache"] += row["inspect_does_not_change_candidate_cache"]["equal"]
            for boundary in row.get("negative_boundaries", []):
                metrics["negative_boundary_observations"] += 1
                metrics["negative_both_rejected"] += boundary["both_rejected"]
                metrics["negative_mask_comparisons"] += boundary["replay"]["full_mask_comparisons"]
            if "empty_boundary" in row:
                empty = row["empty_boundary"]
                metrics["empty_boundary_observations"] += 1
                metrics["empty_boundary_equivalent"] += empty["equivalent_on_trace"]
                metrics["empty_native_complete"] += empty["native_completed_before_eos"]
                metrics["empty_candidate_complete"] += empty["candidate_completed_before_eos"]
                metrics["empty_mask_comparisons"] += empty["full_mask_comparisons"]
    return {
        "case_count": len(cases),
        "unique_case_ids": len({case["id"] for case in cases}),
        "case_statuses": dict(Counter(case["status"] for case in cases)),
        "categories": {key: dict(value) for key, value in categories.items()},
        "populations": {key: dict(value) for key, value in populations.items()},
        "profiles": {key: dict(value) for key, value in profiles.items()},
        "differences": differences,
        "execution_dependency_snapshot_unchanged": document.get("source_snapshot_unchanged"),
        "actual_native_libraries": sorted({case["actual_native_library"]["sha256"]
                                            for case in cases if "actual_native_library" in case}),
        "cases_sha256": document["cases_sha256"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(json.loads(args.summary.read_text()))
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items()
                      if key not in ("categories", "populations")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
