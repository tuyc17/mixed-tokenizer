"""Audit real serialized budget artifacts without exporting any byte table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads((args.matrix / "summary.json").read_text())
    rows = []
    for case in summary["cases"]:
        for profile in case["profiles"]:
            folder = args.matrix / case["id"] / profile
            native = json.loads((folder / "comparison/compiled.native.json").read_text())
            mixed = json.loads((folder / "comparison/compiled.mixed.json").read_text())
            plan = json.loads((folder / "dumps/mixed_compilation_plan.json").read_text())
            has_budget = any(rule[5] >= 0 for rule in native["grammar"]["rules"])
            present = "utf8_start_bytes" in mixed
            plan_present = "utf8_start_bytes" in plan
            row = {"id": case["id"], "profile": profile, "has_character_budget": has_budget,
                   "native_compiled_uses_default": "utf8_start_bytes" not in native,
                   "candidate_compiled_field_present": present, "mixed_plan_field_present": plan_present}
            assert row["native_compiled_uses_default"]
            if has_budget:
                assert present and plan_present, (case["id"], profile, "missing transported predicate")
                values = mixed["utf8_start_bytes"]
                row.update(distinct_byte_count=len(set(values)), byte_count=len(values),
                           compiled_and_plan_predicates_equal=values == plan["utf8_start_bytes"],
                           prefix_binds_mapped_ascii=values[:128] == plan["ascii_bytes"],
                           normalized_predicate_equal=case["profiles"][profile]["compiled"]["metadata"]
                               ["utf8_start_predicate"]["equal"])
                assert len(values) == len(set(values)) == 192
                assert row["compiled_and_plan_predicates_equal"]
                assert row["prefix_binds_mapped_ascii"] and row["normalized_predicate_equal"]
            else:
                assert not present and not plan_present, (case["id"], profile, "unexpected non-budget extension")
            rows.append(row)
    budget_count = sum(row["has_character_budget"] for row in rows)
    result = {"all_pass": True, "compiled_pairs_audited": len(rows),
              "character_budget_candidates": budget_count,
              "non_character_candidates_unchanged": len(rows) - budget_count,
              "note": "Every actual mixed budget artifact contains the predicate. Public native CompiledGrammar absence still denotes its native default; this is not a universal missing-field rejection claim.",
              "records": rows}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "records"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
