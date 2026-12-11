#!/usr/bin/env python3
"""Read-only MiniMax v4 additive dependency errata bound to reviewed Kimi v7."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import verify_p4_minimax_cache_equivalence as harness

V4 = ROOT / "verification/reports/nine-model-p4/minimax-fixture-v4.json"
V6 = ROOT / "verification/reports/nine-model-p4/kimi-fixtures-v6.json"
V7 = ROOT / "verification/reports/nine-model-p4/kimi-fixtures-v7.json"
REVIEW = ROOT / "verification/reports/nine-model-p4/kimi-native-code-review-v2.json"
FINAL = ROOT / "verification/reports/nine-model-p4/minimax-fixture-v4-dependency-errata.json"
CPU = ROOT.parent / "vllm/vllm/model_executor/layers/fused_moe/experts/cpu_moe.py"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
EXPECTED = {
    "v4": "f33ddec32417e4683542b33650359d92d7e4890edefac48631d8865b88d19e78",
    "v6": "6f84b983cbde13a8cc218c8cc7edc796f09d106cb0f346df04f97fe191327bb4",
    "v7": "e73aef34a10ccd90e74d9f9a794cf21e7529c7474ccb7190420e202c5de2ea30",
    "review": "8b1388e6769692bf11bbedb1a8df9d0a9172db19763aedb176660ea2e8a287f7",
    "cpu": "c1a148f20be601ed67f0bc9ad3fb99bffdfa3fa30ffa7c6f0a35d49ac911d741",
}


def build_report() -> dict:
    actual = {name: sha256(path) for name, path in (
        ("v4", V4), ("v6", V6), ("v7", V7), ("review", REVIEW), ("cpu", CPU)
    )}
    v4 = json.loads(V4.read_text(encoding="utf-8"))
    v7 = json.loads(V7.read_text(encoding="utf-8"))
    review = json.loads(REVIEW.read_text(encoding="utf-8"))
    binding = v7["final_regression_binding"]
    expected_tests = {"builder": None, "kimi_full": 28, "minimax_full": 17, "qwen_full": 7}
    logs = {}
    for name, item in binding["commands"].items():
        path = Path(item["path"])
        current = sha256(path) if path.is_file() else None
        review_item = review["regression_logs"].get(name, {})
        valid = (
            item["status"] == "PASS"
            and item["tests"] == expected_tests[name]
            and current == item["sha256"]
            and review_item.get("path") == item["path"]
            and review_item.get("sha256") == item["sha256"]
            and review_item.get("status") == "PASS"
            and (
                expected_tests[name] is None
                or review_item.get("declared_tests")
                == review_item.get("observed_tests_in_log")
                == expected_tests[name]
            )
        )
        logs[name] = {**item, "current_sha256": current, "valid": valid}
    sources = {}
    for name, recorded in binding["source_sha256_after_regressions"].items():
        path = ROOT.parent / name
        current = sha256(path) if path.is_file() else None
        review_hash = review["source_and_artifact_verification"]["source_sha256"].get(name)
        sources[name] = {
            "recorded_sha256": recorded,
            "current_sha256": current,
            "review_sha256": review_hash,
            "unchanged": current == recorded == review_hash,
        }
    artifacts = {}
    for profile, records in binding["artifact_sha256_after_regressions"].items():
        directory = Path(v7["artifacts"][profile])
        artifacts[profile] = {}
        for name, recorded in records.items():
            path = directory / name
            current = sha256(path) if path.is_file() else None
            review_hash = review["source_and_artifact_verification"]["artifact_sha256"][profile].get(name)
            artifacts[profile][name] = {
                "recorded_sha256": recorded,
                "current_sha256": current,
                "review_sha256": review_hash,
                "unchanged": current == recorded == review_hash,
            }
    smoke = harness._kimi_smoke_summary(V7, actual["cpu"])
    old_v5 = ROOT / "verification/reports/nine-model-p4/kimi-fixtures-v5.json"
    closed = review.get("closed_findings", [])
    gates = {
        "exact_frozen_hashes": actual == EXPECTED,
        "minimax_v4_own_numerics_unchanged": (
            v4["status"] == "PASS"
            and all(v4["gates"].values())
            and v4["counts"]["bitwise_comparisons"] == 24
            and v4["counts"]["minimax_regression_tests"] == 17
            and v4["counts"]["qwen_regression_tests"] == 7
        ),
        "review_v2_pass_read_only": (
            review["overall"] == "PASS"
            and review["mode"] == "READ_ONLY"
            and review["review_actions"] == {
                "source_report_or_existing_artifact_modified": False,
                "builders_run": False,
                "tests_run": False,
                "servers_started": False,
                "kimi_artifact_directories_written": False,
                "failure_logs_created": [],
                "only_new_file": str(REVIEW),
            }
        ),
        "v7_authoritative_binding": (
            v7["status"] == "PASS"
            and v7["profiles"] == {"kimi26": "PASS", "kimi3": "PASS"}
            and review["authoritative_report"]["path"] == str(V7)
            and review["authoritative_report"]["expected_sha256"] == EXPECTED["v7"]
            and review["authoritative_report"]["actual_sha256_before_issuance"] == EXPECTED["v7"]
            and review["authoritative_report"]["frozen_hash_match"] is True
        ),
        "six_crosslinks_and_old_v5_quarantine": (
            len(closed) == 2
            and all(item["status"] == "CLOSED" for item in closed)
            and closed[0]["six_of_six_crosslinks_pass"] is True
            and closed[0]["independent_hash_unit_test_present_in_bound_log"] is True
            and closed[1]["original_path_present"] is False
            and not old_v5.exists()
            and binding["six_split_monolithic_hash_crosslinks_verified"] is True
        ),
        "v6_preserved_but_superseded": (
            v7["v6_report_preserved"] == str(V6)
            and v7["v6_report_sha256"] == EXPECTED["v6"]
            and review["prior_review"]["reviewed_v6_sha256"] == EXPECTED["v6"]
            and review["prior_review"]["current_bytes_match_v7_binding"] is True
        ),
        "regression_28_17_7_logs": (
            set(logs) == set(expected_tests) and all(x["valid"] for x in logs.values())
        ),
        "sources_unchanged": bool(sources) and all(x["unchanged"] for x in sources.values()),
        "artifacts_unchanged": all(
            item["unchanged"] for records in artifacts.values() for item in records.values()
        ),
        "real_k26_k3_smoke": smoke["status"] == "PASS",
        "shared_cpu_moe_frozen": (
            actual["cpu"] == binding["shared_cpu_moe_verified_before_and_after"]
            == v4["shared_cpu_moe"]["sha256"]
        ),
    }
    return {
        "schema": "nine-model-p4/minimax-fixture-v4-dependency-errata-v1",
        "status": "PASS" if all(gates.values()) else "FAIL",
        "additive_only": True,
        "base_report": {"path": str(V4), "sha256": actual["v4"], "modified": False},
        "dependency_review": {
            "status": "PASS" if all(gates.values()) else "FAIL",
            "authoritative_report": str(V7),
            "authoritative_sha256": actual["v7"],
            "independent_review": str(REVIEW),
            "independent_review_sha256": actual["review"],
            "review_overall": review["overall"],
            "v6_role": "preserved but superseded for evidence-label and old-v5 layout findings",
        },
        "corrections": [
            "Kimi v6 split/monolithic hidden/logits labels were reversed; v7 corrects and independently cross-links all six pairs.",
            "The ambiguous old Kimi v5 path is absent; its preserved bytes are explicitly invalid/unverified.",
            "These were Kimi evidence-chain findings; MiniMax v4's own 24/24 bitwise comparisons and 17/7 regressions are unchanged.",
        ],
        "gates": gates,
        "counts": {"kimi_full": 28, "minimax_full": 17, "qwen_full": 7, "crosslinks": 6},
        "regression_commands": logs,
        "source_matches": sources,
        "artifact_matches": artifacts,
        "kimi_v7_smoke": smoke,
        "generator_sha256": sha256(Path(__file__)),
        "kimi_builder_or_tests_run": False,
        "kimi_files_or_artifacts_written": False,
        "network": False,
        "scope": "additive read-only dependency evidence; tiny functional CPU fixtures only",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", default="attempt1")
    args = parser.parse_args()
    report = build_report()
    target = FINAL if report["status"] == "PASS" else ROOT / "artifacts/p4-minimax-v4" / f"dependency-errata-{args.attempt}.json"
    payload = (json.dumps(report, sort_keys=True, separators=(",", ":")) + "\n").encode()
    if target.exists():
        if target.read_bytes() != payload:
            raise FileExistsError(f"refusing to overwrite different errata: {target}")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    print(json.dumps({"status": report["status"], "report": str(target), "sha256": sha256(target)}))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
