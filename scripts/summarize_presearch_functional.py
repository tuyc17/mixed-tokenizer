"""Build a small pre-research functional-equivalence summary, not a Stage-4 gate."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEST_DRIVER = ROOT / "tests/test_tiny_constrained_generation.py"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def record(path: Path) -> dict:
    return {"path": str(path.resolve()), "sha256": sha256(path)}


def validate_tiny(report: dict) -> dict:
    require(report["format"] == "tiny-real-forward-constrained-e2e-v1", "tiny format")
    runs = report["runs"]
    summary = report["summary"]
    require(summary["passed"] == summary["expected"] == len(runs), "tiny run scope")
    require(summary["failed_attempts"] == 0, "tiny failed attempts")
    require(all(run["passed"] for run in runs), "tiny run failed")
    compared = [run for run in runs if run["execution_mode"] == "native_mixed"]
    require(compared, "no existing native/mixed comparisons")
    require(
        all(step["masks_equal"] is True for run in compared for step in run["steps"]),
        "existing native/mixed mask mismatch",
    )
    require(
        any(
            run["backend"] == "xgrammar" and run["category"] == "regex"
            for run in compared
        ),
        "missing existing XGrammar real-forward comparison",
    )
    structural = [
        run
        for run in compared
        if run["backend"] == "llguidance" and run["category"] == "structural_tag"
    ]
    require(len(structural) == 1, "missing existing LLGuidance StructTag comparison")
    comparisons = sum(len(run["steps"]) for run in compared)
    require(comparisons > 0, "no existing mask comparisons")
    return {
        "native_mixed_runs": len(compared),
        "full_mask_comparisons": comparisons,
        "forward_calls": sum(run["forward_calls"] for run in compared),
        "weights_sha256": report["weights_sha256"],
    }


def validate_multipleof(report: dict) -> dict:
    require(
        report["format"] == "scheme3-presearch-multipleof-real-forward-v1",
        "multipleOf format",
    )
    require(
        report["case"]["grammar"]
        == {"type": "number", "multipleOf": 0.3, "minimum": 0.3},
        "not the explicit decimal multipleOf case",
    )
    require(report["driver_sha256"] == sha256(TEST_DRIVER), "multipleOf driver drift")
    execution = report["execution"]
    require(execution["backend"] == "llguidance", "multipleOf backend")
    require(execution["mode"] == "native_mixed", "multipleOf comparison mode")
    require(execution["native_no_forcing"] is True, "native forcing was not disabled")
    require(execution["fast_forward_tokens"] is False, "fast-forward was enabled")
    require(execution["full_storage_mask_compared"] is True, "partial mask comparison")
    run = report["run"]
    require(run["passed"] is True and run["text"] == "80.1", "multipleOf output")
    require(run["generated_token_ids"] == [23, 15, 13, 16], "multipleOf token IDs")
    require(run["forward_calls"] == len(run["steps"]) == 4, "multipleOf forward scope")
    require(
        run["constraint_interventions"] == 4, "multipleOf constraints were inactive"
    )
    require(
        all(step["masks_equal"] is True for step in run["steps"]), "multipleOf mask"
    )
    require(
        all(step["storage_words"] == 7761 for step in run["steps"]),
        "multipleOf incomplete storage mask",
    )
    summary = report["summary"]
    for name in (
        "all_masks_equal",
        "native_mixed_accepting_equal",
        "trusted_equals_native",
        "schema_valid",
    ):
        require(summary[name] is True, f"multipleOf {name}")
    require(summary["model_quality_evidence"] is False, "unexpected quality claim")
    return {
        "forward_calls": 4,
        "full_mask_comparisons": 4,
        "constraint_interventions": 4,
        "generated_token_ids": run["generated_token_ids"],
        "text": run["text"],
        "weights_sha256": report["model"]["weights_sha256"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiny-report", type=Path, required=True)
    parser.add_argument("--multipleof-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tiny_path = args.tiny_report.resolve(strict=True)
    multipleof_path = args.multipleof_report.resolve(strict=True)
    output = args.output.resolve()
    require(not output.exists(), f"summary already exists: {output}")

    tiny_document = load(tiny_path)
    multipleof_document = load(multipleof_path)
    tiny = validate_tiny(tiny_document)
    multipleof = validate_multipleof(multipleof_document)
    require(
        tiny["weights_sha256"] == multipleof["weights_sha256"],
        "reports use different model weights",
    )
    model = multipleof_document["model"]
    summary = {
        "task": "SCHEME3_PRESEARCH_FUNCTIONAL_SUMMARY",
        "format": "scheme3-presearch-functional-summary-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "scope": "fixed-random-weight real-forward native/mixed functional equivalence",
        "model": {
            "class": model["class"],
            "source_tokenizer_model": model["source_tokenizer_model"],
            "source_tokenizer_revision": model["source_tokenizer_revision"],
            "weights": "fixed-random-one-layer",
            "weights_sha256": model["weights_sha256"],
            "num_hidden_layers": model["num_hidden_layers"],
            "hidden_size": model["hidden_size"],
            "vocab_size": model["vocab_size"],
        },
        "acceptance": {
            "real_forward_executed": True,
            "native_mixed_full_bitmask_equal": True,
            "multipleof_decimal_covered": True,
            "multipleof_accepting_equal": True,
            "multipleof_trusted_native_text_equal": True,
            "multipleof_schema_valid": True,
        },
        "coverage": {
            "existing_native_mixed_runs": tiny["native_mixed_runs"],
            "existing_full_mask_comparisons": tiny["full_mask_comparisons"],
            "multipleof_forward_calls": multipleof["forward_calls"],
            "multipleof_full_mask_comparisons": multipleof["full_mask_comparisons"],
            "multipleof_constraint_interventions": multipleof[
                "constraint_interventions"
            ],
            "multipleof_generated_token_ids": multipleof["generated_token_ids"],
            "multipleof_text": multipleof["text"],
            "total_native_mixed_full_mask_comparisons": (
                tiny["full_mask_comparisons"] + multipleof["full_mask_comparisons"]
            ),
        },
        "evidence": {
            "existing_tiny_real_forward": record(tiny_path),
            "explicit_multipleof_real_forward": record(multipleof_path),
            "multipleof_driver": record(TEST_DRIVER),
        },
        "method": (
            "Each step uses one real model forward, compares native/mixed full storage "
            "masks on the same prefix, and feeds the selected token ID to both matchers."
        ),
        "model_quality_evidence": False,
        "performance_evidence": False,
        "production_rollout_approval": False,
        "limitations": [
            "Random-weight execution-path evidence only; no pretrained semantic-quality claim.",
            "XGrammar StructTag remains a reviewed LLGuidance fallback case.",
            "No signature-distribution, fault-matrix, performance, or production acceptance claim.",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {"status": "PASS", "output": str(output), "coverage": summary["coverage"]}
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
