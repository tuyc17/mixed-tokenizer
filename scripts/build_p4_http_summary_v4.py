"""Offline strict builder for final frozen-source P4 http-summary-v4.

Only execution reports produced with the canonical final cell schema are
accepted. The common freeze and all evidence bindings are derived from those
reports; there is deliberately no summary-time freeze argument.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import aggregate_nine_model_acceptance as acceptance

from mixed_tokenizer.p5_text import P5_ALIASES, P5_BACKENDS, load_p5_text_manifest, sha256_file

DEFAULT_OUTPUT = ROOT / "verification/reports/nine-model-p4/http-summary-v4.json"
EXPECTED_KEYS = frozenset(
    (alias, backend, "F9")
    for alias in P5_ALIASES
    if alias in acceptance.MULTIMODAL_ALIASES
    for backend in P5_BACKENDS
)


def _alias_for_profile(manifest, value: object) -> str:
    acceptance._require(isinstance(value, str) and bool(value), "execution profile must be a string")
    if value in acceptance.MULTIMODAL_ALIASES:
        return value
    matches = [
        alias
        for alias in acceptance.MULTIMODAL_ALIASES
        if manifest.by_alias(alias).canonical_profile == value
    ]
    acceptance._require(len(matches) == 1, f"unknown or ambiguous execution profile: {value}")
    return matches[0]


def _discover_reports(args) -> list[Path]:
    explicit = list(args.report or [])
    roots = list(args.report_root or [])
    acceptance._require(explicit or roots, "at least one --report or --report-root is required")
    paths = list(explicit)
    for root in roots:
        acceptance._require(root.is_dir(), f"report discovery root is not a directory: {root}")
        for candidate in sorted(root.rglob("report.json")):
            document = acceptance._load_object(candidate)
            if document.get("schema") == acceptance.P4_EXECUTION_CELL_SCHEMA:
                paths.append(candidate)
    acceptance._require(paths, "no execution reports supplied or discovered")
    return [Path(os.path.abspath(os.fspath(path))) for path in paths]


def _atomic_write_new(path: Path, payload: bytes) -> None:
    if os.path.lexists(path):
        raise FileExistsError(f"refusing to overwrite immutable P4 summary: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(path):
        raise FileExistsError(f"refusing to overwrite immutable P4 summary: {path}")
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    published = False
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if os.path.lexists(path):
            raise FileExistsError(f"refusing to overwrite immutable P4 summary: {path}")
        os.link(temporary, path)
        published = True
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except BaseException:
        if published:
            path.unlink(missing_ok=True)
        raise
    finally:
        temporary.unlink(missing_ok=True)


def build_summary(args) -> dict:
    output = Path(os.path.abspath(os.fspath(args.output)))
    if os.path.lexists(output):
        raise FileExistsError(f"refusing to overwrite immutable P4 summary: {output}")
    manifest = load_p5_text_manifest(acceptance.DEFAULT_MANIFEST)
    _, exclusion_provenance, excluded = acceptance._load_exclusions(args.p4_exclusions)
    paths = _discover_reports(args)
    cells = {}
    common_freeze_raw = None
    freeze = None
    for index, path in enumerate(paths):
        label = f"execution reports[{index}]"
        report_record = acceptance._evidence(path, sha256_file(path), excluded, label)
        report = acceptance._load_object(Path(report_record["path"]))
        acceptance._require(
            report.get("schema") == acceptance.P4_EXECUTION_CELL_SCHEMA,
            f"{label}: execution cell schema mismatch",
        )
        acceptance._require(
            report.get("status") in {"PASS", "FAILED", "ERROR"},
            f"{label}: execution cell status must be PASS, FAILED, or ERROR",
        )
        alias = _alias_for_profile(manifest, report.get("profile"))
        backend = report.get("backend")
        feature = report.get("feature")
        acceptance._require(
            backend in P5_BACKENDS and feature == "F9",
            f"{label}: unexpected backend/feature",
        )
        key = (alias, backend, "F9")
        acceptance._require(key not in cells, f"{label}: duplicate final cell key {key}")
        raw_freeze = report.get("source_freeze")
        reference = acceptance._freeze_reference(raw_freeze, f"{label}.source_freeze")
        if common_freeze_raw is None:
            common_freeze_raw = copy.deepcopy(raw_freeze)
            freeze = acceptance._load_f9_source_freeze(
                {"source_freeze": raw_freeze}, excluded
            )
        else:
            acceptance._require(
                raw_freeze == common_freeze_raw,
                f"{label}: freeze reference differs literally from the common execution freeze",
            )
            acceptance._require(
                reference["id"] == freeze["id"]
                and reference["sha256"] == freeze["sha256"]
                and acceptance._path_identity(Path(reference["path"])) == freeze["identity"],
                f"{label}: freeze identity mismatch",
            )
        evidence_path = acceptance._input_path(report.get("evidence"), f"{label}.evidence")
        evidence = acceptance._evidence(
            evidence_path,
            report.get("evidence_sha256"),
            excluded,
            f"{label}.model_total_evidence",
        )
        cell = {
            "attempt": report.get("attempt"),
            "backend": backend,
            "evidence": report.get("evidence"),
            "evidence_sha256": report.get("evidence_sha256"),
            "cell_report": report_record["path"],
            "cell_report_sha256": report_record["sha256"],
            "feature": "F9",
            "profile": alias,
            "scope": report.get("scope"),
            "status": report["status"],
        }
        acceptance._validate_execution_cell_report(
            manifest, cell, report_record, evidence, freeze, key
        )
        cells[key] = cell
    acceptance._require(set(cells) == EXPECTED_KEYS, "final builder requires exactly the twelve expected keys")
    acceptance._require(len(cells) == 12 and freeze is not None, "final builder freeze/cell count mismatch")
    ordered = [
        cells[(alias, backend, "F9")]
        for alias in P5_ALIASES
        if alias in acceptance.MULTIMODAL_ALIASES
        for backend in P5_BACKENDS
    ]
    # Revalidate final bytes and frozen current sources immediately before publication.
    acceptance._load_f9_source_freeze({"source_freeze": common_freeze_raw}, excluded)
    for cell in ordered:
        acceptance._require(
            sha256_file(Path(cell["cell_report"])) == cell["cell_report_sha256"],
            "execution cell report changed during summary generation",
        )
        evidence_path = acceptance._input_path(cell["evidence"], "final evidence recheck")
        acceptance._require(
            sha256_file(evidence_path) == cell["evidence_sha256"],
            "model-total evidence changed during summary generation",
        )
    failed = sum(cell["status"] == "FAILED" for cell in ordered)
    errors = sum(cell["status"] == "ERROR" for cell in ordered)
    passed = sum(cell["status"] == "PASS" for cell in ordered)
    final_acceptance = passed == 12 and failed == 0 and errors == 0
    intrinsic_na = [
        {
            "profile": alias, "backend": backend, "feature": "F9", "status": "N/A",
            "attempt": None, "reason": acceptance.NA_REASON,
        }
        for alias in P5_ALIASES if alias in acceptance.TEXT_ONLY_ALIASES
        for backend in P5_BACKENDS
    ]
    summary = {
        "schema": acceptance.P4_SUMMARY_SCHEMA,
        "status": "PASS" if final_acceptance else "FAILED",
        "overall_p4_complete": True,
        "final_acceptance": final_acceptance,
        "final_matrix_aggregation_pending": True,
        "scope": "final frozen-source scoped native/mixed multimodal HTTP; unified acceptance pending",
        "source_freeze": common_freeze_raw,
        "cells": ordered,
        "intrinsic_na_cells": intrinsic_na,
        "f9_inventory_cells": len(ordered) + len(intrinsic_na),
        "http_cells_pass": passed,
        "http_cells_failed": failed,
        "http_cells_error": errors,
        "http_cells_required": 12,
        "http_profiles_pass": sum(
            cells[(alias, backend, "F9")]["status"] == "PASS"
            for alias in P5_ALIASES if alias in acceptance.MULTIMODAL_ALIASES
            for backend in P5_BACKENDS
        ) // 2,
        "http_profiles_required": 6,
        "generator": {
            "path": str(Path(__file__).resolve()),
            "sha256": sha256_file(Path(__file__).resolve()),
            "freeze_accepted_as_summary_time_input": False,
            "evidence_fields_derived_from_execution_reports": True,
        },
        "p4_exclusions": exclusion_provenance,
    }
    _atomic_write_new(output, acceptance._json_bytes(summary))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, action="append", help="exact execution cell report; repeat twelve times")
    parser.add_argument("--report-root", type=Path, action="append", help="discover canonical execution report.json files below this root")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--p4-exclusions", type=Path, default=acceptance.DEFAULT_P4_EXCLUSIONS)
    args = parser.parse_args(argv)
    try:
        summary = build_summary(args)
    except (acceptance.AcceptanceError, OSError, ValueError) as error:
        print(f"P4 summary generation rejected: {error}", file=sys.stderr)
        return 2
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if summary["final_acceptance"] else 1


if __name__ == "__main__":
    raise SystemExit(main())