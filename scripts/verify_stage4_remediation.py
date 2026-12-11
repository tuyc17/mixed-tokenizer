"""Independently aggregate Stage-4 remediation evidence without promoting open gates."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parent
REMEDIATION = ROOT / "artifacts/t03/stage4-remediation"
WARNING = re.compile(
    rb"There appear to be (\d+) leaked (semaphore|shared_memory) objects"
)


def load(path: Path):
    return json.loads(path.read_bytes())


def sha256(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def warning_counts(path: Path):
    counts = {"semaphore": 0, "shared_memory": 0}
    for match in WARNING.finditer(path.read_bytes()):
        counts[match.group(2).decode()] += int(match.group(1))
    return counts


def evidence_path(path: Path):
    return str(path.relative_to(REPOSITORY))


def assert_driver(report: dict, relative_source: str):
    actual = sha256(REPOSITORY / relative_source)
    assert report["driver_sha256"] == actual
    return actual


def assert_service_implementations(report: dict):
    sources = {
        "service_guard": "mixed-tokenizer/src/mixed_tokenizer/service_guard.py",
        "grammar_build": "mixed-tokenizer/src/mixed_tokenizer/grammar_build.py",
        "llguidance_build": "mixed-tokenizer/src/mixed_tokenizer/llguidance_build.py",
        "engine_process_utils": "vllm/vllm/v1/engine/utils.py",
    }
    assert report["implementation_sha256"] == {
        key: sha256(REPOSITORY / relative) for key, relative in sources.items()
    }


def cleanup_matrix(name: str, expected: tuple[int, int]):
    path = REMEDIATION / name / "results.json"
    report = load(path)
    assert_driver(report, "mixed-tokenizer/scripts/debug_stage4_cleanup.py")
    cells = []
    for cell in report["cells"]:
        log = Path(cell["log"])
        actual = warning_counts(log)
        assert actual == cell["resource_tracker_leaked_objects"]
        assert actual == {
            "semaphore": expected[0],
            "shared_memory": expected[1],
        }
        assert cell["tree_stopped_or_zombie"] and not cell["surviving_pids"]
        assert not cell["shm_new_after"]
        assert sha256(log) == cell["log_sha256"]
        cells.append(
            {
                "cell": cell["cell"],
                "resource_tracker_leaked_objects": actual,
                "request": cell["request"],
                "tree_stopped_or_zombie": True,
                "shm_new_after": [],
            }
        )
    assert len(cells) == 6
    return {
        "results": evidence_path(path),
        "results_sha256": sha256(path),
        "cells": cells,
    }


def service_matrix(name: str):
    path = REMEDIATION / name / "results.json"
    report = load(path)
    assert_driver(report, "mixed-tokenizer/scripts/run_stage4_service.py")
    assert_service_implementations(report)
    assert report["status"] == "PASS"
    assert report["validation_scope"] == "all"
    assert report["complete_non_destructive_matrix"] is True
    assert report["destructive_enginecore_included"] is False
    assert report["resource_cleanup_gate_open"] is False
    services = []
    for service in report["services"]:
        log = Path(service["log"])
        actual = warning_counts(log)
        assert actual == service["resource_tracker_leaked_objects"]
        assert not any(actual.values())
        content = log.read_bytes()
        assert b"force killing" not in content
        assert b"Executor: all workers exited gracefully" in content
        assert not service["engine_dead_error_diagnostic"]
        services.append(
            {"log": evidence_path(log), "log_sha256": sha256(log), **actual}
        )
    assert len(services) == 7
    return {
        "results": evidence_path(path),
        "results_sha256": sha256(path),
        "services": services,
    }


def enginecore_matrix():
    path = REMEDIATION / "enginecore-v5/results.json"
    report = load(path)
    assert_driver(report, "mixed-tokenizer/scripts/run_stage4_service.py")
    assert_service_implementations(report)
    assert report["status"] == "PASS_SUBSET_WITH_OPEN_GATES"
    assert report["resource_cleanup_gate_open"] is True
    services = []
    for service in report["services"]:
        log = Path(service["log"])
        actual = warning_counts(log)
        assert actual == service["resource_tracker_leaked_objects"]
        services.append(
            {
                "log": evidence_path(log),
                "log_sha256": sha256(log),
                "counts": actual,
                "engine_dead_error_diagnostic": service["engine_dead_error_diagnostic"],
            }
        )
    assert services[0]["counts"] == {"semaphore": 0, "shared_memory": 1}
    assert services[0]["engine_dead_error_diagnostic"] is True
    assert services[1]["counts"] == {"semaphore": 0, "shared_memory": 0}
    assert services[1]["engine_dead_error_diagnostic"] is False
    failure = report["enginecore_failure"]
    assert failure["old_tree_stopped_or_zombie"] is True
    assert failure["parent_pid"] != failure["recovery_parent_pid"]
    return {
        "results": evidence_path(path),
        "results_sha256": sha256(path),
        "services": services,
        "functional_recovery": True,
        "warning_free_crash_cleanup": False,
        "persistent_shm_residue_claimed": False,
    }


def resource_matrix():
    path = REMEDIATION / "resource-matrix-v5/results.json"
    report = load(path)
    assert_driver(report, "mixed-tokenizer/scripts/run_stage4_resource_matrix.py")
    assert report["status"] == "PASS_SUBSET_WITH_OPEN_GATES"
    assert report["http"]["below_cap_generation"] == {
        "requested_max_tokens": 8,
        "generated_tokens": 8,
        "finish_reason": "length",
    }
    assert report["http"]["above_cap_rejection"]["status"] == 400
    assert report["http"]["aggregate_work_rejection"]["status"] == 400
    disconnect = report["http"]["client_disconnect"]
    assert disconnect["closed_early"] is True
    assert disconnect["native_interruption_claimed"] is False
    assert disconnect["pre_close_generation"]["token_count"] > 0
    assert disconnect["pre_close_generation"]["valid_grammar_prefix"] is True
    assert report["http"]["healthy_after_disconnect"]["generated_tokens"] == 4
    assert report["service"]["resource_cleanup_clean"] is True
    log = Path(report["service"]["log"])
    assert warning_counts(log) == {"semaphore": 0, "shared_memory": 0}
    assert sha256(log) == report["service"]["log_sha256"]
    assert len(report["nesting"]) == 12
    return {
        "results": evidence_path(path),
        "results_sha256": sha256(path),
        "http": report["http"],
        "native_cancellation_api": report["native_cancellation_api"],
        "resource_cleanup_clean": True,
    }


def distribution_matrix():
    path = REMEDIATION / "distribution-v6/results.json"
    report = load(path)
    assert_driver(report, "mixed-tokenizer/scripts/verify_stage4_distribution.py")
    source = Path(report["functional_source"])
    assert source == REMEDIATION / "service-final-v10/results.json"
    source_report = load(source)
    assert source_report["status"] == "PASS"
    assert source_report["complete_non_destructive_matrix"] is True
    assert source_report["destructive_enginecore_included"] is False
    assert report["status"] == "PASS"
    assert report["source_resource_cleanup_gate_open"] is False
    assert report["functional_source_sha256"] == sha256(source)
    assert report["production_rollout_approval"] is False
    assert report["authenticated_channel_established_by_test"] is False
    return {
        "results": evidence_path(path),
        "results_sha256": sha256(path),
        "unsigned_clean_source_distribution": "PASS",
        "authenticated_channel_established_by_this_report": False,
    }


def sigill_diagnostic():
    path = REMEDIATION / "native-sigill-v1/results.json"
    report = load(path)
    assert report["status"] == "DIAGNOSED_UNSUPPORTED_PRIVATE_IMPORT"
    assert report["subprocess_returncode"] == 132
    assert report["signal"] == "SIGILL"
    assert report["native_fatal_isolation_gate_open"] is True
    assert report["full_suite_pass_claimed_by_this_diagnostic"] is False
    assert report["production_rollout_approval"] is False
    assert report["illegal_instruction"].startswith("vinserti64x4")
    assert_driver(
        report,
        "mixed-tokenizer/artifacts/t03/stage4-remediation/native-sigill-v1/capture_stage4_sigill.py",
    )
    assert (
        sha256(Path(report["supported_test_file"]))
        == report["supported_test_file_sha256"]
    )
    assert sha256(Path(report["native_extension"])) == report["native_extension_sha256"]
    for name, expected in report["artifacts_sha256"].items():
        assert sha256(path.parent / name) == expected
    return {"results": evidence_path(path), "results_sha256": sha256(path), **report}


def junit(
    name: str,
    tests: int,
    expected_skips: int = 0,
    *,
    testcases: int | None = None,
    subtests: int = 0,
):
    path = REMEDIATION / name
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    assert sum(int(suite.attrib["tests"]) for suite in suites) == tests
    assert sum(int(suite.attrib["failures"]) for suite in suites) == 0
    assert sum(int(suite.attrib["errors"]) for suite in suites) == 0
    skipped = sum(int(suite.attrib["skipped"]) for suite in suites)
    assert skipped == expected_skips
    cases = list(root.iter("testcase"))
    expected_cases = tests if testcases is None else testcases
    assert len(cases) == expected_cases
    assert tests - expected_cases == subtests
    marked_skips = sum(case.find("skipped") is not None for case in cases)
    assert marked_skips == expected_skips
    return {
        "path": evidence_path(path),
        "sha256": sha256(path),
        "tests": tests,
        "testcases": expected_cases,
        "subtests": subtests,
        "failures": 0,
        "errors": 0,
        "skipped": skipped,
    }


def failed_junit(name: str, expected: dict[str, int], testcases: int):
    """Retain a known failed run as history without treating it as a pass."""
    path = REMEDIATION / name
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    observed = {
        key: sum(int(suite.attrib[key]) for suite in suites)
        for key in ("tests", "failures", "errors", "skipped")
    }
    assert observed == expected
    cases = list(root.iter("testcase"))
    assert len(cases) == testcases
    return {
        "path": evidence_path(path),
        "sha256": sha256(path),
        **observed,
        "testcases": testcases,
        "subtests": observed["tests"] - testcases,
        "status": "FAILED_HISTORICAL_REGRESSION",
    }


def runner_report(path: Path, status: str, accounting: str):
    report = load(path)
    assert report["status"] == status
    assert report["runner_failure_accounting"] == accounting
    return {
        "path": evidence_path(path),
        "sha256": sha256(path),
        "status": status,
        "runner_failure_accounting": accounting,
    }


def legacy_runner_report_evidence():
    native = {
        "rule_cache": ROOT / "artifacts/t03/rule-cache/unit-report.json",
        "threading": ROOT / "artifacts/t03/multithreading/unit-report.json",
        "lifecycle": ROOT / "artifacts/t04d/unit-summary.json",
    }
    pytest_paths = {
        name: REMEDIATION / "mixed-full-v3-reports" / f"{name}.json" for name in native
    }
    quarantined = {}
    quarantine_names = {
        "rule_cache": "rule-cache.json",
        "threading": "threads.json",
        "lifecycle": "lifecycle.json",
    }
    for name in native:
        path = REMEDIATION / "mixed-full-v2-side-effects" / quarantine_names[name]
        report = load(path)
        assert report["status"] == "PASS"
        assert "runner_failure_accounting" not in report
        quarantined[name] = {
            "path": evidence_path(path),
            "sha256": sha256(path),
            "status": "QUARANTINED_FALSE_PASS_SIDE_EFFECT",
        }
    return {
        "native_unittest": {
            name: runner_report(path, "PASS", "unittest-result")
            for name, path in native.items()
        },
        "pytest_isolated": {
            name: runner_report(path, "COMPLETED_PYTEST_SEE_JUNIT", "pytest-junit")
            for name, path in pytest_paths.items()
        },
        "v2_quarantined_side_effects": quarantined,
    }


def authenticated_result(path: Path):
    resolved = path.resolve()
    report = load(resolved)
    assert report["status"] == "PASS"
    assert report["scope"] == "authenticated-distribution-channel-only"
    assert report["authenticated_channel_established_by_test"] is True
    assert report["overall_stage4_pass"] is False
    assert report["production_activation"] is False
    assert report["production_rollout_approval"] is False
    assert report["http_servers_stopped"] is True
    assert report["ephemeral_private_keys_retained"] is False
    bindings = report["source_bindings"]
    for key, version in (
        ("functional_results", "service-final-v10"),
        ("unsigned_distribution_results", "distribution-v6"),
    ):
        bound = bindings[key]
        expected = REMEDIATION / version / "results.json"
        assert Path(bound["path"]) == expected
        assert bound["sha256"] == sha256(expected)
    for driver in bindings["drivers"].values():
        assert sha256(Path(driver["path"])) == driver["sha256"]
        if "declared_sha256" in driver:
            assert driver["declared_sha256"] == driver["sha256"]
    checks = report["negative_checks"]
    assert {item["case"] for item in checks} == {
        "wrong-ca",
        "prepared-tamper",
        "nested-extra",
        "rollback-v1",
    }
    assert all(
        item["status"] == "PASS"
        and item["output_removed"] is True
        and item["state_unchanged"] is True
        for item in checks
    )
    assert all(
        item["status"] == 200 and item["tls_protocol"] == "TLSv1.3"
        for item in report["tls_requests"]
    )
    state = Path(report["final_state"]["path"])
    assert report["final_state"]["version"] == 2
    assert sha256(state) == report["final_state"]["sha256"]
    assert (
        report["privacy_scan"]["signed_staged_external_and_results_bytes_included"]
        is True
    )
    assert report["privacy_scan"]["private_key_material_hits"] == []
    assert report["privacy_scan"]["native_forbidden_artifact_hits"] == []
    return {"path": str(resolved), "sha256": sha256(resolved), **report}


def structtag_result(path: Path):
    resolved = path.resolve()
    report = load(resolved)
    assert report["status"] == "PASS_FUNCTIONAL_FIXTURE"
    assert report["evidence_scope"] == "locally-fine-tuned-functional-only"
    assert report["pretrained_quality_gate_open"] is True
    assert report["production_rollout_approval"] is False
    assert_driver(report, "mixed-tokenizer/scripts/run_stage4_structtag_real.py")
    assert (
        sha256(Path(report["model"]) / "model.safetensors")
        == report["model_weights_sha256"]
    )
    assert (
        sha256(Path(report["training_manifest"])) == report["training_manifest_sha256"]
    )
    assert report["model_weights_sha256"] != report["base_weights_sha256"]
    metrics = report["training_held_out_independent_metrics"]
    assert metrics == {
        "example_count": 12,
        "trigger": 12,
        "single_complete": 12,
        "schema_valid": 12,
        "natural_free_prefix": 12,
        "correct_value": 0,
    }
    sampling = report["real_sampling"]
    assert sampling["temperature"] > 0
    assert not any(
        sampling[key] for key in ("forced_token_ids", "logit_bias", "allowed_token_ids")
    )
    assert len(report["cells"]) == 4
    assert {cell["cell"] for cell in report["cells"]} == {
        "native-unconstrained",
        "native-xgrammar",
        "native-llguidance",
        "mixed-llguidance",
    }
    assert all(len(cell["generations"]) == 4 for cell in report["cells"])
    for cell in report["cells"]:
        expected_contract = (
            "mixed-pua-byte-carrier-v1"
            if cell["cell"] == "mixed-llguidance"
            else "native-original-text"
        )
        assert all(
            item["response_contract"] == expected_contract
            and item["response_contract_matches"] is True
            for item in cell["generations"]
        )
    acceptance = report["acceptance"]
    assert acceptance["native_unconstrained_autonomous_valid_trigger"] is True
    assert acceptance["all_response_contracts_match"] is True
    assert acceptance["all_original_ids_match_native_unconstrained"] is True
    assert acceptance["all_services_clean"] is True
    for constrained in acceptance["constrained"].values():
        assert constrained["all_valid_prefix"] is True
        assert constrained["any_accepting"] is True
    assert len(report["negative_replays"]) == 3
    assert all(
        item["error_or_stopped"] is True and item["accepting"] is False
        for item in report["negative_replays"]
    )
    assert len(report["services"]) == 4
    for service in report["services"]:
        log = Path(service["log"])
        assert warning_counts(log) == {"semaphore": 0, "shared_memory": 0}
        assert service["resource_cleanup_clean"] is True
        assert service["tree_stopped_or_zombie"] is True
        assert not service["surviving_pids"]
        assert not service["mixed_privacy_probe_hits"]
        assert sha256(log) == service["log_sha256"]
        if service["cell"] == "mixed-llguidance":
            content = log.read_bytes()
            assert not any(
                probe in content
                for probe in (
                    b"multipleOf",
                    b"byte_permutation",
                    b"source-qwen38-27b",
                    b"<tool>",
                )
            )
    return {"path": str(resolved), "sha256": sha256(resolved), **report}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--signed-results", type=Path, required=True)
    parser.add_argument("--structtag-results", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("evidence aggregation requires assertions enabled")
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    signed = authenticated_result(args.signed_results)
    structtag = structtag_result(args.structtag_results)
    gates = {
        "enginecore_sigkill_warning_free_cleanup_open": True,
        "native_hard_wall_clock_and_fatal_fault_isolation_open": True,
        "queued_compile_cancellation_open": True,
        "scheduler_request_abandonment_deadline_open": True,
        "late_result_race_isolation_open": True,
        "universal_deployed_llguidance_resource_ceilings_open": True,
        "current_exclusive_performance_evidence_open": True,
        "pretrained_instruction_following_structtag_quality_open": True,
        "real_structtag_functional_fixture_open": False,
        "authenticated_https_distribution_open": False,
        "real_constrained_disconnect_coverage_open": False,
        "request_body_prebuffering_open": False,
        "mixed_full_regression_open": False,
    }
    source_files = (
        "vllm/vllm/v1/engine/utils.py",
        "vllm/tests/v1/engine/test_startup_watch_processes.py",
        "mixed-tokenizer/src/mixed_tokenizer/grammar_build.py",
        "mixed-tokenizer/src/mixed_tokenizer/llguidance_build.py",
        "mixed-tokenizer/src/mixed_tokenizer/service_guard.py",
        "mixed-tokenizer/src/mixed_tokenizer/distribution_auth.py",
        "mixed-tokenizer/scripts/debug_stage4_cleanup.py",
        "mixed-tokenizer/scripts/run_stage4_service.py",
        "mixed-tokenizer/scripts/run_stage4_resource_matrix.py",
        "mixed-tokenizer/scripts/run_stage4_structtag_real.py",
        "mixed-tokenizer/scripts/run_stage4_authenticated_channel.py",
        "mixed-tokenizer/scripts/train_stage4_structtag_fixture.py",
        "mixed-tokenizer/scripts/sign_stage4_distribution.py",
        "mixed-tokenizer/scripts/deploy_stage4_distribution.py",
        "mixed-tokenizer/scripts/verify_stage4_distribution.py",
        "mixed-tokenizer/scripts/verify_stage4_remediation.py",
        "mixed-tokenizer/tests/test_service.py",
        "mixed-tokenizer/tests/test_cpu_platform_regression.py",
        "mixed-tokenizer/tests/unittest_reporting.py",
        "mixed-tokenizer/tests/test_task03_rule_cache.py",
        "mixed-tokenizer/tests/test_task03_threading.py",
        "mixed-tokenizer/tests/test_task04_lifecycle.py",
        "mixed-tokenizer/tests/test_task04_tokenizer_length.py",
        "mixed-tokenizer/tests/test_vllm_adapter.py",
        "mixed-tokenizer/tests/test_vllm_output.py",
        "mixed-tokenizer/tests/test_stage3_dual_backend.py",
        "mixed-tokenizer/tests/test_distribution_auth.py",
        "mixed-tokenizer/tests/test_stage4_distribution_channel.py",
        "mixed-tokenizer/tests/test_stage4_distribution_tools.py",
        "mixed-tokenizer/requirements-task03.txt",
    )
    report = {
        "task": "SCHEME3_STAGE4_REMEDIATION_FINAL_EVIDENCE",
        "stage4_acceptance": "NOT_PASSED" if any(gates.values()) else "PASSED",
        "production_rollout_approval": False,
        "open_gates": gates,
        "cleanup_attribution_before": cleanup_matrix("cleanup-baseline-v1", (1, 2)),
        "cleanup_attribution_after": cleanup_matrix("cleanup-fixed-v2", (0, 0)),
        "non_destructive_service": service_matrix("service-final-v10"),
        "enginecore_failure": enginecore_matrix(),
        "native_private_import_sigill": sigill_diagnostic(),
        "resource_controls": resource_matrix(),
        "unsigned_distribution": distribution_matrix(),
        "signed_distribution": signed,
        "structtag_real_integration": structtag,
        "regressions": {
            "native_teardown": junit("native-teardown-v2.xml", 26),
            "native_structured_output": junit("native-structured-v2.xml", 67, 1),
            "distribution_authentication": junit(
                "distribution-auth-v2.xml", 36, testcases=27, subtests=9
            ),
            "mixed_full_v3_current": junit(
                "mixed-full-v3.xml", 5779, testcases=329, subtests=5450
            ),
            "mixed_full_v2_historical_failure": failed_junit(
                "mixed-full-v2.xml",
                {"tests": 5312, "failures": 28, "errors": 16, "skipped": 0},
                testcases=330,
            ),
        },
        "legacy_runner_reporting": legacy_runner_report_evidence(),
        "source_sha256": {name: sha256(REPOSITORY / name) for name in source_files},
        "notes": [
            "Normal graceful teardown is clean; intentional SIGKILL remains a separate open gate.",
            "Cooperative disconnect/failure evidence is not a native hard interruption guarantee.",
            "A locally fine-tuned fixture cannot close pretrained model-quality evidence.",
            "Signed/TLS test success never overrides another functional gate or authorizes rollout.",
            "Only native unittest TestResult accounting may emit standalone PASS; pytest matrices defer to JUnit.",
            "mixed-full-v3 closes only the Python regression gate; mixed-full-v2 remains retained failed history.",
            "Internal evidence contains absolute paths, usernames and PIDs; redact before publication.",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(
        json.dumps(
            {"stage4_acceptance": report["stage4_acceptance"], "output": str(output)}
        )
    )


if __name__ == "__main__":
    main()
