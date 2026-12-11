"""Runner-compatible reporting for legacy unittest.TestCase evidence matrices."""

from __future__ import annotations


def runner_result_entries(test_case) -> dict[str, list[str]] | None:
    """Return unittest failures, or None when pytest owns result accounting.

    Pytest supplies a TestCaseFunction through the private unittest outcome
    slot rather than a unittest.TestResult. Pytest-subtests and JUnit own the
    authoritative failure record in that mode; empty stand-ins would incorrectly
    make a completed matrix look like a standalone unittest PASS.
    """
    outcome = getattr(test_case, "_outcome", None)
    result = getattr(outcome, "result", None)
    if any(not hasattr(result, kind) for kind in ("failures", "errors")):
        return None
    return {
        kind: [
            str(test)
            for test, _ in getattr(result, kind)
            if test_case.__class__.__name__ in str(test)
        ]
        for kind in ("failures", "errors")
    }


def report_completion_status(report: dict, complete: bool, *, failed: str) -> str:
    if not complete:
        return failed
    if report.get("runner_failure_accounting") == "pytest-junit":
        return "COMPLETED_PYTEST_SEE_JUNIT"
    return "PASS"
