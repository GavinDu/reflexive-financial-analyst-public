"""Pure structural validation for pytest phase evidence; no pytest dependency."""
from typing import Any

PHASES = ("setup", "call", "teardown")


def phases_passed(phases: Any) -> bool:
    """Require exactly one successful, non-xfail report per phase, in order."""
    return (
        type(phases) is list
        and len(phases) == len(PHASES)
        and all(
            type(report) is dict
            and report.get("when") == when
            and report.get("outcome") == "passed"
            and report.get("wasxfail") is False
            for when, report in zip(PHASES, phases, strict=True)
        )
    )


def phase_issues(actual: dict[str, Any], records: list[dict[str, Any]]) -> list[str]:
    issues = []
    if (
        actual.get("collection_completed") is not True
        or any(type(actual.get(name)) is not int or actual[name] != 0
               for name in ("collection_failures", "deselected", "exit_code"))
    ):
        issues.append("PYTEST_INVENTORY_SESSION_NOT_CLEAN")
    if any(not phases_passed(record.get("phases")) for record in records):
        issues.append("PYTEST_INVENTORY_PHASES_NOT_CLEAN")
    return issues
