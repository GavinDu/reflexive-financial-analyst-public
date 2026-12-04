"""Cross-check self-reported pytest counters against the captured summary."""
from __future__ import annotations

import re

COUNTS = ("passed", "failed", "skipped", "xfailed", "xpassed",
          "deselected", "warnings", "errors")
SUMMARY = re.compile(r"(?:=+\s*)?(\d+ [a-z]+(?:, \d+ [a-z]+)*) in \d+(?:\.\d+)?s(?: \([^\n]*\))?(?:\s*=+)?")


def parse_summary(raw):
    """Accept exactly one final clean pytest summary, not a claimed counter."""
    lines = [line.strip() for line in raw.decode("utf-8", errors="strict").splitlines()
             if line.strip()]
    matches = [m for line in lines if (m := SUMMARY.fullmatch(line))]
    if len(matches) != 1 or not lines or SUMMARY.fullmatch(lines[-1]) is None:
        raise ValueError("missing or ambiguous final pytest summary")
    counts = dict.fromkeys(COUNTS, 0)
    seen = set()
    for item in matches[0][1].split(", "):
        value, key = item.split(" ")
        key = {"warning": "warnings", "error": "errors"}.get(key, key)
        if key not in counts or key in seen:
            raise ValueError("unknown or duplicate pytest outcome")
        counts[key] = int(value)
        seen.add(key)
    if not counts["passed"] or any(counts[k] for k in COUNTS if k != "passed"):
        raise ValueError("pytest did not report an entirely clean run")
    return counts


def stage_claim_matches(raw, item, legacy, name):
    """Reject contradictions; matching claims still do not prove execution."""
    if (type(raw) is not bytes or type(item) is not dict
            or type(legacy) is not dict or item.get("status") != "REVIEW_ONLY"):
        return False
    if name not in ("pytest", "nautilus", "comparison"):
        return True
    try:
        measured = parse_summary(raw)
    except ValueError:
        return False
    if any(type(item.get(k)) is not int or item[k] != v for k, v in measured.items()):
        return False
    if name == "pytest":
        return (legacy.get("status") == "passed"
                and all(type(legacy.get(k)) is int and legacy[k] == v
                        for k, v in measured.items() if k in legacy or k not in ("xpassed", "errors")))
    return (legacy.get("status") == "passed" and legacy.get("actual_import") is True
            and type(legacy.get("executed")) is int and legacy["executed"] == measured["passed"])
