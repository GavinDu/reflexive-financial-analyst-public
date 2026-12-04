"""Pure matched-source guard for observed five-session gross OOS research labels.

This compares local, self-reported receipt identities only. It does not build
price labels, attest venue calendars, fit signals, infer economic effectiveness
or authorize broker execution. Candidate and baseline must share full evidence.
"""
from __future__ import annotations

from datetime import UTC, date, datetime
from hashlib import sha256
import json
from math import isfinite
import re


_SCHEMA = "rfa/research-post-decision-eod-label/1"
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_FIELDS = frozenset({
    "schema", "instrument", "horizon_elapsed_observed_sessions",
    "decision_source_id", "decision_source_session",
    "entry_source_id", "entry_source_session", "exit_source_id",
    "exit_source_session", "decision_source_bar_close_at",
    "decision_source_bar_first_available_at", "decision_asof",
    "entry_observed_at", "entry_first_available_at",
    "exit_observed_at", "exit_first_available_at",
    "entry_price", "exit_price", "gross_price_to_price_return",
    "source_calendar_sha256", "n_used_local_source_receipts",
    "used_local_source_receipts_sha256",
    "source_observation_not_executable_fill", "original_vendor_pit_attested",
    "fees_and_slippage_applied", "broker_execution_allowed",
    "promotion_authorized",
})
_CLOCKS = (
    "decision_source_bar_close_at", "decision_source_bar_first_available_at",
    "decision_asof", "entry_observed_at", "entry_first_available_at",
    "exit_observed_at", "exit_first_available_at",
)
_SESSIONS = ("decision_source_session", "entry_source_session",
             "exit_source_session")
_IDS = ("decision_source_id", "entry_source_id", "exit_source_id")


def _clock(value: object) -> datetime:
    if type(value) is not str:
        raise ValueError("paired label requires aware typed UTC source clocks")
    try:
        ts = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("paired label requires aware typed UTC source clocks") from exc
    if ts.tzinfo is None:
        raise ValueError("paired label requires aware typed UTC source clocks")
    return ts.astimezone(UTC)


def _validate(label: object) -> tuple[tuple[str, str], dict, datetime, datetime]:
    if type(label) is not dict or set(label) != _FIELDS:
        raise ValueError("paired label requires exact canonical source schema")
    if (label["schema"] != _SCHEMA
            or type(label["instrument"]) is not str
            or not label["instrument"].strip()
            or len(label["instrument"]) > 64
            or type(label["horizon_elapsed_observed_sessions"]) is not int
            or label["horizon_elapsed_observed_sessions"] != 5
            or type(label["n_used_local_source_receipts"]) is not int
            or label["n_used_local_source_receipts"] != 7):
        raise ValueError("paired label has invalid five-session source protocol")
    for name in _IDS:
        val = label[name]
        if type(val) is not str or not 1 <= len(val) <= 128 or not val.strip():
            raise ValueError("paired label missing unique source receipt identity")
    if len({label[name] for name in _IDS}) != 3:
        raise ValueError("paired label repeats observed source receipt identity")
    for name in ("source_calendar_sha256", "used_local_source_receipts_sha256"):
        val = label[name]
        if type(val) is not str or _SHA.fullmatch(val) is None:
            raise ValueError("paired label requires local source/calendar digests")
    if (label["source_observation_not_executable_fill"] is not True
            or any(label[name] is not False for name in (
                "original_vendor_pit_attested", "fees_and_slippage_applied",
                "broker_execution_allowed", "promotion_authorized"))):
        raise ValueError("paired gross label cannot inherit source/trading approvals")
    values = []
    for name in ("entry_price", "exit_price", "gross_price_to_price_return"):
        val = label[name]
        if type(val) not in (int, float) or abs(val) > 1e15 or not isfinite(val):
            raise ValueError("paired label needs finite typed gross source prices")
        values.append(val)
    entry, exit_, reported = values
    if entry <= 0 or exit_ <= 0 or reported != exit_ / entry - 1.0:
        raise ValueError("paired label gross return does not match source prices")
    dates = []
    try:
        for name in _SESSIONS:
            val = label[name]
            if type(val) is not str or len(val) != 10 or date.fromisoformat(val).isoformat() != val:
                raise ValueError("invalid calendar source session")
            dates.append(val)
    except (TypeError, ValueError) as exc:
        raise ValueError("paired label requires explicit source session dates") from exc
    if not dates[0] < dates[1] < dates[2]:
        raise ValueError("paired label session ordering is impossible")
    clock = {name: _clock(label[name]) for name in _CLOCKS}
    if not (clock["decision_source_bar_close_at"]
            <= clock["decision_source_bar_first_available_at"]
            <= clock["decision_asof"]
            < clock["entry_observed_at"]
            <= clock["entry_first_available_at"]
            < clock["exit_observed_at"]
            <= clock["exit_first_available_at"]):
        raise ValueError("paired label needs chronological observed/available source clocks")
    # The original label builder prints UTC with isoformat(). The pair key
    # uses actual instants, so Z/+00:00 cannot evade duplicate-fold detection.
    key = (label["instrument"], clock["decision_asof"].isoformat())
    canonical = dict(label)
    for name, when in clock.items():
        canonical[name] = when.isoformat()
    return key, canonical, clock["entry_observed_at"], clock["exit_observed_at"]


def validate_paired_post_decision_labels(
    baseline: list[dict], candidate: list[dict],
) -> dict:
    """Require exact matched OOS source cohort; never select a favorable subset."""
    if (type(baseline) is not list or type(candidate) is not list
            or not 1 <= len(baseline) <= 2000 or not 1 <= len(candidate) <= 2000):
        raise ValueError("paired label needs bounded nonempty candidate and baseline")
    def by_fold(rows: list[dict]) -> dict:
        result = {}
        for item in rows:
            key, canonical, entry, exit_ = _validate(item)
            if key in result:
                raise ValueError("duplicate paired decision/source fold identity")
            result[key] = (canonical, entry, exit_)
        return result
    left, right = by_fold(baseline), by_fold(candidate)
    if left.keys() != right.keys():
        raise ValueError("paired OOS labels have missing or extra source folds")
    for key in left:
        if left[key][0] != right[key][0]:
            raise ValueError("paired OOS labels have different source clocks or prices")
    keys = sorted(left)
    overlap = 0
    previous: dict[str, datetime] = {}
    for symbol, decision in keys:
        _, begin, end = left[symbol, decision]
        if symbol in previous and begin <= previous[symbol]:
            overlap += 1
        previous[symbol] = end
    outcome = {
        "schema": "rfa/paired-post-decision-local-source-evidence/1",
        "n_matched_folds": len(keys),
        "paired_fold_keys": [list(k) for k in keys],
        "overlapping_source_windows_count": overlap,
        "independent_fold_samples_attested": False,
        "original_vendor_pit_attested": False,
        "gross_source_labels_matched_locally": True,
        "net_cost_performance_verified": False,
        "broker_execution_allowed": False,
        "promotion_authorized": False,
        "source_label_digest_sha256": sha256(json.dumps(
            [left[k][0] for k in keys], sort_keys=True,
            separators=(",", ":"), allow_nan=False,
        ).encode("utf-8")).hexdigest(),
    }
    outcome["report_sha256"] = sha256(json.dumps(
        outcome, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")).hexdigest()
    return outcome
