"""Strict pairing of *modeled* five-session source-observed OOS labels.

This validates only matching research observations, never original vendor
first-known, a feasible fill, real costs, independent folds or alpha.
It intentionally does not import a simulator or accept strategy orders.
"""
from __future__ import annotations

import json
import math
import re
from datetime import UTC, date, datetime
from hashlib import sha256

MAX_PAIRED_OBSERVED_LABELS = 4096
_LABEL_SCHEMA = "rfa/research-post-decision-eod-label/1"
_REQUIRED = frozenset({
    "schema", "instrument", "horizon_elapsed_observed_sessions",
    "decision_source_id", "decision_source_session", "entry_source_id",
    "entry_source_session", "exit_source_id", "exit_source_session",
    "decision_source_bar_close_at", "decision_source_bar_first_available_at",
    "decision_asof", "entry_observed_at", "entry_first_available_at",
    "exit_observed_at", "exit_first_available_at", "entry_price", "exit_price",
    "gross_price_to_price_return", "source_calendar_sha256",
    "n_used_local_source_receipts", "used_local_source_receipts_sha256",
    "source_observation_not_executable_fill", "original_vendor_pit_attested",
    "fees_and_slippage_applied", "broker_execution_allowed",
    "promotion_authorized",
})
_TIME_FIELDS = (
    "decision_source_bar_close_at", "decision_source_bar_first_available_at",
    "decision_asof", "entry_observed_at", "entry_first_available_at",
    "exit_observed_at", "exit_first_available_at",
)
_ID_FIELDS = ("instrument", "decision_source_id", "entry_source_id", "exit_source_id")
_SESSION_FIELDS = ("decision_source_session", "entry_source_session", "exit_source_session")
_HASH_FIELDS = ("source_calendar_sha256", "used_local_source_receipts_sha256")


def _finite_number(value: object, field: str, *, positive: bool = False) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{field} must be a typed real number")
    try:
        numeric = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{field} out of numeric bounds") from exc
    if not math.isfinite(numeric) or (positive and numeric <= 0):
        raise ValueError(f"{field} must be finite" + (" and positive" if positive else ""))
    return numeric


def _timestamp(value: object, field: str) -> datetime:
    if type(value) is not str or not 1 <= len(value) <= 64:
        raise ValueError(f"{field} requires an explicit aware timestamp")
    # datetime.fromisoformat silently truncates sub-microsecond source instants.
    if re.search(r"[.,]\d{7,}", value):
        raise ValueError(f"{field} precision beyond microseconds unsupported")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{field} requires ISO timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field} requires an explicit UTC offset")
    return parsed.astimezone(UTC)


def _validate_label(value: object) -> tuple[tuple[str, datetime], dict, datetime, datetime]:
    if (type(value) is not dict or any(type(key) is not str for key in value)
            or set(value) != _REQUIRED):
        raise ValueError("observed label requires exact evidence schema and fields")
    if type(value["schema"]) is not str or value["schema"] != _LABEL_SCHEMA:
        raise ValueError("unsupported observed five-session schema")
    if (type(value["horizon_elapsed_observed_sessions"]) is not int
            or value["horizon_elapsed_observed_sessions"] != 5
            or type(value["n_used_local_source_receipts"]) is not int
            or value["n_used_local_source_receipts"] != 7):
        raise ValueError("observed label requires five elapsed sessions and seven receipts")
    for field in _ID_FIELDS:
        text = value[field]
        if (type(text) is not str or not 1 <= len(text) <= 256
                or text != text.strip()):
            raise ValueError(f"{field} requires a nonblank source identity")
    for field in _HASH_FIELDS:
        text = value[field]
        if type(text) is not str or re.fullmatch(r"[a-f0-9]{64}", text) is None:
            raise ValueError(f"{field} requires a lowercase SHA-256 digest")
    sessions = []
    for field in _SESSION_FIELDS:
        raw = value[field]
        if type(raw) is not str or len(raw) != 10:
            raise ValueError(f"{field} requires an observed session date")
        try:
            parsed_day = date.fromisoformat(raw)
        except ValueError as exc:
            raise ValueError(f"{field} requires ISO calendar date") from exc
        if parsed_day.isoformat() != raw:
            raise ValueError(f"{field} must be canonical ISO date")
        sessions.append(parsed_day)
    if not sessions[0] < sessions[1] < sessions[2]:
        raise ValueError("decision/entry/exit source sessions are not strictly ordered")
    if len({value["decision_source_id"], value["entry_source_id"],
            value["exit_source_id"]}) != 3:
        # Distinct session dates cannot reuse one source receipt as a new bar.
        raise ValueError("label repeats observed source identity across sessions")
    clocks = {field: _timestamp(value[field], field) for field in _TIME_FIELDS}
    ordered = [clocks[field] for field in _TIME_FIELDS]
    if not (
        ordered[0] <= ordered[1] <= ordered[2]
        < ordered[3] <= ordered[4]
        < ordered[5] <= ordered[6]
    ):
        raise ValueError("entry/exit timestamps must follow available decision evidence")
    entry = _finite_number(value["entry_price"], "entry_price", positive=True)
    exit_price = _finite_number(value["exit_price"], "exit_price", positive=True)
    observed_return = _finite_number(value["gross_price_to_price_return"], "gross return")
    if observed_return <= -1.0:
        raise ValueError("gross return cannot be -100% or worse for positive observed prices")
    ratio = exit_price / entry
    if not math.isfinite(ratio) or ratio <= 0 or not math.isclose(
        observed_return, ratio - 1.0, rel_tol=1e-12, abs_tol=1e-12,
    ):
        raise ValueError("observed gross return does not reconcile to source prices")
    required_flags = {
        "source_observation_not_executable_fill": True,
        "original_vendor_pit_attested": False,
        "fees_and_slippage_applied": False,
        "broker_execution_allowed": False,
        "promotion_authorized": False,
    }
    if any(value[k] is not flag for k, flag in required_flags.items()):
        raise ValueError("observed research label contains forged authority or cost flags")
    key = (value["instrument"], clocks["decision_asof"])
    return key, value, clocks["entry_observed_at"], clocks["exit_observed_at"]


def _index_labels(rows: object, arm: str) -> dict[tuple[str, datetime], tuple[dict, datetime, datetime]]:
    if (type(rows) is not list or not 1 <= len(rows) <= MAX_PAIRED_OBSERVED_LABELS):
        raise ValueError(f"{arm} labels require a nonempty bounded list")
    indexed = {}
    for row in rows:
        key, label, entry, exit_at = _validate_label(row)
        if key in indexed:
            raise ValueError(f"{arm} contains duplicate source-observed fold identity")
        indexed[key] = (label, entry, exit_at)
    return indexed


def validate_paired_post_decision_labels(
    baseline: list[dict], candidate: list[dict],
) -> dict:
    """Check identical gross source outcomes for two labeled OOS model arms.

    This does NOT score the models: it prevents a claimed comparison from
    selecting different price-to-price observation windows or receipt sets.
    It cannot authenticate source hashes or attest non-overlapping events.
    """
    base = _index_labels(baseline, "baseline")
    other = _index_labels(candidate, "candidate")
    if base.keys() != other.keys():
        raise ValueError("unmatched candidate and baseline source-observed OOS folds")
    sorted_keys = sorted(base)
    matched = []
    last_exit_by_asset: dict[str, datetime] = {}
    overlaps = 0
    for instrument, decision_at in sorted_keys:
        label, entry_at, exit_at = base[instrument, decision_at]
        comparison = other[instrument, decision_at][0]
        label_bytes = json.dumps(
            label, sort_keys=True, separators=(",", ":"), allow_nan=False,
        ).encode("utf-8")
        comparison_bytes = json.dumps(
            comparison, sort_keys=True, separators=(",", ":"), allow_nan=False,
        ).encode("utf-8")
        if label_bytes != comparison_bytes:
            raise ValueError("candidate and baseline source-observed outcome evidence differs")
        previous_exit = last_exit_by_asset.get(instrument)
        if previous_exit is not None and entry_at <= previous_exit:
            overlaps += 1
        last_exit_by_asset[instrument] = max(
            previous_exit, exit_at,
        ) if previous_exit is not None else exit_at
        matched.append({
            "instrument": instrument,
            "decision_asof": decision_at.isoformat(),
            "entry_observed_at": entry_at.isoformat(),
            "exit_observed_at": exit_at.isoformat(),
            "source_receipts_sha256": label["used_local_source_receipts_sha256"],
            "calendar_sha256": label["source_calendar_sha256"],
            "observed_label_sha256": sha256(label_bytes).hexdigest(),
        })
    digest = sha256(json.dumps(
        matched, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")).hexdigest()
    return {
        "schema": "rfa/paired-observed-five-session-folds/1",
        "status": "structurally_matched_research_only",
        "n_paired_folds": len(matched),
        "n_overlapping_within_instrument_folds": overlaps,
        "folds_sha256": digest,
        # Compare caller-declared labels; the seven actual receipt bodies
        # are not arguments, so their claimed SHA cannot be recomputed here.
        "matched_local_observation_labels": True,
        "original_receipts_digest_recomputed": False,
        "venue_calendar_source_independently_verified": False,
        "independent_fold_samples_attested": False,
        "original_vendor_pit_attested": False,
        "verified_broker_fills": False,
        "economic_alpha_verified": False,
        "fees_and_slippage_applied": False,
        "broker_execution_allowed": False,
        "promotion_authorized": False,
    }
