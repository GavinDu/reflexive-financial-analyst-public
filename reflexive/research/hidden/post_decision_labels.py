"""Source-observed, post-decision EOD return labels (research only).

This is a *gross price-to-price observation*, never an executable price,
broker fill, original-vendor PIT attestation or validated trading alpha.
The target entry bar is the first sourced venue bar AFTER a decision
whose input bar was itself available. Five complete subsequent sessions
must exist before a five-session observation can be evaluated.
"""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import isfinite

import numpy as np
import pandas as pd

from data_loader.market_calendar import ObservedClose, VenueCalendar


def _aware(value: datetime | str, field: str) -> datetime:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"{field} requires an explicit UTC offset") from exc
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ValueError(f"{field} requires an explicit UTC offset")
    return value.astimezone(timezone.utc)


def _match_price(
    close: pd.Series, bar: ObservedClose, *,
    expected: datetime,
) -> float:
    """Refuse a missing/mismatched observed market bar, never forward fill."""
    observed = _aware(bar.observed_at, "observed price bar")
    if observed != expected:
        raise ValueError("observed bar differs from expected venue session")
    if (not isinstance(bar.source_id, str) or not bar.source_id.strip()
            or type(bar.price) not in (int, float)
            or not isfinite(bar.price) or bar.price <= 0):
        raise ValueError("source-observed bar needs valid price and provenance")
    stamp = pd.Timestamp(observed)
    if stamp not in close.index:
        raise ValueError("required source session missing from price panel")
    value = float(close.loc[stamp])
    if not isfinite(value) or value <= 0 or value != bar.price:
        raise ValueError("source-observed receipt and price panel disagree")
    return value


def build_post_decision_label(
    close: pd.Series,
    *, decision_bar: ObservedClose,
    decision_asof: datetime,
    evaluation_asof: datetime,
    venue_calendar: VenueCalendar,
    observed_bars: list[ObservedClose],
    horizon: int = 5,
) -> dict:
    """Build a complete five-*elapsed-session* post-decision return label.

    The input bar's scheduled close may precede decision_asof. The measured
    entry is the FIRST future source-observed EOD bar; the exit is five
    whole observed venue sessions later. This does NOT model a feasible
    fill at either bar close. Research folding must still ensure the price-
    only baseline and news candidate score the SAME labels (#194).
    """
    if type(horizon) is not int or horizon != 5:
        raise ValueError("only explicit five-elapsed-session label is supported")
    if (not isinstance(close, pd.Series) or close.empty
            or not isinstance(close.name, str) or not close.name.strip()
            or not isinstance(close.index, pd.DatetimeIndex)
            or close.index.tz is None or close.index.hasnans
            or not close.index.is_unique
            or not close.index.is_monotonic_increasing
            or getattr(close.dtype, "kind", "") not in "iuf"):
        raise ValueError("research labels require complete aware ordered numeric EOD prices")
    values = close.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("research label prices must be complete finite positive")
    if (not isinstance(decision_bar, ObservedClose)
            or not isinstance(venue_calendar, VenueCalendar)
            or not isinstance(observed_bars, list)
            or decision_bar.instrument != close.name):
        raise ValueError("decision needs typed asset, source bar and venue calendar")

    decision = _aware(decision_asof, "decision_asof")
    evaluation = _aware(evaluation_asof, "evaluation_asof")
    if evaluation < decision:
        raise ValueError("evaluation_asof precedes decision")
    bar_available = _aware(decision_bar.first_available_at, "decision_bar availability")
    bar_observed = _aware(decision_bar.observed_at, "decision_bar observed_at")
    if not bar_observed <= bar_available <= decision:
        raise ValueError("decision cannot consume a future/unavailable source bar")
    venue = venue_calendar.venue_for(close.name)
    if venue == "CRYPTO_UTC":
        raise ValueError("crypto needs a separately versioned nonstop session model")
    # This is an EOD-only research observation path. A second local bar,
    # timestamped intraday or an unscheduled/mislabeled day cannot be
    # quietly accepted into a five-source-session return panel.
    zone = venue_calendar._venue_zones[venue]
    local_days = [stamp.tz_convert(zone).date() for stamp in close.index]
    if len(set(local_days)) != len(local_days):
        raise ValueError("duplicate local venue source session")
    for stamp, day in zip(close.index, local_days, strict=True):
        scheduled_close = venue_calendar.close_at(
            day, venue=venue, decision_asof=evaluation)
        if pd.Timestamp(scheduled_close) != stamp:
            raise ValueError("non-EOD or mislabeled venue source session")
    scheduled = venue_calendar.close_at(
        decision_bar.session_date, venue=venue, decision_asof=decision)
    _match_price(close, decision_bar, expected=scheduled)
    matching_input = [
        bar for bar in observed_bars
        if isinstance(bar, ObservedClose)
        and bar.instrument == close.name
        and bar.session_date == decision_bar.session_date
    ]
    if len(matching_input) != 1 or matching_input[0] != decision_bar:
        raise ValueError("missing or duplicate source-observed decision bar")
    # A caller may pass a valid but *obsolete* source mark. Refuse an input
    # bar when any newer bar of the same asset was already available by
    # the decision instant. This is a local completeness claim about the
    # provided receipt set, not an external exchange feed attestation.
    for bar in observed_bars:
        if not isinstance(bar, ObservedClose):
            raise ValueError("invalid source-observed receipt type")
        if bar.instrument != close.name:
            continue
        bar_at = _aware(bar.observed_at, "historical source bar")
        available_at = _aware(bar.first_available_at, "historical bar availability")
        if available_at < bar_at:
            raise ValueError("historical bar available before its observation")
        if bar_at > bar_observed and available_at <= decision:
            raise ValueError("stale decision input: newer source bar already available")

    first = venue_calendar.next_observed_close(
        close.name, decision, observed_bars, asof=evaluation)
    entry_at = _aware(first.observed_at, "entry observed_at")
    if entry_at <= decision:
        raise ValueError("post-decision entry cannot precede decision")
    entry_price = _match_price(close, first, expected=entry_at)
    used_receipts = [decision_bar, first]
    last = first
    last_at = entry_at
    last_available = _aware(first.first_available_at, "entry source availability")
    for _ in range(horizon):
        # Must observe EVERY next eligible scheduled venue session.
        # A missing intermediate bar is an ERROR, not a chance to
        # opportunistically select a later profitable exit.
        last = venue_calendar.next_observed_close(
            close.name, last_at, observed_bars, asof=evaluation)
        next_at = _aware(last.observed_at, "exit/intermediate observed_at")
        if next_at <= last_at:
            raise ValueError("non-monotonic source session observation")
        _match_price(close, last, expected=next_at)
        available_at = _aware(
            last.first_available_at, "intermediate source availability")
        if available_at <= last_available:
            raise ValueError("non-causal source receipt order across venue sessions")
        used_receipts.append(last)
        last_at = next_at
        last_available = available_at

    exit_price = float(last.price)
    gross_return = exit_price / entry_price - 1.0
    if not isfinite(gross_return):
        raise ValueError("nonfinite observed post-decision price ratio")
    # Immutable local replay key for exactly the receipts USED for the
    # decision + observed outcome; NOT an independently attested vendor hash.
    raw_receipts = json.dumps(
        [asdict(receipt) for receipt in used_receipts],
        sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")
    receipts_sha256 = sha256(raw_receipts).hexdigest()
    return {
        "schema": "rfa/research-post-decision-eod-label/1",
        "instrument": close.name,
        "horizon_elapsed_observed_sessions": horizon,
        "decision_source_id": decision_bar.source_id,
        "decision_source_session": decision_bar.session_date,
        "entry_source_id": first.source_id,
        "entry_source_session": first.session_date,
        "exit_source_id": last.source_id,
        "exit_source_session": last.session_date,
        "decision_source_bar_close_at": bar_observed.isoformat(),
        "decision_source_bar_first_available_at": bar_available.isoformat(),
        "decision_asof": decision.isoformat(),
        "entry_observed_at": entry_at.isoformat(),
        "entry_first_available_at": _aware(
            first.first_available_at, "entry availability").isoformat(),
        "exit_observed_at": last_at.isoformat(),
        "exit_first_available_at": _aware(
            last.first_available_at, "exit availability").isoformat(),
        "entry_price": entry_price,
        "exit_price": exit_price,
        "gross_price_to_price_return": gross_return,
        "source_calendar_sha256": venue_calendar.source_sha256,
        "n_used_local_source_receipts": len(used_receipts),
        "used_local_source_receipts_sha256": receipts_sha256,
        "source_observation_not_executable_fill": True,
        "original_vendor_pit_attested": False,
        "fees_and_slippage_applied": False,
        "broker_execution_allowed": False,
        "promotion_authorized": False,
    }
