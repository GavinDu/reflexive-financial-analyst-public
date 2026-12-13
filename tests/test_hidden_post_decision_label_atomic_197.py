"""#197: no predecision EOD returns or invented source session fills."""
from __future__ import annotations

from dataclasses import replace as _dataclass_replace
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from data_loader.market_calendar import ObservedClose, VenueCalendar
from reflexive.research.hidden.post_decision_labels import build_post_decision_label


def _receipt_fields(bar: ObservedClose, changes: dict) -> dict:
    """Complete source-vintage evidence that main requires on every bar.

    Main's calendar reads only vendor-attested bars by default. The fixture
    publishes each bar at its event, ingests it when it first becomes
    available, and hashes the reported values, so changing a price, a clock
    or a source identity changes the receipt too. Synthetic data only.
    """
    merged = {
        name: changes.get(name, getattr(bar, name))
        for name in ("instrument", "session_date", "observed_at",
                     "first_available_at", "price", "source_id")
    }
    content = "|".join(repr(merged[name]) for name in sorted(merged))
    return {
        "source_version": "fixture-v1",
        "revision_id": "fixture-revision-1",
        "source_published_at": merged["observed_at"],
        "ingested_at": merged["first_available_at"],
        "content_sha256": sha256(content.encode()).hexdigest(),
        "vendor_first_available_attested": True,
        "availability_evidence_sha256": sha256(
            f"availability|{content}".encode()
        ).hexdigest(),
    }


def _with_receipt(bar: ObservedClose) -> ObservedClose:
    return _dataclass_replace(bar, **_receipt_fields(bar, {}))


def replace(bar: ObservedClose, **changes) -> ObservedClose:
    return _dataclass_replace(bar, **changes, **_receipt_fields(bar, changes))


def _source_fixture():
    # Synthetic 2026 US-equity calendar; no vendor certification.
    days = [
        ("2026-11-24", "16:00"),
        ("2026-11-25", "16:00"),
        ("2026-11-27", "13:00"),  # Friday following Thanksgiving
        ("2026-11-30", "16:00"),
        ("2026-12-01", "16:00"),
        ("2026-12-02", "16:00"),
        ("2026-12-03", "16:00"),
        ("2026-12-04", "16:00"),
    ]
    manifest = {
        "schema": "rfa/venue-calendar/1",
        "source": "synthetic-calendar-197",
        "version": "synthetic-2026-holiday-197",
        "recorded_at": "2026-11-01T00:00:00+00:00",
        "instruments": {"GLD": "XNYS"},
        "sessions": [
            {
                "venue": "XNYS", "date": day, "status": "open",
                "recorded_at": "2026-11-01T00:00:00+00:00",
                "timezone": "America/New_York",
                "opens_local": "09:30", "closes_local": hour,
            }
            for day, hour in days
        ] + [
            {
                "venue": "XNYS", "date": "2026-11-26",
                "status": "closed",
                "recorded_at": "2026-11-01T00:00:00+00:00",
            }
        ],
    }
    calendar = VenueCalendar(manifest)
    index = pd.DatetimeIndex([
        pd.Timestamp(f"{day}T{hour}:00")
        .tz_localize("America/New_York").tz_convert("UTC")
        for day, hour in days
    ])
    close = pd.Series(
        [90.0, 110.0, 105.0, 104.0, 107.0, 106.0, 111.0, 115.0],
        index=index, name="GLD",
    )
    bars = [
        _with_receipt(ObservedClose(
            instrument="GLD", session_date=day,
            observed_at=stamp.isoformat(),
            first_available_at=(stamp + pd.Timedelta(minutes=5)).isoformat(),
            price=float(price), source_id=f"fixture-receipt-{day}",
        ))
        for (day, _), stamp, price in zip(days, index, close, strict=True)
    ]
    decision = pd.Timestamp(bars[1].first_available_at).to_pydatetime()
    evaluation = (index[-1] + pd.Timedelta(hours=1)).to_pydatetime()
    return close, calendar, bars, decision, evaluation


def test_entry_is_after_decision_not_missed_wednesday_eod():
    close, cal, bars, decision, evaluation = _source_fixture()
    result = build_post_decision_label(
        close, decision_bar=bars[1], decision_asof=decision,
        evaluation_asof=evaluation, venue_calendar=cal, observed_bars=bars,
    )
    assert result["entry_observed_at"] == bars[2].observed_at
    assert result["exit_observed_at"] == bars[-1].observed_at
    assert result["horizon_elapsed_observed_sessions"] == 5
    assert result["gross_price_to_price_return"] == pytest.approx(
        115 / 105 - 1)
    assert result["gross_price_to_price_return"] != pytest.approx(
        115 / 110 - 1)
    assert pd.Timestamp(result["decision_asof"]) > close.index[1]
    assert pd.Timestamp(result["entry_observed_at"]) > pd.Timestamp(
        result["decision_asof"])
    assert pd.Timestamp(result["entry_first_available_at"]) > pd.Timestamp(
        result["entry_observed_at"])
    assert pd.Timestamp(result["exit_first_available_at"]) <= pd.Timestamp(
        evaluation)
    assert result["source_calendar_sha256"] == cal.source_sha256
    assert result["n_used_local_source_receipts"] == 7
    assert len(result["used_local_source_receipts_sha256"]) == 64
    assert result["original_vendor_pit_attested"] is False
    assert result["source_observation_not_executable_fill"] is True
    assert result["fees_and_slippage_applied"] is False
    assert result["broker_execution_allowed"] is False
    assert result["promotion_authorized"] is False


def test_changing_predecision_close_does_not_change_postdecision_outcome():
    close, calendar, bars, decision, evaluation = _source_fixture()
    candidate = close.copy()
    candidate.iloc[1] = 200.0
    input_bar = replace(bars[1], price=200.0)
    revised_bars = [bars[0], input_bar, *bars[2:]]
    revised = build_post_decision_label(
        candidate, decision_bar=input_bar, decision_asof=decision,
        evaluation_asof=evaluation, venue_calendar=calendar,
        observed_bars=revised_bars,
    )
    assert revised["gross_price_to_price_return"] == pytest.approx(115 / 105 - 1)


@pytest.mark.parametrize("broken", ["first-missing", "first-duplicate",
                                    "middle-missing", "exit-missing"])
def test_missing_or_duplicate_first_eligible_session_is_not_skipped(broken):
    close, cal, bars, decision, evaluation = _source_fixture()
    if broken == "first-missing":
        changed = [*bars[:2], *bars[3:]]
    elif broken == "first-duplicate":
        changed = [*bars[:3], bars[2], *bars[3:]]
    elif broken == "middle-missing":
        changed = [*bars[:4], *bars[5:]]
    else:
        changed = bars[:-1]
    with pytest.raises(ValueError, match="missing or duplicate source-observed"):
        build_post_decision_label(
            close, decision_bar=bars[1], decision_asof=decision,
            evaluation_asof=evaluation, venue_calendar=cal,
            observed_bars=changed,
        )


def test_no_maturity_when_exit_receipt_is_only_available_later():
    close, cal, bars, decision, _ = _source_fixture()
    # After the scheduled close, but before the source's first receipt.
    # Testing before the close would fail at the earlier calendar gate,
    # not at the missing-receipt maturity invariant.
    before_exit = (
        pd.Timestamp(bars[-1].observed_at) + pd.Timedelta(minutes=2)
    ).to_pydatetime()
    with pytest.raises(ValueError, match="not yet available"):
        build_post_decision_label(
            close, decision_bar=bars[1], decision_asof=decision,
            evaluation_asof=before_exit, venue_calendar=cal,
            observed_bars=bars,
        )


@pytest.mark.parametrize("bad", ["stale-decision", "no-offset", "wrong-source-price",
                                 "invalid-value", "duplicate-decision",
                                 "wrong-asset", "naive-panel", "float-horizon",
                                 "bool-horizon", "late-source"])
def test_malformed_or_forged_timing_and_source_evidence_fail_closed(bad):
    close, cal, bars, decision, evaluation = _source_fixture()
    decision_bar = bars[1]
    horizon = 5
    if bad == "stale-decision":
        decision = (pd.Timestamp(decision) -
                    pd.Timedelta(minutes=6)).to_pydatetime()
    elif bad == "no-offset":
        decision = decision.replace(tzinfo=None)
    elif bad == "wrong-source-price":
        decision_bar = replace(decision_bar, price=100.0)
        bars = [bars[0], decision_bar, *bars[2:]]
    elif bad == "invalid-value":
        close.iloc[2] = np.nan
    elif bad == "duplicate-decision":
        bars = [bars[0], bars[1], bars[1], *bars[2:]]
    elif bad == "wrong-asset":
        decision_bar = replace(decision_bar, instrument="SPY")
    elif bad == "naive-panel":
        close.index = close.index.tz_localize(None)
    elif bad == "float-horizon":
        horizon = 5.0
    elif bad == "bool-horizon":
        horizon = True
    elif bad == "late-source":
        bars = [*bars[:-1], replace(
            bars[-1], first_available_at=(
                pd.Timestamp(bars[-1].observed_at) +
                pd.Timedelta(days=2)).isoformat())]
    with pytest.raises(ValueError):
        build_post_decision_label(
            close, decision_bar=decision_bar, decision_asof=decision,
            evaluation_asof=evaluation, venue_calendar=cal,
            observed_bars=bars, horizon=horizon,
        )


def test_price_panels_without_required_observed_entry_bar_do_not_skip_it():
    close, calendar, bars, decision, evaluation = _source_fixture()
    with pytest.raises(ValueError, match="required source session missing"):
        build_post_decision_label(
            close.drop(index=close.index[2]),
            decision_bar=bars[1], decision_asof=decision,
            evaluation_asof=evaluation, venue_calendar=calendar,
            observed_bars=bars,
        )


def test_duplicate_local_session_and_intraday_timestamp_cannot_enter_eod_label():
    close, cal, bars, decision, evaluation = _source_fixture()
    intraday = close.copy()
    extra = pd.Series(
        [99.0], index=pd.DatetimeIndex([
            close.index[2] - pd.Timedelta(hours=2),
        ]), name="GLD",
    )
    intraday = pd.concat([intraday, extra]).sort_index()
    with pytest.raises(ValueError, match="duplicate local venue"):
        build_post_decision_label(
            intraday, decision_bar=bars[1], decision_asof=decision,
            evaluation_asof=evaluation, venue_calendar=cal,
            observed_bars=bars,
        )
    one_mislabeled = close.copy()
    new_index = list(one_mislabeled.index)
    new_index[0] -= pd.Timedelta(minutes=1)
    one_mislabeled.index = pd.DatetimeIndex(new_index)
    with pytest.raises(ValueError, match="non-EOD"):
        build_post_decision_label(
            one_mislabeled, decision_bar=bars[1], decision_asof=decision,
            evaluation_asof=evaluation, venue_calendar=cal,
            observed_bars=bars,
        )


def test_out_of_order_price_source_receipts_cannot_be_called_observed_sequence():
    close, calendar, bars, decision, evaluation = _source_fixture()
    # The Friday entry bar arrives *after* Monday's next session. An
    # archive may contain both revised prices now, but it cannot claim
    # that Friday's entry was first-known before Monday's observation.
    delayed_entry = replace(
        bars[2],
        first_available_at=(
            pd.Timestamp(bars[3].first_available_at)
            + pd.Timedelta(minutes=1)
        ).isoformat(),
    )
    changed = [*bars[:2], delayed_entry, *bars[3:]]
    with pytest.raises(ValueError, match="non-causal source receipt order"):
        build_post_decision_label(
            close, decision_bar=bars[1], decision_asof=decision,
            evaluation_asof=evaluation, venue_calendar=calendar,
            observed_bars=changed,
        )


def test_consumed_receipt_hash_changes_when_provenance_changes_not_price():
    close, cal, bars, decision, evaluation = _source_fixture()
    base = build_post_decision_label(
        close, decision_bar=bars[1], decision_asof=decision,
        evaluation_asof=evaluation, venue_calendar=cal, observed_bars=bars,
    )
    changed = [
        *bars[:3],
        replace(bars[3], source_id="a-different-local-receipt"),
        *bars[4:],
    ]
    other = build_post_decision_label(
        close, decision_bar=changed[1], decision_asof=decision,
        evaluation_asof=evaluation, venue_calendar=cal, observed_bars=changed,
    )
    assert other["gross_price_to_price_return"] == base[
        "gross_price_to_price_return"]
    assert other["used_local_source_receipts_sha256"] != base[
        "used_local_source_receipts_sha256"]


def test_unrecorded_thanksgiving_closure_is_not_a_valid_next_session():
    close, cal, bars, decision, evaluation = _source_fixture()
    broken_manifest = dict(cal._raw)
    broken_manifest["sessions"] = [
        row for row in broken_manifest["sessions"]
        if row["date"] != "2026-11-26"
    ]
    incomplete = VenueCalendar(broken_manifest)
    with pytest.raises(ValueError, match="unrecorded weekday/holiday"):
        build_post_decision_label(
            close, decision_bar=bars[1], decision_asof=decision,
            evaluation_asof=evaluation, venue_calendar=incomplete,
            observed_bars=bars,
        )


def test_dsts_friday_to_monday_uses_source_venue_offsets_not_24h_days():
    # Friday 2026-03-06 16:00 ET is 21:00 UTC; Monday 2026-03-09
    # 16:00 EDT is 20:00 UTC after the US daylight-saving transition.
    days = pd.bdate_range("2026-03-05", periods=9)
    idx = (days.tz_localize("America/New_York") +
           pd.Timedelta(hours=16)).tz_convert("UTC")
    values = pd.Series(
        [100., 100., 99., 100., 101., 103., 102., 106., 108.],
        index=idx, name="GLD",
    )
    calendar = VenueCalendar({
        "schema": "rfa/venue-calendar/1",
        "source": "dst-fixture", "version": "dst-fixture-197",
        "recorded_at": "2026-02-01T00:00:00+00:00",
        "instruments": {"GLD": "XNYS"},
        "sessions": [
            {"venue": "XNYS", "date": day.date().isoformat(),
             "recorded_at": "2026-02-01T00:00:00+00:00",
             "status": "open", "timezone": "America/New_York",
             "opens_local": "09:30", "closes_local": "16:00"}
            for day in days
        ],
    })
    bars = [
        _with_receipt(ObservedClose(
            instrument="GLD", session_date=day.date().isoformat(),
            observed_at=stamp.isoformat(),
            first_available_at=(
                stamp + pd.Timedelta(minutes=5)).isoformat(),
            price=float(price), source_id=f"dst-{day.date()}",
        ))
        for day, stamp, price in zip(days, idx, values, strict=True)
    ]
    decision = pd.Timestamp(bars[1].first_available_at).to_pydatetime()
    result = build_post_decision_label(
        values, decision_bar=bars[1], decision_asof=decision,
        evaluation_asof=(idx[-1] + pd.Timedelta(hours=1)).to_pydatetime(),
        venue_calendar=calendar, observed_bars=bars,
    )
    assert result["entry_observed_at"] == bars[2].observed_at
    assert pd.Timestamp(result["decision_source_bar_close_at"]).hour == 21
    assert pd.Timestamp(result["entry_observed_at"]).hour == 20
    assert result["exit_observed_at"] == bars[7].observed_at


def test_old_valid_source_close_is_stale_if_newer_bar_already_received():
    close, calendar, bars, _, evaluation = _source_fixture()
    decision = pd.Timestamp(bars[1].first_available_at).to_pydatetime()
    # A valid Tue input still exists; however, Wed's 16:05 EOD receipt
    # was already available by the decision. A Tue-based research state
    # must not quietly be relabeled as a current Wed decision.
    with pytest.raises(ValueError, match="stale decision input"):
        build_post_decision_label(
            close, decision_bar=bars[0], decision_asof=decision,
            evaluation_asof=evaluation, venue_calendar=calendar,
            observed_bars=bars,
        )


def test_receipts_cannot_claim_availability_before_their_observation():
    close, calendar, bars, decision, evaluation = _source_fixture()
    # Main refuses such a receipt as soon as it is built, before the
    # label builder ever sees it.
    with pytest.raises(ValueError, match=r"availab\w* before"):
        earlier_than_close = replace(
            bars[-1], first_available_at=(
                pd.Timestamp(bars[-1].observed_at) -
                pd.Timedelta(minutes=1)).isoformat(),
        )
        build_post_decision_label(
            close, decision_bar=bars[1], decision_asof=decision,
            evaluation_asof=evaluation, venue_calendar=calendar,
            observed_bars=[*bars[:-1], earlier_than_close],
        )


def test_unsupported_crypto_clock_is_explicitly_not_a_us_equity_bar():
    close, _, bars, decision, evaluation = _source_fixture()
    crypto_calendar = VenueCalendar({
        "schema": "rfa/venue-calendar/1", "source": "fixture-crypto",
        "version": "fixture-crypto-197",
        "recorded_at": "2026-11-01T00:00:00+00:00",
        "instruments": {"GLD": "CRYPTO_UTC"}, "sessions": [],
    })
    with pytest.raises(ValueError, match="crypto needs"):
        build_post_decision_label(
            close, decision_bar=bars[1], decision_asof=decision,
            evaluation_asof=evaluation, venue_calendar=crypto_calendar,
            observed_bars=bars,
        )


def test_built_label_passes_mains_paired_label_validator():
    from reflexive.research.hidden.paired_post_decision_labels import (
        validate_paired_post_decision_labels,
    )

    close, calendar, bars, decision, evaluation = _source_fixture()
    built = build_post_decision_label(
        close, decision_bar=bars[1], decision_asof=decision,
        evaluation_asof=evaluation, venue_calendar=calendar, observed_bars=bars,
    )
    report = validate_paired_post_decision_labels([built], [dict(built)])
    assert report["n_paired_folds"] == 1
    assert report["broker_execution_allowed"] is False
