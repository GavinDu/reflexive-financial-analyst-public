"""#167: same-day native order creation must match the exact observed EOD bar."""

from __future__ import annotations

import pandas as pd
import pytest

from reflexive.research.nautilus import _validate_native_order_initiation_clock


def _case():
    # UTC timestamps are the actual recorded source bar events, NOT an
    # exchange calendar's guessed nominal 16:00 US Eastern wall time.
    dates = pd.bdate_range("2026-11-09", periods=6, tz="UTC") + (pd.Timedelta(hours=20))
    prices = pd.DataFrame({"GLD": [100.0] * len(dates)}, index=dates)
    targets = pd.DataFrame({"GLD": [0.6, 0.4]}, index=dates[[0, 3]])
    return dates, prices, targets


def _fills(init, last):
    return pd.DataFrame(
        [
            {
                "instrument_id": "GLD.SIM",
                "ts_init": init,
                "ts_last": last,
            }
        ]
    )


def test_exact_observed_next_utc_bar_is_eligible_and_timezones_equivalent():
    dates, px, w = _case()
    exactly_at_bar = _fills(dates[1], dates[2])
    assert _validate_native_order_initiation_clock(exactly_at_bar, px, w) == 1
    eastern_equivalent = dates[1].tz_convert("America/New_York")
    assert (
        _validate_native_order_initiation_clock(
            _fills(eastern_equivalent, dates[2]), px, w
        )
        == 1
    )


@pytest.mark.parametrize(
    "shift",
    [
        pd.Timedelta(hours=-10, minutes=-30),
        pd.Timedelta(minutes=-1),
        pd.Timedelta(nanoseconds=-1),
        pd.Timedelta(nanoseconds=1),
        pd.Timedelta(seconds=1),
        pd.Timedelta(hours=3),
    ],
)
def test_eligible_day_but_not_source_bar_event_cannot_create_order(shift):
    dates, px, w = _case()
    init = dates[1] + shift
    assert init.normalize() == dates[1].normalize()
    with pytest.raises(ValueError, match="exact observed source bar event"):
        _validate_native_order_initiation_clock(_fills(init, dates[2]), px, w)


def test_wrong_session_or_fill_before_creation_still_denied():
    dates, px, w = _case()
    with pytest.raises(ValueError, match="without prior eligible signal"):
        _validate_native_order_initiation_clock(_fills(dates[2], dates[2]), px, w)
    with pytest.raises(ValueError, match="preceded modeled order creation"):
        _validate_native_order_initiation_clock(_fills(dates[1], dates[0]), px, w)


@pytest.mark.parametrize(
    "invalid",
    [
        "2026-11-10T20:00:00Z",
        True,
        pd.Timestamp("2026-11-10T20:00:00"),
        1.8e18,
    ],
)
def test_native_clock_must_still_be_lossless_instant_not_a_guess(invalid):
    dates, px, w = _case()
    with pytest.raises(
        (ValueError, TypeError), match="exact UTC nanoseconds|aware UTC clock"
    ):
        _validate_native_order_initiation_clock(_fills(invalid, dates[2]), px, w)
