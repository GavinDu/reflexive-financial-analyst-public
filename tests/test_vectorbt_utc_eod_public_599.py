"""Native receipt helper must validate the source's real UTC EOD clock.

These are direct original-helper Pandas tests, not native vectorbt E2E.
"""

import numpy as np
import pandas as pd
import pytest

from reflexive.research.vectorbt_order_records import validated_vectorbt_order_records


DTYPE = np.dtype([
    ("id", "i8"), ("col", "i8"), ("idx", "i8"),
    ("size", "f8"), ("price", "f8"), ("fees", "f8"), ("side", "i8"),
])


def records():
    rows = np.zeros(1, dtype=DTYPE)
    rows["idx"] = 1
    rows["size"] = 1.0
    rows["price"] = 101.0
    rows["fees"] = 0.0505
    return pd.DataFrame.from_records(rows)


def close(index):
    return pd.DataFrame({"SPY": [100.0, 101.0, 102.0]}, index=index)


def validate(frame):
    return validated_vectorbt_order_records(
        records(), n_sessions=3, n_assets=1,
        expected_cost_bps=5, observed_close_prices=frame,
    )


def test_reject_two_distinct_timestamps_on_one_utc_eod_session():
    idx = pd.DatetimeIndex([
        "2026-01-05T20:00:00Z", "2026-01-05T21:00:00Z",
        "2026-01-06T21:00:00Z",
    ])
    with pytest.raises(ValueError, match="one.*UTC.*session"):
        validate(close(idx))


def test_reject_two_new_york_observations_in_same_utc_eod_session():
    idx = pd.DatetimeIndex([
        "2026-01-05 15:00", "2026-01-05 16:00",
        "2026-01-06 16:00",
    ]).tz_localize("America/New_York")
    with pytest.raises(ValueError, match="one.*UTC.*session"):
        validate(close(idx))


class ForgedIndex(pd.DatetimeIndex):
    @property
    def is_unique(self):
        return True

    @property
    def is_monotonic_increasing(self):
        return True


def test_refuse_forged_index_overriding_duplicate_clock_checks():
    idx = ForgedIndex([
        "2026-01-05T21:00:00Z", "2026-01-05T21:00:00Z",
        "2026-01-06T21:00:00Z",
    ])
    assert type(idx) is not pd.DatetimeIndex
    with pytest.raises(ValueError, match="plain.*DatetimeIndex"):
        validate(close(idx))


def test_refuse_forged_index_overriding_actual_clock_order():
    idx = ForgedIndex([
        "2026-01-06T21:00:00Z", "2026-01-05T21:00:00Z",
        "2026-01-07T21:00:00Z",
    ])
    with pytest.raises(ValueError, match="plain.*DatetimeIndex"):
        validate(close(idx))


def test_plain_utc_daily_index_accepted_without_source_rewrite():
    frame = close(pd.DatetimeIndex([
        "2026-01-05T21:00:00Z", "2026-01-06T21:00:00Z",
        "2026-01-07T21:00:00Z",
    ]))
    saved = frame.copy(deep=True)
    idx, _, _, _ = validate(frame)
    assert idx.tolist() == [1]
    pd.testing.assert_frame_equal(saved, frame)


def test_aware_new_york_winter_eod_clocks_remain_valid():
    idx = pd.DatetimeIndex([
        "2026-01-05 16:00", "2026-01-06 16:00",
        "2026-01-07 16:00",
    ]).tz_localize("America/New_York")
    assert validate(close(idx))[0].tolist() == [1]


def test_generic_seven_day_research_panel_not_blocked_as_us_equity():
    idx = pd.date_range("2026-01-05T21:00:00Z", periods=3, freq="D")
    assert validate(close(idx))[0].tolist() == [1]


def test_plain_schema_only_receipts_do_not_require_source_calendar():
    assert validated_vectorbt_order_records(
        records(), n_sessions=3, n_assets=1,
    )[0].tolist() == [1]
