"""VectorBT preflight must never guess the source or target EOD timezone.

These tests execute the exact original adapter validator and real Pandas.
No vectorbt engine is imported or treated as an observed broker fill.
"""
import pandas as pd
import pytest

from reflexive.research.vectorbt_engine import _scheduled_orders, _validate


def inputs(*, zone="UTC", hour=21):
    index = pd.date_range("2026-01-05", periods=4, freq="B") + pd.Timedelta(hours=hour)
    if zone is not None:
        index = index.tz_localize(zone)
    source = pd.DataFrame({"SPY": [100.0, 101.0, 103.0, 102.0]}, index=index)
    targets = pd.DataFrame({"SPY": [0.0, 0.5]}, index=index[:2])
    return source, targets


def validate(source, targets):
    return _validate(source, targets, cost_bps=5.0, starting_cash=1000.0)


@pytest.mark.parametrize("hour", [0, 16, 21])
def test_naive_market_and_signal_clocks_are_refused(hour):
    source, targets = inputs(zone=None, hour=hour)
    with pytest.raises(ValueError, match="timezone-aware"):
        validate(source, targets)


def test_naive_only_market_index_rejected_without_guessing_timezone():
    source, targets = inputs(zone="UTC")
    source.index = source.index.tz_localize(None)
    with pytest.raises(ValueError, match="timezone-aware"):
        validate(source, targets)


def test_naive_only_target_index_rejected_without_guessing_timezone():
    source, targets = inputs(zone="UTC")
    targets.index = targets.index.tz_localize(None)
    with pytest.raises(ValueError, match="timezone-aware"):
        validate(source, targets)


def test_valid_utc_daily_source_and_targets_still_pass():
    source, targets = inputs(zone="UTC")
    assert validate(source, targets) is None


def test_valid_new_york_winter_closes_preserve_absolute_time():
    source, targets = inputs(zone="America/New_York", hour=16)
    assert validate(source, targets) is None
    assert source.index[0].tz_convert("UTC") == pd.Timestamp("2026-01-05T21:00:00Z")


def test_valid_utc_and_new_york_labels_share_source_instant():
    source, targets = inputs(zone="UTC", hour=21)
    targets.index = targets.index.tz_convert("America/New_York")
    assert validate(source, targets) is None


def test_next_observed_bar_order_schedule_is_unchanged():
    source, targets = inputs(zone="UTC")
    validate(source, targets)
    instructions = _scheduled_orders(source, targets)
    assert pd.isna(instructions.iloc[0, 0])
    assert instructions.iloc[1, 0] == 0.0
    assert instructions.iloc[2, 0] == 0.5
    assert pd.isna(instructions.iloc[3, 0])


def test_source_two_bars_in_one_utc_day_still_rejected():
    source, targets = inputs(zone="UTC")
    source.index = pd.DatetimeIndex([
        pd.Timestamp("2026-01-05T20:00:00Z"),
        pd.Timestamp("2026-01-05T21:00:00Z"),
        pd.Timestamp("2026-01-06T21:00:00Z"),
        pd.Timestamp("2026-01-07T21:00:00Z"),
    ])
    targets.index = source.index[:2]
    with pytest.raises(ValueError, match="one observed bar"):
        validate(source, targets)


def test_seven_day_source_not_falsely_reclassified_as_us_equity():
    index = pd.date_range("2026-01-05T21:00:00Z", periods=7, freq="D")
    source = pd.DataFrame({"CRYPTO_TYPED_ELSEWHERE": [100.0] * 7}, index=index)
    target = pd.DataFrame({"CRYPTO_TYPED_ELSEWHERE": [0.0]}, index=index[:1])
    assert validate(source, target) is None


def test_negative_weight_is_still_fail_closed():
    source, targets = inputs()
    targets.iloc[1, 0] = -0.01
    with pytest.raises(ValueError, match="long-only"):
        validate(source, targets)
