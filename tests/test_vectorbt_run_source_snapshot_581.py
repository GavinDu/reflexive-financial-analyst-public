"""Full VectorBT adapter preflight captures model inputs before native work.

The target test executes the exact original run prefix until a mandatory
local sentinel. It is NOT an installed VectorBT native portfolio E2E.
"""
import pandas as pd
import pytest

from reflexive.research import vectorbt_engine as m


def inputs():
    index = pd.date_range("2026-03-02T21:00:00Z", periods=4, freq="B")
    close = pd.DataFrame({"SPY": [100.0, 101.0, 102.0, 103.0]}, index=index)
    weights = pd.DataFrame({"SPY": [0.0, .5]}, index=index[:2])
    return close, weights


def run(close, weights):
    with pytest.raises(RuntimeError, match="STOP_AT_VECTORBT_IMPORT"):
        m.run_vectorbt_backtest(close, weights)


def test_original_valid_eod_is_allowed_through_prefight():
    run(*inputs())


@pytest.mark.parametrize("part", ["close", "weights", "clock"])
def test_external_caller_edit_during_validation_cannot_change_pinned_run_source(monkeypatch, part):
    original_close, original_weights = inputs()
    actual = m._validate
    seen = []

    def inspect_and_tamper(close, weights, **kwargs):
        actual(close, weights, **kwargs)
        if part == "close":
            original_close.iloc[0, 0] = 999.0
            seen.append(float(close.iloc[0, 0]))
        elif part == "weights":
            original_weights.iloc[1, 0] = .99
            seen.append(float(weights.iloc[1, 0]))
        else:
            original_close.index = original_close.index + pd.Timedelta(hours=1)
            seen.append(close.index[0])

    monkeypatch.setattr(m, "_validate", inspect_and_tamper)
    run(original_close, original_weights)
    expected = {"close": 100.0, "weights": 0.5, "clock": pd.Timestamp("2026-03-02T21:00:00Z")}
    assert seen == [expected[part]]


class ForgedFrame(pd.DataFrame):
    @property
    def _constructor(self):
        return ForgedFrame

    def copy(self, deep=True):
        raise AssertionError("hostile DataFrame copy must never execute")


@pytest.mark.parametrize("part", ["close", "weights"])
def test_reject_forged_dataframe_before_source_copy(part):
    close, weights = inputs()
    if part == "close":
        close = ForgedFrame(close)
    else:
        weights = ForgedFrame(weights)
    with pytest.raises(TypeError, match="plain DataFrame"):
        m.run_vectorbt_backtest(close, weights)


def test_reject_oversized_source_before_native_compute():
    _, weights = inputs()
    index = pd.date_range("1950-01-02T21:00:00Z", periods=20_001, freq="B")
    close = pd.DataFrame({"SPY": 100.0}, index=index)
    with pytest.raises(ValueError, match="reviewed bounds"):
        m.run_vectorbt_backtest(close, weights)


def test_reject_oversized_target_columns_before_native_compute():
    close, weights = inputs()
    weights = pd.DataFrame({f"SYM{k}": [0., 0.] for k in range(257)}, index=close.index[:2])
    with pytest.raises(ValueError, match="reviewed bounds"):
        m.run_vectorbt_backtest(close, weights)


def test_original_unlevered_bounds_remain_enforced():
    close, weights = inputs()
    weights.iloc[1, 0] = 1.5
    with pytest.raises(ValueError, match="long-only"):
        m.run_vectorbt_backtest(close, weights)


def test_original_timezone_awareness_still_required():
    close, weights = inputs()
    close.index = close.index.tz_localize(None)
    weights.index = weights.index.tz_localize(None)
    with pytest.raises(ValueError, match="timezone-aware"):
        m.run_vectorbt_backtest(close, weights)


def test_genuine_seven_day_market_index_not_reinterpreted_as_us_equity():
    index = pd.date_range("2026-03-02T21:00:00Z", periods=7, freq="D")
    close = pd.DataFrame({"ASSET": [100.0] * 7}, index=index)
    weights = pd.DataFrame({"ASSET": [0.2]}, index=index[:1])
    run(close, weights)
