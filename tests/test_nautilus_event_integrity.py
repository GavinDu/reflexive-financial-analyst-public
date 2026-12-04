"""NautilusTrader model integrity tests that also run WITHOUT native engine."""
import pandas as pd
import numpy as np
import pytest

from reflexive.research.nautilus import (
    _equity_from_fills, _validate_inputs,
    _validate_native_order_coverage,
    _validated_native_bar_inputs,
    run_nautilus_backtest,
)


def frame():
    ix = pd.bdate_range("2026-09-01", periods=6)
    close = pd.DataFrame({"SPY": [100., 102., 103., 101., 104., 105.]}, index=ix)
    weights = pd.DataFrame({"SPY": [0.5]}, index=ix[:1])
    return close, weights


def test_invalid_assets_or_weights_rejected_before_native_import():
    prices, targets = frame()
    # A frame column with boolean dtype (not a numeric weight observation).
    bad = pd.DataFrame({"SPY": [True]}, index=targets.index)
    with pytest.raises(ValueError, match="typed numeric"):
        run_nautilus_backtest(prices, bad)


def test_beyond_source_dates_must_not_be_forced_backwards():
    close, targets = frame()
    targets.index = targets.index + pd.Timedelta(days=200)
    with pytest.raises(ValueError, match="aligned event"):
        _validate_inputs(close, targets, starting_balance=1000, cost_bps=5)


def test_unmodeled_partial_or_cancelled_fill_refused():
    close, _ = frame()
    record = pd.DataFrame([{
        "status": "PARTIALLY_FILLED", "ts_last": close.index[2].value,
        "avg_px": 103, "filled_qty": 5, "side": "BUY",
        "instrument_id": "SPY.SIM",
    }])
    with pytest.raises(RuntimeError, match="unmodeled partial"):
        _equity_from_fills(record, close, 1000)


def test_unknown_instrument_not_ignored_in_cashflow():
    close, _ = frame()
    record = pd.DataFrame([{
        "status": "FILLED", "ts_last": close.index[2].value,
        "avg_px": 103, "filled_qty": 5, "side": "BUY",
        "instrument_id": "OTHER.SIM",
    }])
    with pytest.raises(ValueError, match="unknown fill"):
        _equity_from_fills(record, close, 1000)


def test_trades_outside_market_calendar_are_not_forward_filled():
    close, _ = frame()
    record = pd.DataFrame([{
        "status": "FILLED", "ts_last": pd.Timestamp("2026-09-05").value,
        "avg_px": 103, "filled_qty": 5, "side": "BUY",
        "instrument_id": "SPY.SIM",
    }])
    with pytest.raises(ValueError, match="outside observed"):
        _equity_from_fills(record, close, 1000)


@pytest.mark.parametrize("bad", ["10", True, -1, float("nan")])
def test_costs_and_starting_cash_require_typed_finite_policy(bad):
    close, weights = frame()
    with pytest.raises(ValueError, match="nautilus"):
        _validate_inputs(close, weights, starting_balance=1000, cost_bps=bad)


def test_utc_close_marks_and_native_naive_fill_dates_reconcile_exactly():
    ix = pd.bdate_range("2026-09-01", periods=3, tz="UTC")
    close = pd.DataFrame({"SPY": [100.0, 105.0, 110.0]}, index=ix)
    fill = pd.DataFrame([{
        "status": "FILLED",
        "ts_last": ix[1].value,
        "avg_px": "105.0",
        "filled_qty": "2",
        "side": "BUY",
        "instrument_id": "SPY.SIM",
    }])
    equity, turnover = _equity_from_fills(fill, close, 500.0)
    pd.testing.assert_index_equal(equity.index, ix)
    assert equity.to_list() == pytest.approx([500.0, 500.0, 510.0])
    assert turnover.iloc[1] == pytest.approx(210.0 / 500.0)


def test_native_fill_cannot_create_unfunded_margin_position():
    ix = pd.bdate_range("2026-09-01", periods=3, tz="UTC")
    close = pd.DataFrame({"SPY": [100.0, 105.0, 110.0]}, index=ix)
    fill = pd.DataFrame([{
        "status": "FILLED", "ts_last": ix[1].value,
        "avg_px": "105.0", "filled_qty": "6",
        "side": "BUY", "instrument_id": "SPY.SIM",
    }])
    with pytest.raises(ValueError, match="exceeded available cash"):
        _equity_from_fills(fill, close, 500.0)


def test_repeated_utc_session_dates_cannot_create_duplicate_daily_marks():
    ix = pd.DatetimeIndex([
        "2026-09-01T14:00:00Z", "2026-09-01T21:00:00Z",
        "2026-09-02T21:00:00Z"])
    close = pd.DataFrame({"SPY": [100.0, 101.0, 102.0]}, index=ix)
    target = pd.DataFrame({"SPY": [0.5]}, index=ix[:1])
    with pytest.raises(ValueError, match="one actionable bar per UTC session"):
        _validate_inputs(close, target, starting_balance=500.0, cost_bps=5.0)


def test_intraday_unfunded_buy_cannot_be_laundered_by_later_sale():
    # At close the cash and NAV are positive. The first order was NOT funded.
    ix = pd.bdate_range("2026-09-01", periods=3, tz="UTC")
    prices = pd.DataFrame({"SPY": [100., 100., 100.]}, index=ix)
    events = pd.DataFrame([
        {"status": "FILLED", "ts_last": ix[1].value + 1_000_000,
         "avg_px": 80., "filled_qty": 2., "side": "BUY",
         "instrument_id": "SPY.SIM"},
        {"status": "FILLED", "ts_last": ix[1].value + 2_000_000,
         "avg_px": 100., "filled_qty": 1., "side": "SELL",
         "instrument_id": "SPY.SIM"},
    ])
    with pytest.raises(ValueError, match="exceeded available cash"):
        _equity_from_fills(events, prices, 100.0)


def test_intraday_uncovered_sell_cannot_be_hidden_by_later_buy():
    ix = pd.bdate_range("2026-09-01", periods=3, tz="UTC")
    prices = pd.DataFrame({"SPY": [100., 100., 100.]}, index=ix)
    events = pd.DataFrame([
        {"status": "FILLED", "ts_last": ix[1].value + 1_000_000,
         "avg_px": 110., "filled_qty": 1., "side": "SELL",
         "instrument_id": "SPY.SIM"},
        {"status": "FILLED", "ts_last": ix[1].value + 2_000_000,
         "avg_px": 100., "filled_qty": 1., "side": "BUY",
         "instrument_id": "SPY.SIM"},
    ])
    with pytest.raises(ValueError, match="uncovered short"):
        _equity_from_fills(events, prices, 100.0)


def test_execution_fees_must_be_funded_at_fill_and_counted_once():
    ix = pd.bdate_range("2026-09-01", periods=3, tz="UTC")
    prices = pd.DataFrame({"SPY": [100., 100., 101.]}, index=ix)
    event = pd.DataFrame([{
        "status": "FILLED", "ts_last": ix[1].value + 1_000_000,
        "avg_px": 100., "filled_qty": 1., "side": "BUY",
        "instrument_id": "SPY.SIM",
    }])
    with pytest.raises(ValueError, match="exceeded available cash"):
        _equity_from_fills(event, prices, 100., cost_bps=5.)
    nav, turnover = _equity_from_fills(event, prices, 101., cost_bps=5.)
    assert nav.to_list() == pytest.approx([101., 100.95, 101.95])
    assert turnover.iloc[1] == pytest.approx(100. / 100.95)


@pytest.mark.parametrize("bad", [True, "5", -1, float("inf")])
def test_native_execution_fee_replay_refuses_invalid_policy(bad):
    prices, _ = frame()
    events = pd.DataFrame([{
        "status": "FILLED", "ts_last": prices.index[1].value,
        "avg_px": 100., "filled_qty": 1., "side": "BUY",
        "instrument_id": "SPY.SIM",
    }])
    with pytest.raises(ValueError, match="invalid Nautilus"):
        _equity_from_fills(events, prices, 200., cost_bps=bad)


def test_native_final_order_report_refuses_duplicate_order_replay():
    idx = pd.bdate_range("2026-09-01", periods=3, tz="UTC")
    prices = pd.DataFrame({"SPY": [100., 105., 110.]}, index=idx)
    row = {"status": "FILLED", "ts_last": idx[1].value,
           "avg_px": 105., "filled_qty": 1, "side": "BUY",
           "instrument_id": "SPY.SIM"}
    # A duplicate row must not be counted twice even if 2x funding exists.
    duplicate_index = pd.DataFrame([row, row], index=["O-1", "O-1"])
    with pytest.raises(ValueError, match="duplicate or missing client order"):
        _equity_from_fills(duplicate_index, prices, 1_000.)
    # A source may also carry an explicit redundant client_order_id column.
    duplicate_column = pd.DataFrame(
        [{**row, "client_order_id": "O-1"},
         {**row, "client_order_id": "O-1"}], index=["row-1", "row-2"])
    with pytest.raises(ValueError, match="duplicate or missing client order"):
        _equity_from_fills(duplicate_column, prices, 1_000.)


@pytest.mark.parametrize("invalid_instrument", [
    "SPY.OTHER", "SPY.SIM.FORGED", "OTHER.SIM", "SPY", "SPY.sim"
])
def test_native_fill_cannot_spoof_equity_or_venue(invalid_instrument):
    prices, _ = frame()
    row = pd.DataFrame([{"status": "FILLED",
                         "ts_last": prices.index[1].value,
                         "avg_px": 100, "filled_qty": 1, "side": "BUY",
                         "instrument_id": invalid_instrument}])
    with pytest.raises(ValueError, match="unknown fill"):
        _equity_from_fills(row, prices, 1000)


@pytest.mark.parametrize("quantity", [0.5, 1.25])
def test_native_equity_lot_size_is_enforced(quantity):
    close, _ = frame()
    row = pd.DataFrame([{"status": "FILLED",
                         "ts_last": close.index[1].value,
                         "avg_px": 100., "filled_qty": quantity,
                         "side": "BUY", "instrument_id": "SPY.SIM"}])
    with pytest.raises(ValueError, match="invalid or unknown fill evidence"):
        _equity_from_fills(row, close, 1000.)


def test_native_aggregate_average_price_may_be_subtick_without_fake_venue_claim():
    # An average of individually valid cent-tick fills can have extra
    # decimals. Aggregate final-order report is not individual execution data.
    close, _ = frame()
    event = pd.DataFrame([{"status": "FILLED",
                           "ts_last": close.index[1].value,
                           "avg_px": 100.005, "filled_qty": 2,
                           "side": "BUY", "instrument_id": "SPY.SIM"}])
    nav, turnover = _equity_from_fills(event, close, 1000.)
    assert nav.iloc[1] == pytest.approx(1000 + 2 * (102 - 100.005))
    assert turnover.iloc[1] > 0


@pytest.mark.parametrize("non_equity", [
    "BTC-USD", "ETH-USD", "PAXG-USD", "GC=F", "EURUSD=X", "^VIX",
    "BRK.B",
])
def test_event_engine_refuses_crypto_futures_fx_and_ambiguous_dotted_symbols(non_equity):
    close, target = frame()
    close = close.rename(columns={"SPY": non_equity})
    target = target.rename(columns={"SPY": non_equity})
    with pytest.raises(ValueError, match="equity-only"):
        _validate_inputs(close, target, starting_balance=1000., cost_bps=5.)


def _ohlcv():
    ix = pd.bdate_range("2026-09-01", periods=3, tz="UTC")
    close = pd.Series([100., 102., 103.], index=ix, name="SPY")
    panel = {"Open": [99., 101., 102.], "High": [101., 103., 104.],
             "Low": [98., 100., 101.], "Close": [100., 102., 103.]}
    ohlc = {name: pd.DataFrame({"SPY": values}, index=ix)
            for name, values in panel.items()}
    volume = pd.Series([1000., 2000.75, 0.], index=ix)
    return close, ohlc, volume


def test_complete_valid_ohlcv_remains_a_model_not_original_source_proof():
    close, ohlc, volume = _ohlcv()
    opening, high, low, vol = _validated_native_bar_inputs(
        "SPY", close, ohlc, volume)
    assert opening.iloc[1] == 101
    assert high.iloc[1] == 103
    assert low.iloc[1] == 100
    assert vol.iloc[1] == 2000.75
    # Explicit close-only model is permitted, never a claim of real OHLCV.
    o, h, l, v = _validated_native_bar_inputs("SPY", close, None, None)
    assert o.equals(close) and h.equals(close) and l.equals(close)
    assert v is None


@pytest.mark.parametrize("defect,reason", [
    ("missing_field", "complete Open/High/Low/Close"),
    ("missing_ticker", "complete aligned ticker panels"),
    ("missing_session", "complete aligned ticker panels"),
    ("adjustment_mismatch", "adjustment/source mismatch"),
    ("bad_high", "high/low price bounds"),
    ("bad_low", "high/low price bounds"),
    ("nan_open", "nonfinite or nonpositive"),
])
def test_invalid_or_partly_missing_source_ohlc_never_becomes_flat_bar(defect, reason):
    close, ohlc, volume = _ohlcv()
    if defect == "missing_field":
        del ohlc["Low"]
    elif defect == "missing_ticker":
        ohlc["Low"] = ohlc["Low"].rename(columns={"SPY": "GLD"})
    elif defect == "missing_session":
        ohlc["High"] = ohlc["High"].iloc[:-1]
    elif defect == "adjustment_mismatch":
        ohlc["Close"].iloc[1, 0] = 99.
    elif defect == "bad_high":
        ohlc["High"].iloc[1, 0] = 99.
    elif defect == "bad_low":
        ohlc["Low"].iloc[1, 0] = 105.
    else:
        ohlc["Open"].iloc[1, 0] = float("nan")
    with pytest.raises(ValueError, match=reason):
        _validated_native_bar_inputs("SPY", close, ohlc, volume)


@pytest.mark.parametrize("defect,reason", [
    ("missing", "must align to every observed session"),
    ("negative", "nonnegative, finite"),
    ("nan", "nonnegative, finite"),
    ("oversized", "nonnegative, finite"),
    ("string", "must align to every observed session"),
])
def test_invalid_supplied_native_volume_does_not_turn_into_zero(defect, reason):
    close, ohlc, volume = _ohlcv()
    if defect == "missing":
        volume = volume.iloc[:-1]
    elif defect == "negative":
        volume.iloc[1] = -2.
    elif defect == "nan":
        volume.iloc[1] = float("nan")
    elif defect == "oversized":
        volume.iloc[1] = float(2**54)
    else:
        volume = volume.astype(str)
    with pytest.raises(ValueError, match=reason):
        _validated_native_bar_inputs("SPY", close, ohlc, volume)


def test_native_order_summary_must_cover_every_final_order_report_row():
    ix = pd.bdate_range("2026-09-01", periods=3, tz="UTC")
    order = pd.DataFrame([{
        "status": "FILLED", "ts_last": ix[1].value,
        "avg_px": 100., "filled_qty": 1., "side": "BUY",
        "instrument_id": "SPY.SIM",
    }], index=["O-1"])
    assert _validate_native_order_coverage(order, 1) == 1
    assert _validate_native_order_coverage(None, 0) == 0
    with pytest.raises(RuntimeError, match="incomplete or count mismatched"):
        _validate_native_order_coverage(order, 2)
    with pytest.raises(RuntimeError, match="incomplete or count mismatched"):
        _validate_native_order_coverage(order, 0)
    with pytest.raises(RuntimeError, match="incomplete or count mismatched"):
        _validate_native_order_coverage(None, 1)


@pytest.mark.parametrize("broken", [None, True, -1, 1.0, "1", float("nan")])
def test_missing_coercible_or_negative_native_order_counters_fail_closed(broken):
    with pytest.raises(RuntimeError, match="native total order count"):
        _validate_native_order_coverage(None, broken)


def test_native_order_report_unknown_shape_is_not_synthetic_no_order():
    with pytest.raises(TypeError, match="unsupported type"):
        _validate_native_order_coverage({"status": "FILLED"}, 0)
