"""Synthetic order-account reconciliation; no native engine installation needed."""
import numpy as np
import pandas as pd
import pytest

from reflexive.research.vectorbt_account import reconcile_vectorbt_account


def fixture():
    idx = pd.bdate_range("2026-11-02", periods=5, tz="UTC")
    close = pd.DataFrame({"SPY": [100., 101., 105., 110., 112.],
                          "GLD": [200., 201., 203., 205., 207.]}, index=idx)
    orders = pd.DataFrame.from_records(np.array([
        (0, 0, 1, 2.5, 101., .25, 0),
        (1, 1, 1, 1., 201., .5, 0),
        (2, 0, 3, 1.5, 110., .75, 1),
    ], dtype=[("id", "i8"), ("col", "i8"), ("idx", "i8"), ("size", "f8"),
              ("price", "f8"), ("fees", "f8"), ("side", "i8")]))
    positions = pd.DataFrame({"SPY": [0., 2.5, 2.5, 1., 1.],
                              "GLD": [0., 1., 1., 1., 1.]}, index=idx)
    cash = pd.Series([1000., 545.75, 545.75, 710., 710.], index=idx)
    nav = pd.Series([1000., 999.25, 1011.25, 1025., 1029.], index=idx)
    return close, orders, positions, cash, nav


def test_fractional_fills_cash_fees_positions_and_nav_reconcile():
    args = fixture()
    before = [x.copy(deep=True) for x in args]
    result = reconcile_vectorbt_account(*args, starting_cash=1000.)
    assert result["modeled_native_account_reconciled"] is True
    assert result["modeled_execution_terms_reconciled"] is False
    assert result["configured_cost_bps"] is None
    assert result["n_reconciled_sessions"] == 5
    assert result["n_reconciled_order_records"] == 3
    assert result["final_cash_usd"] == 710.
    assert result["final_position_quantities"] == {"SPY": 1., "GLD": 1.}
    assert result["final_nav_usd"] == 1029.
    for field in ("intrabar_order_sequence_attested", "security_settlement_attested",
                  "broker_execution_allowed", "parity_certified"):
        assert result[field] is False
    for original, snapshot in zip(args, before, strict=True):
        if isinstance(original, pd.DataFrame):
            pd.testing.assert_frame_equal(original, snapshot, check_exact=True)
        else:
            pd.testing.assert_series_equal(original, snapshot, check_exact=True)


@pytest.mark.parametrize("field,pattern", [(2, "positions"), (3, "cash"), (4, "NAV")])
def test_interior_snapshot_forgery_rejected_even_when_final_matches(field, pattern):
    args = fixture()
    if field == 2:
        args[field].iloc[2, 0] += 1.
    else:
        args[field].iloc[2] += 1.
    with pytest.raises(ValueError, match=pattern + " does not reconcile"):
        reconcile_vectorbt_account(*args, starting_cash=1000.)


@pytest.mark.parametrize("column,change", [("fees", .01), ("price", .01), ("size", .01)])
def test_order_record_changes_cannot_be_hidden_by_unchanged_native_curves(column, change):
    args = fixture()
    args[1].loc[0, column] += change
    with pytest.raises(ValueError, match="does not reconcile"):
        reconcile_vectorbt_account(*args, starting_cash=1000.)


def test_zero_order_portfolio_cannot_mint_cash():
    close, orders, positions, cash, nav = fixture()
    orders = orders.iloc[:0]
    positions[:] = 0.
    cash[:] = nav[:] = 1000.
    assert reconcile_vectorbt_account(close, orders, positions, cash, nav,
                                      starting_cash=1000.)["n_reconciled_order_records"] == 0
    cash.iloc[3] = nav.iloc[3] = 1001.
    with pytest.raises(ValueError, match="cash does not reconcile"):
        reconcile_vectorbt_account(close, orders, positions, cash, nav, starting_cash=1000.)


@pytest.mark.parametrize("field", [2, 3, 4])
def test_numeric_strings_are_not_native_receipts(field):
    args = list(fixture())
    args[field] = args[field].astype(str)
    with pytest.raises(ValueError, match="typed numeric"):
        reconcile_vectorbt_account(*args, starting_cash=1000.)


@pytest.mark.parametrize("field", [2, 3, 4])
def test_shifted_native_sessions_refused(field):
    args = fixture()
    args[field].index = args[field].index + pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="session or universe mismatch"):
        reconcile_vectorbt_account(*args, starting_cash=1000.)


def test_unfunded_purchase_is_rejected():
    args = fixture()
    args[1].loc[0, "size"] = 20.
    with pytest.raises(ValueError, match="unfunded"):
        reconcile_vectorbt_account(*args, starting_cash=1000.)


def test_uncovered_sale_is_rejected():
    args = fixture()
    args[1].loc[2, "size"] = 3.
    with pytest.raises(ValueError, match="unfunded"):
        reconcile_vectorbt_account(*args, starting_cash=1000.)


def test_context_bar_orders_rejected():
    args = fixture()
    args[1].loc[0, "idx"] = 0
    with pytest.raises(ValueError, match="first executable session"):
        reconcile_vectorbt_account(*args, starting_cash=1000.)


@pytest.mark.parametrize("cost", [0., 5., 1000.])
def test_configured_proportional_fees_apply_to_buys_and_sells(cost):
    close, orders, positions, cash, nav = fixture()
    orders["fees"] = orders["size"] * orders["price"] * (cost / 10_000.)
    first_cash = 1000. - 453.5 - orders.loc[:1, "fees"].sum()
    last_cash = first_cash + 165. - orders.loc[2, "fees"]
    cash.iloc[1:3] = first_cash
    cash.iloc[3:] = last_cash
    nav = cash + (positions * close).sum(axis=1)
    out = reconcile_vectorbt_account(close, orders, positions, cash, nav,
                                     starting_cash=1000., cost_bps=cost)
    assert out["modeled_execution_terms_reconciled"] is True
    assert out["configured_cost_bps"] == cost
    assert out["parity_certified"] is False
    assert out["broker_execution_allowed"] is False


@pytest.mark.parametrize("cost", [True, "5", float("nan"), float("inf"), -1., 1001.])
def test_invalid_execution_terms_cost_is_rejected(cost):
    with pytest.raises(ValueError, match="execution terms cost"):
        reconcile_vectorbt_account(*fixture(), starting_cash=1000., cost_bps=cost)
