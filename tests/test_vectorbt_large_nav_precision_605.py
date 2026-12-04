"""Reject economically meaningful native NAV and share drift at large portfolios.

This tests source-exact RFA Python adapter with mocked optional vectorbt,
not installed native vectorbt or broker E2E.
"""
from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from reflexive.research import vectorbt_engine as m
from test_vectorbt_native_record_bridge_591 import native


def invoke(monkeypatch, *, initial, receipts, shares, nav):
    dates = pd.date_range("2026-01-05T21:00:00Z", periods=4, freq="B")
    close = pd.DataFrame({"SPY": [100.0, 101.0, 102.0, 103.0]}, index=dates)
    targets = pd.DataFrame({"SPY": [0.0, 0.5]}, index=dates[:2])

    class MockPortfolio:
        orders = SimpleNamespace(records=receipts)

        def value(self):
            return pd.Series(nav, index=dates, dtype="float64")

        def returns(self):
            curve = np.asarray(nav, dtype=float)
            return pd.Series(np.r_[curve[0] / initial - 1.0,
                                   curve[1:] / curve[:-1] - 1.0], index=dates)

        def assets(self):
            return pd.DataFrame({"SPY": shares}, index=dates, dtype="float64")

    class MockPortfolioAPI:
        @staticmethod
        def from_orders(*args, **kwargs):
            assert kwargs["init_cash"] == initial
            assert kwargs["fees"] == 5 / 10_000
            return MockPortfolio()

    package = ModuleType("vectorbt")
    package.__path__ = []
    package.Portfolio = MockPortfolioAPI
    pkg = ModuleType("vectorbt.portfolio")
    pkg.__path__ = []
    enums = ModuleType("vectorbt.portfolio.enums")
    enums.SizeType = SimpleNamespace(TargetPercent="TargetPercent")
    monkeypatch.setitem(sys.modules, "vectorbt", package)
    monkeypatch.setitem(sys.modules, "vectorbt.portfolio", pkg)
    monkeypatch.setitem(sys.modules, "vectorbt.portfolio.enums", enums)
    monkeypatch.setattr(m, "version", lambda name: "1.2.1")
    monkeypatch.setattr(m, "backtest", lambda *args, **kwargs: {
        "returns": pd.Series(np.zeros(4), index=dates),
        "equity": pd.Series(np.ones(4), index=dates),
    }, raising=False)
    return m.run_vectorbt_backtest(close, targets, starting_cash=initial, cost_bps=5.0)


@pytest.mark.parametrize("unearned", [50.0, -50.0, 12.5])
def test_no_orders_cannot_generate_unearned_dollars_with_large_start(monkeypatch, unearned):
    cash = 1_000_000_000_000.0
    reported = [cash, cash + unearned, cash + unearned, cash + unearned]
    with pytest.raises(ValueError, match="cash and NAV|NAV.*reconcile"):
        invoke(monkeypatch, initial=cash, receipts=native(0), shares=[0.0] * 4,
               nav=reported)


def test_no_orders_at_large_start_can_be_flat(monkeypatch):
    cash = 1_000_000_000_000.0
    report = invoke(monkeypatch, initial=cash, receipts=native(0),
                    shares=[0.0] * 4, nav=[cash] * 4)
    assert report["stats"]["n_orders"] == 0


def test_single_float64_roundoff_ulp_is_not_misclassified_as_fraud(monkeypatch):
    cash = 1_000_000_000_000.0
    small = float(np.spacing(cash))
    report = invoke(monkeypatch, initial=cash, receipts=native(0),
                    shares=[0.0] * 4,
                    nav=[cash, cash + small, cash + small, cash + small])
    assert report["stats"]["n_orders"] == 0


def _big_order_scenario(forged_shares=0.0):
    original_shares = 1_000_000_000_000.0
    first_cash = 200_000_000_000_000.0
    order = native()
    order.loc[0, "size"] = original_shares
    order.loc[0, "fees"] = original_shares * 101.0 * 5.0 / 10_000
    actual_cash = first_cash - original_shares * 101.0 - order.loc[0, "fees"]
    assets = [0.0, original_shares + forged_shares,
              original_shares + forged_shares, original_shares + forged_shares]
    nav = [first_cash] + [actual_cash + assets[i] * price
                          for i, price in enumerate([100.0, 101.0, 102.0, 103.0]) if i]
    return first_cash, order, assets, nav


def test_one_forged_share_cannot_hide_in_huge_true_inventory(monkeypatch):
    cash, orders, shares, nav = _big_order_scenario(forged_shares=1.0)
    with pytest.raises(ValueError, match="share holdings|holdings.*orders"):
        invoke(monkeypatch, initial=cash, receipts=orders, shares=shares, nav=nav)


def test_actual_huge_inventory_if_funded_is_consistent(monkeypatch):
    cash, orders, shares, nav = _big_order_scenario()
    report = invoke(monkeypatch, initial=cash, receipts=orders, shares=shares, nav=nav)
    assert report["stats"]["n_orders"] == 1


def test_existing_small_buy_ledger_stays_valid(monkeypatch):
    report = invoke(monkeypatch, initial=1000.0, receipts=native(),
                    shares=[0.0, 1.0, 1.0, 1.0],
                    nav=[1000.0, 999.9495, 1000.9495, 1001.9495])
    assert report["stats"]["n_orders"] == 1
