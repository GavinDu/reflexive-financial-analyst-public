"""Modeled vectorbt native shares/cash/NAV must describe one funded ledger.

Uses a mocked optional native Portfolio with independent hand-calculated
source marks. This is NOT installed vectorbt engine or actual broker E2E.
"""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from test_vectorbt_native_record_bridge_591 import native

from reflexive.research import vectorbt_engine as m


def invoke(monkeypatch, *, orders, shares, nav):
    days = pd.date_range("2026-01-05T21:00:00Z", periods=4, freq="B")
    prices = pd.DataFrame({"SPY": [100., 101., 102., 103.]}, index=days)
    targets = pd.DataFrame({"SPY": [0., .5]}, index=days[:2])

    order_records = orders

    class FakePortfolio:
        orders = SimpleNamespace(records=order_records)

        def value(self):
            return pd.Series(nav, index=days, dtype="float64")

        def returns(self):
            curve = np.array(nav, dtype=float)
            return pd.Series(np.r_[curve[0] / 1000. - 1.,
                                   curve[1:] / curve[:-1] - 1.], index=days)

        def assets(self):
            return pd.DataFrame({"SPY": shares}, index=days, dtype="float64")

    class FakePortfolioAPI:
        @staticmethod
        def from_orders(*args, **kwargs):
            assert kwargs["init_cash"] == 1000.
            assert kwargs["fees"] == 0.0005
            return FakePortfolio()

    fake = ModuleType("vectorbt")
    fake.__path__ = []
    fake.Portfolio = FakePortfolioAPI
    pkg = ModuleType("vectorbt.portfolio")
    pkg.__path__ = []
    enums = ModuleType("vectorbt.portfolio.enums")
    enums.SizeType = SimpleNamespace(TargetPercent="TargetPercent")
    monkeypatch.setitem(sys.modules, "vectorbt", fake)
    monkeypatch.setitem(sys.modules, "vectorbt.portfolio", pkg)
    monkeypatch.setitem(sys.modules, "vectorbt.portfolio.enums", enums)
    monkeypatch.setattr(m, "version", lambda _: "1.2.1")
    monkeypatch.setattr(m, "backtest", lambda *a, **kw: {
        "returns": pd.Series([0.] * len(days), index=days),
        "equity": pd.Series([1.] * len(days), index=days),
    }, raising=False)
    return m.run_vectorbt_backtest(prices, targets, starting_cash=1000., cost_bps=5.)


def test_buy_receipt_cannot_coexist_with_zero_modeled_holdings(monkeypatch):
    with pytest.raises(ValueError, match="holdings.*orders|share.*reconcile"):
        invoke(monkeypatch, orders=native(), shares=[0.] * 4, nav=[1000.] * 4)


def test_buy_receipt_and_correct_shares_cannot_hide_unchanged_cash(monkeypatch):
    with pytest.raises(ValueError, match="cash.*NAV|NAV.*cash"):
        invoke(monkeypatch, orders=native(), shares=[0., 1., 1., 1.],
               nav=[1000.] * 4)


def test_no_order_cannot_manufacture_nav_gain_without_cashflow(monkeypatch):
    with pytest.raises(ValueError, match="cash.*NAV|NAV.*cash"):
        invoke(monkeypatch, orders=native(0), shares=[0.] * 4,
               nav=[1000., 1001., 1001., 1001.])


def test_no_order_cannot_manufacture_phantom_held_shares(monkeypatch):
    with pytest.raises(ValueError, match="holdings.*orders|share.*reconcile"):
        invoke(monkeypatch, orders=native(0), shares=[0., 1., 1., 1.],
               nav=[1000.] * 4)


def test_sell_from_no_inventory_must_not_pass_even_if_reported_flat(monkeypatch):
    orders = native()
    orders["side"] = np.array([1], dtype=np.int64)
    with pytest.raises(ValueError, match="holdings.*orders|share.*reconcile"):
        invoke(monkeypatch, orders=orders, shares=[0.] * 4,
               nav=[1000.] * 4)


def test_signed_order_quantities_must_match_reported_shares(monkeypatch):
    with pytest.raises(ValueError, match="holdings.*orders|share.*reconcile"):
        invoke(monkeypatch, orders=native(), shares=[0., 2., 2., 2.],
               nav=[1000., 999.9495, 1000.9495, 1001.9495])


def test_one_buy_has_independently_funded_eod_share_cash_and_nav(monkeypatch):
    # One share bought on session 1 at 101, fee 0.0505.
    # Cash after the buy: 1000 - 101 - .0505 = 898.9495.
    report = invoke(monkeypatch, orders=native(), shares=[0., 1., 1., 1.],
                    nav=[1000., 999.9495, 1000.9495, 1001.9495])
    assert report["stats"]["n_orders"] == 1
    assert report["modeled_fee_fraction"].iloc[1] == pytest.approx(.0505 / 1000)
    assert report["modeled_held_weights"].iloc[2, 0] == pytest.approx(102 / 1000.9495)


def test_no_orders_and_flat_portfolio_still_valid(monkeypatch):
    report = invoke(monkeypatch, orders=native(0), shares=[0.] * 4,
                    nav=[1000.] * 4)
    assert report["stats"]["n_orders"] == 0


def test_buy_then_sell_same_close_cancels_shares_but_not_two_fees(monkeypatch):
    orders = native(2)
    orders["side"] = np.array([0, 1], dtype=np.int64)
    report = invoke(monkeypatch, orders=orders, shares=[0.] * 4,
                    nav=[1000., 999.899, 999.899, 999.899])
    assert report["stats"]["n_orders"] == 2
    assert report["modeled_turnover_fraction"].iloc[1] == pytest.approx(202. / 1000.)
    assert report["modeled_fee_fraction"].iloc[1] == pytest.approx(.101 / 1000.)


def test_later_valid_sell_releases_cash_and_inventory(monkeypatch):
    orders = native(2)
    orders.loc[1, "idx"] = 2
    orders.loc[1, "side"] = 1
    orders.loc[1, "price"] = 102.
    orders.loc[1, "fees"] = .051
    report = invoke(monkeypatch, orders=orders, shares=[0., 1., 0., 0.],
                    nav=[1000., 999.9495, 1000.8985, 1000.8985])
    assert report["stats"]["n_orders"] == 2
    assert report["model_only"] is True


def test_unlevered_target_cannot_create_negative_modeled_cash(monkeypatch):
    orders = native()
    orders.loc[0, "size"] = 20.0
    orders.loc[0, "fees"] = 1.01
    # The fabricated source arithmetic reconciles internally but borrows
    # $1,021.01 against a $1,000 long-only cash-sharing research portfolio.
    with pytest.raises(ValueError, match="unfunded.*cash"):
        invoke(monkeypatch, orders=orders, shares=[0., 20., 20., 20.],
               nav=[1000., 998.99, 1018.99, 1038.99])
