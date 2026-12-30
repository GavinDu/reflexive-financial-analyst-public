"""Paper orders that know which account makes each trade (#174). All numbers are made up."""
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from rfa.accounts import read_accounts
from rfa.orders import apply as orders
from rfa.tax import evaluate
from rfa_core import native  # noqa: F401

sys.path.insert(0, str(Path(__file__).parent))
from test_discovery_and_orders import _doc as _order_doc


def _plan(doc):
    return orders(evaluate(doc))["order_plan"]


def _of(plan, symbol, side=None):
    return [o for o in plan["orders"] if o["symbol"] == symbol and (side is None or o["side"] == side)]


def _accounts_doc(**policy):
    doc = _order_doc()
    doc["book"]["account_positions"] = [
        {"ticker": "SPY", "account": "taxable", "quantity": 40, "market_value": 4000},
        {"ticker": "SPY", "account": "ira", "quantity": 20, "market_value": 2000},
        {"ticker": "GLD", "account": "taxable", "quantity": 10, "market_value": 2000},
        {"ticker": "CASH", "account": "taxable", "quantity": 1500, "market_value": 1500},
        {"ticker": "CASH", "account": "ira", "quantity": 500, "market_value": 500},
    ]
    doc["policy"]["accounts"] = {
        "taxable": {"tax": "taxable"}, "ira": {"tax": "sheltered"}
    }
    for name, change in policy.items():
        doc["policy"]["accounts"][name].update(change)
    doc["proposal"]["trading_cost"] = 0.0
    doc["tax_costs"] = {
        "asset_rates": {"SPY": 0.05, "GLD": 0.05},
        "sell_blocked_tickers": [],
        "sale_lots": {
            "SPY": {"sold_on": "2026-11-06", "short_rate": 0.4, "long_rate": 0.2, "lots": [
                {"value": 4000.0, "basis": 3000.0, "acquired_at": "2020-01-02", "account": "taxable", "sheltered": False},
                {"value": 2000.0, "basis": 2000.0, "acquired_at": "2020-01-02", "account": "ira", "sheltered": True},
            ]},
            "GLD": {"sold_on": "2026-11-06", "short_rate": 0.4, "long_rate": 0.2, "lots": [
                {"value": 2000.0, "basis": 1500.0, "acquired_at": "2020-01-02", "account": "taxable", "sheltered": False},
            ]},
        },
    }
    return doc


def test_without_account_policy_returns_none():
    doc = _accounts_doc()
    del doc["policy"]["accounts"]
    assert read_accounts(doc) is None


def test_reads_accounts_and_aggregates_positions():
    accounts = read_accounts(_accounts_doc())
    assert accounts.ids == ["taxable", "ira"]
    assert accounts.sheltered == [False, True]
    assert accounts.cash == [1500, 500]
    assert accounts.held[("ira", "SPY")] == (2000, 20)
    assert accounts.can_buy("GLD") == [True, True]


def test_allowed_and_no_buy_limit_purchases():
    accounts = read_accounts(_accounts_doc(
        taxable={"allowed": ["SPY"]}, ira={"no_buy": ["GLD"]}
    ))
    assert accounts.can_buy("GLD") == [False, False]
    assert accounts.can_buy("SPY") == [True, True]


def test_no_sell_is_per_ticker_and_allowed_does_not_limit_sales():
    accounts = read_accounts(_accounts_doc(ira={"no_sell": ["SPY"]}))
    assert accounts.can_sell("SPY") == [True, False]
    assert accounts.can_sell("GLD") == [True, True]
    accounts = read_accounts(_accounts_doc(taxable={"allowed": ["GLD"]}))
    assert accounts.can_sell("SPY") == [True, True]


@pytest.mark.parametrize(("mutate", "reason"), [
    (lambda d: d["policy"]["accounts"]["taxable"].pop("tax"), "invalid_account_policy"),
    (lambda d: d["policy"]["accounts"]["taxable"].update(tax="roth"), "invalid_account_policy"),
    (lambda d: d["policy"]["accounts"]["taxable"].update(no_sell=True), "invalid_account_policy"),
    (lambda d: d["policy"]["accounts"]["taxable"].update(no_buy=["CASH"]), "invalid_account_policy"),
    (lambda d: d["policy"]["accounts"]["taxable"].update(allowed=["SPY", "SPY"]), "invalid_account_policy"),
    (lambda d: d["policy"]["accounts"]["taxable"].update(no_sell=["SPY", ""]), "invalid_account_policy"),
    (lambda d: d["book"]["account_positions"][0].update(account="hsa"), "unknown_account"),
    (lambda d: d["book"]["account_positions"][0].update(account=None), "unknown_account"),
    (lambda d: d["book"]["account_positions"][4].update(market_value=400), "account_rows_do_not_add_up"),
    (lambda d: d["book"]["account_positions"][1].update(quantity=19), "account_rows_do_not_add_up"),
    (lambda d: d["tax_costs"]["sale_lots"]["SPY"]["lots"][0].pop("account"), "lot_without_account"),
    (lambda d: d["tax_costs"]["sale_lots"]["SPY"]["lots"][0].update(account="hsa"), "unknown_account"),
    (lambda d: d["tax_costs"]["sale_lots"]["SPY"]["lots"][1].update(sheltered=False), "account_tax_mismatch"),
    (lambda d: d["book"].pop("account_positions"), "account_positions_missing"),
])
def test_invalid_account_input_returns_reason(mutate, reason):
    doc = deepcopy(_accounts_doc())
    mutate(doc)
    assert read_accounts(doc) == reason


def test_a_sale_comes_from_the_ira_when_that_is_cheaper():
    plan = _plan(_accounts_doc())
    sells = _of(plan, "SPY", "SELL")
    assert sells
    assert all(o["account"] == "ira" for o in sells)
    assert any(
        row["account"] == "ira" and row["ticker"] == "SPY"
        and row["side"] == "SELL" and row["dollars"] == pytest.approx(1000)
        for row in plan["account_trades"]
    )


def test_a_limit_that_raises_the_tax_blocks_the_sale():
    plan = _plan(_accounts_doc(ira={"no_sell": ["SPY"]}))
    assert not _of(plan, "SPY")
    assert any(
        row["ticker"] == "SPY" and row["side"] == "SELL"
        and row["reason_code"] == "account_limit_raises_tax"
        for row in plan["account_unplaced"]
    )
    assert any(
        row["symbol"] == "SPY" and row["side"] == "SELL"
        and row["reason_code"] == "account_limit_raises_tax"
        for row in plan["blocked"]
    )


def test_no_account_allowed_to_sell():
    plan = _plan(_accounts_doc(
        taxable={"no_sell": ["SPY"]}, ira={"no_sell": ["SPY"]}
    ))
    assert not _of(plan, "SPY")
    assert any(
        row["ticker"] == "SPY" and row["side"] == "SELL"
        and row["reason_code"] == "not_enough_in_accounts_allowed_to_sell"
        for row in plan["account_unplaced"]
    )


def test_a_purchase_uses_cash_already_in_its_account():
    plan = _plan(_accounts_doc())
    buys = _of(plan, "GLD", "BUY")
    assert buys
    assert all(o["account"] == "taxable" for o in buys)
    assert sum(o["max_notional"] for o in buys) <= 1000 + 1e-6


def test_a_restricted_account_never_gets_a_forbidden_buy():
    plan = _plan(_accounts_doc(taxable={"allowed": ["SPY"]}))
    buys = _of(plan, "GLD", "BUY")
    assert buys
    assert all(o["account"] != "taxable" for o in buys)
    ira_buys = [o for o in buys if o["account"] == "ira"]
    assert ira_buys
    assert sum(o["max_notional"] for o in ira_buys) <= 500 + 1e-6
    assert any(
        row["ticker"] == "GLD" and row["side"] == "BUY"
        and row["reason_code"] == "no_cash_in_allowed_accounts"
        for row in plan["account_unplaced"]
    )


def test_a_no_buy_account_gets_no_purchase():
    plan = _plan(_accounts_doc(
        taxable={"allowed": ["SPY"]}, ira={"no_buy": ["GLD"]}
    ))
    assert not _of(plan, "GLD", "BUY")
    assert any(
        row["symbol"] == "GLD" and row["side"] == "BUY"
        and row["reason_code"] == "no_cash_in_allowed_accounts"
        for row in plan["blocked"]
    )


def test_open_buys_come_off_every_account():
    doc = _accounts_doc(taxable={"allowed": ["SPY"]})
    doc["open_orders"] = [{
        "symbol": "SPY", "side": "BUY", "remaining_quantity": 2,
        "limit_price": 100.0,
    }]
    plan = _plan(doc)
    buys = _of(plan, "GLD", "BUY")
    assert buys, plan
    assert all(o["account"] == "ira" for o in buys)
    total = sum(o["max_notional"] for o in buys)
    assert 0 < total <= 300 + 1e-6
    assert any(
        row["ticker"] == "GLD" and row["side"] == "BUY"
        and row["reason_code"] == "no_cash_in_allowed_accounts"
        and row["dollars"] == pytest.approx(700.0)
        for row in plan["account_unplaced"]
    )
