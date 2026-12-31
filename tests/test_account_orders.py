"""Paper orders that know which account makes each trade (#174). All numbers are made up."""
import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from rfa.account_orders import place
from rfa.accounts import read_accounts
from rfa.brief import apply as brief
from rfa.execution_gate import apply as execution_gate
from rfa.orders import apply as orders
from rfa.tax import evaluate
from rfa_core import native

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


def test_a_wash_sale_sells_ira_lots_first_and_is_flagged():
    doc = _accounts_doc()
    doc["tax_costs"]["sale_lots"]["SPY"]["lots"][0].update(
        basis=5000.0, acquired_at="2026-10-20"
    )
    plan = _plan(doc)
    assert {o["account"] for o in _of(plan, "SPY", "SELL")} == {"ira"}
    assert any(
        row["ticker"] == "SPY" and row["wash_sale"] is False
        for row in plan["account_trades"]
    )

    doc["proposal"]["weights"] = [0.35, 0.45, 0.2]
    plan = _plan(doc)
    spy_rows = [row for row in plan["account_trades"] if row["ticker"] == "SPY"]
    assert {row["account"] for row in spy_rows} >= {"taxable", "ira"}
    assert all(row["wash_sale"] is True for row in spy_rows if row["side"] == "SELL")


def test_split_tax_without_limits_equals_tax_evaluate():
    doc = _accounts_doc()
    doc["proposal"]["weights"] = [0.3, 0.5, 0.2]
    ev = evaluate(doc)["tax_costs"]["evaluation"]["rows"]
    spy = next(row for row in ev if row["ticker"] == "SPY")
    lots = [
        (x["value"], x["basis"], (2020, 1, 2),
         0 if x["account"] == "taxable" else 1, x["sheltered"])
        for x in doc["tax_costs"]["sale_lots"]["SPY"]["lots"]
    ]
    r = native.split_sale(
        lots, spy["sell_value"], (2026, 11, 6), 0.4, 0.2, [True, True], []
    )
    assert r[2] == pytest.approx(spy["estimated_tax"])
    assert r[1] == pytest.approx(spy["estimated_tax"])
    assert spy["estimated_tax"] == pytest.approx(50.0)


def test_one_order_is_one_account():
    doc = _accounts_doc()
    doc["tax_costs"]["sale_lots"]["SPY"]["lots"][0]["basis"] = 4000.0
    doc["proposal"]["weights"] = [0.3, 0.5, 0.2]
    sells = _of(_plan(doc), "SPY", "SELL")
    assert {o["account"] for o in sells} == {"ira", "taxable"}
    assert all("account" in o for o in sells)
    assert len({o["order_id"] for o in sells}) == len(sells)
    assert sum(o["quantity"] for o in sells if o["account"] == "ira") <= 20


def test_a_blocked_sale_voids_the_paper_plan():
    assert execution_gate(orders(evaluate(_accounts_doc())))["execution_gate"]["paper_plan_valid"] is True
    result = execution_gate(orders(evaluate(_accounts_doc(ira={"no_sell": ["SPY"]}))))["execution_gate"]
    assert result["paper_plan_valid"] is False
    assert "some_targets_unplanned" in result["reason_codes"]


def test_a_small_leftover_piece_is_listed_not_blocked():
    doc = _accounts_doc()
    acc = read_accounts(doc)

    def ladder(asset, side, qty, quote, account):
        return [{
            "symbol": asset, "side": side, "quantity": qty,
            "account": account, "max_notional": qty * quote["ask"],
        }]

    _o, b, t, u, _ = place(
        [("SPY", "SELL", 2010.0, doc["quotes"]["SPY"])],
        acc, doc["tax_costs"]["sale_lots"], 0.0, 0.0, 25.0, ladder,
    )
    assert b == []
    assert [row["account"] for row in t] == ["ira"]
    assert len(u) == 1
    assert u[0]["account"] == "taxable"
    assert u[0]["reason_code"] == "piece_below_min_trade"


def test_no_wash_order_without_the_wash_sale_rule():
    doc = _accounts_doc()
    doc["tax_costs"]["sale_lots"]["SPY"]["lots"][0].update(
        basis=5000.0, acquired_at="2026-10-20"
    )
    acc = read_accounts(doc)
    btc = replace(acc, held={
        (a, "BTC-USD" if k == "SPY" else k): v
        for (a, k), v in acc.held.items()
    })

    def ladder(asset, side, qty, quote, account):
        return [{
            "symbol": asset, "side": side, "quantity": qty,
            "account": account, "max_notional": qty * quote["ask"],
        }]

    sale_lots = {"BTC-USD": doc["tax_costs"]["sale_lots"]["SPY"]}
    _, _, btc_trades, _, _ = place(
        [("BTC-USD", "SELL", 1000.0, doc["quotes"]["SPY"])],
        btc, sale_lots, 0.0, 0.0, 25.0, ladder,
    )
    assert [(row["account"], row["wash_sale"]) for row in btc_trades] == [("taxable", False)]

    _, _, spy_trades, _, _ = place(
        [("SPY", "SELL", 1000.0, doc["quotes"]["SPY"])],
        acc, doc["tax_costs"]["sale_lots"], 0.0, 0.0, 25.0, ladder,
    )
    assert [(row["account"], row["wash_sale"]) for row in spy_trades] == [("ira", False)]


def test_bad_accounts_stop_the_plan():
    doc = _accounts_doc()
    doc["book"]["account_positions"][0]["account"] = "hsa"
    plan = _plan(doc)
    assert plan["reason_code"] == "unknown_account"
    assert plan["orders"] == []

    doc = _accounts_doc()
    doc["book"]["account_positions"][0]["account"] = ["ira"]
    plan = _plan(doc)
    assert plan["reason_code"] == "invalid_account_policy"
    assert plan["orders"] == []


def test_without_accounts_the_plan_is_unchanged():
    d1 = _accounts_doc()
    del d1["policy"]["accounts"]
    d2 = deepcopy(d1)
    del d2["book"]["account_positions"]
    for lots in d2["tax_costs"]["sale_lots"].values():
        for lot in lots["lots"]:
            lot.pop("account")
            lot.pop("sheltered")

    p1 = _plan(d1)
    p2 = _plan(d2)
    assert p1 == p2
    assert all("account" not in order for order in p1["orders"])
    assert "account_trades" not in p1
    assert p1["status"] == "candidate_paper_only"


def test_the_brief_names_the_account_and_what_was_not_placed():
    text = brief(execution_gate(orders(evaluate(_accounts_doc()))))["brief"]["text"]
    assert " SPY in ira limit " in text
    text = brief(execution_gate(orders(evaluate(_accounts_doc(ira={"no_sell": ["SPY"]})))))["brief"]["text"]
    assert "NOT PLACED SPY SELL" in text
