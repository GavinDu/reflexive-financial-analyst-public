"""P22 challenger tests: untrusted order inputs cannot evade lot/cash limits."""
from copy import deepcopy

import pytest

from reflexive.research.execution import propose_levels
from reflexive.research.paper_fills import FillAssumptions, simulate_limit_fill
from rfa.orders import apply as order_plan


def _doc():
    return {
        "schema": "rfa/1", "asof": "2026-11-06T15:00:00Z",
        "book": {"asof": "2026-11-06T14:55:00Z",
                 "total_market_value": 10000.0,
                 "positions": [{"ticker": "SPY", "quantity": 60.0, "market_value": 6000.0},
                               {"ticker": "GLD", "quantity": 10.0, "market_value": 2000.0},
                               {"ticker": "CASH", "market_value": 2000.0}]},
        "policy": {"constraints": {"cash_floor": 0.1},
                   "execution": {"max_quote_age_seconds": 900,
                                 "max_book_age_hours": 36,
                                 "min_trade_notional": 25, "commission_bps": 2}},
        "proposal": {"status": "candidate",
                     "assets": ["SPY", "GLD", "CASH"],
                     "weights": [0.5, 0.3, 0.2]},
        "gate": {"act": True},
        "quotes": {"SPY": {"bid": 99.95, "ask": 100.05,
                            "asof": "2026-11-06T14:59:00Z"},
                   "GLD": {"bid": 199.95, "ask": 200.05,
                            "asof": "2026-11-06T14:59:00Z"}},
    }


@pytest.mark.parametrize("field,value", [
    ("max_spread_bps", float("inf")), ("max_spread_bps", 10001.0),
    ("max_book_age_hours", float("inf")), ("max_book_age_hours", 100000),
    ("min_trade_notional", float("nan")), ("max_quote_age_seconds", True),
    ("max_quote_age_seconds", "900"), ("max_quote_age_seconds", 0),
])
def test_order_policy_never_turns_nonfinite_or_unbounded_into_unlimited(field, value):
    doc = _doc()
    doc["policy"]["execution"][field] = value
    proposed = order_plan(doc)["order_plan"]
    assert proposed["status"] == "not_ready"
    assert proposed["orders"] == []
    assert proposed["reason_code"] == "missing_or_invalid_execution_policy"


@pytest.mark.parametrize("mutate,reason", [
    (lambda d: d["book"].update(total_market_value=float("nan")),
     "invalid_portfolio_snapshot"),
    (lambda d: d["book"]["positions"].append(deepcopy(d["book"]["positions"][0])),
     "invalid_portfolio_snapshot"),
    (lambda d: d["proposal"]["weights"].__setitem__(0, float("nan")),
     "invalid_allocation_weights"),
    (lambda d: d["proposal"]["weights"].__setitem__(0, 1.5),
     "invalid_allocation_weights"),
    (lambda d: d["book"]["positions"][0].update(market_value=float("inf")),
     "invalid_holding_or_target_economics"),
    (lambda d: d["gate"].update(act="yes"),
     "allocation_gate_did_not_pass"),
])
def test_bad_book_weights_or_forged_gate_do_not_create_candidate(mutate, reason):
    doc = _doc()
    mutate(doc)
    proposed = order_plan(doc)["order_plan"]
    assert proposed["orders"] == []
    assert proposed["reason_code"] == reason


def test_untrusted_quote_or_open_order_cannot_be_coerced_to_cash_commitment():
    doc = _doc()
    doc["quotes"]["GLD"]["ask"] = "200.05"
    out = order_plan(doc)["order_plan"]
    assert any(x["symbol"] == "GLD" and x["reason_code"] == "invalid_quote"
               for x in out["blocked"])
    doc = _doc()
    doc["open_orders"] = [{"symbol": "GLD", "side": "BUY",
                           "remaining_quantity": "1", "limit_price": 200.0}]
    out = order_plan(doc)["order_plan"]
    assert out["status"] == "not_ready"
    assert out["reason_code"] == "malformed_existing_open_order"


def test_limit_ladder_does_not_invent_one_more_full_lot():
    levels, _ = propose_levels(symbol="GLD", side="BUY",
                               quantity=0.99999999995, bid=10, ask=10.1,
                               lot_size=1)
    assert levels == []
    levels, _ = propose_levels(symbol="GLD", side="BUY",
                               quantity=0.29999999995, bid=10, ask=10.1,
                               lot_size=0.1)
    assert sum(x["quantity"] for x in levels) == pytest.approx(0.2)
    assert sum(x["quantity"] for x in levels) <= 0.29999999995


def test_ladder_preserves_fractional_lots_and_full_precision_notional():
    levels, _ = propose_levels(symbol="GLD", side="BUY",
                               quantity=0.999999999, bid=1, ask=1.01,
                               lot_size=0.333333333, tick_size=0.001)
    assert sum(x["quantity"] for x in levels) <= 0.999999999
    assert sum(x["quantity"] for x in levels) == pytest.approx(0.999999999)
    assert all(x["max_notional"] == pytest.approx(
        x["quantity"] * x["limit_price"]) for x in levels)


def _bar(**changes):
    result = {"start_at": "2026-11-06T14:01:00Z",
              "end_at": "2026-11-06T14:02:00Z",
              "quote_asof": "2026-11-06T14:00:59Z",
              "bid": 99.9, "ask": 100.1, "volume": 10000,
              "volatility": 0.01, "halted": False}
    result.update(changes)
    return result


def _order(**changes):
    result = {"order_id": "p1", "symbol": "SPY", "side": "BUY",
              "quantity": 300.0, "limit_price": 101.0,
              "lot_size": 1.0, "submitted_at": "2026-11-06T14:00:00Z"}
    result.update(changes)
    return result


def _fill(order=None, bar=None):
    return simulate_limit_fill(order or _order(), bar or _bar(),
                               assumptions=FillAssumptions(),
                               evaluated_at="2026-11-06T14:03:00Z")


def test_partial_volume_less_than_a_lot_never_fills_by_tolerance():
    result = _fill(bar=_bar(volume=49.9999999975))
    assert result["filled_quantity"] == 0
    assert result["reason_code"] == "insufficient_volume_or_filled"


def test_tiny_unfilled_remainder_never_claims_a_completed_order():
    # Original quantity is exactly three minimum lots; historical
    # 2.05e-9 with a 1e-9 lot was never a valid ticket.
    # Only volume participation creates the legitimate partial fill.
    result = _fill(
        order=_order(quantity=3e-9, lot_size=1e-9),
        bar=_bar(volume=1.25e-7))
    assert result["status"] == "paper_simulated_partial"
    assert result["filled_quantity"] == 2e-9
    assert result["remaining_quantity"] == 1e-9
    assert not result["broker_execution_allowed"]


def test_forged_nonmultiple_original_order_never_enters_paper_fill():
    result = _fill(order=_order(quantity=2.05e-9, lot_size=1e-9))
    assert result["status"] == "blocked"
    assert result["reason_code"] == "unaligned_order_or_past_fill_lots"
    assert result["filled_quantity"] == 0.0


def test_rounded_display_price_is_never_better_than_modeled_execution():
    buy = _fill()
    assert buy["filled_quantity"] > 0
    sell = _fill(order=_order(side="SELL", quantity=1, limit_price=90))
    assert sell["filled_quantity"] == 1
    assert buy["commission"] > 0
    assert sell["commission"] > 0
    assert buy["broker_execution_allowed"] is False
    assert sell["broker_execution_allowed"] is False
