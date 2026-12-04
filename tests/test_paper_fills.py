"""Conservative bar-level paper fills never imply observed execution."""
from __future__ import annotations

import json

import pytest

from reflexive.research.paper_fills import (
    FillAssumptions, simulate_limit_fill,
)
from rfa.paper_simulation import apply


def _order():
    return {"order_id": "paper-1", "symbol": "SPY", "side": "BUY",
            "quantity": 300.0, "limit_price": 101.0, "lot_size": 1,
            "submitted_at": "2026-11-06T14:00:00Z"}


def _bar():
    return {"start_at": "2026-11-06T14:01:00Z",
            "end_at": "2026-11-06T14:02:00Z",
            "quote_asof": "2026-11-06T14:00:59Z",
            "bid": 99.9, "ask": 100.1, "volume": 10000,
            "volatility": 0.01, "halted": False}


def test_conservative_partial_fill_respects_capacity_and_limit_price():
    out = simulate_limit_fill(
        _order(), _bar(), assumptions=FillAssumptions(),
        evaluated_at="2026-11-06T14:03:00Z")
    assert out["status"] == "paper_simulated_partial"
    assert out["filled_quantity"] == 200
    assert out["remaining_quantity"] == 100
    assert 100.1 < out["fill_price"] <= 101.0
    assert out["commission"] > 0
    assert out["broker_execution_allowed"] is False


def test_non_marketable_or_halted_stale_or_future_bar_never_fills():
    order = _order()
    policy = FillAssumptions()
    for bar in (
        dict(_bar(), ask=102.0),
        dict(_bar(), halted=True),
        dict(_bar(), quote_asof="2026-11-05T12:00:00Z"),
        dict(_bar(), end_at="2026-11-06T18:00:00Z"),
    ):
        result = simulate_limit_fill(
            order, bar, assumptions=policy,
            evaluated_at="2026-11-06T14:03:00Z")
        assert result["filled_quantity"] == 0
        assert result["broker_execution_allowed"] is False


def test_modeled_impact_above_limit_blocks_fill_without_touch_claim():
    too_tight = dict(_order(), limit_price=100.1)
    out = simulate_limit_fill(
        too_tight, _bar(), assumptions=FillAssumptions(),
        evaluated_at="2026-11-06T14:03:00Z")
    assert out["filled_quantity"] == 0
    assert out["reason_code"] == "limit_not_marketable_after_modeled_impact"


def test_paper_simulation_cli_adapter_does_not_change_positions_or_submit(tmp_path):
    order = dict(_order(), plan_asof=_order()["submitted_at"])
    order.pop("submitted_at")
    path = tmp_path / "bars.json"
    path.write_text(json.dumps({"paper-1": _bar()}))
    doc = {"schema": "rfa/1", "asof": "2026-11-06T14:00:00Z",
           "book": {"positions": [{"ticker": "CASH", "weight": 1.0}]},
           "order_plan": {"mode": "paper_only", "orders": [order]}}
    result = apply(doc, bars=path, evaluated_at="2026-11-06T14:03:00Z")
    assert result["book"] == doc["book"]
    assert result["paper_simulation"]["n_fills"] == 1
    assert result["paper_simulation"]["broker_execution_allowed"] is False


def test_bad_execution_config_refused():
    with pytest.raises(ValueError):
        FillAssumptions(max_participation=0.80)


def test_paper_fill_cli_outputs_offline_only(tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    order = dict(_order(), plan_asof=_order()["submitted_at"])
    order.pop("submitted_at")
    path = tmp_path / "bars.json"
    path.write_text(json.dumps({"paper-1": _bar()}))
    command = [sys.executable, "scripts/rfa-paper-sim",
               "--bars", str(path),
               "--evaluated-at", "2026-11-06T14:03:00Z"]
    doc = {"schema": "rfa/1", "asof": "2026-11-06T14:00:00Z",
           "order_plan": {"mode": "paper_only", "orders": [order]}}
    proc = subprocess.run(
        command, cwd=Path(__file__).resolve().parents[1],
        input=json.dumps(doc), text=True, capture_output=True, check=True)
    result = json.loads(proc.stdout)
    assert result["paper_simulation"]["n_fills"] == 1
    assert result["paper_simulation"]["promotion_authorized"] is False
    assert result["paper_simulation"]["broker_execution_allowed"] is False


def test_sell_fill_respects_bid_side_and_lot_size():
    order = dict(_order(), side="SELL", limit_price=99.5, quantity=150)
    result = simulate_limit_fill(
        order, _bar(), assumptions=FillAssumptions(),
        evaluated_at="2026-11-06T14:03:00Z")
    assert result["status"] == "paper_simulated_full"
    assert result["filled_quantity"] == 150
    assert result["fill_price"] < _bar()["bid"]
    assert result["fill_price"] >= order["limit_price"]


def test_infinite_quote_age_cannot_disable_stale_quote_rejection():
    for invalid in (float("inf"), float("nan"), 120.5, True):
        with pytest.raises(ValueError, match="invalid fill assumptions"):
            FillAssumptions(max_quote_age_seconds=invalid)


def test_rounded_price_may_not_exceed_customer_buy_limit():
    import math

    assumed_impact = 100.0 * 0.5 * 0.01 * math.sqrt(200.0 / 10000.0)
    theoretical = _bar()["ask"] + assumed_impact
    limit = theoretical + 1e-10
    assert round(theoretical, 8) > limit
    output = simulate_limit_fill(
        dict(_order(), limit_price=limit), _bar(),
        assumptions=FillAssumptions(),
        evaluated_at="2026-11-06T14:03:00Z")
    assert output["filled_quantity"] == 0
    assert output["reason_code"] == "limit_not_marketable_after_modeled_impact"


@pytest.mark.parametrize("halted", [None, "false", 0, 1])
def test_missing_or_ambiguous_market_halt_status_blocks_fill(halted):
    quote = _bar()
    if halted is None:
        quote.pop("halted")
    else:
        quote["halted"] = halted
    output = simulate_limit_fill(
        _order(), quote, assumptions=FillAssumptions(),
        evaluated_at="2026-11-06T14:03:00Z")
    assert output["filled_quantity"] == 0
    assert output["reason_code"] == "missing_or_invalid_market_halt_status"
    assert output["broker_execution_allowed"] is False


@pytest.mark.parametrize("field,value", [
    ("quantity", "300"), ("quantity", True),
    ("limit_price", "101"), ("limit_price", True),
    ("lot_size", "1"), ("lot_size", False),
])
def test_paper_fill_rejects_coercible_untrusted_order_values(field, value):
    output = simulate_limit_fill(
        dict(_order(), **{field: value}), _bar(),
        assumptions=FillAssumptions(),
        evaluated_at="2026-11-06T14:03:00Z")
    assert output["filled_quantity"] == 0
    assert output["reason_code"] == "missing_or_invalid_paper_fill_inputs"


def test_paper_fill_blocks_nonfinite_modeled_cashflows():
    quote = dict(_bar(), bid=1e308, ask=1e308, volatility=0.0)
    ticket = dict(_order(), quantity=10.0, limit_price=1e308)
    result = simulate_limit_fill(
        ticket, quote, assumptions=FillAssumptions(),
        evaluated_at="2026-11-06T14:03:00Z")
    assert result["status"] == "blocked"
    assert result["filled_quantity"] == 0
    assert result["reason_code"] == "nonfinite_modeled_fill_economics"


def test_fill_assumptions_reject_nonoperational_quote_age():
    with pytest.raises(ValueError, match="invalid fill assumptions"):
        FillAssumptions(max_quote_age_seconds=86401)
