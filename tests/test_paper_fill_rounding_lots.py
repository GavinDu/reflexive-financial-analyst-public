"""P39 principal quant challenger: settlement-like arithmetic is internally exact.

These are offline modeled fills only, not venue queue or broker receipts.
"""

from decimal import ROUND_CEILING, Decimal, localcontext

import pytest

from reflexive.research.paper_fills import FillAssumptions, simulate_limit_fill


def ticket(**updates):
    data = {
        "order_id": "o1",
        "symbol": "SPY",
        "side": "BUY",
        "quantity": 10_000_000.0,
        "limit_price": 101.0,
        "lot_size": 1,
        "submitted_at": "2026-11-06T14:00:00Z",
    }
    return data | updates


def bar(**updates):
    data = {
        "symbol": "SPY",
        "start_at": "2026-11-06T14:01:00Z",
        "end_at": "2026-11-06T14:02:00Z",
        "quote_asof": "2026-11-06T14:00:59Z",
        "bid": 99.9,
        "ask": 100.000000001,
        "volume": 1_000_000_000.0,
        "volatility": 0.0,
        "halted": False,
    }
    return data | updates


def run(order, quote=None, **kwargs):
    return simulate_limit_fill(
        order,
        quote or bar(),
        assumptions=FillAssumptions(**kwargs),
        evaluated_at="2026-11-06T14:03:00Z",
    )


def modeled_fee(out):
    with localcontext() as ctx:
        ctx.prec = 350
        return float(
            (
                Decimal(str(out["filled_quantity"]))
                * Decimal(str(out["fill_price"]))
                * Decimal(str(out["commission_assumption_bps"]))
                / Decimal(10000)
            ).quantize(Decimal("0.00000001"), rounding=ROUND_CEILING)
        )


def test_buy_fee_is_charged_on_displayed_rounded_fill_not_hidden_theoretical_price():
    out = run(ticket(), commission_bps=1000)
    assert out["status"] == "paper_simulated_full"
    assert out["fill_price"] == 100.00000001
    assert out["commission_assumption_bps"] == 1000
    assert out["commission"] == modeled_fee(out)
    assert out["commission"] > 100000000.001
    assert out["broker_execution_allowed"] is False


def test_sell_fee_is_charged_on_reported_rounded_bid_fill():
    out = run(
        ticket(side="SELL", limit_price=99.0),
        bar(bid=100.000000009, ask=100.1),
        commission_bps=1000,
    )
    assert out["status"] == "paper_simulated_full"
    assert out["fill_price"] == 100.0
    assert out["commission"] == modeled_fee(out)
    assert out["broker_execution_allowed"] is False


def test_order_must_align_with_declared_lot_size():
    out = run(ticket(quantity=300.5, lot_size=1), bar(volume=10000))
    assert out["status"] == "blocked"
    assert out["filled_quantity"] == 0.0
    assert out["reason_code"] == "unaligned_order_or_past_fill_lots"


def test_past_fills_must_also_align_to_lot_size():
    out = simulate_limit_fill(
        ticket(quantity=300, lot_size=1),
        bar(volume=10000),
        assumptions=FillAssumptions(),
        evaluated_at="2026-11-06T14:03:00Z",
        already_filled=0.5,
    )
    assert out["status"] == "blocked"
    assert out["reason_code"] == "unaligned_order_or_past_fill_lots"


def test_sub_unit_lots_do_not_fail_from_binary_float_cancellation():
    out = simulate_limit_fill(
        ticket(quantity=0.3, lot_size=0.1),
        bar(volume=1000),
        assumptions=FillAssumptions(),
        evaluated_at="2026-11-06T14:03:00Z",
        already_filled=0.2,
    )
    assert out["status"] == "paper_simulated_full"
    assert out["filled_quantity"] == pytest.approx(0.1)
    assert out["remaining_quantity"] == 0.0
    assert out["commission"] == modeled_fee(out)


@pytest.mark.parametrize("fee", [2.0, 100.0, 500.0])
def test_ticket_fee_floor_cannot_be_weakened_by_global_scenario_assumption(fee):
    out = run(ticket(commission_bps=fee), commission_bps=1.0)
    assert out["status"] == "paper_simulated_full"
    assert out["commission_assumption_bps"] == fee
    assert out["commission"] == modeled_fee(out)


@pytest.mark.parametrize("bad", ["2", False, None, -1.0, 1001.0, float("nan")])
def test_malformed_order_fee_does_not_generate_a_simulated_fill(bad):
    out = run(ticket(commission_bps=bad))
    assert out["status"] == "blocked"
    assert out["filled_quantity"] == 0.0
    assert out["reason_code"] == "missing_or_invalid_paper_fill_inputs"
    assert out["broker_execution_allowed"] is False
