"""#159: real modeled arithmetic from one bar reconciles to existing ledger."""
from __future__ import annotations

from copy import deepcopy

import pytest

from reflexive.research.paper_event_ledger import (
    PaperLedgerPolicy,
    PaperOrder,
    order_plan_sha256,
)
from reflexive.research.paper_fill_event_bridge import (
    _utc,
    replay_single_modeled_bar_fill,
)
from reflexive.research.paper_fills import FillAssumptions


def _order(*, side="BUY", quantity=300.0, limit_price=None):
    return PaperOrder(
        order_id="modeled159", symbol="GLD", side=side,
        quantity=quantity, limit_price=(
            (101.0 if side == "BUY" else 99.0)
            if limit_price is None else limit_price),
    )


def _policy(order, *, pinned=None, max_fee=100.0,
            replay_at="2026-11-06T14:04:00Z"):
    return PaperLedgerPolicy(
        decision_asof="2026-11-06T13:59:00Z",
        replay_asof=replay_at,
        order_plan_sha256=(
            order_plan_sha256([order]) if pinned is None else pinned),
        minimum_cash_usd=100.0,
        max_modeled_fee_bps=max_fee,
        max_quote_age_seconds=300,
        sell_proceeds_reuse_delay_seconds=3600,
    )


def _bar(**updates):
    return {
        "symbol": "GLD",
        "start_at": "2026-11-06T14:01:00Z",
        "end_at": "2026-11-06T14:02:00Z",
        "quote_asof": "2026-11-06T14:00:59Z",
        "bid": 99.9, "ask": 100.1, "volume": 10000.0,
        "volatility": .01, "halted": False,
    } | updates


def _run(*, ticket=None, bar=None, policy=None,
         cash=50_000.0, shares=None,
         assumptions=None, evaluated_at="2026-11-06T14:03:00Z",
         submitted_at="2026-11-06T14:00:00Z", lot=1.0):
    ticket = _order() if ticket is None else ticket
    return replay_single_modeled_bar_fill(
        order=ticket,
        bar=_bar() if bar is None else bar,
        submitted_at=submitted_at,
        evaluated_at=evaluated_at,
        assumptions=FillAssumptions() if assumptions is None else assumptions,
        policy=_policy(ticket) if policy is None else policy,
        initial_cash_usd=cash,
        initial_shares={} if shares is None else shares,
        lot_size=lot,
    )


def test_partial_buy_fill_is_reconciled_to_cash_inventory_and_reservation():
    ticket = _order()
    candle = _bar()
    prior = deepcopy(candle)
    a = _run(ticket=ticket, bar=candle)
    b = _run(ticket=ticket, bar=candle)
    assert a == b
    assert candle == prior
    assert a["model_receipt"]["status"] == "paper_simulated_partial"
    assert a["model_receipt"]["filled_quantity"] == 200
    assert a["paper_replay"]["orders"][ticket.order_id]["status"] == (
        "PARTIALLY_FILLED")
    assert a["paper_replay"]["owned_shares"]["GLD"] == pytest.approx(200)
    assert a["paper_replay"]["orders"][ticket.order_id]["remaining"] == 100
    assert a["paper_replay"]["cash_reserved_usd"] == pytest.approx(
        100 * 101 * 1.01)
    assert a["paper_replay"]["cash_total_usd"] == pytest.approx(
        50_000 - 200 * a["model_receipt"]["fill_price"]
        - a["model_receipt"]["commission"])
    assert a["paper_replay"]["modeled_total_fees_usd"] == (
        a["model_receipt"]["commission"])
    assert len(a["modeled_transitions"]) == 3
    assert a["modeled_transitions"][2]["kind"] == "PARTIAL_FILL"
    assert a["event_origin"] == "fabricated_for_deterministic_scenario_replay"
    for key in (
        "source_bar_first_known_attested", "original_broker_ack_or_fill_attested",
        "native_nautilus_subfill_stream_attested",
        "multiple_bar_execution_reconciled", "venue_queue_priority_attested",
        "broker_execution_allowed", "new_risk_authorized",
        "promotion_authorized",
    ):
        assert a[key] is False


def test_full_buy_fill_clears_all_outstanding_cash_and_order_reservation():
    out = _run(ticket=_order(quantity=100.0))
    assert out["model_receipt"]["status"] == "paper_simulated_full"
    assert out["paper_replay"]["orders"]["modeled159"]["status"] == "FILLED"
    assert out["paper_replay"]["cash_reserved_usd"] == 0
    assert out["paper_replay"]["owned_shares"]["GLD"] == 100
    assert out["modeled_transitions"][2]["kind"] == "FILL"


def test_sell_requires_owned_inventory_and_models_delayed_cash_settlement():
    ticket = _order(side="SELL")
    out = _run(ticket=ticket, cash=200.0, shares={"GLD": 300.0})
    assert out["paper_replay"]["orders"]["modeled159"]["status"] == (
        "PARTIALLY_FILLED")
    assert out["paper_replay"]["owned_shares"]["GLD"] == 100.0
    assert out["paper_replay"]["sell_reserved_shares"]["GLD"] == 100.0
    assert out["paper_replay"]["cash_unsettled_modeled_usd"] > 0
    assert out["paper_replay"]["cash_uncommitted_usd"] == pytest.approx(200.0)
    assert out["paper_replay"]["subfills_attested_by_broker"] is False
    with pytest.raises(ValueError, match="insufficient free owned shares"):
        _run(ticket=ticket, cash=200.0, shares={"GLD": 100.0})


def test_missing_buy_funding_fails_at_existing_canonical_ledger():
    with pytest.raises(ValueError, match="insufficient uncommitted cash"):
        _run(cash=10_000.0)


@pytest.mark.parametrize("blocker,expected", [
    ({"halted": True}, "market_halted"),
    ({"halted": None}, "missing_or_invalid_market_halt_status"),
    ({"quote_asof": "2026-11-05T14:00:59Z"}, "stale_or_future_quote"),
    ({"quote_asof": "2026-11-06T14:01:01Z"}, "stale_or_future_quote"),
    ({"volume": 0.0}, "missing_or_invalid_paper_fill_inputs"),
    ({"ask": 103.0}, "limit_not_marketable_after_modeled_impact"),
    ({"bid": "99.9"}, "missing_or_invalid_paper_fill_inputs"),
])
def test_no_eligible_bar_does_not_create_a_fake_ack_or_fill(blocker, expected):
    with pytest.raises(ValueError, match="no eligible fill: " + expected):
        _run(bar=_bar(**blocker))


def test_forged_plan_fee_ceiling_and_execution_clock_do_not_create_ledger():
    ticket = _order()
    with pytest.raises(ValueError, match="SHA differs"):
        _run(ticket=ticket, policy=_policy(ticket, pinned="f" * 64))
    with pytest.raises(ValueError, match="fee exceeds"):
        _run(ticket=ticket, policy=_policy(ticket, max_fee=1.0),
             assumptions=FillAssumptions(commission_bps=100.0))
    with pytest.raises(ValueError, match="outside pinned paper replay window"):
        _run(ticket=ticket, policy=_policy(
            ticket, replay_at="2026-11-06T14:02:30Z"))
    with pytest.raises(ValueError, match="outside pinned paper replay window"):
        _run(ticket=ticket, submitted_at="2026-11-06T13:58:00Z")


@pytest.mark.parametrize("invalid_lot", [True, "1", None, 0, 1.3])
def test_bad_ticket_lot_fails_without_synthetic_authority(invalid_lot):
    with pytest.raises(ValueError, match="typed numeric|no eligible fill"):
        _run(lot=invalid_lot)

def test_bridge_clock_parser_distinguishes_type_and_value():
    with pytest.raises(TypeError, match="offset-aware event clocks"):
        _utc(None)
    with pytest.raises(ValueError, match="invalid modeled bar bridge event clock"):
        _utc("not-a-clock")


@pytest.mark.parametrize("field", ["submitted_at", "evaluated_at"])
def test_wrong_type_public_clock_cannot_produce_modeled_fill(field):
    with pytest.raises(ValueError, match="offset-aware event clocks") as caught:
        _run(**{field: None})
    assert isinstance(caught.value.__cause__, TypeError)
