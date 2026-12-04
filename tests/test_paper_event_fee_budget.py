"""P62 adversarial paper event fee budget and reservation accounting.

Tests use synthetic local events. The fee cap is NOT a venue tariff or a
broker authenticated receipt; the strict replay cannot authorize paper orders.
"""
from dataclasses import replace

import pytest

from reflexive.research.paper_event_ledger import PaperEvent, replay_events


def ev(event_id, order, kind, *, quantity=0., price=0., fee=0.,
       side="", symbol="", cap=None, request_id=""):
    return PaperEvent(
        event_id=event_id, order_id=order, kind=kind,
        quantity=quantity, price=price, fee=fee,
        side=side, symbol=symbol, request_id=request_id,
        max_fee_bps=cap,
    )


def replay(events, cash=101., positions=None, **extra):
    return replay_events(
        initial_cash=cash,
        initial_positions={} if positions is None else positions,
        events=events,
        require_fee_budget=True, **extra,
    )


def submit(quantity=10., price=10., cap=100., order="a", side="BUY",
           symbol="SPY"):
    return ev("s-" + order, order, "SUBMIT", quantity=quantity,
              price=price, side=side, symbol=symbol, cap=cap)


def test_fee_budget_reserves_open_buy_and_reports_no_fictitious_free_cash():
    state = replay([submit()])
    assert state["cash"] == 101.
    assert state["reserved_buy_cash"] == pytest.approx(101.)
    assert state["uncommitted_cash"] == pytest.approx(0.)
    assert state["declared_fee_budgets_enforced"] is True
    assert state["all_open_orders_have_declared_fee_budgets"] is True
    assert state["cost_provenance"] == "modeled_not_observed"
    assert state["paper_execution_authorized"] is False
    assert state["broker_execution_allowed"] is False


def test_commission_cap_blocks_unfunded_pending_submit_before_fill():
    with pytest.raises(ValueError, match="pending buy reservations"):
        replay([submit()], cash=100.)
    with pytest.raises(ValueError, match="pending buy reservations"):
        replay([submit(), submit(order="b")], cash=201.)


def test_fee_ceiling_applies_to_each_partial_fill_not_only_aggregate_total():
    events = [submit(), ev("f1", "a", "FILL", quantity=5., price=9., fee=.405)]
    state = replay(events)
    assert state["cash"] == pytest.approx(55.595)
    assert state["positions"]["SPY"] == 5.
    assert state["reserved_buy_cash"] == pytest.approx(50.5)
    assert state["uncommitted_cash"] == pytest.approx(5.095)
    assert state["orders"]["a"]["remaining"] == 5.
    with pytest.raises(ValueError, match="fill commission exceeds"):
        replay([submit(), ev("f1", "a", "FILL", quantity=5.,
                             price=9., fee=.451)])


def test_cancel_request_does_not_release_fee_reservations_before_ack():
    base = [submit(), ev("q", "a", "CANCEL_REQUEST")]
    pending = replay(base)
    assert pending["reserved_buy_cash"] == pytest.approx(101.)
    assert pending["uncommitted_cash"] == pytest.approx(0.)
    with pytest.raises(ValueError, match="pending buy reservations"):
        replay(base + [submit(order="b", quantity=1.)])
    after = replay(base + [
        ev("ack", "a", "CANCEL_ACK", request_id="q"),
        submit(order="b", quantity=1.),
    ])
    assert after["orders"]["a"]["status"] == "CANCELED"
    assert after["reserved_buy_cash"] == pytest.approx(10.1)
    assert after["uncommitted_cash"] == pytest.approx(90.9)
    assert after["broker_execution_allowed"] is False


def test_inflight_partial_fill_and_replace_ack_preserve_remaining_fee_reservation():
    events = [
        submit(),
        ev("q", "a", "REPLACE_REQUEST", quantity=4., price=9.),
        ev("f1", "a", "FILL", quantity=3., price=9., fee=.27),
        ev("ack", "a", "REPLACE_ACK", request_id="q"),
    ]
    result = replay(events)
    assert result["cash"] == pytest.approx(73.73)
    assert result["orders"]["a"]["remaining"] == 4.
    assert result["orders"]["a"]["limit"] == 9.
    assert result["reserved_buy_cash"] == pytest.approx(36.36)
    assert result["uncommitted_cash"] == pytest.approx(37.37)


def test_explicit_zero_assumption_is_not_missing_fee_budget():
    state = replay([submit(cap=0.)], cash=100.)
    assert state["declared_fee_budgets_enforced"] is True
    assert state["reserved_buy_cash"] == 100.
    with pytest.raises(ValueError, match="fill commission exceeds"):
        replay([submit(cap=0.), ev("fill", "a", "FILL",
                                  quantity=1., price=9., fee=.001)], cash=100.)


@pytest.mark.parametrize("invalid", [None, "1", True, float("inf"),
                                    float("nan"), -0.01, 1001.])
def test_missing_or_untyped_fee_caps_refused_in_strict_replay(invalid):
    with pytest.raises(ValueError, match="commission fee budget|strict order"):
        replay([submit(cap=invalid)])


def test_cap_in_non_submit_event_cannot_mutate_open_order_policy():
    with pytest.raises(ValueError, match="only SUBMIT"):
        replay([submit(), ev("fill", "a", "FILL", quantity=1.,
                             price=9., cap=1000.)])


@pytest.mark.parametrize("wrong", ["yes", 1, None, 0])
def test_strict_fee_policy_switch_requires_an_actual_bool(wrong):
    with pytest.raises(ValueError, match="require_fee_budget"):
        replay_events(initial_cash=100., initial_positions={},
                      events=[], require_fee_budget=wrong)


def test_legacy_no_cap_logs_cannot_claim_fee_reservation_enforcement():
    old = replace(submit(), max_fee_bps=None)
    result = replay_events(initial_cash=100., initial_positions={}, events=[old])
    assert result["declared_fee_budgets_enforced"] is False
    assert result["all_open_orders_have_declared_fee_budgets"] is False
    assert result["broker_execution_allowed"] is False
