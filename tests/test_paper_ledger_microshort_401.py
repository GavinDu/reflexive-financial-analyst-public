"""Exact share conservation in actual modeled event ledger, not a brokerage fill."""
import pytest

from reflexive.research.paper_event_ledger import (
    PaperLedgerPolicy,
    PaperOrder,
    PaperTransition,
    order_plan_sha256,
    replay_paper_events,
)

DAY = "2026-11-06"


def event(order_id, sequence, kind, second, *, qty=0.0, price=0.0):
    stamp = f"{DAY}T14:00:{second:02d}Z"
    return PaperTransition(
        event_id=f"{order_id}-e{sequence}", order_id=order_id, sequence=sequence,
        kind=kind, occurred_at=stamp, known_at=stamp,
        fill_quantity=qty, fill_price=price, fee_usd=0.0,
        quote_at=f"{DAY}T14:00:{second-1:02d}Z" if kind in {"FILL", "PARTIAL_FILL"} else None,
    )


def run(orders, events, *, shares=None, cash=0.0):
    policy=PaperLedgerPolicy(
        decision_asof=f"{DAY}T13:59:00Z", replay_asof=f"{DAY}T14:02:00Z",
        order_plan_sha256=order_plan_sha256(orders),
        minimum_cash_usd=0.0, max_modeled_fee_bps=100.0,
        max_quote_age_seconds=120,
    )
    return replay_paper_events(
        orders=orders, transitions=events,
        policy=policy, initial_cash_usd=cash, initial_shares=shares or {},
    )


def sell(qty=5e-9, oid="SELLNANO", limit=1e9):
    return PaperOrder(order_id=oid, symbol="GLD", side="SELL",
                      quantity=qty, limit_price=limit)


def lifecycle(oid, qty, price, *, start=1):
    return [
        event(oid, 1, "SUBMIT", start), event(oid, 2, "ACK", start+1),
        event(oid, 3, "FILL", start+2, qty=qty, price=price),
    ]


@pytest.mark.parametrize("initial_qty", [0.0, 1e-12, 1e-9])
def test_zero_or_insufficient_micro_shares_cannot_mint_cash_by_short_sell(initial_qty):
    order = sell()
    with pytest.raises(ValueError, match="insufficient free owned shares"):
        run([order], lifecycle(order.order_id, order.quantity, 1e9),
            shares={"GLD": initial_qty})


def test_missing_security_position_fails_at_submission_not_late_keyerror():
    order=sell()
    with pytest.raises(ValueError, match="insufficient free owned shares"):
        run([order], lifecycle(order.order_id, order.quantity, 1e9), shares={})


def test_legitimate_fractional_share_partial_then_final_does_not_reject_due_to_binary_rounding():
    order=sell(.3, oid="FRACTIONAL", limit=1.0)
    seq=[event(order.order_id,1,"SUBMIT",1),event(order.order_id,2,"ACK",2),
         event(order.order_id,3,"PARTIAL_FILL",3,qty=.1,price=1.0),
         event(order.order_id,4,"FILL",4,qty=.2,price=1.0)]
    report=run([order],seq,shares={"GLD":.3})
    assert report["owned_shares"]["GLD"] == 0.0
    assert report["orders"][order.order_id]["remaining"] == 0.0
    assert report["orders"][order.order_id]["status"] == "FILLED"
    assert report["cash_total_usd"] == pytest.approx(.3)
    assert report["broker_execution_allowed"] is False


def test_legitimate_fractional_buy_partial_then_final_fully_settles_shares():
    order=PaperOrder(order_id="BUYFRACT",symbol="GLD",side="BUY",quantity=.3,limit_price=1.0)
    seq=[event(order.order_id,1,"SUBMIT",1),event(order.order_id,2,"ACK",2),
         event(order.order_id,3,"PARTIAL_FILL",3,qty=.1,price=1.0),
         event(order.order_id,4,"FILL",4,qty=.2,price=1.0)]
    report=run([order],seq,cash=2.0)
    assert report["owned_shares"]["GLD"] == pytest.approx(.3)
    assert report["orders"][order.order_id]["remaining"] == 0.0
    assert report["cash_total_usd"] == pytest.approx(1.7)


def test_exact_whole_position_sale_is_still_allowed():
    order=sell(.3, limit=1.0)
    report=run([order],lifecycle(order.order_id,.3,1.0),shares={"GLD":.3})
    assert report["cash_total_usd"] == pytest.approx(.3)
    assert report["owned_shares"]["GLD"] == 0.0


def test_two_parallel_sells_cannot_overreserve_same_fractional_shares():
    a=sell(.2,oid="S1",limit=1.)
    b=sell(.2,oid="S2",limit=1.)
    seq=[event("S1",1,"SUBMIT",1),event("S2",1,"SUBMIT",2)]
    with pytest.raises(ValueError, match="insufficient free owned shares"):
        run([a,b],seq,shares={"GLD":.3})
