"""#111: modeled SELL proceeds mature separately before BUY cash can be used.

Research-only scenario fixtures. No observed brokerage settlement or queue evidence.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import timedelta

import pytest
from pydantic import ValidationError

from reflexive.research.paper_event_ledger import (
    PaperLedgerPolicy,
    PaperOrder,
    PaperTransition,
    order_plan_sha256,
    replay_paper_events,
)

DAY = "2026-11-12T09:"


def _t(minutes: int) -> str:
    from datetime import UTC, datetime

    return (
        datetime(2026, 11, 12, 9, tzinfo=UTC) + timedelta(minutes=minutes)
    ).isoformat()


def _orders():
    return [
        PaperOrder(
            order_id="sale", symbol="SPY", side="SELL", quantity=5.0, limit_price=100.0
        ),
        PaperOrder(
            order_id="buy", symbol="GLD", side="BUY", quantity=5.0, limit_price=100.0
        ),
    ]


def _policy(orders, *, delay=0, cutoff=3000):
    return PaperLedgerPolicy(
        decision_asof=_t(0),
        replay_asof=_t(cutoff),
        order_plan_sha256=order_plan_sha256(orders),
        minimum_cash_usd=100.0,
        max_modeled_fee_bps=100.0,
        max_quote_age_seconds=900,
        sell_proceeds_reuse_delay_seconds=delay,
    )


def _event(oid, kind, seq, minute, *, q=0.0, px=0.0, fee=0.0, known=None, quote=None):
    return PaperTransition(
        event_id=f"{oid}-{seq}",
        order_id=oid,
        sequence=seq,
        kind=kind,
        occurred_at=_t(minute),
        known_at=_t(minute if known is None else known),
        fill_quantity=q,
        fill_price=px,
        fee_usd=fee,
        quote_at=_t(quote) if quote is not None else None,
    )


def _sale():
    return [
        _event("sale", "SUBMIT", 1, 1),
        _event("sale", "ACK", 2, 2),
        _event("sale", "FILL", 3, 3, q=5.0, px=100.0, fee=5.0, quote=2),
    ]


def _run(events, *, delay=0, cutoff=3000, orders=None):
    orders = _orders() if orders is None else orders
    return replay_paper_events(
        orders=orders,
        transitions=events,
        initial_cash_usd=200.0,
        initial_shares={"SPY": 5.0},
        policy=_policy(orders, delay=delay, cutoff=cutoff),
    )


def test_delayed_sale_cash_cannot_fund_next_event_buy():
    events = _sale() + [_event("buy", "SUBMIT", 1, 4)]
    copy = deepcopy(events)
    with pytest.raises(ValueError, match="insufficient uncommitted cash"):
        _run(events, delay=86400)
    assert events == copy
    legacy = _run(events, delay=0)
    assert legacy["orders"]["buy"]["status"] == "SUBMITTED"
    assert legacy["cash_reserved_usd"] == pytest.approx(505.0)
    assert legacy["sell_proceeds_reuse_delay_seconds_model"] == 0
    assert legacy["cash_settlement_venue_calendar_verified"] is False
    assert legacy["new_risk_authorized"] is False
    assert legacy["broker_execution_allowed"] is False


def test_modeled_next_day_cash_can_fund_buy_but_not_before():
    events = _sale() + [_event("buy", "SUBMIT", 1, 1444)]
    report = _run(events, delay=86400)
    assert report["orders"]["buy"]["status"] == "SUBMITTED"
    assert report["cash_total_usd"] == pytest.approx(695.0)
    assert report["cash_unsettled_modeled_usd"] == pytest.approx(0.0)
    assert report["cash_settled_modeled_usd"] == pytest.approx(695.0)
    assert report["cash_reserved_usd"] == pytest.approx(505.0)
    assert report["cash_uncommitted_usd"] == pytest.approx(190.0)
    assert report["modeled_sale_settlement_pending_count"] == 0
    assert report["subfills_attested_by_broker"] is False


def test_multiple_partials_settle_independently_and_cutoff_matures_them():
    events = _sale()[:2] + [
        _event("sale", "PARTIAL_FILL", 3, 3, q=2.0, px=100.0, fee=2.0, quote=2),
        _event("sale", "FILL", 4, 10, q=3.0, px=100.0, fee=3.0, quote=9),
    ]
    report = _run(events, delay=600, cutoff=14)
    assert report["cash_total_usd"] == pytest.approx(695.0)
    assert report["cash_unsettled_modeled_usd"] == pytest.approx(297.0)
    assert report["cash_settled_modeled_usd"] == pytest.approx(398.0)
    assert report["cash_uncommitted_usd"] == pytest.approx(398.0)
    assert report["modeled_sale_settlement_pending_count"] == 1
    later = _run(events, delay=600, cutoff=21)
    assert later["cash_unsettled_modeled_usd"] == 0.0
    assert later["cash_uncommitted_usd"] == pytest.approx(695.0)
    assert later["modeled_sale_settlement_pending_count"] == 0


def test_duplicate_sale_event_does_not_double_settle_credit():
    base = _sale()
    duplicated = base[:2] + [base[2], base[2]]
    first = _run(base, delay=86400, cutoff=5)
    repeated = _run(duplicated, delay=86400, cutoff=5)
    assert repeated["input_event_count"] == 4
    assert repeated["event_count_applied"] == 3
    for key in (
        "cash_total_usd",
        "cash_unsettled_modeled_usd",
        "cash_settled_modeled_usd",
        "modeled_sale_settlement_pending_count",
    ):
        assert repeated[key] == first[key]
    assert repeated["new_risk_authorized"] is False


def test_sale_receipt_after_buy_occurrence_is_not_spendable_at_zero_delay():
    events = _sale()
    events[-1] = events[-1].model_copy(update={"known_at": _t(60)})
    events.append(_event("buy", "SUBMIT", 1, 4, known=61))
    with pytest.raises(ValueError, match="insufficient uncommitted cash"):
        _run(events, delay=0)


@pytest.mark.parametrize("delay", [-1, 604801, 1.0, True, "86400"])
def test_delay_contract_must_be_strict_bounded_integer(delay):
    with pytest.raises(ValidationError):
        _policy(_orders(), delay=delay)
