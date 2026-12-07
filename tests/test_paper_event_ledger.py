"""Adversarial deterministic paper-order subfill cash/owned-share invariants."""

from __future__ import annotations

from copy import deepcopy
from datetime import UTC, datetime, timedelta

import pytest

from reflexive.research.paper_event_ledger import (
    PaperLedgerPolicy,
    PaperOrder,
    PaperTransition,
    order_plan_sha256,
    replay_paper_events,
)


def _time(minutes: int) -> str:
    return (
        datetime(2026, 11, 12, 9, tzinfo=UTC) + timedelta(minutes=minutes)
    ).isoformat()


def _orders():
    return [
        PaperOrder(
            order_id="buy-1", symbol="GLD", side="BUY", quantity=5.0, limit_price=100.0
        ),
    ]


def _policy(orders=None, **overrides):
    orders = _orders() if orders is None else orders
    kwargs = {
        "decision_asof": _time(0),
        "replay_asof": _time(180),
        "order_plan_sha256": order_plan_sha256(orders),
        "minimum_cash_usd": 100.0,
        "max_modeled_fee_bps": 100.0,
        "max_quote_age_seconds": 900,
    }
    kwargs.update(overrides)
    return PaperLedgerPolicy(**kwargs)


def _event(
    kind,
    sequence,
    minute,
    *,
    order_id="buy-1",
    event_id=None,
    quantity=0.0,
    price=0.0,
    fee=0.0,
    quote_minute=None,
):
    return PaperTransition(
        event_id=event_id or f"{order_id}-{sequence}",
        order_id=order_id,
        sequence=sequence,
        kind=kind,
        occurred_at=_time(minute),
        known_at=_time(minute),
        fill_quantity=quantity,
        fill_price=price,
        fee_usd=fee,
        quote_at=_time(quote_minute) if quote_minute is not None else None,
    )


def _valid():
    return [
        _event("SUBMIT", 1, 1),
        _event("ACK", 2, 2),
        _event(
            "PARTIAL_FILL", 3, 3, quantity=2.0, price=99.0, fee=1.98, quote_minute=2
        ),
        _event("FILL", 4, 4, quantity=3.0, price=98.0, fee=2.94, quote_minute=3),
    ]


def _run(events, *, orders=None, cash=1000.0, shares=None, policy=None):
    orders = _orders() if orders is None else orders
    return replay_paper_events(
        orders=orders,
        transitions=events,
        initial_cash_usd=cash,
        initial_shares={} if shares is None else shares,
        policy=_policy(orders) if policy is None else policy,
    )


def test_subfills_cash_cost_shares_and_accounting_are_deterministic():
    events = _valid()
    input_copy = deepcopy(events)
    a = _run(events)
    b = _run(events)
    assert a == b
    assert events == input_copy
    assert a["status"] == "research_only_modeled_event_replay"
    assert a["orders"]["buy-1"]["status"] == "FILLED"
    assert a["orders"]["buy-1"]["filled"] == pytest.approx(5.0)
    assert a["orders"]["buy-1"]["remaining"] == pytest.approx(0.0)
    assert a["owned_shares"]["GLD"] == pytest.approx(5.0)
    assert a["modeled_total_fees_usd"] == pytest.approx(4.92)
    assert a["cash_total_usd"] == pytest.approx(503.08)
    assert a["cash_reserved_usd"] == pytest.approx(0.0)
    assert a["cash_uncommitted_usd"] == pytest.approx(503.08)
    assert a["subfills_local_scenario_count"] == 2
    assert a["subfills_attested_by_broker"] is False
    assert a["native_nautilus_subfill_stream_attested"] is False
    assert a["venue_queue_and_settlement_attested"] is False
    assert a["source_clock_independently_attested"] is False
    assert not a["broker_execution_allowed"]
    assert not a["new_risk_authorized"]
    assert not a["order_submission_authorized"]
    assert len(a["source_sha256"]) == len(a["report_sha256"]) == 64


def test_buy_reservation_prevents_sibling_order_double_spend():
    orders = [
        PaperOrder(
            order_id="b1", symbol="GLD", side="BUY", quantity=6.0, limit_price=100.0
        ),
        PaperOrder(
            order_id="b2", symbol="SPY", side="BUY", quantity=4.0, limit_price=100.0
        ),
    ]
    events = [
        _event("SUBMIT", 1, 1, order_id="b1"),
        _event("SUBMIT", 1, 2, order_id="b2"),
    ]
    with pytest.raises(ValueError, match="insufficient uncommitted cash"):
        _run(events, orders=orders, cash=1000.0)
    canceled = [
        events[0],
        _event("CANCEL", 2, 2, order_id="b1"),
        _event("SUBMIT", 1, 3, order_id="b2"),
    ]
    result = _run(canceled, orders=orders, cash=1000.0)
    assert result["orders"]["b1"]["status"] == "CANCELED"
    assert result["orders"]["b2"]["status"] == "SUBMITTED"
    assert result["cash_reserved_usd"] == pytest.approx(404.0)
    assert result["cash_uncommitted_usd"] == pytest.approx(596.0)


def test_sell_share_reservation_cancellation_and_sale_inventory():
    orders = [
        PaperOrder(
            order_id="s1", symbol="SPY", side="SELL", quantity=7.0, limit_price=100.0
        ),
        PaperOrder(
            order_id="s2", symbol="SPY", side="SELL", quantity=7.0, limit_price=100.0
        ),
    ]
    events = [
        _event("SUBMIT", 1, 1, order_id="s1"),
        _event("SUBMIT", 1, 2, order_id="s2"),
    ]
    with pytest.raises(ValueError, match="insufficient free owned shares"):
        _run(events, orders=orders, shares={"SPY": 10.0}, cash=150.0)
    replay = [
        events[0],
        _event("CANCEL", 2, 2, order_id="s1"),
        _event("SUBMIT", 1, 3, order_id="s2"),
        _event("ACK", 2, 4, order_id="s2"),
        _event(
            "PARTIAL_FILL",
            3,
            5,
            order_id="s2",
            quantity=3.0,
            price=101.0,
            fee=3.03,
            quote_minute=4,
        ),
    ]
    result = _run(replay, orders=orders, shares={"SPY": 10.0}, cash=150.0)
    assert result["owned_shares"]["SPY"] == pytest.approx(7.0)
    assert result["sell_reserved_shares"]["SPY"] == pytest.approx(4.0)
    assert result["orders"]["s2"]["remaining"] == pytest.approx(4.0)
    assert result["cash_total_usd"] == pytest.approx(150 + 303 - 3.03)


def test_sell_cash_receipt_can_fund_later_buy_but_not_before_sale():
    orders = [
        PaperOrder(
            order_id="s1", symbol="SPY", side="SELL", quantity=5.0, limit_price=100.0
        ),
        PaperOrder(
            order_id="b1", symbol="GLD", side="BUY", quantity=5.0, limit_price=100.0
        ),
    ]
    sell = [
        _event("SUBMIT", 1, 1, order_id="s1"),
        _event("ACK", 2, 2, order_id="s1"),
        _event(
            "FILL",
            3,
            3,
            order_id="s1",
            quantity=5.0,
            price=100.0,
            fee=5.0,
            quote_minute=2,
        ),
    ]
    after = sell + [_event("SUBMIT", 1, 4, order_id="b1")]
    result = _run(after, orders=orders, shares={"SPY": 10.0}, cash=200.0)
    assert result["cash_total_usd"] == pytest.approx(695.0)
    assert result["cash_reserved_usd"] == pytest.approx(505.0)
    assert result["cash_uncommitted_usd"] == pytest.approx(190.0)
    before = [
        _event("SUBMIT", 1, 1, order_id="b1"),
        *[_event("SUBMIT", 1, 2, order_id="s1")],
    ]
    with pytest.raises(ValueError, match="insufficient uncommitted cash"):
        _run(before, orders=orders, shares={"SPY": 10.0}, cash=200.0)


def test_duplicate_event_idempotence_and_conflict_rejection():
    first = _valid()
    replay = first[:3] + [first[2]] + first[3:]
    repeated = _run(replay)
    original = _run(first)
    assert repeated["event_count_applied"] == 4
    assert repeated["input_event_count"] == 5
    assert repeated["cash_total_usd"] == original["cash_total_usd"]
    assert repeated["owned_shares"] == original["owned_shares"]
    assert repeated["source_sha256"] != original["source_sha256"]
    conflict = first[:3] + [first[2].model_copy(update={"fee_usd": 0.0})] + first[3:]
    with pytest.raises(ValueError, match="conflicting idempotency"):
        _run(conflict)


@pytest.mark.parametrize(
    "events,reason",
    [
        (lambda e: e[1:], "paper fill requires|paper ACK|missing"),
        (lambda e: [e[0], e[2], e[1], e[3]], "missing, reordered"),
        (
            lambda e: [
                e[0],
                e[1],
                e[2].model_copy(update={"fill_quantity": 7.0}),
                e[3],
            ],
            "exceeds remaining",
        ),
        (
            lambda e: [e[0], e[1], e[2].model_copy(update={"fill_price": 101.0}), e[3]],
            "violates submitted limit",
        ),
        (
            lambda e: [e[0], e[1], e[2].model_copy(update={"fee_usd": 1000.0}), e[3]],
            "fee exceeds",
        ),
        (
            lambda e: [
                e[0],
                e[1],
                e[2].model_copy(update={"quote_at": _time(50)}),
                e[3],
            ],
            "stale or future execution quote",
        ),
        (
            lambda e: [
                e[0],
                e[1],
                e[2].model_copy(update={"quote_at": _time(-25)}),
                e[3],
            ],
            "stale or future execution quote",
        ),
        (
            lambda e: [e[0], e[1], e[2].model_copy(update={"kind": "FILL"}), e[3]],
            "must exhaust outstanding",
        ),
        (
            lambda e: [
                e[0],
                e[1],
                e[2].model_copy(update={"fill_quantity": 5.0}),
                e[3],
            ],
            "PARTIAL_FILL cannot exhaust",
        ),
        (
            lambda e: [
                e[0],
                _event("CANCEL", 2, 2),
                _event("FILL", 3, 3, quantity=5.0, price=99.0, quote_minute=2),
            ],
            "fill requires acknowledged",
        ),
        (
            lambda e: [e[0], e[1], e[2].model_copy(update={"sequence": 99}), e[3]],
            "missing, reordered",
        ),
        (
            lambda e: [
                e[0],
                e[1],
                e[2].model_copy(update={"occurred_at": _time(-1)}),
                e[3],
            ],
            "out-of-order",
        ),
        (
            lambda e: [
                e[0],
                e[1],
                e[2].model_copy(update={"known_at": _time(181)}),
                e[3],
            ],
            "future",
        ),
    ],
)
def test_adversarial_subfill_sequences_fail_closed(events, reason):
    with pytest.raises(ValueError, match=reason):
        _run(events(_valid()))


def test_plan_digest_and_fake_paper_policy_never_authorize():
    orders = _orders()
    forged = _policy(orders, order_plan_sha256="f" * 64)
    with pytest.raises(ValueError, match="digest mismatch"):
        _run(_valid(), policy=forged)
    with pytest.raises(ValueError, match="unfunded"):
        _run([], cash=0.0)
    with pytest.raises(ValueError, match="nonfinite"):
        _run([], shares={"GLD": float("nan")})
    with pytest.raises(ValueError, match="negative owned"):
        _run([], shares={"GLD": -1.0})


def test_event_clock_and_unknown_model_data_fail_closed():
    with pytest.raises(ValueError, match="UTC offset"):
        PaperTransition.model_validate(
            _event("SUBMIT", 1, 1).model_dump() | {"occurred_at": "2026-11-12T09:00:00"}
        )
    with pytest.raises(ValueError, match="non-fill event"):
        PaperTransition(
            event_id="bad",
            order_id="buy-1",
            kind="SUBMIT",
            sequence=1,
            occurred_at=_time(1),
            known_at=_time(1),
            fill_quantity=1.0,
        )


def test_tiny_oversize_fill_is_not_excused_by_roundoff_tolerance():
    events = _valid()
    events[-1] = events[-1].model_copy(
        update={"fill_quantity": events[-1].fill_quantity + 1e-9}
    )
    with pytest.raises(ValueError, match="fill exceeds remaining"):
        _run(events)


def test_terminal_fill_canonicalizes_only_tiny_positive_roundoff_residual():
    events = _valid()
    events[-1] = events[-1].model_copy(
        update={"fill_quantity": events[-1].fill_quantity - 5e-13}
    )
    result = _run(events)
    assert result["orders"]["buy-1"]["status"] == "FILLED"
    assert result["orders"]["buy-1"]["remaining"] == 0.0
    assert result["cash_reserved_usd"] == 0.0
    assert result["sell_reserved_shares"] == {}


def test_unbounded_initial_book_cannot_overflow_float_conversion():
    with pytest.raises(ValueError, match="unfunded or nonfinite"):
        _run([], cash=10**400)
    with pytest.raises(ValueError, match="nonfinite or negative"):
        _run([], shares={"SPY": 10**400})
