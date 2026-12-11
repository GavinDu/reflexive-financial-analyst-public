"""Paper event and modeled-fill gates reject lossy native clock conversion."""
import pytest

from reflexive.research.paper_event_ledger import (
    PaperLedgerPolicy,
    PaperOrder,
    PaperTransition,
    order_plan_sha256,
)
from reflexive.research.paper_fill_event_bridge import replay_single_modeled_bar_fill
from reflexive.research.paper_fills import FillAssumptions, simulate_limit_fill

SUBMICROSECOND = "2026-11-19T12:00:00.000000001Z"
SUBMITTED = "2026-11-19T11:00:00Z"
DECISION = "2026-11-19T11:30:00Z"
REPLAY = "2026-11-19T12:30:00Z"


def _order():
    return PaperOrder(
        order_id="clock-test",
        symbol="GLD",
        side="BUY",
        quantity=100.0,
        limit_price=101.0,
    )


def _policy(order):
    return PaperLedgerPolicy(
        decision_asof=DECISION,
        replay_asof=REPLAY,
        order_plan_sha256=order_plan_sha256([order]),
        minimum_cash_usd=0.0,
        max_modeled_fee_bps=100.0,
        max_quote_age_seconds=300,
        sell_proceeds_reuse_delay_seconds=0,
    )


def test_submicrosecond_transition_cannot_enter_the_paper_ledger():
    with pytest.raises(ValueError, match="precision"):
        PaperTransition(
            event_id="e1",
            order_id="clock-test",
            sequence=1,
            kind="SUBMIT",
            occurred_at=SUBMICROSECOND,
            known_at=REPLAY,
        )


def test_single_bar_bridge_rejects_submicrosecond_evaluation_clock():
    ticket = _order()
    with pytest.raises(ValueError, match="precision"):
        replay_single_modeled_bar_fill(
            order=ticket,
            bar={},
            submitted_at=SUBMITTED,
            evaluated_at=SUBMICROSECOND,
            assumptions=FillAssumptions(),
            policy=_policy(ticket),
            initial_cash_usd=50_000.0,
            initial_shares={},
        )


def test_fill_model_rejects_submicrosecond_evaluation_clock():
    ticket = {
        "order_id": "clock-test",
        "symbol": "GLD",
        "side": "BUY",
        "quantity": 100.0,
        "limit_price": 101.0,
        "submitted_at": SUBMITTED,
    }
    bar = {
        "symbol": "GLD",
        "start_at": "2026-11-19T12:01:00Z",
        "end_at": "2026-11-19T12:02:00Z",
        "quote_asof": "2026-11-19T12:00:59Z",
        "bid": 99.9,
        "ask": 100.1,
        "volume": 10_000.0,
        "volatility": 0.01,
        "halted": False,
    }
    with pytest.raises(ValueError, match="precision"):
        simulate_limit_fill(
            ticket,
            bar,
            assumptions=FillAssumptions(),
            evaluated_at=SUBMICROSECOND,
        )
