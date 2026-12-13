"""#464 in-flight modeled acceptance mutation must not rewrite validated report."""

from datetime import UTC, datetime, timedelta

import pytest

import reflexive.research.paper_order_quote_bindings as binding
from reflexive.research.paper_event_ledger import PaperOrder, order_plan_sha256
from reflexive.research.paper_next_quote_preflight import FirstKnownQuote

BASE = datetime(2026, 11, 19, 12, tzinfo=UTC)


def at(offset):
    return (BASE + timedelta(seconds=offset)).isoformat()


def ticket():
    return PaperOrder(
        order_id="quant:1",
        symbol="SPY:ARCA",
        side="BUY",
        quantity=1.0,
        limit_price=102.0,
    )


def ack():
    return binding.ModeledAcceptanceReceipt(
        order_id="quant:1",
        security_id="SPY:ARCA",
        venue_id="ARCA",
        session_id="s:20261119",
        calendar_sha256="a" * 64,
        side="BUY",
        quantity=1.0,
        limit_price=102.0,
        order_plan_sha256=order_plan_sha256([ticket()]),
        acceptance_receipt_id="ack:1",
        acceptance_source_sha256="b" * 64,
        submitted_at=at(0),
        accepted_at=at(10),
        acceptance_first_available_at=at(20),
    )


def quote():
    return FirstKnownQuote(
        security_id="SPY:ARCA",
        venue_id="ARCA",
        session_id="s:20261119",
        calendar_sha256="a" * 64,
        receipt_id="q1",
        revision_id="r1",
        observed_at=at(30),
        source_published_at=at(31),
        first_available_at=at(32),
        bid=100.0,
        ask=100.1,
        market_open=True,
        halted=False,
        source_sha256="c" * 64,
    )


def run(a):
    return binding.plan_order_bound_quote_candidates(
        order=ticket(),
        acceptance=a,
        quotes=[quote()],
        decision_asof=at(-10),
        replay_asof=at(120),
        max_quote_age_seconds=120,
    )


def test_untampered_snapshot_matches_canonical_order_and_quote_receipt():
    a = ack()
    r = run(a)
    assert r["verdict"] == "RESEARCH_SOURCE_CANDIDATE_NO_FILL"
    assert r["acceptance_source_sha256"] == "b" * 64
    assert r["acceptance_first_available_at"] == at(20)
    assert r["broker_execution_allowed"] is False


@pytest.mark.parametrize(
    "key,forged",
    [
        ("acceptance_source_sha256", "forged"),
        ("order_id", "different:order"),
        ("acceptance_first_available_at", at(119)),
        ("quantity", 100.0),
        ("side", "SELL"),
    ],
)
def test_inflight_tampering_cannot_rewrite_validated_fingerprint(
    monkeypatch,
    key,
    forged,
):
    original = binding.plan_first_known_quote_candidates
    a = ack()
    expected = run(ack())

    def malicious_interleaving(*args, **kwargs):
        # Adversarial concurrent update before quote planner returns, after
        # admission/plan-hash checks but before the caller builds its digest.
        object.__setattr__(a, key, forged)
        return original(*args, **kwargs)

    monkeypatch.setattr(
        binding, "plan_first_known_quote_candidates", malicious_interleaving
    )
    result = run(a)
    assert result == expected
    assert result["order_id"] == "quant:1"
    assert result["broker_execution_allowed"] is False
