"""#500: the starting-inventory receipt must be the ledger's accounting source.

Tests execute the actual original paper_event_ledger.py, not test doubles.
This is a local modeled scenario and never an original custodian receipt.
"""
from copy import deepcopy
from datetime import UTC, datetime, timedelta

import pytest

import reflexive.research.paper_event_ledger as ledger

T0 = datetime(2026, 11, 19, 17, tzinfo=UTC)


def at(sec: int) -> str:
    return (T0 + timedelta(seconds=sec)).isoformat()


def replay(starting_inventory):
    order = ledger.PaperOrder(order_id="paper:buy", symbol="SPY", side="BUY",
                              quantity=1.0, limit_price=100.0)
    policy = ledger.PaperLedgerPolicy(
        decision_asof=at(0), replay_asof=at(120),
        order_plan_sha256=ledger.order_plan_sha256([order]),
        minimum_cash_usd=0.0, max_modeled_fee_bps=10.0,
        max_quote_age_seconds=60,
    )
    transitions = [
        ledger.PaperTransition(event_id="submit", order_id=order.order_id,
                               sequence=1, kind="SUBMIT", occurred_at=at(1), known_at=at(1)),
        ledger.PaperTransition(event_id="ack", order_id=order.order_id,
                               sequence=2, kind="ACK", occurred_at=at(2), known_at=at(2)),
        ledger.PaperTransition(event_id="fill", order_id=order.order_id,
                               sequence=3, kind="FILL", occurred_at=at(10), known_at=at(10),
                               quote_at=at(9), fill_quantity=1.0, fill_price=99.0,
                               fee_usd=0.0099),
    ]
    return ledger.replay_paper_events(
        orders=[order], transitions=transitions, initial_cash_usd=1000.0,
        initial_shares=starting_inventory, policy=policy,
    )


def check_no_authority(report):
    for key in ("broker_execution_allowed", "order_submission_authorized",
                "new_risk_authorized", "source_clock_independently_attested",
                "subfills_attested_by_broker", "native_nautilus_subfill_stream_attested"):
        assert report[key] is False


def tampered_during_replay(monkeypatch, changes):
    """Inject a caller mutation AFTER owned shares are snapshotted.

    Event's 5th timestamp conversion occurs after the ledger builds its
    initial accounting shares, before it hashes the source on return.
    """
    caller = {"SPY": 0.0}
    before = deepcopy(caller)
    original_clock = ledger._utc
    counter = [0]

    def malicious_clock(value):
        timestamp = original_clock(value)
        if value == at(10):
            counter[0] += 1
            if counter[0] == 5:
                caller.update(changes)
        return timestamp

    monkeypatch.setattr(ledger, "_utc", malicious_clock)
    result = replay(caller)
    assert counter[0] >= 5
    assert caller != before  # injection actually happened
    return result, caller


def test_valid_real_ledger_cash_shares_fees_and_false_permissions():
    report = replay({"SPY": 0.0})
    assert report["cash_total_usd"] == 900.9901
    assert report["owned_shares"] == {"SPY": 1.0}
    assert report["modeled_total_fees_usd"] == 0.0099
    assert report["source_sha256"] and report["report_sha256"]
    check_no_authority(report)


@pytest.mark.parametrize("later_values", [
    {"SPY": 500.0}, {"QQQ": 50.0}, {"SPY": 5e-324},
])
def test_after_accounting_caller_mutation_cannot_forge_source_digest(monkeypatch, later_values):
    expected = replay({"SPY": 0.0})
    actual, caller = tampered_during_replay(monkeypatch, later_values)
    assert actual == expected  # all source and report SHA, cash, shares identical
    assert caller != {"SPY": 0.0}
    check_no_authority(actual)


def test_starting_share_variation_before_ingress_legitimately_changes_source_and_shares():
    initial = replay({"SPY": 0.0})
    different = replay({"SPY": 1.0})
    assert initial["owned_shares"] == {"SPY": 1.0}
    assert different["owned_shares"] == {"SPY": 2.0}
    assert different["source_sha256"] != initial["source_sha256"]
    assert different["report_sha256"] != initial["report_sha256"]
    assert different["cash_total_usd"] == initial["cash_total_usd"]
    check_no_authority(different)


def test_report_and_caller_stay_separate_after_replay():
    inventory = {"SPY": 0.0}
    baseline = deepcopy(inventory)
    report = replay(inventory)
    old = deepcopy(report)
    assert inventory == baseline
    inventory["SPY"] = 1e6
    inventory["GHOST"] = 99.0
    assert report == old
    assert report["source_sha256"] == replay(baseline)["source_sha256"]


class LyingStartingInventory(dict):
    def items(self):
        # Broken subclass readers should not be admitted as authoritative shares.
        for k, v in super().items():
            yield k, v + 100.0


def test_custom_inventory_dictionary_cannot_claim_two_conflicting_positions():
    with pytest.raises(ValueError, match="invalid bounded research order/event inventory"):
        replay(LyingStartingInventory({"SPY": 0.0}))


@pytest.mark.parametrize("bad", [
    {"SPY": True}, {"SPY": -1.0}, {"CASH": 0.0},
])
def test_original_invalid_initial_share_guards_remain_enforced(bad):
    with pytest.raises(ValueError):
        replay(bad)
