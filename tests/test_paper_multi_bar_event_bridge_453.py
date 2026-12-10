"""#453: actual causal source + fill model + funded ledger integration."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

import reflexive.research.paper_multi_bar_event_bridge as paper_bridge
from reflexive.research.paper_bar_source_windows import ModeledBarReceipt
from reflexive.research.paper_event_ledger import (
    PaperLedgerPolicy,
    PaperOrder,
    order_plan_sha256,
)
from reflexive.research.paper_fills import FillAssumptions
from reflexive.research.paper_multi_bar_event_bridge import (
    replay_multi_modeled_bar_fills,
)


def order(*, side="BUY", quantity=300.0):
    return PaperOrder(order_id="quant:453", symbol="SPY", side=side,
                      quantity=quantity, limit_price=101.0 if side == "BUY" else 98.0)


def bar(i=0, *, halted=False, volume=10000.0):
    start = datetime(2026, 11, 19, 12 + i*2, tzinfo=UTC)
    return ModeledBarReceipt(
        symbol="SPY", source_id=f"spy-bar-{i}",
        start_at=start.isoformat(),
        end_at=(start + timedelta(seconds=45)).isoformat(),
        first_available_at=(start + timedelta(seconds=46)).isoformat(),
        quote_at=(start - timedelta(seconds=20)).isoformat(),
        quote_first_available_at=(start - timedelta(seconds=10)).isoformat(),
        halted=halted, bid=99.9, ask=100.1,
        volume=volume, volatility=.01,
    )


def policy(ticket=None, *, fee=100.0, age=120, cutoff="2026-11-19T19:00:00Z"):
    ticket = ticket or order()
    return PaperLedgerPolicy(
        decision_asof="2026-11-19T10:00:00Z",
        replay_asof=cutoff, order_plan_sha256=order_plan_sha256([ticket]),
        minimum_cash_usd=100.0,
        max_modeled_fee_bps=fee, max_quote_age_seconds=age,
        sell_proceeds_reuse_delay_seconds=3600,
    )


def replay(*, ticket=None, bars=None, funded=50000.0, inventory=None,
           assumptions=None, config=None, request=None, cancel=None, lot_size=1.0):
    ticket = ticket or order()
    return replay_multi_modeled_bar_fills(
        order=ticket, bars=[bar(0), bar(1)] if bars is None else bars,
        submitted_at="2026-11-19T11:00:00Z",
        assumptions=assumptions or FillAssumptions(),
        policy=config or policy(ticket), initial_cash_usd=funded,
        initial_shares={} if inventory is None else inventory,
        cancellation_requested_at=request, cancellation_at=cancel,
        lot_size=lot_size,
    )


def test_two_observed_bars_reconcile_partial_then_full_fills_and_fees():
    original = [bar(0), bar(1)]
    untouched = deepcopy(original)
    result = replay(bars=original)
    ledger = result["funded_paper_replay"]
    assert ledger["orders"]["quant:453"]["status"] == "FILLED"
    assert ledger["orders"]["quant:453"]["filled"] == 300.0
    assert ledger["owned_shares"]["SPY"] == 300.0
    assert ledger["cash_reserved_usd"] == 0.0
    assert [f["quantity"] for f in ledger["fills"]] == [200.0, 100.0]
    assert len(result["modeled_transitions"]) == 4
    assert [r["kind"] for r in result["modeled_transitions"]] == [
        "SUBMIT", "ACK", "PARTIAL_FILL", "FILL"]
    assert [x["status"] for x in result["source_bar_model_results"]] == [
        "paper_simulated_partial", "paper_simulated_full"]
    assert ledger["modeled_total_fees_usd"] == pytest.approx(sum(
        x["commission"] for x in result["source_bar_model_results"]))
    assert ledger["cash_total_usd"] == pytest.approx(
        50000 - sum(f["quantity"]*f["price"]+f["modeled_fee_usd"]
                    for f in ledger["fills"]))
    assert original == untouched
    assert result["report_sha256"] == replay(bars=original)["report_sha256"]
    for field in ("broker_execution_allowed", "promotion_authorized",
                  "original_broker_ack_or_fill_attested", "source_vendor_attested",
                  "paper_orders_executed", "native_nautilus_subfill_stream_attested"):
        assert result[field] is False


def test_replay_pins_caller_owned_order_policy_assumptions_inventory_and_bars(
    monkeypatch,
):
    ticket = order()
    config = policy(ticket)
    assumptions = FillAssumptions()
    bars = [bar(0)]
    inventory = {"SPY": 0.0}
    original_plan = paper_bridge.plan_causal_bar_windows

    def mutate_caller_inputs_after_planning(source_bars, **kwargs):
        planned = original_plan(source_bars, **kwargs)
        object.__setattr__(ticket, "quantity", 999.0)
        object.__setattr__(config, "max_modeled_fee_bps", 0.0)
        object.__setattr__(assumptions, "max_quote_age_seconds", 0)
        object.__setattr__(bars[0], "ask", 500.0)
        inventory["SPY"] = 999.0
        return planned

    monkeypatch.setattr(
        paper_bridge, "plan_causal_bar_windows", mutate_caller_inputs_after_planning
    )
    result = paper_bridge.replay_multi_modeled_bar_fills(
        order=ticket,
        bars=bars,
        submitted_at="2026-11-19T11:00:00Z",
        assumptions=assumptions,
        policy=config,
        initial_cash_usd=50000.0,
        initial_shares=inventory,
    )

    ledger = result["funded_paper_replay"]
    assert ledger["orders"]["quant:453"]["filled"] == 200.0
    assert ledger["owned_shares"]["SPY"] == 200.0
    assert result["source_bar_model_results"][0]["status"] == "paper_simulated_partial"
    assert ticket.quantity == 999.0
    assert config.max_modeled_fee_bps == 0.0
    assert assumptions.max_quote_age_seconds == 0
    assert bars[0].ask == 500.0
    assert inventory["SPY"] == 999.0


def test_first_partial_then_halted_bar_retains_exact_cash_reservation():
    result = replay(bars=[bar(0), bar(1, halted=True)])
    ledger = result["funded_paper_replay"]
    assert ledger["orders"]["quant:453"]["status"] == "PARTIALLY_FILLED"
    assert ledger["cash_reserved_usd"] == pytest.approx(100*101*1.01)
    assert ledger["owned_shares"]["SPY"] == 200
    assert result["source_bar_model_results"][1]["status"] == "halted_no_fill"
    assert len(ledger["fills"]) == 1


def test_cancel_request_while_bar_in_flight_does_not_erase_pre_ack_partial():
    result = replay(request="2026-11-19T12:00:30Z", cancel="2026-11-19T13:00:00Z")
    ledger = result["funded_paper_replay"]
    assert ledger["orders"]["quant:453"]["status"] == "CANCELED"
    assert ledger["owned_shares"]["SPY"] == 200
    assert ledger["cash_reserved_usd"] == 0
    assert len(ledger["fills"]) == 1
    assert [e["kind"] for e in result["modeled_transitions"]] == [
        "SUBMIT", "ACK", "PARTIAL_FILL", "CANCEL"]
    assert result["source_bar_model_results"][1]["status"] == "canceled_before_receipt"
    assert result["modeled_cancel_ack_source_attested"] is False


def test_effective_cancel_before_first_bar_receipt_produces_no_fake_fill():
    result = replay(request="2026-11-19T12:00:20Z", cancel="2026-11-19T12:00:30Z")
    assert result["funded_paper_replay"]["orders"]["quant:453"]["status"] == "CANCELED"
    assert result["funded_paper_replay"]["fills"] == []
    assert len(result["modeled_transitions"]) == 3


def test_effective_cancel_of_already_filled_order_refuses_false_ack():
    with pytest.raises(ValueError, match="cancel.*full fill"):
        replay(request="2026-11-19T14:30:00Z", cancel="2026-11-19T15:00:00Z")


def test_no_marketable_bar_preserves_unfilled_funded_order_without_fake_fill():
    ticket = order(quantity=300.0)
    quote = replace(bar(0), ask=103.0)
    result = replay(bars=[quote, replace(bar(1), ask=103.0)])
    assert result["funded_paper_replay"]["fills"] == []
    assert result["funded_paper_replay"]["orders"][ticket.order_id]["status"] == "ACKNOWLEDGED"
    assert result["funded_paper_replay"]["cash_reserved_usd"] == pytest.approx(300*101*1.01)
    assert all(r["status"] == "blocked" for r in result["source_bar_model_results"])


def test_ledger_enforces_buy_funding_not_just_source_fill_price():
    with pytest.raises(ValueError, match="insufficient uncommitted cash"):
        replay(funded=10000.0)


def test_sell_lots_and_owned_reservations_reconcile_two_bars():
    ticket = order(side="SELL")
    result = replay(ticket=ticket, funded=200.0, inventory={"SPY": 300.0})
    ledger = result["funded_paper_replay"]
    assert ledger["orders"][ticket.order_id]["status"] == "FILLED"
    assert ledger["owned_shares"]["SPY"] == 0.0
    assert ledger["modeled_total_fees_usd"] > 0
    assert ledger["subfills_attested_by_broker"] is False


def test_ledger_denies_unowned_short_even_if_bar_has_liquidity():
    ticket = order(side="SELL")
    with pytest.raises(ValueError, match="insufficient free owned shares"):
        replay(ticket=ticket, inventory={"SPY": 100.0})


def test_missing_source_session_identity_is_not_silently_skipped():
    with pytest.raises(ValueError, match="duplicate source bar"):
        replay(bars=[bar(0), replace(bar(1), source_id=bar(0).source_id)])


def test_late_first_known_bar_receipt_refuses_retroactive_next_bar_fill():
    with pytest.raises(ValueError, match="previous paper receipt not known"):
        replay(bars=[replace(bar(0), first_available_at="2026-11-19T14:00:01Z"), bar(1)])


def test_quote_age_model_must_match_ledger_policy():
    with pytest.raises(ValueError, match="quote-age policy differ"):
        replay(assumptions=FillAssumptions(max_quote_age_seconds=121))


def test_model_commission_ceiling_must_be_covered_by_ledger():
    with pytest.raises(ValueError, match="commission exceeds"):
        replay(assumptions=FillAssumptions(commission_bps=120.0))


def test_forged_order_plan_fingerprint_fails_closed():
    other = order(quantity=200.0)
    with pytest.raises(ValueError, match="pinned ledger order plan"):
        replay(config=policy(other))


def test_missing_or_stale_source_quote_bar_blocks_unwitnessed_fill():
    stale=replace(bar(0), quote_at="2026-11-19T11:55:00Z",
                  quote_first_available_at="2026-11-19T11:55:10Z")
    with pytest.raises(ValueError, match="source-age"):
        replay(bars=[stale])


def test_no_source_bar_in_replay_future_can_create_ledger_receipt():
    with pytest.raises(ValueError, match="future bar"):
        replay(config=policy(cutoff="2026-11-19T14:00:00Z"))


def test_cancel_request_without_ack_does_not_imply_effective_cancellation():
    with pytest.raises(ValueError, match="effective cancel ack"):
        replay(request="2026-11-19T12:00:30Z")


def test_order_with_multiple_source_bars_preserves_per_fragment_fees():
    result = replay(bars=[bar(0, volume=5000.0),
                          bar(1, volume=5000.0), bar(2, volume=5000.0)])
    ledger = result["funded_paper_replay"]
    assert [f["quantity"] for f in ledger["fills"]] == [100.0, 100.0, 100.0]
    assert ledger["orders"]["quant:453"]["status"] == "FILLED"
    assert len(ledger["fills"]) == 3
    assert ledger["modeled_total_fees_usd"] == pytest.approx(sum(
        f["modeled_fee_usd"] for f in ledger["fills"]))


def test_halted_only_bars_are_not_modeled_fills_or_broker_receipts():
    result = replay(bars=[bar(0, halted=True), bar(1, halted=True)],
                    request="2026-11-19T15:00:00Z", cancel="2026-11-19T16:00:00Z")
    assert result["funded_paper_replay"]["orders"]["quant:453"]["status"] == "CANCELED"
    assert result["funded_paper_replay"]["fills"] == []
    assert result["broker_execution_allowed"] is False


def test_same_modeled_fills_with_distinct_valid_lot_policies_get_distinct_shas():
    one = replay(lot_size=1.0)
    two = replay(lot_size=2.0)
    assert one["funded_paper_replay"]["fills"] == two["funded_paper_replay"]["fills"]
    assert one["source_window_sha256"] == two["source_window_sha256"]
    assert one["lot_size_model"] == 1.0
    assert two["lot_size_model"] == 2.0
    assert one["report_sha256"] != two["report_sha256"]


@pytest.mark.parametrize("lot", [0, -1, float("nan"), float("inf"), 10**1000])
def test_invalid_lot_policy_fails_even_if_source_bars_halted(lot):
    with pytest.raises(ValueError, match="lot-size"):
        replay(bars=[bar(0, halted=True)], lot_size=lot)


@pytest.mark.parametrize("lot", [True, "1", None])
def test_coercive_lot_policy_is_not_accepted_even_when_halted(lot):
    with pytest.raises(TypeError, match="typed modeled"):
        replay(bars=[bar(0, halted=True)], lot_size=lot)


def test_retroactive_bar_end_fill_explicitly_does_not_attest_causal_tradability():
    report = replay()
    assert report["bar_end_fills_are_retrospective_counterfactuals"] is True
    assert report["tradable_execution_timing_verified"] is False
    assert report["paper_orders_executed"] is False
    assert report["funded_paper_replay"]["subfills_attested_by_broker"] is False


def test_price_source_revision_changes_report_sha_without_mutating_other_inputs():
    original = [bar(0), bar(1)]
    modified = [replace(original[0], ask=100.2), original[1]]
    a, b = replay(bars=original), replay(bars=modified)
    assert a["source_window_sha256"] != b["source_window_sha256"]
    assert a["report_sha256"] != b["report_sha256"]
    assert original[0].ask == 100.1


def test_quote_first_available_after_open_is_not_first_known_prebar():
    # The actual source schema rejects a future-known quote during construction.
    with pytest.raises(ValueError, match="availability out of order"):
        replace(bar(0), quote_first_available_at="2026-11-19T12:00:01Z")


def test_halted_bar_does_not_mint_unauthorized_synthetic_fills():
    result = replay(bars=[bar(0, halted=True)])
    assert result["funded_paper_replay"]["fills"] == []
    assert len(result["modeled_transitions"]) == 2
    assert result["paper_orders_executed"] is False


def test_witnessed_model_only_event_ids_are_stable_unique_and_bounded():
    result = replay()
    ids = [r["event_id"] for r in result["modeled_transitions"]]
    assert len(ids) == len(set(ids))
    assert all(len(eid) <= 128 for eid in ids)
    assert ids == [r["event_id"] for r in replay()["modeled_transitions"]]


def test_funded_sell_cash_is_not_falsely_settled_before_delay():
    ticket = order(side="SELL")
    cfg = policy(ticket, cutoff="2026-11-19T14:02:00Z")
    result = replay(ticket=ticket, funded=200.0, inventory={"SPY": 300.0},
                    config=cfg)
    ledger = result["funded_paper_replay"]
    assert ledger["orders"][ticket.order_id]["status"] == "FILLED"
    assert ledger["modeled_sale_settlement_pending_count"] == 1
    assert ledger["cash_unsettled_modeled_usd"] > 0
    assert ledger["cash_uncommitted_usd"] < ledger["cash_total_usd"]
    assert ledger["cash_settlement_venue_calendar_verified"] is False


def test_fee_policy_applied_to_each_partial_not_one_combined_ticket_fee():
    assumption = FillAssumptions(commission_bps=100.0)
    result = replay(assumptions=assumption)
    ledger = result["funded_paper_replay"]
    assert len(ledger["fills"]) == 2
    assert ledger["modeled_total_fees_usd"] == pytest.approx(
        sum(f["modeled_fee_usd"] for f in ledger["fills"]))
    assert all(f["modeled_fee_usd"] > 0 for f in ledger["fills"])
    assert result["assumptions"]["commission_bps"] == 100.0
    assert ledger["subfills_attested_by_broker"] is False


def test_canonical_ledger_rejects_forged_second_modeled_fill_fee():
    # The final bridge never bypasses the actual ledger's policy ceiling.
    ticket = order()
    cfg = policy(ticket, fee=0.0)
    with pytest.raises(ValueError, match="commission exceeds"):
        replay(config=cfg)


def test_source_duplicated_bar_volume_cannot_double_count_participation():
    first = bar(0)
    with pytest.raises(ValueError, match="duplicate source bar"):
        replay(bars=[first, replace(bar(1), source_id=first.source_id)])


def test_valid_one_bar_full_fill_reconciles_without_second_bar():
    ticket = order(quantity=100.0)
    result = replay(ticket=ticket, bars=[bar(0)])
    ledger = result["funded_paper_replay"]
    assert ledger["orders"][ticket.order_id]["status"] == "FILLED"
    assert len(ledger["fills"]) == 1
    assert [e["kind"] for e in result["modeled_transitions"]] == [
        "SUBMIT", "ACK", "FILL"]
    assert result["paper_orders_executed"] is False


def test_cancellation_time_in_bar_without_known_result_blocks_incomplete_source():
    result = replay(
        bars=[bar(0), bar(1)],
        request="2026-11-19T11:30:00Z",
        cancel="2026-11-19T12:00:20Z",
    )
    assert result["funded_paper_replay"]["fills"] == []
    assert result["funded_paper_replay"]["orders"]["quant:453"]["status"] == "CANCELED"
    assert result["source_bar_model_results"][0]["status"] == "canceled_before_receipt"


def test_excess_source_bar_count_fails_without_creating_fills():
    # The source planner has a bounded maximum of 252 observed windows.
    data = [bar(0)] * 253
    with pytest.raises(ValueError, match="bounded paper source-bar schedule"):
        replay(bars=data)


def test_source_first_known_future_of_replay_cutoff_is_rejected():
    future = replace(bar(0), first_available_at="2026-11-19T20:00:00Z")
    with pytest.raises(ValueError, match="future bar"):
        replay(bars=[future])


def test_fractional_lots_do_not_fail_on_cumulative_binary_float_drift():
    ticket = order(quantity=0.3)
    results = replay(
        ticket=ticket, lot_size=0.1,
        bars=[bar(0, volume=5.0), bar(1, volume=5.0), bar(2, volume=5.0)],
    )
    ledger = results["funded_paper_replay"]
    assert ledger["orders"][ticket.order_id]["status"] == "FILLED"
    assert ledger["orders"][ticket.order_id]["filled"] == 0.3
    assert ledger["orders"][ticket.order_id]["remaining"] == 0.0
    assert [f["quantity"] for f in ledger["fills"]] == [0.1, 0.1, 0.1]
    assert ledger["broker_execution_allowed"] is False
