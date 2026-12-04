"""Wrong-type inputs must retain the existing fail-closed risk and order outcomes."""

import pytest
from pydantic import model_validator
from test_final_target_risk import fixture as final_fixture
from test_final_target_risk import screen as final_screen
from test_gate_integration_atomic import fixture
from test_independent_risk_guard import E, P
from test_orders_inventory_canonical_atomic_180 import _optimistic_gate

from reflexive.research import final_target_risk, independent_risk_guard
from rfa import execution_gate, gate, orders


@pytest.mark.parametrize(("parser", "bad_type", "bad_value"), [
    (final_target_risk._time, 123, "not-a-clock"),
    (independent_risk_guard._time, None, "not-a-clock"),
    (independent_risk_guard._finite, True, float("inf")),
    (gate._time, [], "not-a-clock"),
])
def test_private_type_and_value_errors_are_distinct(parser, bad_type, bad_value):
    with pytest.raises(TypeError):
        parser(bad_type)
    with pytest.raises(ValueError):
        parser(bad_value)


@pytest.mark.parametrize(("changes", "reason"), [
    ({"policy": {}}, "invalid_final_target_policy"),
    ({"decision_asof": 123}, "invalid_final_target_inputs"),
    ({"quotes": {"SPY": {"price": 100.0, "observed_at": None}}},
     "invalid_or_missing_quote"),
])
def test_final_target_wrong_types_are_non_authorizing(changes, reason):
    result = final_screen(**changes)
    assert reason in result["reason_codes"]
    assert result["numeric_screen_passed"] is False
    assert result["new_risk_authorized"] is False
    assert result["broker_execution_allowed"] is False


@pytest.mark.parametrize("changes", [
    {"now": 123},
    {"evidence": []},
    {"policy": []},
    {"evidence": E | {"gross_leverage": True}},
])
def test_independent_wrong_types_are_non_authorizing(changes):
    args = {"evidence": E, "policy": P, "now": "2026-11-12T12:00:30Z"}
    args.update(changes)
    result = independent_risk_guard.screen_new_risk(**args)
    assert "missing_or_invalid_independent_risk_evidence" in result["reason_codes"]
    assert result["numeric_screen_passed"] is False
    assert result["new_risk_authorized"] is False
    assert result["broker_execution_allowed"] is False


@pytest.mark.parametrize("change", [
    lambda d: d.update(asof=123),
    lambda d: d["book"].update(positions="not-a-list"),
])
def test_gate_type_errors_never_authorize_orders(change):
    doc = fixture()
    change(doc)
    result = gate.apply(doc)["gate"]
    assert "missing_or_invalid_final_target_evidence" in result["reason_codes"]
    assert result["research_risk_screen_passed"] is False
    assert result["act"] is False
    assert result["new_risk_authorized"] is False
    assert result["broker_execution_allowed"] is False
    plan = orders.apply(doc)["order_plan"]
    assert plan["orders"] == []
    assert plan["order_submission_authorized"] is False


@pytest.mark.parametrize(("change", "reason"), [
    (lambda d: d["book"]["positions"].append("not-a-position"),
     "invalid_or_unreconciled_portfolio_snapshot"),
    (lambda d: d["policy"].update(execution="not-a-mapping"),
     "missing_or_invalid_execution_policy"),
    (lambda d: d.update(open_orders=["not-an-order"]),
     "malformed_existing_open_order"),
])
def test_direct_planner_wrong_types_fail_even_with_optimistic_gate(
    monkeypatch, change, reason,
):
    _optimistic_gate(monkeypatch)
    doc = fixture()
    change(doc)
    result = orders.apply(doc)
    plan = result["order_plan"]
    assert plan["reason_code"] == reason
    assert plan["status"] == "not_ready"
    assert plan["orders"] == []
    assert plan["order_submission_authorized"] is False
    assert plan["new_risk_authorized"] is False
    assert result["broker_execution_allowed"] is False


def test_last_hop_wrong_order_types_preserve_unknown_reservations():
    doc = orders.apply(fixture())
    doc["open_orders"] = ["not-an-order"]
    doc["order_plan"]["orders"] = ["not-an-order"]
    result = execution_gate.apply(doc)["execution_gate"]
    assert "malformed_existing_open_order_inventory" in result["reason_codes"]
    assert "malformed_order" in result["reason_codes"]
    assert result["pending_buy_reserved_notional"] is None
    assert result["pending_sell_reserved_quantity"] is None
    assert result["available_uncommitted_cash"] == 0
    assert result["paper_plan_valid"] is False
    assert result["new_risk_authorized"] is False
    assert result["broker_execution_allowed"] is False
    assert result["order_submission_authorized"] is False


def test_pydantic_validator_type_error_is_non_authorizing(monkeypatch):
    # Pydantic v2 does not wrap TypeError from a model validator in ValidationError.
    # Build the original policy before installing an actual compiled faulting validator.
    inputs = final_fixture()
    original = inputs["policy"]
    assert final_target_risk.assess_final_target(**inputs)["numeric_screen_passed"]
    calls = []

    class FaultingPolicy(final_target_risk.FinalTargetRiskPolicy):
        @model_validator(mode="after")
        def injected_validator(self):
            calls.append("validator")
            raise TypeError("injected validator failure")

    with pytest.raises(TypeError, match="injected validator failure"):
        FaultingPolicy.model_validate(original.model_dump())

    assert calls == ["validator"]
    calls.clear()
    monkeypatch.setattr(
        final_target_risk.FinalTargetRiskPolicy,
        "__pydantic_validator__",
        FaultingPolicy.__pydantic_validator__,
    )
    # Do not call a fixture factory after injecting the validator: its default
    # policy construction would fail before entering the public API.
    result = final_target_risk.assess_final_target(**inputs)
    assert calls == ["validator"]
    assert "invalid_final_target_policy" in result["reason_codes"]
    assert result["numeric_screen_passed"] is False
    assert result["new_risk_authorized"] is False
    assert result["broker_execution_allowed"] is False
    assert result["scenario_source_truth_attested"] is False
    assert result["quote_source_truth_attested"] is False
