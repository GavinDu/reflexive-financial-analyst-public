"""Atomic cost evidence presence rejects missing metadata, not real zeros."""

from __future__ import annotations

from copy import deepcopy

import pytest

from rfa.gate_cost_presence import candidate_cost_receipt_gap


@pytest.mark.parametrize("cost", [[], 0, False, True, "", "no-cost", {"rates": {}}])
def test_missing_or_nonmapping_cost_section_rejected(cost):
    proposal = {"status": "candidate", "expected_benefit": 0.5}
    before_proposal, before_cost = deepcopy(proposal), deepcopy(cost)
    assert candidate_cost_receipt_gap(proposal, cost) == "missing_tax_cost_evaluation"
    assert proposal == before_proposal and cost == before_cost


@pytest.mark.parametrize("cost", [None, {}])
def test_unconfigured_cost_section_keeps_main_no_modeled_tax_behaviour(cost):
    # main's pipeline runs without a tax/cost section; only a configured or
    # malformed section without an evaluation is a missing receipt.
    proposal = {"status": "candidate", "expected_benefit": 0.5}
    assert candidate_cost_receipt_gap(proposal, cost) is None


def test_explicit_structured_zero_receipt_is_not_absent():
    doc = {
        "evaluation": {
            "blocked_sales": [],
            "estimated_tax": 0.0,
            "estimated_trading_cost": 0.0,
            "estimated_all_in_cost": 0.0,
        }
    }
    assert candidate_cost_receipt_gap({"status": "candidate"}, doc) is None


@pytest.mark.parametrize("present_but_invalid", [None, False, "", [], {}, 0])
def test_present_evaluation_deferred_to_typed_arithmetic_gate(present_but_invalid):
    # The existing final gate rejects malformed typed evaluation/fields.
    # This presence check must not silently substitute an empty mapping.
    costs = {"evaluation": present_but_invalid}
    assert candidate_cost_receipt_gap({"status": "candidate"}, costs) is None


@pytest.mark.parametrize("status", ["not_candidate", "infeasible", None, 0, False])
def test_noncandidate_does_not_gain_authority_from_absent_costs(status):
    assert candidate_cost_receipt_gap({"status": status}, {}) is None


def test_nonmapping_proposal_is_not_a_candidate():
    assert candidate_cost_receipt_gap(None, {}) is None
    assert candidate_cost_receipt_gap("candidate", {}) is None
