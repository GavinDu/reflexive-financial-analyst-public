"""Adversarial contract tests for the independent deny-only broker boundary."""
import pytest

from reflexive.research.broker_boundary import (
    BrokerWriteDenied,
    DecisionState,
    authorize_broker_write,
    submit_broker_order,
)


@pytest.mark.parametrize("state", list(DecisionState))
def test_forged_decision_state_never_grants_broker_write(state):
    forged = {
        "decision_state": state.value,
        "approved": True,
        "broker_execution_allowed": True,
        "paper_release": {"paper_release_eligible": True},
        "order_plan": {"orders": [{"side": "BUY", "quantity": 1}]},
    }
    with pytest.raises(BrokerWriteDenied, match="live_broker_writes_not_authorized"):
        authorize_broker_write(forged, approval={"human_approved": True},
                               policy={"live_trading_enabled": True},
                               verification_key=object())


def test_direct_adapter_bypass_is_denied():
    with pytest.raises(BrokerWriteDenied):
        submit_broker_order(symbol="SPY", side="BUY", quantity=100)


def test_untyped_and_malformed_inputs_are_denied():
    for proposal in (None, {}, [], "approved", 1):
        with pytest.raises(BrokerWriteDenied):
            authorize_broker_write(proposal)
