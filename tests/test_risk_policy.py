"""Policy bounds, hash stability and forged enablement."""
import pytest
from pydantic import ValidationError

from reflexive.research.risk_policy import RiskPolicyV1


def policy(**updates):
    return RiskPolicyV1(**({
        "policy_owner": "independent-risk", "max_quote_age_seconds": 60,
        "max_gross_leverage": 1.5, "max_position_concentration": .4,
        "max_scenario_cvar_loss": .05, "max_order_participation": .05,
        "max_turnover": .2, "min_cash": 50.,
    } | updates))


def test_policy_hash_stable_and_change_sensitive():
    assert policy().fingerprint() == policy().fingerprint()
    assert policy(max_turnover=.3).fingerprint() != policy().fingerprint()


@pytest.mark.parametrize("updates", [
    {"broker_execution_enabled": True}, {"max_gross_leverage": 9.},
    {"max_quote_age_seconds": -1}, {"schema_version": "rfa/risk-policy/0"},
    {"unknown_trade_authority": True},
])
def test_policy_cannot_be_escalated(updates):
    with pytest.raises(ValidationError):
        policy(**updates)
