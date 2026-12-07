"""#137: research advisory must never pass invalid ES or regime evidence."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from reflexive.research.winloss import decision_gate

PROBS = pd.Series({"calm": 0.6, "stress": 0.4})
CURRENT = {"expected_return": 0.003, "es95": -0.09, "reward_to_loss": 0.8}
PROPOSAL = {"expected_return": 0.009, "es95": -0.07, "reward_to_loss": 1.5}


def _run(probs=None, current=None, proposed=None, **controls):
    return decision_gate(
        PROBS if probs is None else probs,
        CURRENT if current is None else current,
        PROPOSAL if proposed is None else proposed,
        **controls,
    )


def test_valid_research_gain_and_es_stays_advisory_only():
    current, proposed = deepcopy(CURRENT), deepcopy(PROPOSAL)
    out = _run(current=current, proposed=proposed)
    assert out["act"] is True
    assert out["research_rule_only"] is True
    assert out["broker_execution_allowed"] is False
    assert out["new_risk_authorized"] is False
    assert out["promotion_authorized"] is False
    assert current == CURRENT and proposed == PROPOSAL
    assert _run(data_ok=False)["act"] is False
    assert _run(proposed={**PROPOSAL, "es95": -0.4})["act"] is False


@pytest.mark.parametrize(
    "bad",
    [
        float("nan"),
        float("inf"),
        -float("inf"),
        "0.01",
        True,
        False,
        None,
        {},
        [],
        np.nan,
    ],
)
def test_forged_or_unmeasured_tail_risk_cannot_pass(bad):
    proposal = {**PROPOSAL, "es95": bad}
    out = _run(proposed=proposal)
    assert out["act"] is False
    assert any("ES95" in reason for reason in out["flags"])
    assert out["broker_execution_allowed"] is False


def test_missing_tail_risk_never_passes_even_when_gain_is_huge():
    proposal = {"expected_return": 1000.0, "reward_to_loss": 100.0}
    out = _run(proposed=proposal)
    assert out["act"] is False
    assert any("ES95" in reason for reason in out["flags"])


@pytest.mark.parametrize(
    "bad",
    [
        float("nan"),
        float("inf"),
        -float("inf"),
        "0.2",
        True,
        None,
    ],
)
def test_invalid_expected_return_fails_closed_without_coercion(bad):
    for section in ("current", "proposed"):
        current, proposed = deepcopy(CURRENT), deepcopy(PROPOSAL)
        (current if section == "current" else proposed)["expected_return"] = bad
        out = _run(current=current, proposed=proposed)
        assert out["act"] is False
        assert any("expected_return" in reason for reason in out["flags"])


def test_missing_expected_return_and_nan_display_ratio_keep_legacy_semantics():
    no_return = {"es95": -0.03, "reward_to_loss": 1.0}
    assert _run(proposed=no_return)["act"] is False
    with_nan_gl = {**PROPOSAL, "reward_to_loss": float("nan")}
    out = _run(proposed=with_nan_gl)
    assert out["act"] is True
    assert np.isnan(out["reward_to_loss_proposed"])


@pytest.mark.parametrize(
    "invalid",
    [
        pd.Series(dtype=float),
        pd.Series({"calm": 1.0, "stress": -0.0, "extra": 0.1}),
        pd.Series({"calm": 0.8, "stress": -0.2}),
        pd.Series({"calm": 0.8, "stress": 0.1}),
        pd.Series({"calm": np.nan, "stress": 0.4}),
        pd.Series({"calm": float("inf"), "stress": 0.4}),
        pd.Series({"calm": "0.6", "stress": "0.4"}),
        pd.Series({"calm": True, "stress": False}),
        pd.Series([0.6, 0.4], index=["calm", "calm"]),
        pd.Series([0.6, 0.4], index=[1, 2]),
    ],
)
def test_bad_regime_distribution_rejected(invalid):
    with pytest.raises(ValueError, match="regime|probabilities"):
        _run(probs=invalid)


@pytest.mark.parametrize(
    "name,bad",
    [
        ("min_confidence", float("nan")),
        ("min_confidence", True),
        ("min_confidence", 1.01),
        ("min_net_gain", -0.1),
        ("min_net_gain", "0.0"),
        ("es_budget", float("nan")),
        ("es_budget", -float("inf")),
        ("es_budget", "-0.10"),
        ("data_ok", "yes"),
        ("data_ok", 1),
    ],
)
def test_invalid_research_controls_are_rejected(name, bad):
    with pytest.raises(ValueError, match="invalid research advisory"):
        _run(**{name: bad})


def test_unknown_metric_mapping_and_nonunit_finite_probs_never_approve():
    with pytest.raises(ValueError, match="metrics"):
        _run(proposed=["not a metric mapping"])
    with pytest.raises(ValueError, match="unit mass"):
        _run(probs=pd.Series({"calm": 0.95, "stress": 0.2}))
