"""Tests for the Bayes evidence calibrator.

Locks in: (1) the labeled Hormuz/Ukraine case stays sign-correct under the
current EVIDENCE_PARAMS, (2) the calibrator's grid search reproduces the
defaults as the winner (conservative tie-break), (3) the parameter dict
stays well-formed so evidence_for_assumption never KeyErrors.
"""
import copy

import pytest

from reflexive.bayes import calibrate
from reflexive.bayes.mispricing import EVIDENCE_PARAMS, evidence_for_assumption


@pytest.fixture(scope="module")
def labeled_state():
    return calibrate.build_labeled_state()


def test_labeled_case_sign_correct(labeled_state):
    """The load-bearing invariants: real_yield and inflation evidence
    must be positive on the Hormuz/Ukraine case, with rates dominating."""
    ry_est, _, _ = evidence_for_assumption(labeled_state, "real_yield")
    inf_est, _, _ = evidence_for_assumption(labeled_state, "inflation")
    assert ry_est > 0, f"real_yield evidence should be positive, got {ry_est}"
    assert inf_est > 0, f"inflation evidence should be positive, got {inf_est}"
    assert ry_est > inf_est, (
        "rates channel was the dominant read on this case; "
        f"real_yield {ry_est} should exceed inflation {inf_est}"
    )


def test_channel_pressure_fires(labeled_state):
    """Regression: _channel_pressure_z must actually compute (the reorg
    broke its import and it silently returned zeros)."""
    from reflexive.bayes.mispricing import _channel_pressure_z
    z = _channel_pressure_z(labeled_state)
    assert (z != 0).any(), "channel pressure is dead -- check the import"


def test_grid_search_keeps_defaults(labeled_state):
    """With one labeled case, the grid search should not move the params:
    ties break toward the current defaults."""
    ranked = calibrate.grid_search(labeled_state, verbose=False)
    _best_params, best_res, dist = ranked[0]
    assert best_res["score"] >= 5, f"best score {best_res['score']} < 5"
    assert dist == pytest.approx(0.0), (
        f"grid search moved params (dist {dist}); review before accepting"
    )


def test_params_override_path(labeled_state):
    """evidence_for_assumption honors an explicit params override."""
    alt = copy.deepcopy(EVIDENCE_PARAMS)
    alt["real_yield"]["sens"] = 0.01  # near-zero sensitivity
    est_default, _, _ = evidence_for_assumption(labeled_state, "real_yield")
    est_alt, _, _ = evidence_for_assumption(
        labeled_state, "real_yield", params=alt)
    assert abs(est_alt) < abs(est_default), (
        "params override did not change the evidence estimate"
    )


def test_evidence_params_well_formed():
    """Every assumption needs a positive sens and weights for the terms
    evidence_for_assumption actually emits."""
    for name, cfg in EVIDENCE_PARAMS.items():
        assert cfg["sens"] > 0, f"{name}: sens must be positive"
        assert isinstance(cfg["weights"], dict) and cfg["weights"], (
            f"{name}: weights must be a non-empty dict"
        )
        for term, w in cfg["weights"].items():
            assert w > 0, f"{name}/{term}: weight must be positive"


# ---------------------------------------------------------------------------
# Shock-day term (vol branch) -- the Oct-8 blind-spot fix.
# ---------------------------------------------------------------------------

def _vol_state(last_brent_ret: float):
    """Minimal price-only state with a volatility factor panel and a Brent
    series whose last-day return is `last_brent_ret`."""
    import numpy as np
    import pandas as pd

    from reflexive.core.state import MarketState

    n = 300
    idx = pd.bdate_range("2025-01-01", periods=n)
    rng = np.random.default_rng(3)
    brent = 100 * np.exp(np.cumsum(rng.standard_normal(n) * 0.01))
    brent[-1] = brent[-2] * (1 + last_brent_ret)
    close = pd.DataFrame(
        {"BZ=F": brent, "SPY": 100 * np.exp(
            np.cumsum(rng.standard_normal(n) * 0.01))},
        index=idx,
    )
    vol = pd.DataFrame(
        {
            ("SPY", "vol_z"): pd.Series(-1.0, index=idx),
            ("SPY", "vol_accel"): pd.Series(0.0, index=idx),
        },
        index=idx,
    )
    vol.columns = pd.MultiIndex.from_tuples(vol.columns)
    return MarketState(close=close, factors={"volatility": vol})


def test_shock_day_z_fires_both_directions():
    from reflexive.bayes.mispricing import _shock_day_z
    assert float(_shock_day_z(_vol_state(0.055)).iloc[-1]) == 2.0
    assert float(_shock_day_z(_vol_state(-0.06)).iloc[-1]) == 2.0
    assert float(_shock_day_z(_vol_state(0.01)).iloc[-1]) == 0.0


def test_shock_day_term_disabled_in_vol_evidence():
    """The shock-day term was DISABLED 2026-10-23: a full-history test
    (727 shock days) showed the opposite sign -- after >4% Brent days VIX
    tends to FALL. The detector (_shock_day_z) still fires (tested
    above), but the term must not enter vol evidence."""
    est_calm, _, _notes_calm = evidence_for_assumption(_vol_state(0.01), "vol")
    est_shock, _, notes_shock = evidence_for_assumption(
        _vol_state(0.055), "vol")
    titles_shock = [t for t, _, _ in notes_shock]
    assert "energy shock day" not in titles_shock
    assert est_shock == est_calm, (
        f"disabled term must not move vol evidence: {est_shock} vs {est_calm}"
    )
