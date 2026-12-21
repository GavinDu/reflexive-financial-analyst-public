"""Sandbox candidates from the 20 Dec 2026 paper batch: static check, no look-ahead, sane output."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reflexive.research.papers.sandbox import check_target
from reflexive.research.sandbox_candidates import recalibrated_var_target as rvt
from reflexive.research.sandbox_candidates import regime_gate as rg

PKG = "reflexive.research.sandbox_candidates."
CASES = [
    ("recalibrated_var_target", {"recalibrate": True}, 6),
    ("recalibrated_var_target", {"recalibrate": False}, 6),
    ("fhs_es_target", {"gaussian": False}, 6),
    ("regime_gate", {"mode": "binary", "min_train": 260, "refit_days": 40}, 6),
    ("regime_gate", {"mode": "vol_scale"}, 6),
    ("ridge_var_leadlag", {"mode": "ridge", "window": 200}, 6),
    ("ridge_var_leadlag", {"mode": "network", "window": 200}, 6),
    ("ridge_var_leadlag", {"mode": "pooled", "window": 200}, 6),
    ("es_risk_parity", {"measure": "es", "window": 250}, 6),
    ("power_law_kelly", {"min_days": 300, "var_window": 120}, 1),
    ("power_law_reversion", {"min_days": 300}, 1),
]


def _panel(k: int, n: int = 700, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    r = 0.0003 + 0.01 * rng.standard_t(5, (n, k)) / np.sqrt(5 / 3)
    idx = pd.bdate_range("2020-01-01", periods=n)
    return pd.DataFrame(
        100 * np.cumprod(1 + r, axis=0), index=idx, columns=[f"A{i}" for i in range(k)]
    )


@pytest.mark.parametrize(("module", "params", "k"), CASES)
def test_candidate_is_clean_and_point_in_time(module, params, k):
    target = PKG + module + ".weights"
    assert check_target(target) == []
    fn = __import__(PKG + module, fromlist=["weights"]).weights
    close = _panel(k)
    w = fn(close, **params)
    assert w.shape == close.shape and list(w.columns) == list(close.columns)
    assert np.isfinite(w.to_numpy()).all()
    for cut in (420, 600):
        early = fn(close.iloc[:cut], **params)
        np.testing.assert_allclose(w.iloc[:cut].to_numpy(), early.to_numpy(), atol=1e-9)


def test_norm_ppf_and_cdf_round_trip():
    p = np.array([1e-4, 0.01, 0.025, 0.5, 0.975, 0.9999])
    assert np.allclose(rvt.norm_cdf(rvt.norm_ppf(p)), p, atol=1e-8)
    assert abs(rvt.norm_ppf(np.array([0.975]))[0] - 1.959964) < 1e-5


def test_beta_ppf_uniform_case():
    assert abs(rvt.beta_ppf(0.3, 1.0, 1.0) - 0.3) < 1e-3


def test_hmm_recovers_two_volatility_states():
    rng = np.random.default_rng(3)
    n, s = 1500, np.zeros(1500, int)
    for t in range(1, n):
        s[t] = s[t - 1] if rng.random() < (0.98, 0.95)[s[t - 1]] else 1 - s[t - 1]
    x = rng.standard_normal(n) * np.where(s == 1, 0.03, 0.01)
    P, mu, sd, pi = rg.hmm2_fit(x)
    p = rg.hmm2_filter(x, P, mu, sd, pi)
    assert sd[1] > 2 * sd[0]
    assert np.mean((p > 0.5) == (s == 1)) > 0.85
