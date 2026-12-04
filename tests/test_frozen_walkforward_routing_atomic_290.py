"""#290: opt-in actual walkforward must request true fold-frozen factor basis."""
from __future__ import annotations

import sys
import types

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.walkforward import walk_forward_event_score


def _prices(n=350, aware=True):
    rng = np.random.default_rng(291)
    dates = pd.bdate_range("2025-01-02", periods=n, tz="UTC" if aware else None)
    x = rng.normal(0, .005, (n, 3))
    return pd.DataFrame(100 * np.cumprod(1 + x, axis=0),
                        index=dates, columns=["GLD", "VOO", "TLT"])


def _inject(monkeypatch, *, fold_tracker=None, legacy_tracker=None):
    prefix = "reflexive.research.hidden"
    def factors(r, n_factors):
        if legacy_tracker is not None:
            legacy_tracker.append(len(r))
        scores = pd.DataFrame(np.arange(len(r)), index=r.index, columns=["LF1"])
        return scores, pd.DataFrame(), pd.Series({"LF1": 1.0})
    factor = types.ModuleType(prefix + ".factors")
    factor.extract_latent_factors = factors
    factor.estimate_betas = lambda r, fac: {}
    factor.factor_neutral_returns = lambda r, betas, fac, n_factors=1: r
    monkeypatch.setitem(sys.modules, prefix + ".factors", factor)
    ev = types.ModuleType(prefix + ".events")
    ev.detect_price_shocks = lambda *a, **k: []
    ev.events_from_newsdb = lambda *a, **k: []
    ev.complete_response = lambda *a, **k: True
    ev.make_events = lambda raw, neutral, factors: []
    monkeypatch.setitem(sys.modules, prefix + ".events", ev)
    syn = types.ModuleType(prefix + ".synthetic")
    syn.synthetic_event = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, prefix + ".synthetic", syn)
    foldmod = types.ModuleType(prefix + ".fold_factors")
    def project(r, *, decision_asof, n_factors, label_horizon_sessions):
        if fold_tracker is not None:
            fold_tracker.append((r.copy(), decision_asof, n_factors, label_horizon_sessions))
        data = pd.DataFrame(np.linspace(0, 1, len(r)), index=r.index, columns=["LF1"])
        return types.SimpleNamespace(scores=data)
    foldmod.fit_frozen_asof_fold = project
    monkeypatch.setitem(sys.modules, prefix + ".fold_factors", foldmod)


def _run(source, **kwargs):
    return walk_forward_event_score(
        source, "GLD", horizon=5, step=63, n_factors=1,
        min_events=8, min_assets=3, news_db=None, **kwargs)


def test_train_frozen_mode_routes_actual_fold_through_source_clock(monkeypatch):
    history = _prices()
    original = history.copy(deep=True)
    captured, legacy = [], []
    _inject(monkeypatch, fold_tracker=captured, legacy_tracker=legacy)
    result = _run(history, factor_basis="train_frozen")
    assert len(captured) == 1
    source, cutoff, n_factors, horizon = captured[0]
    assert cutoff == history.index[320]
    assert source.index[-1] == cutoff
    assert source.index[0] == history.index[1]
    assert horizon == 5 and n_factors == 1
    assert np.isfinite(source.to_numpy()).all()
    assert legacy == []  # never invoke the older fit in this mode
    assert result.empty and result["date"].dtype.tz is not None
    pd.testing.assert_frame_equal(history, original)


def test_legacy_mode_is_explicitly_separate_and_never_invokes_frozen_fit(monkeypatch):
    captured, legacy = [], []
    _inject(monkeypatch, fold_tracker=captured, legacy_tracker=legacy)
    _run(_prices(), factor_basis="retrospective")
    assert captured == [] and legacy == [320]


@pytest.mark.parametrize("mode", [None, True, 1, "frozen", "invalid"])
def test_unrecognized_or_coercive_basis_modes_fail_closed(monkeypatch, mode):
    _inject(monkeypatch)
    with pytest.raises(ValueError, match="factor basis mode"):
        _run(_prices(), factor_basis=mode)


def test_frozen_mode_refuses_naive_calendar_instead_of_inventing_utc_receipt(monkeypatch):
    captured = []
    _inject(monkeypatch, fold_tracker=captured)
    with pytest.raises(ValueError, match="timezone-aware source bars"):
        _run(_prices(aware=False), factor_basis="train_frozen")
    assert captured == []


def test_future_source_price_shock_does_not_rewrite_earlier_fold_input(monkeypatch):
    original = _prices(410)
    later = original.copy(deep=True)
    later.loc[later.index[350]:, "GLD"] *= 1.4
    first, second = [], []
    _inject(monkeypatch, fold_tracker=first)
    _run(original, factor_basis="train_frozen")
    _inject(monkeypatch, fold_tracker=second)
    _run(later, factor_basis="train_frozen")
    assert len(first) == len(second) >= 2
    pd.testing.assert_frame_equal(first[0][0], second[0][0], check_exact=True)
    assert first[0][1] == second[0][1]
    assert not first[-1][0].equals(second[-1][0])


def test_bad_derived_source_ratio_denied_before_fold_pca(monkeypatch):
    data = _prices()
    data.iloc[200, 0] = 1e-320
    seen = []
    _inject(monkeypatch, fold_tracker=seen)
    with pytest.raises(ValueError, match="nonfinite observed derived returns"):
        _run(data, factor_basis="train_frozen")
    assert seen == []
