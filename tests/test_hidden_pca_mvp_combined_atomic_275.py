"""#275: exercise the exact rank/beta implementation through the newer MVP.

Only the market/news loader, event builder, peer grouping, and distribution
stages are isolated fixtures; PCA and OLS residuals are the real source.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_hidden_mvp_positive_kernel_atomic_263 import run

from reflexive.research.hidden import universe


def actual_factors_module():
    source = Path(__file__).resolve().parents[1] / "reflexive/research/hidden/factors.py"
    spec = importlib.util.spec_from_file_location("reflexive.research.hidden.factors", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prices(n=176):
    rng = np.random.default_rng(275)
    index = pd.bdate_range("2025-01-02", periods=n)
    independent = rng.normal(0, 0.01, (n, 3))
    return pd.DataFrame(
        (100 * np.cumprod(1 + independent, axis=0)),
        index=index, columns=["GLD", "VOO", "TLT"],
    )


def _run(monkeypatch, close, *, factor_count=2, neutral_tap=None):
    monkeypatch.setattr(universe, "ECONOMIC_FACTORS", {}, raising=False)
    return run(
        monkeypatch, [], prices_override=close, selected_assets=list(close.columns),
        selected_focus=("GLD", "VOO"), selected_n_factors=factor_count,
        factors_implementation=actual_factors_module(), neutral_tap=neutral_tap,
    )


def test_real_pca_and_rolling_beta_warmup_reach_new_mvp_without_forged_response(monkeypatch):
    close = prices()
    original = close.copy(deep=True)
    tap = []
    result = _run(monkeypatch, close, neutral_tap=tap)
    assert len(tap) == 1
    assert tap[0].shape == close.shape
    assert tap[0].iloc[:126].isna().all().all()
    assert np.isfinite(tap[0].iloc[126:].to_numpy(dtype=float)).all()
    assert result["n_events"] == 0
    assert result["synthetic"] is None
    assert result["groups"] == {}
    assert result["scenarios"] == {}
    assert not result["broker_execution_allowed"]
    assert not result["promotion_authorized"]
    pd.testing.assert_frame_equal(close, original)


def test_identical_positive_price_series_fail_before_event_library(monkeypatch):
    close = prices()
    close["VOO"] = 2.0 * close["GLD"]
    # The source price panel is valid, but two derived return columns are
    # mathematically dependent and cannot establish two independent PCs.
    tap = []
    with pytest.raises(ValueError, match="rank deficient"):
        _run(monkeypatch, close, factor_count=3, neutral_tap=tap)
    assert tap == []


def test_constant_positive_price_column_fails_before_event_library(monkeypatch):
    close = prices()
    close["TLT"] = 100.0
    tap = []
    with pytest.raises(ValueError, match="constant or unscaled"):
        _run(monkeypatch, close, factor_count=2, neutral_tap=tap)
    assert tap == []


def test_single_retained_factor_on_rank_one_prices_can_still_be_descriptive(monkeypatch):
    close = prices()
    close["VOO"] = 2.0 * close["GLD"]
    close["TLT"] = 3.0 * close["GLD"]
    tap = []
    result = _run(monkeypatch, close, factor_count=1, neutral_tap=tap)
    assert result["n_events"] == 0
    assert result["synthetic"] is None
    assert tap and tap[0].iloc[:126].isna().all().all()
