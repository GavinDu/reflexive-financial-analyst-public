"""#263: MVP must abstain without two positive, identifiable analogs.

Runs real GitHub MVP, state-distance and synthetic kernel source. Only the
unrelated factor extraction, market/event construction, grouping and density
stages use deterministic fixtures; not a full project/native-engine test.
"""
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys
import types

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.mvp import run_mvp


@dataclass
class Event:
    event_id: str
    factor_state: pd.Series
    confidence: object
    date: pd.Timestamp
    complete: bool = True
    label: str = "test"
    event_type: str = "labeled"
    source: str = "price_detector"


def record(n, state, confidence, *, complete=True):
    return Event(f"E{n}", pd.Series({"LF1": state}), confidence,
                 pd.Timestamp("2026-02-04") + pd.Timedelta(days=n), complete)


def module(name, **functions):
    result = types.ModuleType(name)
    result.__dict__.update(functions)
    return result


def run(monkeypatch, records, *, now=1.0, horizon=5, group_probe=None,
        prices_override=None, selected_assets=None, selected_focus=("GLD", "VOO"),
        selected_n_factors=1, returns_tap=None, news_override=None, raw_tap=None,
        news_auto=False, news_db_factory=None, db_news_loader=None,
        factors_implementation=None, neutral_tap=None):
    prefix = "reflexive.research.hidden"
    index = pd.bdate_range("2026-02-02", periods=15)
    prices = pd.DataFrame({"GLD": 100 + np.arange(15),
                           "VOO": 200 + np.arange(15)}, index=index)
    if prices_override is not None:
        prices = prices_override
    factors = pd.DataFrame({"LF1": np.linspace(0, 3, 15)}, index=index)
    factors.loc[index[-1], "LF1"] = now
    def extract(returns, n):
        if returns_tap is not None:
            returns_tap.append(returns.copy())
        return factors, pd.DataFrame(), pd.Series({"LF1": 1.0})
    monkeypatch.setitem(sys.modules, prefix + ".factors", module(
        prefix + ".factors",
        extract_latent_factors=extract,
        estimate_betas=lambda *a: {},
        factor_neutral_returns=lambda returns, *a: returns,
        economic_factor_returns=lambda *a: pd.DataFrame()))
    if factors_implementation is not None:
        monkeypatch.setitem(sys.modules, prefix + ".factors", factors_implementation)

    def matrix(source, assets, horizon="5d"):
        return pd.DataFrame(0.02, index=[e.event_id for e in source],
                            columns=assets, dtype=float)

    def construct_events(raw, neutral, factor_frame):
        if neutral_tap is not None:
            neutral_tap.append(neutral.copy(deep=True))
        if raw_tap is not None:
            raw_tap.extend(raw)
        return records
    monkeypatch.setitem(sys.modules, prefix + ".events", module(
        prefix + ".events", EventRecord=Event, build_event_matrix=matrix,
        complete_response=lambda e, a, horizon: e.complete,
        detect_price_shocks=lambda *a: [],
        events_from_newsdb=(db_news_loader if db_news_loader is not None else
                            (lambda *a, **kw: [])),
        make_events=construct_events))
    monkeypatch.setitem(sys.modules, prefix + ".groups", module(
        prefix + ".groups",
        group_by_signature=(group_probe if group_probe is not None else
                            (lambda mat: {} if mat.empty else {a: 0 for a in mat.columns})),
        group_coherence=lambda *a: 0))
    monkeypatch.setitem(sys.modules, prefix + ".conflicts", module(
        prefix + ".conflicts",
        asset_factor_betas=lambda *a: pd.DataFrame(),
        current_pressures=lambda *a: pd.Series(dtype=float),
        detect_conflicts=lambda *a: pd.DataFrame()))
    monkeypatch.setitem(sys.modules, prefix + ".distributions", module(
        prefix + ".distributions",
        conditional_distributions=lambda *a: pd.DataFrame({"kl": [0.0]}),
        scenario_mixture=lambda *a: {"scenarios": []}))
    monkeypatch.setitem(sys.modules, "data_loader", module(
        "data_loader", NewsDB=(news_db_factory if news_db_factory is not None else object),
        default_db_path=lambda: None))
    # Import exact tested source for the *actual* analog weighting and peers.
    path = Path(__file__).resolve().parents[1] / "reflexive/research/hidden/synthetic.py"
    spec = importlib.util.spec_from_file_location(prefix + ".synthetic", path)
    actual = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(actual)
    monkeypatch.setitem(sys.modules, prefix + ".synthetic", actual)
    return run_mvp(close=prices, assets=(["GLD", "VOO"] if selected_assets is None else selected_assets),
                   focus=selected_focus,
                   news_events=(None if news_auto else
                                ([] if news_override is None else news_override)),
                   n_factors=selected_n_factors, horizon=horizon)


def test_one_positive_and_one_zero_is_inconclusive(monkeypatch):
    result = run(monkeypatch, [record(0, 0.0, 0.7), record(1, 1.0, 0.0)])
    assert result["n_events"] == 2
    assert result["n_zero_confidence_events_excluded"] == 1
    assert result["n_positive_event_candidates"] == 1
    assert result["n_positive_comparable_analogs"] == 0
    assert result["synthetic"] is None
    assert result["scenarios"] == {} and result["kl_report"].empty
    assert result["similar_events"].empty and result["contradictory"] == {}
    assert not result["broker_execution_allowed"]
    assert not result["promotion_authorized"]


def test_two_positive_and_extreme_zero_have_identical_kernel(monkeypatch):
    positive = [record(0, 0.0, 0.7), record(1, 2.0, 0.9)]
    a = run(monkeypatch, positive)
    b = run(monkeypatch, positive + [record(2, 1e12, 0.0)])
    assert a["synthetic"] is not None and b["synthetic"] is not None
    pd.testing.assert_series_equal(a["synthetic"]["weights"],
                                   b["synthetic"]["weights"], check_exact=True)
    pd.testing.assert_series_equal(a["synthetic"]["response"],
                                   b["synthetic"]["response"], check_exact=True)
    assert a["synthetic"]["sigma"] == b["synthetic"]["sigma"]
    assert b["n_zero_confidence_events_excluded"] == 1
    assert b["n_positive_comparable_analogs"] == 2


def test_constant_positive_states_cannot_borrow_zero_event_scale(monkeypatch):
    result = run(monkeypatch, [record(0, 1.0, 0.8), record(1, 1.0, 0.7),
                               record(2, 999999.0, 0.0)])
    assert result["n_positive_event_candidates"] == 2
    assert result["n_positive_comparable_analogs"] == 0
    assert result["synthetic"] is None


def test_missing_factor_state_cannot_be_imputed_to_zero(monkeypatch):
    result = run(monkeypatch, [record(0, 0., .7), record(1, 2., .8),
                               record(2, np.nan, 0.)])
    assert result["n_zero_confidence_events_excluded"] == 0
    assert result["n_uncomparable_state_events_excluded"] == 1
    assert result["n_positive_comparable_analogs"] == 2
    assert result["synthetic"] is not None


@pytest.mark.parametrize("invalid", [None, True, False, "0.7", np.nan,
                                         np.inf, -np.inf, -.01, 1.01])
def test_invalid_comparable_confidence_refused(monkeypatch, invalid):
    with pytest.raises(ValueError, match="invalid synthetic event confidence"):
        run(monkeypatch, [record(0, 0., .7), record(1, 2., invalid)])


def test_current_unknown_factor_refused(monkeypatch):
    with pytest.raises(ValueError, match="current state is not fully observed"):
        run(monkeypatch, [record(0, 0., 1.)], now=np.nan)


def test_all_zero_confidence_is_inconclusive(monkeypatch):
    result = run(monkeypatch, [record(0, 0., 0.), record(1, 2., 0.)])
    assert result["n_zero_confidence_events_excluded"] == 2
    assert result["n_positive_comparable_analogs"] == 0
    assert result["synthetic"] is None


def test_maturity_filter_preserved_for_one_and_five_sessions(monkeypatch):
    for horizon in (1, 5):
        result = run(monkeypatch, [record(0, 0., 1.), record(1, 1., .8, complete=False),
                                   record(2, 2., 0.)], horizon=horizon)
        assert result["n_incomplete_response_events_excluded"] == 1
        assert result["n_zero_confidence_events_excluded"] == 1
        assert result["synthetic"] is None


def test_empty_event_inventory_abstains(monkeypatch):
    result = run(monkeypatch, [])
    assert result["n_events"] == 0
    assert result["synthetic"] is None and result["scenarios"] == {}
    assert result["n_positive_comparable_analogs"] == 0
