"""The Rust core and the Python reference give the same floats, not just close ones.

Evidence is fingerprinted from its floats. If the two differed in the last digit, the
same run would get one fingerprint on a computer with the extension and another on a
computer without it. All inputs here are made up.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
import sys
import tomllib
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import rfa_core
from reflexive.research import backtest, rust_core, selection_bias, stand_ins
from reflexive.research.papers import simulation
from reflexive.research.papers.intake import IdeaSpec, PaperRef
from reflexive.research.sandbox_candidates import news_sentiment

ROOT = Path(__file__).resolve().parents[1]
needs_rust = pytest.mark.skipif(not rfa_core.available(), reason="Rust core not installed")
# From 8 assets on, NumPy adds up in another order than a plain loop.
WIDTHS = (1, 3, 7, 8, 12, 40)


def same(actual, expected) -> None:
    a, b = (np.ascontiguousarray(np.asarray(x, dtype=float)) for x in (actual, expected))
    assert a.shape == b.shape
    np.testing.assert_array_equal(a, b)
    # -0.0 equals 0.0 but is written, and fingerprinted, differently.
    np.testing.assert_array_equal(np.signbit(a), np.signbit(b))


def panel(seed: int, width: int, gaps: bool):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=300)
    names = [f"T{i}" for i in range(width)]
    close = pd.DataFrame(
        100 * np.exp(rng.normal(0.0005, 0.02, (300, width)).cumsum(axis=0)), dates, names)
    if gaps:
        close = close.mask(rng.random(close.shape) < 0.04)
    weights = pd.DataFrame(
        rng.dirichlet(np.ones(width), 300) * rng.choice([-1.0, 0.0, 1.0], (300, width)),
        dates, names)
    news = pd.DataFrame(rng.normal(0, 0.1, (300, width)), dates, names)
    return close, weights, news.mask(rng.random(news.shape) < 0.1)


def by_day(frame: pd.DataFrame) -> pd.DataFrame:
    """The same numbers, laid out day after day in memory instead of name after name."""
    values = np.array(frame.to_numpy(), order="C")
    return pd.DataFrame(values, index=frame.index, columns=frame.columns, copy=False)


@pytest.mark.parametrize("width", WIDTHS)
def test_the_memory_layout_of_the_inputs_does_not_matter(width):
    close, weights, news = panel(width, width, gaps=True)
    first = simulation._python_portfolio_series(weights, close)
    for again in (simulation._python_portfolio_series(by_day(weights), by_day(close)),
                  simulation.portfolio_series(by_day(weights), by_day(close))):
        same(again[0], first[0])
        same(again[1], first[1])
    for weigh in (news_sentiment._python_weights, news_sentiment.weights):
        same(weigh(close, by_day(news)), news_sentiment._python_weights(close, news))


@needs_rust
@pytest.mark.parametrize("gaps", [False, True])
@pytest.mark.parametrize("width", WIDTHS)
def test_value_path_and_news_weights(width, gaps):
    for seed in range(5):
        close, weights, news = panel(seed, width, gaps)
        gross, turnover = simulation._python_portfolio_series(weights, close)
        for module in (simulation, rust_core):
            got = module.portfolio_series(weights, close)
            same(got[0], gross)
            same(got[1], turnover)
            same(module.holding_value(gross, turnover, 5.0),
                 simulation._python_holding_value(gross, turnover, 5.0))
        same(rust_core.max_drawdown(gross), selection_bias.max_drawdown(gross))
        for long_only in (False, True):
            for size in (1.0, 0.7):
                same(news_sentiment.weights(close, news, gross=size, long_only=long_only),
                     news_sentiment._python_weights(close, news, gross=size, long_only=long_only))


@needs_rust
@pytest.mark.parametrize("clock", ["interval_start", "interval_end"])
@pytest.mark.parametrize("width", WIDTHS)
def test_portfolio_simulator(width, clock):
    for seed in range(5):
        close, weights, _ = panel(seed, width, gaps=False)
        returns, weights = close.pct_change().fillna(0.0), weights * 0.9
        returns["CASH"], weights["CASH"] = 0.0, 0.05
        flags = pd.Series(np.random.default_rng(seed).random(300) < 0.4, returns.index)
        args = (returns, weights, 5.0, 0.03, flags, 30.0, clock)
        expected = backtest.backtest_from_returns(*args)
        actual = rust_core.backtest_from_returns(*args)
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            if isinstance(value, (pd.Series, pd.DataFrame)):
                same(actual[key], value)
            else:
                assert actual[key] == value


@needs_rust
def test_a_zero_price_is_as_infinite_as_in_python():
    dates = pd.bdate_range("2020-01-01", periods=4)
    close = pd.DataFrame({"A": [1.0, 0.0, 2.0, 2.0], "B": [0.0, 0.0, 1.0, 1.0]}, dates)
    weights = pd.DataFrame({"A": [1.0, 1.0, 1.0, 1.0], "B": [0.0, 0.0, 0.0, 0.0]}, dates)
    gross, turnover = simulation._python_portfolio_series(weights, close)
    assert np.isinf(gross).any()
    got = simulation.portfolio_series(weights, close)
    same(got[0], gross)
    same(got[1], turnover)


@needs_rust
@pytest.mark.parametrize("params", [{}, {"long_only": True}])
def test_evidence_fingerprint_does_not_depend_on_the_extension(monkeypatch, params):
    """The whole path of the daily paper run: news, weights, returns, evidence, digest."""
    tickers = [f"T{i}" for i in range(12)]
    dates = pd.bdate_range("2022-01-03", "2026-12-15")
    rng = np.random.default_rng(3)
    news = pd.DataFrame(rng.normal(0, 0.1, (len(dates), 12)), dates, tickers)
    close = simulation.synthetic_prices(dates, tickers, seed=1, news_panel=news, news_beta=0.05)
    world = simulation.SimulationWorld(
        close=close, holdings=simulation.synthetic_holdings(dates, tickers, seed=2),
        news=news, asof=date(2026, 12, 15))
    idea = IdeaSpec(
        paper=PaperRef(
            source="arxiv", paper_id="2401.00001", version="v1", title="Made-up news effect",
            published_at=datetime(2024, 1, 2, tzinfo=UTC).isoformat(),
            retrieved_at=datetime(2024, 2, 1, tzinfo=UTC).isoformat(),
            sample_end="2023-12-29", content_sha256="0" * 64),
        idea_summary="Made-up news effect", method_kind="rule",
        required_datasets=("prices", "news"), asset_universe=tuple(tickers),
        rebalance_days=1, free_parameters=2)
    cand = SimpleNamespace(
        id="made-up", params=params,
        target="reflexive.research.sandbox_candidates.news_sentiment.weights")

    def digest():
        evidence = simulation.SimulatedEvaluator(world)(cand, idea)
        return evidence.sha256(), evidence.skill_panel.model_dump_json()

    with_rust = digest()
    for module in (simulation, news_sentiment):
        monkeypatch.setattr(module, "_native", None)
    assert digest() == with_rust


def whole_numbers(width: int):
    """A panel made with whole-number draws and plain arithmetic, the same on every chip."""
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2024-01-02", periods=500)
    names = [f"T{i}" for i in range(width)]
    moves = rng.integers(-300, 310, (500, width)) / 10_000
    close = pd.DataFrame(100.0 * np.cumprod(1.0 + moves, axis=0), dates, names)
    news = pd.DataFrame(rng.integers(-1000, 1001, (500, width)) / 3_000, dates, names)
    return close, news


@pytest.mark.parametrize("rust", [False, pytest.param(True, marks=needs_rust)])
@pytest.mark.parametrize(("long_only", "expected"), [
    (False, "204b26333a931675ca06be6cf3943f17136ed22718adbb7c3c6ba2425a251908"),
    (True, "5dede79221e665c58e7884c3bae3dcbff0ee971f28d29f15ca9fd0c163eec110"),
])
def test_the_floats_are_those_behind_the_fingerprints_on_file(
        monkeypatch, rust, long_only, expected):
    """Worked out with the pandas code and the pandas version (3.0.5) of the stored runs.

    A new pandas, NumPy, chip or Rust build must not move them.
    """
    if not rust:
        for module in (simulation, news_sentiment):
            monkeypatch.setattr(module, "_native", None)
    digest = hashlib.sha256()
    for width in (5, 12, 40):
        close, news = whole_numbers(width)
        weights = news_sentiment.weights(close, news, long_only=long_only)
        gross, turnover = simulation.portfolio_series(weights, close)
        value = simulation.holding_value(gross, turnover, 5.0)
        exposure = stand_ins.baseline_exposure(weights, tolerance=0.0)
        for part in (weights, gross, turnover, value, exposure):
            digest.update(np.ascontiguousarray(np.asarray(part, dtype=float)).tobytes())
    assert digest.hexdigest() == expected


def test_every_place_names_the_same_core_version():
    versions = {
        str(path.relative_to(ROOT)): tomllib.loads(path.read_text(encoding="utf-8"))
        for path in sorted((ROOT / "crates").glob("rfa-*/*.toml"))
    }
    found = {name: doc.get("package", doc.get("project"))["version"]
             for name, doc in versions.items()}
    assert len(found) == 4
    assert set(found.values()) == {rfa_core.CORE_VERSION}
    lock = (ROOT / "crates/Cargo.lock").read_text(encoding="utf-8")
    assert set(re.findall(r'name = "rfa-\w+"\nversion = "([^"]+)"', lock)) == {
        rfa_core.CORE_VERSION}


@pytest.mark.parametrize(("module", "message"), [
    ("__version__ = '0.0.1'", "is version 0.0.1 and this code needs"),
    ("", "is version 0.1.0 and this code needs"),  # builds from before the version was named
    ("import no_such_module_for_this_test", "No module named 'no_such_module_for_this_test'"),
])
def test_a_wrong_or_broken_build_stops_instead_of_falling_back(tmp_path, module, message):
    (tmp_path / "rfa_core_native.py").write_text(module, encoding="utf-8")
    code = f"import sys; sys.path[:0] = [{str(tmp_path)!r}, {str(ROOT)!r}]; import rfa_core"
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode != 0
    assert message in done.stderr
