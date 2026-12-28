"""The Rust core and the Python reference give the same floats, not just close ones.

Evidence is fingerprinted from its floats. If the last digit moved, a rerun of a stored
verdict would get another fingerprint than the one on file. All inputs here are made up.
"""

from __future__ import annotations

import hashlib
import math
import re
import shutil
import subprocess
import sys
import tomllib
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import python_reference as reference

import rfa_core
from reflexive.research import backtest, risk, selection_bias, skill_checks, stand_ins
from reflexive.research.final_target_risk import FinalTargetRiskPolicy
from reflexive.research.papers import simulation
from reflexive.research.papers.intake import IdeaSpec, PaperRef
from reflexive.research.sandbox_candidates import news_sentiment
from rfa_core import native as _native

ROOT = Path(__file__).resolve().parents[1]
# From 8 assets on, NumPy adds up in another order than a plain loop.
WIDTHS = (1, 3, 7, 8, 12, 40)
MARGIN = 0.02 / 252  # growth that an overlay may cost, per day
DIGITS = [
    "-0x1.41ec22e4e4052p-4",
    "0x1.ca17604ce8dc4p+0",
    "0x1.9110ed0c0e419p-4",
    "0x1.7560e51055a52p-2",
    "0x1.87dd2f8516176p+0",
    "0x1.eb505eca916a6p+0",
    "0x1.40f82d2763d6ap+0",
    "0x1.50722e3523ee3p-2",
    "0x1.cceb21aa426fap-12",
    "0x1.dd7fd0d548d02p-8",
]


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
    first = reference.portfolio_series(weights, close)
    for again in (reference.portfolio_series(by_day(weights), by_day(close)),
                  simulation.portfolio_series(by_day(weights), by_day(close))):
        same(again[0], first[0])
        same(again[1], first[1])
    for weigh in (reference.news_weights, news_sentiment.weights):
        same(weigh(close, by_day(news)), reference.news_weights(close, news))


@pytest.mark.parametrize("gaps", [False, True])
@pytest.mark.parametrize("width", WIDTHS)
def test_value_path_and_news_weights(width, gaps):
    for seed in range(5):
        close, weights, news = panel(seed, width, gaps)
        gross, turnover = reference.portfolio_series(weights, close)
        got = simulation.portfolio_series(weights, close)
        same(got[0], gross)
        same(got[1], turnover)
        value = simulation.holding_value(gross, turnover, 5.0)
        same(value, reference.holding_value(gross, turnover, 5.0))
        pd.testing.assert_frame_equal(
            simulation.reallocation_log(value, turnover),
            reference.reallocation_log(value, turnover), check_exact=True, check_freq=False)
        same(selection_bias.max_drawdown(gross), reference.max_drawdown(gross))
        for long_only in (False, True):
            for size in (1.0, 0.7):
                same(news_sentiment.weights(close, news, gross=size, long_only=long_only),
                     reference.news_weights(close, news, gross=size, long_only=long_only))


@pytest.mark.parametrize("n", [2, 7, 8, 129, 757])
def test_overlay_measures_and_their_resamples(n):
    for seed in range(20):
        rng = np.random.default_rng([seed, n])
        c = rng.standard_t(4, n) * 0.01
        x = 0.6 * c + rng.normal(0, 0.004, n)
        if seed == 0:
            c = np.zeros(n)  # no volatility to match
        if seed == 1:
            c[n // 2] = -1.5  # wiped out
        same(_native.vol_match(x, c), reference.vol_match(x, c))
        got, expected = _native.matched(x, c), reference.matched(x, c)
        assert (got is None) == (expected is None)
        if got is not None:
            same(got, expected)
        same(_native.overlay_downside_gain(x, c), reference.overlay_downside_gain(x, c))
        same(_native.downside_semivariance(x), np.mean(np.minimum(x, 0.0) ** 2))
        same(_native.expected_shortfall(x, 0.975), reference.expected_shortfall(x, 0.975))
        block = min(n // 2, 21)
        starts = np.concatenate(list(
            selection_bias.block_starts(n, block, 99, np.random.default_rng(seed))))
        for name, statistic, extra in (
                ("downside_gain", reference.overlay_downside_gain, {}),
                ("growth_gap", lambda a, b: reference.overlay_growth_gap(a, b, MARGIN),
                 {"margin": MARGIN})):
            got = selection_bias.paired_block_bootstrap_pvalue(
                x, c, name, block=block, n_boot=99, seed=seed, **extra)
            observed = statistic(x, c)
            assert (got["statistic"] is None) == (not np.isfinite(observed))
            if got["statistic"] is None:
                assert got["p_value"] == 1.0
                continue
            assert got["statistic"] == pytest.approx(observed, rel=1e-12, abs=1e-15)
            at_most = reference.paired_at_most(x, c, statistic, starts, block, 1e-12)
            assert got["p_value"] == (1 + at_most) / 100


@pytest.mark.parametrize("n", [3, 8, 129, 757])
def test_sharpe_statistics(n):
    """Exact up to the power, the logarithm and the bell curve, then to the last digit."""
    for seed in range(20):
        rng = np.random.default_rng([seed, n])
        x = rng.standard_t(4, n) * 0.01 + 0.0005
        got, expected = selection_bias.sharpe_moments(x), reference.sharpe_moments(x)
        assert (got["sharpe"], got["n"]) == (expected["sharpe"], expected["n"])
        assert got == pytest.approx(expected, rel=1e-11, abs=1e-14)
        trials, variance = int(rng.integers(1, 3000)), float(rng.random() * 0.01)
        luck = selection_bias.expected_max_sharpe(trials, variance)
        assert luck == pytest.approx(reference.expected_max_sharpe(trials, variance), rel=1e-14)
        assert selection_bias.deflated_sharpe_ratio(x, trials, variance)["dsr"] == pytest.approx(
            reference.probabilistic_sharpe_ratio(benchmark=luck, **expected), rel=1e-11)
        for sharpes in (x, [], [0.1, float("nan")]):
            assert selection_bias.trial_sharpe_variance(sharpes, 90_000) == (
                reference.trial_sharpe_variance(sharpes, 90_000))
        y = 0.5 * x + rng.normal(0, 0.01, n)
        assert _native.correlation(x, y) == pytest.approx(np.corrcoef(x, y)[0, 1], rel=1e-10)
        gain, main, blended, ratio = _native.book_growth(x, y)
        log_x, log_y = np.log1p(x), np.log1p(y)
        assert gain == pytest.approx(log_x - log_y, abs=1e-15)
        assert (main, blended, ratio) == pytest.approx(
            (np.exp(log_y.sum()), np.exp(log_x.sum()), np.exp((log_x - log_y).sum())), rel=1e-12)
    assert _native.book_growth(x, np.full(n, -1.0)) is None
    assert _native.correlation(x, np.zeros(n)) is None
    flat = selection_bias.sharpe_moments(np.zeros(n))
    assert np.isnan(flat["sharpe"]) and (flat["skew"], flat["kurtosis"]) == (0.0, 3.0)


def test_statistics_have_the_same_digits_on_every_computer():
    """Nothing in them comes from the system's math library, so these never change."""
    x = np.random.default_rng(7).integers(-300, 310, 500) / 10_000
    y = np.random.default_rng(8).integers(-300, 310, 500) / 10_000
    out = selection_bias.deflated_sharpe_ratio(x, 40, 0.002)
    digits = [out["skew"], out["kurtosis"], out["expected_max_null_sharpe"], out["dsr"],
              *_native.book_growth(x, y)[1:], _native.annual_log_growth(x),
              _native.overlay_growth_gap(x, y, 0.0), _native.correlation(x, y)]
    assert [float(v).hex() for v in digits] == DIGITS


def test_final_risk_check():
    """The losses, the tail loss and each limit, to the last digit."""
    policy = FinalTargetRiskPolicy(
        min_cash_weight=0.05, max_single_risky_weight=0.4, max_gross_leverage=1.0,
        max_scenario_cvar_loss=0.04, tail_confidence=0.95, max_quote_age_seconds=60,
        min_scenarios=40)
    bars = {"min_cash": 0.05, "max_single": 0.4, "max_gross": 1.0, "max_tail_loss": 0.04,
            "tail_confidence": 0.95, "min_scenarios": 40}
    seen = set()
    for seed in range(300):
        rng = np.random.default_rng(seed)
        rows = np.maximum(rng.standard_t(3, (int(rng.integers(20, 200)), 6)) * 0.02, -1.0)
        rows[:, 0] = 0.0
        weights = [round(float(w), 3) for w in rng.dirichlet(np.ones(6))]
        if seed % 2:
            weights[0] = 1.0 - math.fsum(weights[1:])
        if seed % 7 == 0:
            weights[2] = -weights[2]
        losses = _native.scenario_losses(weights, 0, rows.tolist())
        assert losses == [
            -math.fsum(w * r for w, r in zip(weights, row, strict=True)) for row in rows.tolist()]
        tail = reference.tail_loss(losses, 0.95)
        for reported in (None, tail, 0.0, -1.0, float("nan")):
            got = _native.target_risk(weights, 0, losses, reported, **bars)
            assert got == reference.target_risk(weights, 0, losses, reported, policy)
            seen.update(got[-1])
        level = float(rng.uniform(0.5, 0.995))
        assert _native.tail_loss(losses, level) == reference.tail_loss(losses, level)
        w = np.array(weights)
        assert risk.scenario_cvar_loss(rows, w, level) == pytest.approx(
            reference.scenario_cvar_loss(rows, w, level), rel=1e-11)
    assert len(seen) == 8  # each limit was broken at least once


@pytest.mark.parametrize("width", WIDTHS)
def test_fake_skill_statistics(width):
    for seed in range(4):
        rng = np.random.default_rng([seed, width])
        n = (280, 280, 60, 45)[seed]
        close, weights, _ = panel(seed, width, gaps=False)
        # Day after day in memory, as the evidence panel gives them.
        returns, weights = (np.ascontiguousarray(f.to_numpy()[:n]) for f in (
            close.pct_change().fillna(0.0), weights))
        if seed == 1:
            weights = np.repeat(weights[::20], 20, axis=0)  # a slow book has many near ties
        # Some instruments have two columns, and some days are missing.
        names = [f"T{i // 2}@{i % 2}" if i % 3 else f"T{i // 2}" for i in range(width)]
        dates = [str(d.date()) for d in close.index[:n + 9].delete(rng.choice(n, 9, False))]
        same(skill_checks.least_trading(weights, returns, dates=dates, instruments=names),
             reference.least_trading(weights, returns, dates=dates, instruments=names))
        for limit in (50, 1000):
            assert skill_checks.slide_pvalue(
                weights, returns, max_shifts=limit) == reference.slide_pvalue(
                weights, returns, max_shifts=limit)


@pytest.mark.parametrize("n", [1, 2, 7, 129, 757])
def test_cost_stress_and_holm(n):
    rng = np.random.default_rng(n)
    gross, turnover = rng.normal(0, 0.01, n), rng.choice([0.0, 0.3, 1.1], n)
    for traded in (turnover, np.zeros(n)):
        assert repr(selection_bias.cost_stress(gross, traded, 5.0, (1.0, 2.5))) == repr(
            reference.cost_stress(gross, traded, 5.0, (1.0, 2.5)))
    p = [*rng.random(n), 0.0, 1.0, 0.5, 0.5]
    assert selection_bias.holm_adjust(p) == reference.holm_adjust(p)
    with pytest.raises(ValueError, match="p-values must lie"):
        selection_bias.holm_adjust([0.5, float("nan")])


@pytest.mark.parametrize("clock", ["interval_start", "interval_end"])
@pytest.mark.parametrize("width", WIDTHS)
def test_portfolio_simulator(width, clock):
    for seed in range(5):
        close, weights, _ = panel(seed, width, gaps=False)
        returns, weights = close.pct_change().fillna(0.0), weights * 0.9
        returns["CASH"], weights["CASH"] = 0.0, 0.05
        flags = pd.Series(np.random.default_rng(seed).random(300) < 0.4, returns.index)
        args = (returns, weights, 5.0, 0.03, flags, 30.0, clock)
        got = backtest.backtest_from_returns(*args)
        _, *prepared = backtest._prepare_backtest(
            returns, weights, 5.0, 0.03, flags, 30.0, clock)
        expected = reference.simulate(*prepared, clock == "interval_end")
        for key, value in zip(
                ("held_weights", "returns", "turnover", "fees", "equity"), expected, strict=True):
            same(got[key], value)


@pytest.mark.parametrize(("clock", "day", "cost"), [
    ("interval_start", -1.0, 5.0), ("interval_end", -1.0, 5.0), ("interval_end", 0.0, 1000.0)])
def test_the_simulator_stops_where_the_python_version_did(clock, day, cost):
    """A wiped-out portfolio is an error with the same words, never a number."""
    dates = pd.bdate_range("2020-01-01", periods=60)
    returns = pd.DataFrame({"A": 0.0, "B": 0.0}, dates)
    returns.iloc[30] = day
    side = np.where(np.arange(60) % 2, 1.0, -1.0)
    weights = pd.DataFrame({"A": side, "B": 0.0}, dates)
    weights.iloc[29:31] = [1.0, 0.0]
    _, *prepared = backtest._prepare_backtest(returns, weights, cost, 0.0, None, 0.0, clock)
    outcomes = []
    for run in (reference.simulate, _native.simulate):
        try:
            outcomes.append([np.asarray(part).tolist()
                             for part in run(*prepared, clock == "interval_end")])
        except ValueError as exc:
            outcomes.append(str(exc))
    assert outcomes[0] == outcomes[1]
    assert day == 0.0 or "exhaust" in outcomes[0]


def test_a_zero_price_is_as_infinite_as_in_python():
    dates = pd.bdate_range("2020-01-01", periods=4)
    close = pd.DataFrame({"A": [1.0, 0.0, 2.0, 2.0], "B": [0.0, 0.0, 1.0, 1.0]}, dates)
    weights = pd.DataFrame({"A": [1.0, 1.0, 1.0, 1.0], "B": [0.0, 0.0, 0.0, 0.0]}, dates)
    gross, turnover = reference.portfolio_series(weights, close)
    assert np.isinf(gross).any()
    got = simulation.portfolio_series(weights, close)
    same(got[0], gross)
    same(got[1], turnover)


@pytest.mark.parametrize("params", [{}, {"long_only": True}])
def test_evidence_fingerprint_is_the_same_with_the_python_reference(monkeypatch, params):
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
    monkeypatch.setattr(simulation, "portfolio_series", reference.portfolio_series)
    monkeypatch.setattr(simulation, "holding_value", reference.holding_value)
    monkeypatch.setattr(news_sentiment, "weights", reference.news_weights)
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


@pytest.mark.parametrize("rust", [False, True])
@pytest.mark.parametrize(("long_only", "expected"), [
    (False, "204b26333a931675ca06be6cf3943f17136ed22718adbb7c3c6ba2425a251908"),
    (True, "5dede79221e665c58e7884c3bae3dcbff0ee971f28d29f15ca9fd0c163eec110"),
])
def test_the_floats_are_those_behind_the_fingerprints_on_file(
        rust, long_only, expected):
    """Worked out with the pandas code and the pandas version (3.0.5) of the stored runs.

    A new pandas, NumPy, chip or Rust build must not move them.
    """
    rules = simulation if rust else reference
    weigh = news_sentiment.weights if rust else reference.news_weights
    digest = hashlib.sha256()
    for width in (5, 12, 40):
        close, news = whole_numbers(width)
        weights = weigh(close, news, long_only=long_only)
        gross, turnover = rules.portfolio_series(weights, close)
        value = rules.holding_value(gross, turnover, 5.0)
        exposure = stand_ins.baseline_exposure(weights, tolerance=0.0)
        for part in (weights, gross, turnover, value, exposure):
            digest.update(np.ascontiguousarray(np.asarray(part, dtype=float)).tobytes())
    assert digest.hexdigest() == expected


def test_every_place_names_the_same_core_version():
    versions = {
        str(path.relative_to(ROOT)): tomllib.loads(path.read_text(encoding="utf-8"))
        for path in sorted((ROOT / "crates").glob("rfa-*/Cargo.toml"))
    }
    found = {name: doc["package"]["version"] for name, doc in versions.items()}
    assert len(found) == 3
    assert set(found.values()) == {rfa_core.CORE_VERSION}
    lock = (ROOT / "crates/Cargo.lock").read_text(encoding="utf-8")
    assert set(re.findall(r'name = "rfa-\w+"\nversion = "([^"]+)"', lock)) == {
        rfa_core.CORE_VERSION}


@pytest.mark.parametrize(("module", "message"), [
    (None, "the Rust core is not built; build it with: python -m pip install -e ."),
    ("__version__ = '0.0.1'", "is version 0.0.1 and this code needs"),
    ("", "is version None and this code needs"),
    ("import no_such_module_for_this_test", "No module named 'no_such_module_for_this_test'"),
])
def test_a_missing_old_or_broken_build_stops_with_the_fix(tmp_path, module, message):
    door = tmp_path / "rfa_core"
    door.mkdir()
    shutil.copy(rfa_core.__file__, door / "__init__.py")
    if module is not None:
        (door / "_native.py").write_text(module, encoding="utf-8")
    done = subprocess.run(
        [sys.executable, "-S", "-c", f"import sys; sys.path.insert(0, {str(tmp_path)!r}); import rfa_core"],
        capture_output=True, text=True, check=False)
    assert done.returncode != 0
    assert message in done.stderr
