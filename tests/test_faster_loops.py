"""The fast versions of four slow loops give what the plain loops gave.

Each reference below is the loop as it stood until 2026-12-23. Made-up series only.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
import python_reference as reference

from data_loader.news import NewsEvent
from reflexive.research import selection_bias as sb
from reflexive.research import skill_checks as sc
from reflexive.research.papers.simulation import KnownNews, news_signal_panel
from reflexive.research.sandbox_candidates import regime_gate as rg


def old_bootstrap(d, block, n_boot, seed):
    rng = np.random.default_rng(seed)
    n = len(d)
    centred = d - d.mean()
    nb = math.ceil(n / block)
    means = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, n - block + 1, nb)
        means[i] = np.concatenate([centred[s : s + block] for s in starts])[:n].mean()
    return (1 + int((means >= float(d.mean())).sum())) / (n_boot + 1)


def series(kind, n, rng):
    x = rng.standard_t(4, n) * 0.01
    return {"returns": x, "drift": x + 0.0005, "few values": np.sign(x) * 0.01,
            "mostly zero": np.where(rng.random(n) < 0.9, 0.0, x), "zero": np.zeros(n),
            "constant": np.full(n, 0.001), "huge and tiny": x * np.where(x > 0, 1e6, 1e-6)}[kind]


@pytest.mark.parametrize("kind", [
    "returns", "drift", "few values", "mostly zero", "zero", "constant", "huge and tiny"])
@pytest.mark.parametrize(("n", "block"), [(4, 2), (7, 2), (12, 3), (42, 21), (250, 1), (757, 21)])
def test_bootstrap_p_value_is_the_plain_loops(kind, n, block):
    for seed in range(4):
        d = series(kind, n, np.random.default_rng([seed, n]))
        got = sb.block_bootstrap_pvalue(d, block=block, n_boot=199, seed=seed)
        assert got["p_value"] == old_bootstrap(d, block, 199, seed)


def test_bootstrap_draws_the_same_blocks_in_small_batches(monkeypatch):
    d = series("drift", 300, np.random.default_rng(1))
    whole = sb.block_bootstrap_pvalue(d, block=7, n_boot=501, seed=3)
    monkeypatch.setattr(sb, "_MAX_DRAWS", 100)
    assert sb.block_bootstrap_pvalue(d, block=7, n_boot=501, seed=3) == whole
    assert whole["p_value"] == old_bootstrap(d, 7, 501, 3)


@pytest.mark.parametrize(("n", "names", "kind"), [
    (80, 1, "slow"), (400, 6, "slow"), (1300, 12, "slow"), (400, 5, "on off"), (300, 3, "repeats")])
def test_slide_p_value_is_the_plain_loops(n, names, kind):
    rng = np.random.default_rng([n, names])
    w = np.cumsum(rng.standard_normal((n, names)), axis=0) / 20
    r = rng.standard_t(4, (n, names)) * 0.01
    if kind == "on off":
        w = (w > 0).astype(float)
    if kind == "repeats":  # some slides repeat the real order exactly: ties
        w, r = np.tile(w[:50], (6, 1)), np.tile(r[:50], (6, 1))
    got = sc.slide_pvalue(w, r, max_shifts=300)
    moving = w - w.mean(axis=0)
    offsets = np.arange(21, n - 20)
    if len(offsets) > 300:
        offsets = np.unique(np.linspace(21, n - 21, 300).round().astype(int))
    twice = np.concatenate([moving, moving])
    old = np.array([reference._t((twice[k : k + n] * r).sum(axis=1)) for k in offsets])
    at_least = int((old >= got["statistic"] - 1e-12).sum())
    assert got["statistic"] == reference._t((moving * r).sum(axis=1))
    assert got["n_slides"] == len(offsets)
    assert got["p_value"] == (1 + at_least) / (len(offsets) + 1)


def news(n, dates, rng):
    out = []
    for i in range(n):
        at = datetime(2026, 1, 1, tzinfo=UTC) + timedelta(hours=float(rng.uniform(0, 24 * 90)))
        ev = NewsEvent(
            event_type="tech", headline=f"story {i}", sentiment=float(rng.uniform(-1, 1)),
            severity=float(rng.uniform(0, 1)), reliability=float(rng.uniform(0, 1)),
            entities=list(rng.choice(["AAA", "BBB", "CCC", "ZZZ"], size=2)),
            published_at=at, fetched_at=at, source="made up", dedup_key=str(i))
        out.append(KnownNews(at, ev))
    return out


def test_news_panel_is_the_plain_loops():
    dates, tickers = pd.bdate_range("2026-01-05", periods=50), ["AAA", "BBB", "CCC", "DDD"]
    stories = news(300, dates, np.random.default_rng(5))
    raw = pd.DataFrame(0.0, index=dates, columns=tickers)
    for k in stories:
        day = pd.Timestamp(k.knowledge_time.astimezone(UTC).date())
        pos = int(dates.normalize().searchsorted(day, side="right"))
        if pos >= len(dates):
            continue
        for ent in set(k.event.entities):
            if ent in raw.columns:
                raw.iat[pos, raw.columns.get_loc(ent)] += k.score
    old = raw.ewm(alpha=1.0 - 0.5 ** (1.0 / 3.0), adjust=False).mean()
    pd.testing.assert_frame_equal(news_signal_panel(stories, dates, tickers), old, check_exact=True)
    empty = news_signal_panel([], dates, tickers)
    assert empty.shape == (50, 4)
    assert not empty.to_numpy().any()


def old_passes(dens, P, pi):
    n = len(dens)
    alpha, beta, scale = np.empty((n, 2)), np.ones((n, 2)), np.empty(n)
    a = pi * dens[0]
    scale[0] = a.sum()
    alpha[0] = a / scale[0]
    for t in range(1, n):
        a = (alpha[t - 1] @ P) * dens[t]
        scale[t] = a.sum()
        alpha[t] = a / scale[t]
    for t in range(n - 2, -1, -1):
        beta[t] = (P @ (dens[t + 1] * beta[t + 1])) / scale[t + 1]
    return alpha, scale, beta


def test_market_state_passes_agree_with_the_array_loops():
    """To rounding, not to the last digit: how ``@`` rounds depends on the computer."""
    rng = np.random.default_rng(2)
    dens = np.maximum(rng.random((800, 2)) ** 40, 1e-300)
    P, pi = np.array([[0.97, 0.03], [0.08, 0.92]]), np.array([0.7, 0.3])
    alpha, scale, beta = old_passes(dens, P, pi)
    got_alpha, got_scale = rg._forward(dens, P, pi)
    np.testing.assert_allclose(got_alpha, alpha, rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(got_scale, scale, rtol=1e-10)
    np.testing.assert_allclose(rg._backward(dens, P, got_scale), beta, rtol=1e-10)
