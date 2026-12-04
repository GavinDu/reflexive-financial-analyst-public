"""Baseline ladder: the promotion bar every candidate must clear.

From the 2026-10-21/23 reviews. A candidate (regime mixture, hidden
factors, a new signal) is worthless until it beats the best DUMB
forecast on matched folds:

  B0  unconditional -- the raw pool of historical h-day returns.
  B1  implied-vol-scaled filtered historical simulation: standardize
      each historical h-day return by the vol implied at its window
      start, rescale the pool by TODAY's implied vol. Captures vol
      clustering/regimes with no directional claim.
  B2  B1 with the rescale vol replaced by a forecast: half implied,
      half a mean-reverting blend of trailing realized vol and its
      long-run level (HAR-lite).

Comparisons use a PAIRED block bootstrap on per-fold CRPS differences
(pre-registered method: block = 4 folds, B = 2000). A candidate whose CI
straddles zero is INCONCLUSIVE, and INCONCLUSIVE is not a pass. Power
warning (review 2026-10-23): at ~200 monthly folds the minimum
detectable CRPS gain is ~4%; prefer weekly folds or a cross-asset
panel for incremental vol/tail features.

This module is research code: it scores forecasts, it does not trade.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS_YEAR = 252


def _implied_month_vol(vix: float, horizon: int) -> float:
    """Vol over `horizon` trading days implied by a VIX level (decimal)."""
    return (vix / 100.0) * np.sqrt(horizon / TRADING_DAYS_YEAR)


def _complete_prices(prices: pd.Series) -> pd.Series:
    """Never compress an h-session horizon by dropping missing price bars."""
    if (not isinstance(prices, pd.Series) or prices.empty
            or not prices.index.is_unique
            or not prices.index.is_monotonic_increasing):
        raise ValueError("invalid or missing historical price sessions")
    values = prices.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("invalid or missing historical price sessions")
    return prices.astype(float)


def _fwd_returns(prices: pd.Series, horizon: int) -> pd.Series:
    return (prices.shift(-horizon) / prices - 1.0).rename("fwd")


def ladder_samples(prices: pd.Series, vix: pd.Series, asof,
                   horizon: int = 21) -> dict[str, np.ndarray]:
    """B0/B1/B2 forecast samples for the h-day return as of `asof`.

    Uses only windows that fully elapsed by `asof` (same point-in-time
    discipline as winloss.build_pools).
    """
    px = _complete_prices(prices)
    if horizon < 1:
        raise ValueError("forward return horizon must be positive")
    pos = int(px.index.searchsorted(pd.Timestamp(asof), side="right")) - 1
    if pos < horizon + 30:
        raise ValueError("not enough history before asof")
    px = px.iloc[: pos + 1]
    fwd = _fwd_returns(px, horizon).iloc[: pos + 1 - horizon].dropna()
    iv = (vix.reindex(fwd.index).ffill() / 100.0) \
        * np.sqrt(horizon / TRADING_DAYS_YEAR)
    iv_today = _implied_month_vol(float(vix.reindex(px.index).ffill()
                                       .iloc[-1]), horizon)
    if (not np.isfinite(iv.to_numpy(dtype=float)).all()
            or (iv <= 0).any()
            or not np.isfinite(iv_today) or iv_today <= 0):
        raise ValueError("missing or invalid point-in-time implied volatility")
    std_pool = (fwd / iv).values            # vol-standardized outcomes
    b0 = fwd.values
    b1 = std_pool * iv_today
    # B2: forecast vol = 0.5*implied + 0.5*mean-reverting realized blend
    logret = np.log(px).diff()
    rv_short = float(logret.rolling(horizon).std().iloc[-1]
                     * np.sqrt(horizon))
    rv_long = float(logret.std() * np.sqrt(horizon))
    rv_fc = 0.7 * rv_short + 0.3 * rv_long
    sigma_fc = 0.5 * iv_today + 0.5 * rv_fc
    b2 = std_pool * sigma_fc
    return {"B0": b0, "B1": b1, "B2": b2}


def _crps(samples: np.ndarray, y: float) -> float:
    from .winloss import _crps as wl_crps
    return wl_crps(samples, y)


def paired_block_bootstrap(diffs: np.ndarray, block: int = 4,
                           n_boot: int = 2000, seed: int = 0) -> dict:
    """Paired block bootstrap on a per-fold difference series.

    Returns mean, 95% CI, and a verdict: BETTER (CI > 0), WORSE (CI < 0),
    or INCONCLUSIVE (CI straddles 0 -- not a pass). Pre-registered
    method from the 2026-10-23 review; do not tune block/B post hoc.
    """
    d = np.asarray(diffs, dtype=float)
    # Removing invalid folds is post-hoc selection of winners, not a
    # valid paired significance test. Fail the entire comparison closed.
    if d.ndim != 1 or not np.isfinite(d).all():
        raise ValueError("paired bootstrap requires complete finite fold differences")
    if (not isinstance(block, int) or isinstance(block, bool) or block < 1
            or not isinstance(n_boot, int) or isinstance(n_boot, bool)
            or n_boot < 1):
        raise ValueError("invalid paired bootstrap block or replication count")
    n = len(d)
    if n >= 8 and block > n:
        raise ValueError("paired bootstrap block exceeds available folds")
    if n < 8:
        return {"mean": float(d.mean()) if n else float("nan"),
                "ci": (float("nan"), float("nan")), "n_folds": int(n),
                "verdict": "INCONCLUSIVE (too few folds)"}
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    means = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, n - block + 1, nb)
        sample = np.concatenate([d[s:s + block] for s in starts])[:n]
        means[i] = sample.mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    verdict = ("BETTER" if lo > 0 else
               "WORSE" if hi < 0 else "INCONCLUSIVE")
    return {"mean": float(d.mean()), "ci": (float(lo), float(hi)),
            "n_folds": int(n), "verdict": verdict}


def walk_forward_ladder(prices: pd.Series, vix: pd.Series,
                        horizon: int = 21, min_train: int = 756,
                        step: int | None = None,
                        candidate: str | None = None) -> dict:
    """Score B0/B1/B2 (and optionally one candidate sample-maker) on
    matched non-overlapping folds.

    `candidate`: name of a ladder key to compare against B1, or None to
    compare B1 itself against B0. Returns per-fold CRPS and the paired
    block-bootstrap verdict on (baseline CRPS - candidate CRPS).
    """
    step = horizon if step is None else step
    if horizon < 1 or min_train <= horizon or step < horizon:
        raise ValueError("fold spacing must be nonoverlapping and training sufficient")
    px = _complete_prices(prices)
    rows = []
    for i in range(min_train, len(px) - horizon, step):
        t = px.index[i]
        try:
            samples = ladder_samples(px, vix, t, horizon)
        except ValueError as exc:
            # A missing IV/market fold cannot silently disappear from a
            # statistical significance screen. Refuse the entire study.
            raise ValueError("incomplete point-in-time baseline fold") from exc
        y = float(px.iloc[i + horizon] / px.iloc[i] - 1.0)
        rows.append({"date": t, "realized": y,
                     **{k: _crps(v, y) for k, v in samples.items()}})
    folds = pd.DataFrame(rows)
    if folds.empty:
        return {"folds": folds,
                "comparison": {"verdict": "INCONCLUSIVE (no folds)",
                               "n_folds": 0}}
    cand = candidate or "B1"
    base = "B0" if candidate is None else "B1"
    diffs = (folds[base] - folds[cand]).values  # >0 => candidate better
    comp = paired_block_bootstrap(diffs)
    comp.update({"candidate": cand, "baseline": base,
                 "mean_crps": {k: float(folds[k].mean())
                               for k in ("B0", "B1", "B2") if k in folds}})
    return {"folds": folds, "comparison": comp}
