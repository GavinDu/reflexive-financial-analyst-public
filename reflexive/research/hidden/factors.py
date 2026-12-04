"""Latent factor extraction and factor-neutral returns.

PCA via numpy SVD (no sklearn dependency). Betas are estimated on trailing
windows only -- no look-ahead: an event at date t uses betas from data
strictly before t.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def extract_latent_factors(returns: pd.DataFrame, n_factors: int = 5):
    """PCA on standardized returns.

    Returns (factors, loadings, explained): factors is T x K scores
    (standardized), loadings is N x K, explained is variance share per
    factor. NaNs are filled with 0 after standardization (documented).
    """
    r = returns.copy()
    z = (r - r.mean()) / r.std().replace(0, np.nan)
    z = z.fillna(0.0).values
    # SVD: z = U S Vt ; scores = U*S, loadings = Vt.T
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    k = min(n_factors, vt.shape[0])
    scores = u[:, :k] * s[:k]
    # standardize scores so 1 unit = 1 sigma move
    scores = scores / scores.std(axis=0, keepdims=True)
    factors = pd.DataFrame(scores, index=returns.index,
                           columns=[f"LF{i+1}" for i in range(k)])
    loadings = pd.DataFrame(vt[:k, :].T, index=returns.columns,
                            columns=factors.columns)
    explained = (s[:k] ** 2) / (s ** 2).sum()
    return factors, loadings, pd.Series(explained, index=factors.columns)


def _ols_beta(y: np.ndarray, X: np.ndarray):
    """OLS betas with intercept; returns (k,) excluding the intercept."""
    X1 = np.column_stack([np.ones(len(X)), X])
    coef, *_ = np.linalg.lstsq(X1, y, rcond=None)
    return coef[1:]


def estimate_betas(returns: pd.DataFrame, factors: pd.DataFrame,
                   window: int = 126, step: int = 21,
                   min_periods: int = 63) -> dict[str, pd.DataFrame]:
    """Rolling trailing-window betas per asset -> {asset: T x K DataFrame}.

    Computed every `step` days and forward-filled (cheap and honest:
    betas are slow-moving). Each beta at date t uses data in (t-window, t].
    """
    assets = list(returns.columns)
    dates = returns.index
    out = {a: pd.DataFrame(index=dates, columns=factors.columns,
                           dtype=float) for a in assets}
    for i in range(window, len(dates), step):
        d = dates[i]
        win = slice(i - window, i)
        X = factors.iloc[win].values
        if np.isnan(X).any():
            continue
        for a in assets:
            y = returns[a].iloc[win].values
            mask = ~np.isnan(y)
            if mask.sum() < min_periods:
                continue
            try:
                out[a].loc[d] = _ols_beta(y[mask], X[mask])
            except np.linalg.LinAlgError:
                continue
    return {a: df.ffill() for a, df in out.items()}


def beta_at(betas: dict[str, pd.DataFrame], asset: str,
            date: pd.Timestamp) -> pd.Series | None:
    """Beta vector for one asset as of a date (last available <= date)."""
    df = betas.get(asset)
    if df is None:
        return None
    sub = df.loc[:date]
    if sub.empty or sub.iloc[-1].isna().all():
        return None
    return sub.iloc[-1]


def factor_neutral_returns(returns: pd.DataFrame, betas: dict[str, pd.DataFrame],
                           factors: pd.DataFrame, n_factors: int = 1
                           ) -> pd.DataFrame:
    """r_i - beta_i' F : the event-specific component.

    This is the 'noise offset': the broad common move is stripped so the
    residual carries the event-specific information.

    n_factors is deliberately small (default 1 = the market-like first
    PC). Neutralizing against the FULL PCA basis is a trap: an event that
    moves a latent factor (e.g. a gold shock moving the gold factor) gets
    reconstructed by beta'F and subtracted out -- the very signal we want
    to measure. Strip only the broad market move; keep factor-specific
    event responses intact.
    """
    f = factors.iloc[:, :n_factors]
    resid = returns.copy()
    for a in returns.columns:
        b = betas.get(a)
        if b is None:
            continue
        b_aligned = b.reindex(returns.index).ffill().iloc[:, :n_factors]
        common = (b_aligned * f.reindex(returns.index)).sum(axis=1)
        resid[a] = returns[a] - common
    return resid


def economic_factor_returns(close: pd.DataFrame) -> pd.DataFrame:
    """Interpretable factor return series from the universe itself."""
    from .universe import ECONOMIC_FACTORS
    rets = close.pct_change()
    out = {}
    for name, (ticker, sign) in ECONOMIC_FACTORS.items():
        if ticker in rets:
            out[name] = sign * rets[ticker]
    if "HYG" in rets and "TLT" in rets:
        out["credit"] = rets["HYG"] - rets["TLT"]  # credit excess over duration
    return pd.DataFrame(out)
