"""Latent factor extraction and factor-neutral returns.

PCA via numpy SVD (no sklearn dependency). Betas are estimated on trailing
windows only -- no look-ahead: an event at date t uses betas from data
strictly before t.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def extract_latent_factors(returns: pd.DataFrame, n_factors: int = 5):
    """Fit identifiable, finite PCA factors to complete observed return rows.

    Fail closed rather than converting an absent/constant return to a zero
    observation or emitting NaN 0/0 factor confidence. Only requested leading
    singular directions whose ratio to the strongest direction exceeds 1e-8
    count as numerically identified; this is NOT economic predictive validity.
    Naive dates remain accepted for synthetic research, not vendor PIT proof.
    """
    if (not isinstance(returns, pd.DataFrame)
            or not isinstance(returns.index, pd.DatetimeIndex)
            or returns.index.hasnans or not returns.index.is_unique
            or not returns.index.is_monotonic_increasing
            or len(returns) < 3 or not 1 <= len(returns.columns) <= 256
            or len(returns) * len(returns.columns) > 1_000_000):
        raise ValueError("latent source requires ordered unique dated sessions and at least three rows")
    dates = (returns.index.tz_convert("UTC").normalize()
             if returns.index.tz is not None else returns.index.normalize())
    if not dates.is_unique:
        raise ValueError("latent source requires one observed session per UTC date")
    if (not returns.columns.is_unique
            or any(type(a) is not str or not a.strip() for a in returns.columns)):
        raise ValueError("latent source requires unique literal asset identifiers")
    if (type(n_factors) is not int or not 1 <= n_factors <= len(returns.columns)
            or n_factors > len(returns)):
        raise ValueError("latent factor count must fit observed source dimensionality")
    if any(getattr(dtype, "kind", "") not in "iuf" for dtype in returns.dtypes):
        raise ValueError("latent returns require typed numeric finite measurements")
    # Scale before mean/variance to prevent intermediate overflow on otherwise
    # finite large values and underflow of valid very-small research returns.
    try:
        values = returns.to_numpy(dtype=np.float64, copy=True)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("latent returns require typed numeric finite measurements") from exc
    if not np.isfinite(values).all():
        raise ValueError("latent returns require complete finite measurements")
    scale = np.max(np.abs(values), axis=0)
    if not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("latent asset variance is not identifiable")
    with np.errstate(all="ignore"):
        scaled = values / scale
        stdev = scaled.std(axis=0, ddof=1)
        means = scaled.mean(axis=0)
        z = (scaled - means) / stdev
    if (not np.isfinite(stdev).all() or (stdev <= 1e-14).any()
            or not np.isfinite(z).all()):
        raise ValueError("latent asset variance is not identifiable")
    try:
        u, singular, vt = np.linalg.svd(z, full_matrices=False)
    except np.linalg.LinAlgError as exc:
        raise ValueError("latent requested factor rank is not identifiable") from exc
    # No min(n_factors, rank) fallback: silently lowering K changes the
    # research factor family and invalidates cross-fold comparisons.
    if (not np.isfinite(singular).all() or singular[0] <= 0
            or singular[n_factors - 1] / singular[0] <= 1e-8):
        raise ValueError("latent requested factor rank is not identifiable")
    scores = u[:, :n_factors] * singular[:n_factors]
    sigma_scores = scores.std(axis=0, ddof=0)
    if (not np.isfinite(sigma_scores).all() or (sigma_scores <= 0).any()):
        raise ValueError("latent factor score variance is not identifiable")
    scores = scores / sigma_scores
    shares = (singular / singular[0]) ** 2
    explained = shares[:n_factors] / shares.sum()
    if (not np.isfinite(scores).all() or not np.isfinite(vt[:n_factors]).all()
            or not np.isfinite(explained).all()):
        raise ValueError("latent source produced unidentifiable nonfinite PCA scores")
    names = [f"LF{i + 1}" for i in range(n_factors)]
    factors = pd.DataFrame(scores, index=returns.index, columns=names)
    loadings = pd.DataFrame(vt[:n_factors].T, index=returns.columns, columns=names)
    return factors, loadings, pd.Series(explained, index=names)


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
