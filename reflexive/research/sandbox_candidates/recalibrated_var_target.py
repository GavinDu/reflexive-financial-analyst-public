"""Risk-targeted equal-weight book sized by a recalibrated left-tail quantile.

Paper: arXiv 2611.19452, "Time-Varying Recalibration of Forecast
Distributions". The paper recalibrates a base forecaster's PITs with a
score-driven Beta map combined by dynamic model averaging. This module uses
a simpler stand-in (ours): an exponentially weighted method-of-moments Beta
fit to past PITs of a Gaussian rolling-volatility forecast, re-fitted every
session. The recalibrated 1% quantile of the book's next-day return sets
exposure so that the forecast VaR equals ``target_var``.

``recalibrate=False`` gives the base Gaussian sizing (the comparison point).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

# numpy-only helpers, kept inside the module so the candidate stays self-contained
_ERF = np.vectorize(math.erf, otypes=[float])


def norm_cdf(x):
    return 0.5 * (1.0 + _ERF(np.asarray(x, dtype=float) / math.sqrt(2.0)))


def norm_ppf(p):
    """Inverse standard normal CDF (Acklam's rational approximation, |err| < 1.2e-9)."""
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    out = np.empty_like(p)
    lo, hi = p < 0.02425, p > 1 - 0.02425
    mid = ~(lo | hi)
    q = np.sqrt(-2 * np.log(p[lo]))
    out[lo] = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1
    )
    q = np.sqrt(-2 * np.log(1 - p[hi]))
    out[hi] = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1
    )
    q = p[mid] - 0.5
    r = q * q
    out[mid] = (
        (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
        * q
        / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    )
    return out


def beta_ppf(p: float, a: float, b: float, grid: int = 2001) -> float:
    """Quantile of Beta(a, b) by numerical inversion of its CDF on a grid."""
    u = np.linspace(0.0, 1.0, grid)[1:-1]
    logpdf = (a - 1) * np.log(u) + (b - 1) * np.log1p(-u)
    pdf = np.exp(logpdf - logpdf.max())
    cdf = np.cumsum(pdf)
    cdf /= cdf[-1]
    return float(np.interp(p, cdf, u))


def weights(
    close: pd.DataFrame,
    vol_window: int = 60,
    halflife: int = 120,
    tail_p: float = 0.01,
    target_var: float = 0.02,
    max_gross: float = 1.5,
    recalibrate: bool = True,
) -> pd.DataFrame:
    rets = close.pct_change(fill_method=None)
    book = rets.mean(axis=1, skipna=True)
    sd = book.rolling(vol_window, min_periods=vol_window).std()
    z = book / sd.shift(1)
    u = pd.Series(norm_cdf(z.to_numpy()), index=z.index).where(z.notna())
    if recalibrate:
        lam = 1.0 - 0.5 ** (1.0 / halflife)
        m = u.ewm(alpha=lam, min_periods=250).mean()
        v = u.ewm(alpha=lam, min_periods=250).var()
        k = (m * (1 - m) / v - 1.0).clip(lower=0.5)
        a, b = (m * k).clip(lower=0.05), ((1 - m) * k).clip(lower=0.05)
        p_adj = pd.Series(np.nan, index=u.index)
        ok = a.notna() & b.notna()
        p_adj[ok] = [
            beta_ppf(tail_p, ai, bi) for ai, bi in zip(a[ok], b[ok], strict=True)
        ]
        # base quantile level whose recalibrated probability equals tail_p
        q = pd.Series(norm_ppf(p_adj.fillna(tail_p).to_numpy()), index=u.index).where(
            ok
        )
    else:
        q = pd.Series(norm_ppf(np.array([tail_p]))[0], index=u.index)
    var_forecast = (-q * sd).where(sd > 0)
    expo = (target_var / var_forecast).clip(upper=max_gross).fillna(0.0)
    n = close.shape[1]
    return pd.DataFrame(
        np.outer(expo.to_numpy(), np.ones(n)) / max(n, 1),
        index=close.index,
        columns=close.columns,
    )
