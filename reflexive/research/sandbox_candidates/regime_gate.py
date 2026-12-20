"""Equal-weight book switched by a two-state Markov regime filter.

Papers: arXiv 2612.15400 (common transition matrices across series) and
arXiv 2612.17275 (whether a state is really discrete). One HMM is fitted to
the book's daily return on an expanding window, re-fitted every
``refit_days`` sessions; the filtered stress probability known at each close
sets the next session's exposure.

modes: ``binary`` (out when p_stress > 0.5), ``soft`` (exposure 1 - p_stress),
``vol_scale`` (no HMM: continuous inverse-volatility scaling, the
alternative 2612.17275 points to when states are not discrete).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


# numpy-only helpers, kept inside the module so the candidate stays self-contained
def hmm2_fit(x: np.ndarray, n_iter: int = 60, seed: int = 0):
    """Two-state Gaussian HMM with switching mean and variance, fitted by EM.

    Returns (P, mu, sd, pi) with state 1 the higher-variance state.
    """
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    sd0 = x.std() or 1e-4
    mu = np.array([x.mean(), x.mean()])
    sd = np.array([0.7 * sd0, 1.6 * sd0]) * (1 + 0.05 * rng.standard_normal(2))
    P = np.array([[0.97, 0.03], [0.08, 0.92]])
    pi = np.array([0.7, 0.3])
    n = len(x)
    for _ in range(n_iter):
        dens = np.exp(-0.5 * ((x[:, None] - mu) / sd) ** 2) / (
            sd * math.sqrt(2 * math.pi)
        )
        dens = np.maximum(dens, 1e-300)
        alpha = np.empty((n, 2))
        scale = np.empty(n)
        a = pi * dens[0]
        scale[0] = a.sum()
        alpha[0] = a / scale[0]
        for t in range(1, n):
            a = (alpha[t - 1] @ P) * dens[t]
            scale[t] = a.sum()
            alpha[t] = a / scale[t]
        beta = np.ones((n, 2))
        for t in range(n - 2, -1, -1):
            beta[t] = (P @ (dens[t + 1] * beta[t + 1])) / scale[t + 1]
        gamma = alpha * beta
        gamma /= gamma.sum(axis=1, keepdims=True)
        xi = (
            alpha[:-1, :, None]
            * P[None]
            * (dens[1:] * beta[1:])[:, None, :]
            / scale[1:, None, None]
        )
        P = xi.sum(axis=0)
        P /= P.sum(axis=1, keepdims=True)
        w = gamma.sum(axis=0)
        mu = (gamma * x[:, None]).sum(axis=0) / w
        sd = np.sqrt((gamma * (x[:, None] - mu) ** 2).sum(axis=0) / w)
        sd = np.maximum(sd, 1e-6)
        pi = gamma[0]
    if sd[0] > sd[1]:
        order = [1, 0]
        P, mu, sd, pi = P[np.ix_(order, order)], mu[order], sd[order], pi[order]
    return P, mu, sd, pi


def hmm2_filter(x: np.ndarray, P, mu, sd, pi) -> np.ndarray:
    """Filtered probability of state 1 (high variance) at each row, using rows <= t."""
    x = np.asarray(x, dtype=float)
    out = np.empty(len(x))
    a = np.asarray(pi, dtype=float)
    for t in range(len(x)):
        d = np.exp(-0.5 * ((x[t] - mu) / sd) ** 2) / sd
        a = (a @ P if t else a) * np.maximum(d, 1e-300)
        a = a / a.sum()
        out[t] = a[1]
    return out


def weights(
    close: pd.DataFrame,
    mode: str = "binary",
    min_train: int = 504,
    refit_days: int = 63,
    vol_window: int = 21,
    target_vol: float = 0.10,
    max_gross: float = 1.5,
) -> pd.DataFrame:
    rets = close.pct_change(fill_method=None)
    book = rets.mean(axis=1, skipna=True).fillna(0.0)
    n = len(book)
    expo = np.zeros(n)
    if mode == "vol_scale":
        vol = book.rolling(vol_window, min_periods=vol_window).std() * np.sqrt(252)
        expo = (target_vol / vol).clip(upper=max_gross).fillna(0.0).to_numpy()
    else:
        x = book.to_numpy()
        params = None
        a = None
        for t in range(min_train, n):
            if params is None or (t - min_train) % refit_days == 0:
                params = hmm2_fit(x[1 : t + 1])
                p = hmm2_filter(x[1 : t + 1], *params)[-1]
                a = np.array([1.0 - p, p])
            else:
                P, mu, sd, _ = params
                d = np.exp(-0.5 * ((x[t] - mu) / sd) ** 2) / sd
                a = (a @ P) * np.maximum(d, 1e-300)
                a = a / a.sum()
                p = a[1]
            expo[t] = (0.0 if p > 0.5 else 1.0) if mode == "binary" else 1.0 - p
    m = close.shape[1]
    return pd.DataFrame(
        np.outer(expo, np.ones(m)) / max(m, 1), index=close.index, columns=close.columns
    )
