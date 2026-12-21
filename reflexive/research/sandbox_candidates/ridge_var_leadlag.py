"""Dollar-neutral long-short on next-day forecasts from a shrunk VAR(1).

Papers: arXiv 2612.21755 (network priors for VARs) and arXiv 2612.23754
(semi-homogeneous panel VARs). Stand-ins (ours), numpy only:

* ``mode="ridge"``: each asset's next return regressed on every asset's
  lagged return with a ridge penalty (a flat prior, the paper's baseline);
* ``mode="network"``: the ridge penalty is lighter on links to assets whose
  past returns co-move (a data-built graph stands in for the paper's known
  network), heavier elsewhere;
* ``mode="pooled"``: own-lag coefficient shared across assets, cross terms
  ridge-shrunk (the semi-homogeneous idea of pooling what is common).

Fitted on a rolling window, re-fitted every ``refit_days`` sessions, using
only returns up to the fit date. Weights are the demeaned forecasts scaled
to ``gross`` total exposure.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _fit(X: np.ndarray, Y: np.ndarray, pen: np.ndarray) -> np.ndarray:
    # columns of B: one equation per asset; pen is (k, k) penalty per (regressor, equation)
    k = X.shape[1]
    B = np.zeros((k, Y.shape[1]))
    XtX, XtY = X.T @ X, X.T @ Y
    for j in range(Y.shape[1]):
        B[:, j] = np.linalg.solve(XtX + np.diag(pen[:, j]), XtY[:, j])
    return B


def weights(
    close: pd.DataFrame,
    mode: str = "ridge",
    window: int = 504,
    refit_days: int = 21,
    ridge: float = 5.0,
    gross: float = 1.0,
) -> pd.DataFrame:
    r = close.pct_change(fill_method=None).fillna(0.0)
    sd = r.rolling(window, min_periods=window).std()
    R = r.to_numpy()
    n, k = R.shape
    W = np.zeros((n, k))
    B = None
    for t in range(window + 1, n):
        if B is None or (t - window - 1) % refit_days == 0:
            s = sd.iloc[t].to_numpy()
            s = np.where(s > 0, s, 1.0)
            Z = R[t - window : t + 1] / s  # rows up to t, standardised
            X, Y = Z[:-1], Z[1:]
            lam = ridge * len(X) / 252.0
            pen = np.full((k, k), lam)
            if mode == "network":
                c = np.corrcoef(Z.T)
                pen = lam * (1.5 - np.abs(c))  # lighter penalty on co-moving links
            if mode == "pooled":
                own = float((X * Y).sum() / (X * X).sum())
                Yr = Y - own * X
                pen = pen.copy()
                np.fill_diagonal(pen, 1e9)  # own lag fixed to the pooled value
                B = _fit(X, Yr, pen)
                B[np.arange(k), np.arange(k)] = own
            else:
                B = _fit(X, Y, pen)
            scale = s
        f = (R[t] / scale) @ B
        f = f - f.mean()
        tot = np.abs(f).sum()
        if tot > 0:
            W[t] = gross * f / tot
    return pd.DataFrame(W, index=close.index, columns=close.columns)
