"""Kelly sizing of one long-lived asset under a power-law-in-age model.

Paper: arXiv 2609.22612, "Asymptotic Invariance of Kelly Allocation Under
Power-Law Asset Dynamics". If log price drifts like alpha/age and volatility
decays like age**-gamma with gamma near 1/2, the Kelly fraction is roughly
constant in age. Estimates use an expanding window only: alpha from log
price on log age, sigma0 and gamma from log rolling variance on log age.
``fraction`` is the share of full Kelly held; exposure is capped at
``max_lev``. ``plugin=True`` gives the rolling mean/variance Kelly the paper
contrasts with.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def weights(
    close: pd.DataFrame,
    fraction: float = 0.5,
    min_days: int = 756,
    max_lev: float = 1.5,
    plugin: bool = False,
    var_window: int = 252,
    first_age_days: int = 365,
    refit_days: int = 5,
) -> pd.DataFrame:
    s = close.iloc[:, 0]
    lp = np.log(s.to_numpy())
    r = np.diff(lp, prepend=np.nan)
    age = (np.arange(len(s)) + first_age_days) / 365.25
    rv = (
        pd.Series(r).rolling(var_window, min_periods=var_window).var().to_numpy()
        * 365.25
    )
    expo = np.zeros(len(s))
    k = 0.0
    for t in range(min_days, len(s)):
        if (t - min_days) % refit_days == 0:
            if plugin:
                mu = np.nanmean(r[t - var_window + 1 : t + 1]) * 365.25
                k = (mu + 0.5 * rv[t]) / rv[t] if rv[t] > 0 else 0.0
            else:
                la = np.log(age[1 : t + 1])
                alpha = np.polyfit(la, lp[1 : t + 1], 1)[0]  # log P ~ alpha log age
                ok = ~np.isnan(rv[: t + 1]) & (rv[: t + 1] > 0)
                g, c0 = np.polyfit(np.log(age[: t + 1][ok]), np.log(rv[: t + 1][ok]), 1)
                gamma, sig0_sq = -g / 2.0, np.exp(c0)
                a_t = age[t]
                mu = alpha / a_t  # instantaneous log drift
                var_t = sig0_sq * a_t ** (-2 * gamma)
                k = (mu + 0.5 * var_t) / var_t
        expo[t] = float(np.clip(fraction * k, 0.0, max_lev))
    return pd.DataFrame({close.columns[0]: expo}, index=close.index)
