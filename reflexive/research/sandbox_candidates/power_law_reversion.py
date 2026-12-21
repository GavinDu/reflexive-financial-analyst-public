"""Buy below a fitted power-law trend, sell above it.

Paper: arXiv 2611.13962, "Deceleration without identification". The paper
warns that reversion to a power-law trend cannot be identified on the
record; this module exists to test that warning, not to trade. Expanding
fit of log price on log age; exposure rises as price falls below the trend.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def weights(
    close: pd.DataFrame,
    min_days: int = 756,
    band: float = 0.5,
    first_age_days: int = 365,
    refit_days: int = 5,
) -> pd.DataFrame:
    s = close.iloc[:, 0]
    lp = np.log(s.to_numpy())
    age = (np.arange(len(s)) + first_age_days) / 365.25
    expo = np.zeros(len(s))
    coef = None
    for t in range(min_days, len(s)):
        if coef is None or (t - min_days) % refit_days == 0:
            coef = np.polyfit(np.log(age[: t + 1]), lp[: t + 1], 1)
        dev = lp[t] - np.polyval(coef, np.log(age[t]))
        expo[t] = float(np.clip(0.5 - dev / (2 * band), 0.0, 1.0))
    return pd.DataFrame({close.columns[0]: expo}, index=close.index)
