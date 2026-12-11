import numpy as np
import pandas as pd

from reflexive.core.factors import factor_volatility


def test_parkinson_volatility_vectorized_matches_rolling_reference():
    index = pd.bdate_range("2025-01-01", periods=80)
    close = pd.DataFrame(
        {"SPY": np.linspace(100.0, 120.0, len(index))},
        index=index,
    )
    high = close * 1.01
    low = close * 0.99

    actual = factor_volatility(
        close,
        {"High": high, "Low": low},
    )[("SPY", "vol_parkinson")]
    log_hl = np.log(high["SPY"] / low["SPY"])
    expected = log_hl.rolling(21).apply(
        lambda values: np.sqrt(np.mean(values**2) / (4.0 * np.log(2.0))) * np.sqrt(252),
        raw=False,
    )

    np.testing.assert_allclose(
        actual.to_numpy(),
        expected.to_numpy(),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
