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
        raise ValueError("latent source requires complete ordered dated sessions and at least three rows")
    dates = (returns.index.tz_convert("UTC").normalize()
             if returns.index.tz is not None else returns.index.normalize())
    if not dates.is_unique:
        raise ValueError("latent source requires one observed session per UTC date")
    if (not returns.columns.is_unique
            or any(type(a) is not str or not a.strip() for a in returns.columns)):
        raise ValueError("latent source requires complete ordered dated asset returns with unique literal asset identifiers")
    if (type(n_factors) is not int or not 1 <= n_factors <= len(returns.columns)
            or n_factors >= len(returns)):
        raise ValueError("latent PCA requires an explicitly supported factor count within observed source dimensionality")
    if any(getattr(dtype, "kind", "") not in "iuf" for dtype in returns.dtypes):
        raise ValueError("latent returns require typed numeric finite measurements")
    # Scale before mean/variance to prevent intermediate overflow on otherwise
    # finite large values and underflow of valid very-small research returns.
    try:
        values = returns.to_numpy(dtype=np.float64, copy=True)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("latent returns require typed numeric finite measurements") from exc
    if not np.isfinite(values).all():
        raise ValueError("latent PCA cannot fit missing or nonfinite returns")
    scale = np.max(np.abs(values), axis=0)
    if not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("latent asset variance is not identifiable: constant or unscaled assets")
    with np.errstate(all="ignore"):
        scaled = values / scale
        stdev = scaled.std(axis=0, ddof=1)
        means = scaled.mean(axis=0)
        z = (scaled - means) / stdev
    if (not np.isfinite(stdev).all() or (stdev <= 1e-14).any()
            or not np.isfinite(z).all()):
        raise ValueError("latent asset variance is not identifiable: constant or unscaled assets")
    try:
        u, singular, vt = np.linalg.svd(z, full_matrices=False)
    except np.linalg.LinAlgError as exc:
        raise ValueError("latent requested factor rank is not identifiable: rank deficient") from exc
    # No min(n_factors, rank) fallback: silently lowering K changes the
    # research factor family and invalidates cross-fold comparisons.
    if (not np.isfinite(singular).all() or singular[0] <= 0
            or singular[n_factors - 1] / singular[0] <= 1e-8):
        raise ValueError("latent requested factor rank is not identifiable: rank deficient")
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


class _UnidentifiableRollingBeta(ValueError):
    """A trailing OLS window cannot support an identifiable coefficient."""


def _ols_beta(y: np.ndarray, X: np.ndarray):
    """OLS beta only when the local intercept+factor design is identifiable.

    Globally rank-valid PCA factors can become collinear within one trailing
    window; a least-squares pseudo-inverse is NOT measured asset exposure.
    """
    X1 = np.column_stack([np.ones(len(X)), X])
    singular = np.linalg.svd(X1, compute_uv=False)
    if (not np.isfinite(singular).all() or len(singular) != X1.shape[1]
            or singular[0] <= 0
            or singular[-1] <= singular[0] * 1e-8):
        raise _UnidentifiableRollingBeta("rolling beta OLS design is rank deficient")
    coef, *_ = np.linalg.lstsq(X1, y, rcond=None)
    if not np.isfinite(coef).all():
        raise _UnidentifiableRollingBeta("rolling beta OLS coefficients are nonfinite")
    return coef[1:]


def estimate_betas(returns: pd.DataFrame, factors: pd.DataFrame,
                   window: int = 126, step: int = 21,
                   min_periods: int = 63,
                   max_age_sessions: int = 21) -> dict[str, pd.DataFrame]:
    """Rolling trailing-window betas per asset -> {asset: T x K DataFrame}.

    Computed every `step` source sessions, using only rows before the fit bar.
    A fitted beta can be carried forward at most `max_age_sessions` observed
    source rows. When it expires or has never been fitted it remains unknown
    (NaN), not an exposure of zero. This is not a venue-calendar receipt.
    """
    # Source clock identity is essential: positional regression on a shifted
    # factor index silently fits future factors against earlier returns.
    if (not isinstance(returns, pd.DataFrame)
            or not isinstance(factors, pd.DataFrame)
            or returns.empty or factors.empty
            or not isinstance(returns.index, pd.DatetimeIndex)
            or returns.index.hasnans or not returns.index.is_unique
            or not returns.index.is_monotonic_increasing
            or not factors.index.equals(returns.index)
            or not returns.columns.is_unique or not factors.columns.is_unique
            or any(type(k) is not str or not k.strip()
                   for k in list(returns.columns) + list(factors.columns))):
        raise ValueError("rolling beta requires aligned ordered source dates and assets")
    if (type(window) is not int or type(step) is not int
            or type(min_periods) is not int or step < 1
            or min_periods < len(factors.columns) + 2
            or window < min_periods):
        raise ValueError("rolling beta requires identifiable integer window, step and periods")
    if (type(max_age_sessions) is not int
            or not 0 <= max_age_sessions <= 252):
        raise ValueError("rolling beta max_age_sessions requires a bounded integer")
    if (any(getattr(dtype, "kind", "") not in "iuf" for dtype in returns.dtypes)
            or any(getattr(dtype, "kind", "") not in "iuf" for dtype in factors.dtypes)):
        raise ValueError("rolling beta requires typed numeric inputs")
    try:
        observed_returns = returns.to_numpy(dtype=float, na_value=np.nan)
        observed_factors = factors.to_numpy(dtype=float, na_value=np.nan)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("rolling beta requires numeric source measurements") from exc
    # Missing returns/factors are still genuinely unavailable; the per-window
    # fit must skip them, never fill with zero. Infinity is not missingness.
    if (np.isinf(observed_returns).any() or np.isinf(observed_factors).any()):
        raise ValueError("rolling beta cannot accept infinite measurements")
    assets = list(returns.columns)
    dates = returns.index
    out = {a: pd.DataFrame(index=dates, columns=factors.columns,
                           dtype=float) for a in assets}
    for i in range(window, len(dates), step):
        d = dates[i]
        win = slice(i - window, i)
        X = observed_factors[win]
        if np.isnan(X).any():
            continue
        for j, a in enumerate(assets):
            y = observed_returns[win, j]
            mask = ~np.isnan(y)
            if mask.sum() < min_periods:
                continue
            try:
                out[a].loc[d] = _ols_beta(y[mask], X[mask])
            except (_UnidentifiableRollingBeta, np.linalg.LinAlgError):
                # No newly observed beta; keep prior known estimates via
                # the existing forward-fill, never invent a zero exposure.
                continue
    # Retain only betas whose most recent actual fitting bar lies within the
    # finite source-session freshness budget. A missing/invalid later window
    # does not refresh a previous beta or convert unknown exposure into zero.
    fresh = {}
    for asset, estimates in out.items():
        fit_rows = estimates.notna().all(axis=1).to_numpy(dtype=bool)
        last_fit = pd.Series(np.where(fit_rows, np.arange(len(dates)), np.nan),
                             index=dates, dtype=float).ffill().to_numpy()
        age = np.arange(len(dates)) - last_fit
        valid = np.isfinite(age) & (age <= max_age_sessions)
        result = estimates.ffill()
        result.iloc[~valid] = np.nan
        fresh[asset] = result
    return fresh


def beta_at(betas: dict[str, pd.DataFrame], asset: str,
            date: pd.Timestamp) -> pd.Series | None:
    """An observed, fully identified beta within the available source horizon.

    Do not extrapolate the last source beta to unobserved future dates, even
    when that beta is still within a session-based freshness budget. A source
    bar date is not proof of a provider first-known receipt.
    """
    if (not isinstance(betas, dict) or type(asset) is not str or not asset.strip()):
        raise ValueError("beta as-of requires a named asset source")
    df = betas.get(asset)
    if df is None:
        return None
    if (not isinstance(df, pd.DataFrame) or df.empty
            or not isinstance(df.index, pd.DatetimeIndex)
            or df.index.hasnans or not df.index.is_unique
            or not df.index.is_monotonic_increasing
            or df.columns.empty or not df.columns.is_unique
            or any(type(k) is not str or not k.strip() for k in df.columns)
            or any(getattr(dt, "kind", "") not in "iuf" for dt in df.dtypes)):
        raise ValueError("beta as-of requires ordered beta source")
    if (type(date) is not pd.Timestamp or pd.isna(date)
            or (date.tz is None) != (df.index.tz is None)):
        raise ValueError("beta as-of requires aware matching source clock")
    if date < df.index[0] or date > df.index[-1]:
        return None
    sub = df.loc[:date]
    if sub.empty:
        return None
    latest = sub.iloc[-1]
    # Partially measured vectors cannot be treated as a valid common factor
    # exposure. Missing is unknown; infinite is malformed evidence.
    if latest.isna().any():
        return None
    if not np.isfinite(latest.to_numpy(dtype=float)).all():
        raise ValueError("beta as-of requires finite beta")
    return latest


def factor_neutral_returns(returns: pd.DataFrame, betas: dict[str, pd.DataFrame],
                           factors: pd.DataFrame, n_factors: int = 1
                           ) -> pd.DataFrame:
    """Return research residuals only where *all* selected betas are known.

    No modeled factor exposure before a rolling window has been fitted is
    evidence of zero exposure. Earlier versions used pandas sum(skipna=True),
    silently changing an unestimated beta vector into a zero subtraction.
    NaN here means UNIDENTIFIED, not a zero factor-neutral price return.
    Downstream event maturity checks must separately quarantine those NaNs.
    """
    if (not isinstance(returns, pd.DataFrame)
            or not isinstance(factors, pd.DataFrame)
            or not isinstance(betas, dict)
            or returns.empty or factors.empty
            or not isinstance(returns.index, pd.DatetimeIndex)
            or returns.index.hasnans or not returns.index.is_unique
            or not returns.index.is_monotonic_increasing
            or not factors.index.equals(returns.index)
            or not returns.columns.is_unique or not factors.columns.is_unique
            or any(type(a) is not str or not a.strip() for a in returns.columns)
            or any(type(a) is not str or not a.strip() for a in factors.columns)):
        raise ValueError("factor residuals need aligned ordered typed source frames")
    if type(n_factors) is not int or not 1 <= n_factors <= len(factors.columns):
        raise ValueError("factor residuals need a supported integer factor count")
    for frame in (returns, factors):
        if any(getattr(dtype, "kind", "") not in "iuf"
               for dtype in frame.dtypes):
            raise ValueError("factor residuals require numeric measurements")
        if not np.isfinite(frame.to_numpy(dtype=float)).all():
            raise ValueError("factor residuals require complete finite measurements")
    if set(betas) - set(returns.columns):
        raise ValueError("factor beta inventory contains unknown assets")
    selected = list(factors.columns[:n_factors])
    f = factors.loc[:, selected]
    # Preserve the original typed observations and always output float NaNs
    # for unidentified sessions, not an optimistic raw return.
    resid = returns.astype(float).copy()
    for asset in returns.columns:
        b = betas.get(asset)
        if b is None:
            resid[asset] = np.nan
            continue
        if (not isinstance(b, pd.DataFrame)
                or not b.index.equals(returns.index)
                or not b.columns.is_unique
                or any(type(a) is not str or not a.strip() for a in b.columns)
                or not set(selected).issubset(b.columns)
                or any(getattr(dtype, "kind", "") not in "iuf"
                       for dtype in b.loc[:, selected].dtypes)):
            raise ValueError("factor beta source index/columns/types mismatch")
        selected_betas = b.loc[:, selected]
        # NaN is allowed while an estimator is warming up. Inf is not a
        # valid pending estimate and must not be confused with missing.
        numeric_beta = selected_betas.to_numpy(dtype=float)
        if np.isinf(numeric_beta).any():
            raise ValueError("factor beta values must be finite or missing")
        with np.errstate(invalid="ignore", over="ignore"):
            product = selected_betas * f
            # min_count is CRITICAL: one missing component makes the entire
            # modeled common return unidentified, not magically zero.
            common = product.sum(axis=1, min_count=n_factors)
            measured = returns[asset] - common
        # Finiteness must be checked for every row with ALL observed betas.
        # +Inf and -Inf can cancel to NaN while Pandas skipna/min_count would
        # otherwise make that overflow indistinguishable from warm-up NaN.
        beta_known = selected_betas.notna().all(axis=1)
        if not np.isfinite(measured.loc[beta_known].to_numpy(dtype=float)).all():
            raise ValueError("factor beta multiplication overflowed")
        resid[asset] = measured
    return resid


def economic_factor_returns(close: pd.DataFrame) -> pd.DataFrame:
    """Interpretable economic proxy returns from complete observed price bars.

    Source integrity is mandatory even for direct consumers that did not pass
    through the MVP's earlier price preflight. The first return is unknown,
    never a fabricated zero. Source date is NOT first-known venue provenance.
    """
    from .universe import ECONOMIC_FACTORS
    if (not isinstance(close, pd.DataFrame) or len(close) < 2
            or not isinstance(close.index, pd.DatetimeIndex)
            or close.index.hasnans or not close.index.is_unique
            or not close.index.is_monotonic_increasing
            or not close.columns.is_unique
            or any(type(c) is not str or not c.strip() for c in close.columns)):
        raise ValueError("economic proxy source frame requires ordered unique dated assets")
    # Do not fabricate a missing proxy. Unrelated input columns do not define
    # economic factor returns; the selected source proxies still must be real.
    selected = list(dict.fromkeys(ticker for ticker, _ in ECONOMIC_FACTORS.values()
                                  if ticker in close.columns))
    if any(getattr(close[c].dtype, "kind", "") not in "iuf" for c in selected):
        raise ValueError("typed numeric economic proxy marks required")
    source = close.loc[:, selected]
    measured = source.to_numpy(dtype=float)
    if not np.isfinite(measured).all() or (measured <= 0).any():
        raise ValueError("finite positive economic proxy marks required")
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        rets = source.pct_change(fill_method=None)
    if not np.isfinite(rets.iloc[1:].to_numpy(dtype=float)).all():
        raise ValueError("nonfinite derived economic returns")
    out = {}
    for name, (ticker, sign) in ECONOMIC_FACTORS.items():
        if ticker in rets:
            out[name] = sign * rets[ticker]
    if "HYG" in rets and "TLT" in rets:
        out["credit"] = rets["HYG"] - rets["TLT"]  # credit excess over duration
    return pd.DataFrame(out, index=close.index)
