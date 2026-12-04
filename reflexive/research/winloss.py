"""Probability-based win/lose layer: regime probabilities -> conditional
return distributions -> reward-to-loss, tail risk, and a calibration test.

Why this exists
---------------
The mispricing engine (reflexive.bayes) ends at "implied vs posterior" for
macro assumptions. It never produces a distribution of *portfolio returns*,
so nothing downstream can say how much is risked to win how much. This module
is that bridge, built only on pieces the repo already has:

  regime labels (strategy_quarterly_accelerator["_state"], point-in-time)
    -> Markov transition matrix estimated on PAST labels only
    -> P(regime at t+h) by propagating today's state h steps
    -> regime-conditional h-day forward-return pools (empirical, joint across
       assets, so cross-asset dependence per regime is preserved)
    -> mixture simulation  p(R) = sum_s p_s * p(R | s)
    -> portfolio metrics: G = E[max(R,0)], L = E[max(-R,0)], G/L, ES, P(loss)

Design rules (same spirit as the promotion gate)
------------------------------------------------
* No look-ahead: every pool only contains windows that had fully elapsed by
  the forecast date.
* Honest uncertainty: sparse regimes are shrunk toward the unconditional pool
  by effective sample size (overlapping h-day windows count as n/h).
* Tail humility: an empirical pool cannot contain events that are not in the
  sample, so explicit stress scenarios can be mixed in.
* Accountability: ``walk_forward_winloss`` scores the regime mixture against
  the unconditional baseline (CRPS, VaR coverage, PIT). INCONCLUSIVE is not a
  pass, matching ARCHITECTURE.md.

This is research code. It does not trade and has not been validated on real
market data in this repository.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

EPS_LOSS = 1e-6  # below this expected loss, G/L is reported as NaN, not inf


# --------------------------------------------------------------------------
# 1. Regime probabilities
# --------------------------------------------------------------------------

def transition_matrix(labels: pd.Series, states: list[str] | None = None,
                      alpha: float = 1.0) -> pd.DataFrame:
    """Daily Markov transition matrix from a label history.

    ``alpha`` is a Dirichlet pseudo-count added to every cell so unseen
    transitions keep a small non-zero probability (rows always sum to 1).
    Pass only labels that were observable at the forecast date.
    """
    lab = labels.dropna().astype(str)
    states = states or sorted(lab.unique())
    idx = {s: i for i, s in enumerate(states)}
    counts = np.full((len(states), len(states)), float(alpha))
    a, b = lab.values[:-1], lab.values[1:]
    for x, y in zip(a, b):
        if x in idx and y in idx:
            counts[idx[x], idx[y]] += 1.0
    counts /= counts.sum(axis=1, keepdims=True)
    return pd.DataFrame(counts, index=states, columns=states)


def forward_regime_probs(current: str | pd.Series, A: pd.DataFrame,
                         horizon: int = 21) -> pd.Series:
    """P(S_{t+h} = j) by propagating the current state through A^h.

    ``current`` is either a state name (certain) or a probability Series over
    states (e.g. a filtered posterior). Today's state probability is NOT
    next month's probability -- that is the point of propagating.
    """
    states = list(A.index)
    if isinstance(current, str):
        p0 = pd.Series(0.0, index=states)
        p0[current] = 1.0
    else:
        p0 = current.reindex(states).fillna(0.0)
        p0 = p0 / p0.sum()
    Ah = np.linalg.matrix_power(A.values, int(horizon))
    return pd.Series(p0.values @ Ah, index=states, name=f"p_t+{horizon}")


# --------------------------------------------------------------------------
# 2. Regime-conditional forward-return pools
# --------------------------------------------------------------------------

def forward_returns(close: pd.DataFrame, horizon: int = 21) -> pd.DataFrame:
    """h-day simple forward return per asset, dated at the START of the window."""
    return close.shift(-horizon) / close - 1.0


@dataclass
class RegimePools:
    states: list[str]
    unconditional: np.ndarray               # (n, assets)
    by_state: dict[str, np.ndarray]         # state -> (n_s, assets)
    n_eff: dict[str, float]                 # overlap-adjusted sample size
    assets: list[str]
    horizon: int
    shrink_k: float
    stats: dict = field(default_factory=dict)

    def shrink_weight(self, s: str) -> float:
        """Weight on the regime pool (rest goes to the unconditional pool)."""
        n = self.n_eff.get(s, 0.0)
        return n / (n + self.shrink_k)


def build_pools(close: pd.DataFrame, labels: pd.Series, asof: pd.Timestamp,
                horizon: int = 21, shrink_k: float = 10.0) -> RegimePools:
    """Regime pools using only windows that fully elapsed by ``asof``.

    A window starting on day d uses close[d+h]; it is admitted only if d+h
    <= asof's position, so nothing after ``asof`` leaks in.
    """
    pos = int(close.index.searchsorted(pd.Timestamp(asof), side="right")) - 1
    if pos < horizon + 2:
        raise ValueError("not enough history before asof for one window")
    c = close.iloc[: pos + 1]
    # A full historical label panel may contain labels first observed well
    # after 'asof'. Using its global unique() leaks the *future ontology*
    # into past forecasts even if the return windows were truncated.
    asof_labels = labels.reindex(c.index)
    states = sorted(asof_labels.dropna().astype(str).unique())
    if not states:
        raise ValueError("no regime labels observable at forecast cutoff")
    fwd = forward_returns(c, horizon).iloc[: pos + 1 - horizon]
    lab = asof_labels.reindex(fwd.index)
    ok = fwd.notna().all(axis=1)
    fwd, lab = fwd[ok], lab[ok]
    # Include a regime observed recently at asof even if no h-day outcome
    # has matured for it yet; n_eff=0 makes its return pool fall back to
    # the unconditional historical sample rather than fabricate evidence.
    by_state, n_eff = {}, {}
    for s in states:
        m = (lab.astype(str) == s).values
        by_state[s] = fwd.values[m]
        n_eff[s] = m.sum() / horizon
    return RegimePools(states, fwd.values, by_state, n_eff,
                       list(close.columns), horizon, shrink_k,
                       {"n_windows": int(len(fwd)), "asof": str(c.index[-1])})


# --------------------------------------------------------------------------
# 3. Mixture simulation and portfolio metrics
# --------------------------------------------------------------------------

def simulate_asset_returns(pools: RegimePools, regime_probs: pd.Series,
                           n_sim: int = 20000, seed: int = 0,
                           stress: list[dict] | None = None) -> np.ndarray:
    """Draw joint asset-return scenarios from the regime mixture.

    stress: optional list of {"name", "prob", "returns": {asset: r}} mixed in
    with the given probability (taken pro rata from the regime mixture).
    Assets missing from a stress dict get 0.
    """
    rng = np.random.default_rng(seed)
    p = regime_probs.reindex(pools.states).fillna(0.0).values
    p = p / p.sum()
    out = np.empty((n_sim, pools.unconditional.shape[1]))
    stress = stress or []
    sp = np.array([s["prob"] for s in stress], float)
    if sp.sum() >= 1.0:
        raise ValueError("stress probabilities must sum to < 1")
    # component: -1 = regime mixture, k>=0 = stress k
    comp = rng.choice(len(stress) + 1, size=n_sim,
                      p=np.append(1 - sp.sum(), sp)) if len(stress) else \
        np.zeros(n_sim, int)
    reg = rng.choice(len(pools.states), size=n_sim, p=p)
    u = rng.random(n_sim)
    for i, s in enumerate(pools.states):
        sel = np.where((comp == 0) & (reg == i))[0]
        if not len(sel):
            continue
        pool = pools.by_state[s]
        use_regime = (u[sel] < pools.shrink_weight(s)) & (len(pool) > 0)
        src = np.where(use_regime[:, None],
                       pool[rng.integers(0, max(len(pool), 1), len(sel))]
                       if len(pool) else 0.0,
                       pools.unconditional[
                           rng.integers(0, len(pools.unconditional), len(sel))])
        out[sel] = src
    for k, st in enumerate(stress, start=1):
        sel = np.where(comp == k)[0]
        vec = np.array([st["returns"].get(a, 0.0) for a in pools.assets])
        out[sel] = vec
    return out


def portfolio_returns_from(asset_ret: np.ndarray, assets: list[str],
                           weights: dict[str, float], rf_period: float = 0.0
                           ) -> np.ndarray:
    """Weighted portfolio return. ``CASH`` earns ``rf_period`` (per horizon).

    Weights must sum to 1 (long-only, fully invested incl. cash).
    """
    tot = sum(weights.values())
    if abs(tot - 1.0) > 1e-6:
        raise ValueError(f"weights must sum to 1, got {tot:.6f}")
    rp = np.zeros(asset_ret.shape[0])
    for k, w in weights.items():
        if k == "CASH":
            rp += w * rf_period
        else:
            rp += w * asset_ret[:, assets.index(k)]
    return rp


def winloss_metrics(rp: np.ndarray, loss_threshold: float = -0.05,
                    alpha: float = 0.05) -> dict:
    """Reward-to-loss and tail metrics for simulated portfolio returns."""
    rp = np.asarray(rp, float)
    G = float(np.maximum(rp, 0).mean())
    L = float(np.maximum(-rp, 0).mean())
    q = float(np.quantile(rp, alpha))
    tail = rp[rp <= q]
    return {
        "expected_return": float(rp.mean()),
        "gain_G": G,
        "loss_L": L,
        "reward_to_loss": (G / L) if L > EPS_LOSS else float("nan"),
        "reward_to_loss_note": ("" if L > EPS_LOSS else
                                "expected loss ~0: ratio not reliable; "
                                "stress the tail"),
        "p_loss": float((rp < 0).mean()),
        "p_breach": float((rp < loss_threshold).mean()),
        "loss_threshold": loss_threshold,
        f"var{int((1 - alpha) * 100)}": q,
        f"es{int((1 - alpha) * 100)}": float(tail.mean()),
        "worst": float(rp.min()),
        "n_sim": int(len(rp)),
    }


def regime_contributions(pools: RegimePools, regime_probs: pd.Series,
                         weights: dict[str, float], rf_period: float = 0.0
                         ) -> pd.DataFrame:
    """Per-regime view: probability, mean portfolio return, and each regime's
    contribution to total expected gain and expected loss.

    Shows how a low-probability regime can dominate expected loss. Uses the
    shrunk regime pool (regime mean blended with unconditional mean).
    """
    rows = []
    unc = portfolio_returns_from(pools.unconditional, pools.assets, weights,
                                 rf_period)
    for s in pools.states:
        p = float(regime_probs.get(s, 0.0))
        pool = pools.by_state[s]
        a = pools.shrink_weight(s)
        r_s = (portfolio_returns_from(pool, pools.assets, weights, rf_period)
               if len(pool) else unc)
        # shrunk pool = mixture; its G/L contributions are linear in mixture
        g = a * np.maximum(r_s, 0).mean() + (1 - a) * np.maximum(unc, 0).mean()
        l = a * np.maximum(-r_s, 0).mean() + (1 - a) * np.maximum(-unc, 0).mean()
        m = a * r_s.mean() + (1 - a) * unc.mean()
        rows.append({"regime": s, "prob": p, "mean_return": float(m),
                     "n_eff": round(pools.n_eff[s], 1), "shrink_a": round(a, 2),
                     "gain_contrib": p * g, "loss_contrib": p * l})
    df = pd.DataFrame(rows).set_index("regime")
    tl = df["loss_contrib"].sum()
    df["share_of_expected_loss"] = df["loss_contrib"] / tl if tl > 0 else np.nan
    return df


def tail_sensitivity(pools: RegimePools, base_probs: pd.Series,
                     weights: dict[str, float], tail_regime: str,
                     grid=(0.0, 0.05, 0.10, 0.20, 0.30, 0.50),
                     rf_period: float = 0.0, n_sim: int = 20000,
                     seed: int = 0) -> pd.DataFrame:
    """Vary one regime's probability, rescaling the others pro rata.

    Mirrors the spec's funding-shock calculator, but on the empirical
    mixture instead of hand-typed scenario returns.
    """
    others = [s for s in base_probs.index if s != tail_regime]
    rest = base_probs[others] / base_probs[others].sum()
    rows = []
    for q in grid:
        p = (rest * (1 - q)).reindex(base_probs.index).fillna(0.0)
        p[tail_regime] = q
        ar = simulate_asset_returns(pools, p, n_sim, seed)
        m = winloss_metrics(portfolio_returns_from(ar, pools.assets, weights,
                                                   rf_period))
        rows.append({f"p_{tail_regime}": q, "exp_ret": m["expected_return"],
                     "reward_to_loss": m["reward_to_loss"],
                     "es95": m["es95"], "p_loss": m["p_loss"]})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 4. Decision gate (initial research rules from the spec, not tuned values)
# --------------------------------------------------------------------------

def _finite_research_metric(value: object) -> float | None:
    """No bool/string/coerced or nonfinite numerical evidence is decision-grade."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)):
        return None
    try:
        measurement = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return measurement if np.isfinite(measurement) else None


def decision_gate(regime_probs: pd.Series, current: dict, proposed: dict,
                  min_confidence: float = 0.45, min_net_gain: float = 0.0,
                  es_budget: float = -0.10, data_ok: bool = True) -> dict:
    """Research-only advisory: net gain + finite ES + fresh evidence.

    A legacy 'act' flag is retained for research callers, but it cannot
    authorize paper/live orders, override the independent final risk gate,
    or certify calibrated probabilities or original source provenance.
    """
    if (not isinstance(regime_probs, pd.Series)
            or regime_probs.empty or not regime_probs.index.is_unique
            or any(type(name) is not str or not name.strip()
                   for name in regime_probs.index)
            or getattr(regime_probs.dtype, "kind", "") not in "iuf"):
        raise ValueError("invalid research regime probability vector")
    try:
        probs = regime_probs.to_numpy(dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("invalid research regime probability vector") from exc
    if (not np.isfinite(probs).all() or (probs < 0).any()
            or (probs > 1).any()
            or abs(float(np.sum(probs)) - 1.0) > 1e-8):
        raise ValueError("regime probabilities must be finite unit mass")
    confidence = _finite_research_metric(min_confidence)
    minimum_gain = _finite_research_metric(min_net_gain)
    budget = _finite_research_metric(es_budget)
    if (confidence is None or not 0.0 <= confidence <= 1.0
            or minimum_gain is None or minimum_gain < 0.0
            or budget is None or not -1.0 <= budget <= 1.0
            or type(data_ok) is not bool):
        raise ValueError("invalid research advisory risk or data controls")
    if not isinstance(current, dict) or not isinstance(proposed, dict):
        raise ValueError("research advisory requires current and proposed metrics")

    flags: list[str] = []
    ok = True
    top = float(probs.max())
    mixed = top < confidence
    if mixed:
        flags.append(f"mixed regime (max p={top:.2f} < {confidence}): "
                     "do not force a single-state label")
    if not data_ok:
        flags.append("provisional: stale/misaligned data; no automatic change")
        ok = False

    ec = _finite_research_metric(current.get("expected_return"))
    ep = _finite_research_metric(proposed.get("expected_return"))
    if ec is None or ep is None:
        flags.append("finite typed expected_return (net of costs) required "
                     "on both sides; cannot judge the proposal")
        ok = False
    elif ep - ec <= minimum_gain:
        flags.append(f"net expected-return gain {ep - ec:+.4f} <= "
                     f"{minimum_gain}: hold")
        ok = False

    es95 = _finite_research_metric(proposed.get("es95"))
    if es95 is None:
        flags.append("finite typed proposed ES95 required: hold")
        ok = False
    elif es95 < budget:
        flags.append(f"ES95 {es95:.1%} breaches budget {budget:.0%}: "
                     "reject/reduce")
        ok = False
    return {
        "act": bool(ok), "mixed_regime": bool(mixed),
        "top_regime_prob": top, "flags": flags,
        "reward_to_loss_current": current.get("reward_to_loss"),
        "reward_to_loss_proposed": proposed.get("reward_to_loss"),
        # This is a statistical screening rule, never a permission grant.
        "research_rule_only": True,
        "new_risk_authorized": False,
        "broker_execution_allowed": False,
        "promotion_authorized": False,
    }

# --------------------------------------------------------------------------
# 5. Walk-forward calibration (prove it before using it)
# --------------------------------------------------------------------------

def _crps(samples: np.ndarray, y: float) -> float:
    """CRPS of an empirical forecast distribution vs a realized value."""
    x = np.sort(np.asarray(samples, float))
    n = len(x)
    term1 = np.abs(x - y).mean()
    # mean |X - X'| via sorted formula
    i = np.arange(1, n + 1)
    term2 = (2.0 / (n * n)) * np.sum((2 * i - n - 1) * x)
    return float(term1 - 0.5 * term2)


def walk_forward_winloss(close: pd.DataFrame, labels: pd.Series,
                         weights: dict[str, float], horizon: int = 21,
                         min_train: int = 756, step: int | None = None,
                         n_sim: int = 4000, rf_period: float = 0.0,
                         shrink_k: float = 10.0, seed: int = 0) -> dict:
    """Score the regime-mixture forecast against the unconditional baseline.

    At each forecast date t: estimate A and pools from data through t only,
    forecast the h-day portfolio distribution, then score the realized
    return. Non-overlapping by default (step = horizon).

    Reported: mean CRPS (lower is better) for regime-mixture vs unconditional,
    paired difference with an approximate 95% CI, 5%-VaR exceedance rate
    (target 5%), and PIT values. A verdict of INCONCLUSIVE is NOT a pass.
    """
    step = step or horizon
    if (not isinstance(close, pd.DataFrame)
            or not isinstance(close.index, pd.DatetimeIndex)
            or close.index.hasnans or not close.index.is_unique
            or not close.index.is_monotonic_increasing
            or not isinstance(labels, pd.Series)
            or not isinstance(labels.index, pd.DatetimeIndex)
            or labels.index.hasnans or not labels.index.is_unique
            or not labels.index.is_monotonic_increasing):
        raise ValueError("winloss walk-forward requires sorted unique dated source clocks")
    if (close.index.tz is None) != (labels.index.tz is None):
        raise ValueError("winloss close and regime label clock awareness mismatch")
    px = close[[c for c in close.columns]]
    idx = px.index
    asset_cols = list(px.columns)
    rows = []
    for i in range(min_train, len(idx) - horizon, step):
        t = idx[i]
        # Label observations and close sessions can have different row
        # counts or shifted publication clocks. Slice by the *timestamp* of
        # the current price decision, never the index count 'i'.
        lab_t = labels.reindex(idx[: i + 1])
        cur = lab_t.dropna()
        if cur.empty:
            continue
        try:
            pools = build_pools(px, labels, t, horizon, shrink_k)
        except ValueError:
            continue
        A = transition_matrix(lab_t, pools.states)
        p = forward_regime_probs(str(cur.iloc[-1]), A, horizon)
        ar = simulate_asset_returns(pools, p, n_sim, seed + i)
        rp = portfolio_returns_from(ar, asset_cols, weights, rf_period)
        uni = portfolio_returns_from(pools.unconditional, asset_cols, weights,
                                     rf_period)
        real_assets = (px.iloc[i + horizon] / px.iloc[i] - 1.0).values
        y = float(portfolio_returns_from(real_assets[None, :], asset_cols,
                                         weights, rf_period)[0])
        var5 = float(np.quantile(rp, 0.05))
        rows.append({"date": t, "realized": y,
                     "crps_regime": _crps(rp, y),
                     "crps_uncond": _crps(uni, y),
                     "pit": float((rp <= y).mean()),
                     "var5": var5, "breach": bool(y < var5),
                     "top_regime": p.idxmax(), "top_p": float(p.max())})
    df = pd.DataFrame(rows)
    if df.empty:
        return {"folds": df, "summary": {"verdict": "INCONCLUSIVE (no folds)",
                                         "n_folds": 0,
                                         "source_first_known_attested": False,
                                         "economic_alpha_verified": False,
                                         "broker_execution_allowed": False}}
    d = df["crps_uncond"] - df["crps_regime"]  # >0 => regime mixture better
    n = len(d)
    mean = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    lo, hi = mean - 1.96 * se, mean + 1.96 * se
    scale = float(df["crps_uncond"].mean())
    if n < 20:
        verdict = "INCONCLUSIVE (fewer than 20 folds)"
    elif lo > 0:
        verdict = "REGIME MIXTURE BETTER"
    elif hi < 0:
        verdict = "REGIME MIXTURE WORSE"
    else:
        verdict = "INCONCLUSIVE"
    summary = {
        "n_folds": n,
        "crps_regime": float(df["crps_regime"].mean()),
        "crps_uncond": scale,
        "crps_improvement": mean,
        "crps_improvement_rel": mean / scale if scale else float("nan"),
        "ci95": (lo, hi),
        "var5_breach_rate": float(df["breach"].mean()),
        "var5_target": 0.05,
        "pit_mean": float(df["pit"].mean()),   # ~0.5 if centered
        "verdict": verdict,
        "source_first_known_attested": False,
        "economic_alpha_verified": False,
        "broker_execution_allowed": False,
    }
    return {"folds": df, "summary": summary}
