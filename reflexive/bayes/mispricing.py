"""Bayesian mispricing layer.

Thesis: every price embeds an *implied prior* over market assumptions (Fed
path, inflation, growth, vol, credit). Edge = posterior - implied, where the
posterior updates the implied prior on the 10-factor evidence.

Two edges fall out:
  1. The market's assumptions are WRONG about fundamentals (expectation gap).
  2. The market's assumptions are about to CHANGE (reflexive repricing).
     Here you predict the repricing itself -- the shock/decay classifier and
     channel decomposition are the likelihood for this.

Updating is Gaussian-conjugate and deliberately transparent: the posterior is
a precision-weighted blend of the implied prior and the evidence estimate.
Wide posterior -> no trade, however juicy the gap looks.

All implied reads are labeled with their source and proxy limitations.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Assumption:
    name: str
    label: str
    implied: float  # market-implied estimate (level)
    implied_std: float  # typical 1-month move of the implied read
    source: str  # where the implied read came from
    units: str = ""


@dataclass
class Posterior:
    name: str
    implied: float
    implied_std: float
    evidence_est: float  # what the 10-factor evidence implies
    evidence_std: float
    posterior: float
    posterior_std: float
    edge: float  # posterior - implied (in native units)
    edge_z: float  # edge / posterior_std  (the bet signal)
    repricing_p: float  # P(the implied prior itself reprices)
    bet_score: float  # edge_z * repricing_p
    evidence_notes: list = field(default_factory=list)


def _typical_move(s: pd.Series, window: int = 63) -> float:
    """Std of daily changes x sqrt(21): how much the series moves in a month."""
    d = s.dropna().diff()
    v = d.rolling(window).std().iloc[-1] if len(d) > window else d.std()
    return float(v * np.sqrt(21)) if pd.notna(v) and v > 0 else np.nan


def _last(s: pd.Series) -> float:
    s = s.dropna()
    return float(s.iloc[-1]) if len(s) else np.nan


def extract_implied_prior(state) -> dict[str, Assumption]:
    """Read priced-in assumptions off market prices.

    Proxies are honest about what they are:
      inflation  = 10y breakeven (T10YIE) -- term proxy, not 1y CPI swaps
      real_yield = 10y nominal - breakeven
      growth     = 10y-2y slope mapped to a growth-expectation z (unitless)
      credit     = HY spread level (default-concern proxy)
      vol        = VIX if present else 21d realized vol x 100
    """
    out: dict[str, Assumption] = {}
    m = state.macro

    # vol works price-only (VIX preferred, realized vol as honest proxy)
    if "SPY" in state.close.columns:
        if "^VIX" in state.close.columns:
            v = _last(state.close["^VIX"])
            out["vol"] = Assumption(
                "vol", "Market-implied vol", v, v * 0.2, "VIX", "pts"
            )
        else:
            rv = (
                np.log(state.close["SPY"]).diff().rolling(21).std() * np.sqrt(252) * 100
            ).dropna()
            if len(rv):
                out["vol"] = Assumption(
                    "vol",
                    "Realized vol (implied proxy)",
                    _last(rv),
                    _typical_move(rv),
                    "21d realized vol; no options feed",
                    "pts",
                )

    if m is None or m.empty:
        # price-only mode: vol read only; macro assumptions need FRED
        return {
            k: a
            for k, a in out.items()
            if pd.notna(a.implied) and pd.notna(a.implied_std)
        }

    if "T10YIE" in m:
        s = m["T10YIE"].dropna()
        if len(s):
            out["inflation"] = Assumption(
                "inflation",
                "Market-implied inflation",
                _last(s),
                _typical_move(s),
                "10y breakeven (T10YIE); term proxy",
                "pp",
            )
    if "DGS10" in m and "T10YIE" in m:
        s = (m["DGS10"] - m["T10YIE"]).dropna()
        if len(s):
            out["real_yield"] = Assumption(
                "real_yield",
                "Market-implied real yield",
                _last(s),
                _typical_move(s),
                "10y nominal - breakeven",
                "pp",
            )
    if "DGS10" in m and "DGS2" in m:
        s = (m["DGS10"] - m["DGS2"]).dropna()
        if len(s):
            out["growth"] = Assumption(
                "growth",
                "Market-implied growth (curve slope)",
                _last(s),
                _typical_move(s),
                "10y-2y slope; directional proxy",
                "pp",
            )
    if "BAMLH0A0HYM2" in m:
        s = m["BAMLH0A0HYM2"].dropna()
        if len(s):
            out["credit"] = Assumption(
                "credit",
                "Market-implied credit stress",
                _last(s),
                _typical_move(s),
                "HY spread; default-concern proxy",
                "bps",
            )
    return {
        k: a for k, a in out.items() if pd.notna(a.implied) and pd.notna(a.implied_std)
    }


def _z(s: pd.Series, window: int = 252) -> pd.Series:
    mu = s.rolling(window, min_periods=63).mean()
    sd = s.rolling(window, min_periods=63).std()
    return (s - mu) / sd.replace(0, np.nan)


# Evidence parameters: sensitivity (native units per blended z) and the
# per-term weights used in the z-blend. These were hardcoded heuristics;
# they are now tunable data so calibrate.py can grid-search them against
# labeled cases. See reflexive/bayes/CALIBRATION.md for provenance.
EVIDENCE_PARAMS = {
    "inflation": {
        "sens": 0.15,  # pp per z
        "weights": {
            "weekend gold fear (PAXG)": 1.0,
            "inflation expectation gap": 1.0,
        },
    },
    "real_yield": {
        "sens": 0.20,  # pp per z
        "weights": {
            "real 10y yield level": 1.0,
            "rates-channel pressure": 0.75,
        },
    },
    "growth": {
        "sens": 0.25,
        "weights": {
            "growth composite": 1.0,
            "equity trend 63d": 0.5,
        },
    },
    "credit": {
        "sens": 25.0,  # bps per z
        "weights": {
            "HY spread z": 1.0,
            "HY spread velocity": 0.5,
        },
    },
    "vol": {
        "sens": 2.0,  # pts per z
        "weights": {
            "realized vol z": 1.0,
            "vol acceleration": 0.5,
            "energy shock day": 1.0,
        },
    },
}


def evidence_for_assumption(state, name: str, params=None):
    """Map 10-factor readings to an evidence estimate for one assumption.

    Returns (evidence_est, evidence_std, notes) in the assumption's native
    units, via: evidence_est = sensitivity * z_blend, where z_blend is the
    weight-blended factor z-scores. Sensitivities/weights come from
    EVIDENCE_PARAMS; pass `params` to override (used by calibrate.py's
    grid search). Calibrated values live in CALIBRATION.md -- treat the
    defaults as tuned, not worshipped.
    """
    p = params or EVIDENCE_PARAMS
    if name not in p:
        return 0.0, np.inf, [("no mapping", 0.0, 0.0)]
    cfg = p[name]
    sens = cfg["sens"]
    weights = cfg["weights"]

    f = state.factors
    idx = state.close.index
    notes: list[tuple[str, float, float]] = []  # (title, z, weight)

    def add(title, z):
        w = weights.get(title, 1.0)
        z = pd.Series(z, index=idx).ffill().fillna(0.0)
        notes.append((title, float(z.iloc[-1]), w))

    if name == "inflation":
        oh = f.get("offhours")
        if oh is not None and "weekend_fear" in oh:
            add("weekend gold fear (PAXG)", oh["weekend_fear"])
        fund = f.get("fundamental")
        if fund is not None and "expect_gap_infl" in fund:
            add("inflation expectation gap", _z(fund["expect_gap_infl"].dropna()))
    elif name == "real_yield":
        fc = f.get("fincond")
        if fc is not None and "real_10y" in fc:
            add("real 10y yield level", _z(fc["real_10y"].dropna()))
        # channel pressure: rates dominating gold while yields flat
        add("rates-channel pressure", _channel_pressure_z(state))
    elif name == "growth":
        fund = f.get("fundamental")
        if fund is not None and "growth_composite" in fund:
            add("growth composite", fund["growth_composite"].fillna(0))
        tr = f.get("trend")
        if tr is not None and ("SPY", "trend_63d") in tr.columns:
            add("equity trend 63d", tr[("SPY", "trend_63d")].fillna(0))
    elif name == "credit":
        fc = f.get("fincond")
        if fc is not None and "hy_spread_z" in fc:
            add("HY spread z", fc["hy_spread_z"].fillna(0))
        if fc is not None and "d_hy" in fc:
            add("HY spread velocity", _z(fc["d_hy"].dropna()))
    elif name == "vol":
        vol = f.get("volatility")
        if vol is not None and ("SPY", "vol_z") in vol.columns:
            add("realized vol z", vol[("SPY", "vol_z")].fillna(0))
        if vol is not None and ("SPY", "vol_accel") in vol.columns:
            add("vol acceleration", _z(vol[("SPY", "vol_accel")].dropna()))
        # DISABLED 2026-10-23 (prior design decision, quant-lead review P0): the
        # shock-day term. A full-history test (727 Brent shock days,
        # 1990-2026; reproduced on independent data) showed the OPPOSITE
        # sign: after >4% Brent days, VIX fell over the next 5-20 days
        # (P(up) ~32-39% vs ~46-48% base). The term was calibrated on the
        # single Oct-2026 episode. _shock_day_z stays as a detector for
        # the events/shock screen, but it must not enter vol evidence
        # until a conditional version passes a full-history test.

    if not notes:
        return 0.0, np.inf, []
    zs = np.array([z for _, z, _ in notes])
    ws = np.array([w for _, _, w in notes])
    z_blend = float(np.sum(zs * ws) / np.sum(ws))
    # evidence is noisier than the market read: std scales with disagreement
    evidence_std = sens * (1.0 + 0.5 * float(np.std(zs)))
    return sens * z_blend, evidence_std, notes


def _shock_day_z(state) -> pd.Series:
    """Score for 'today is an energy-shock day': +2.0 on a shock, else 0.

    A same-day Brent move beyond the detect_energy_shock threshold (4%)
    is a vol event in either direction. Trailing realized-vol terms
    cannot see it -- they average the calm before the shock. Uses BZ=F
    when present, USO as fallback. Returns a constant series (matching
    _channel_pressure_z's convention) so `add` reads the last day.
    """
    idx = state.close.index
    try:
        for col in ("BZ=F", "USO"):
            if col in state.close.columns:
                ret = state.close[col].pct_change().dropna()
                if not len(ret):
                    return pd.Series(0.0, index=idx)
                today = float(ret.iloc[-1])
                val = 2.0 if abs(today) > 0.04 else 0.0
                return pd.Series(val, index=idx)
        return pd.Series(0.0, index=idx)
    except (ValueError, TypeError, KeyError, IndexError, np.linalg.LinAlgError):
        return pd.Series(0.0, index=idx)


def _channel_pressure_z(state) -> pd.Series:
    """Do rates dominate gold's moves while the curve hasn't repriced?

    Positive = pressure for higher yields than priced in.
    """
    idx = state.close.index
    try:
        # NOTE: was `from .events import ...` -- broke in the feature-hierarchy
        # reorg (no reflexive/bayes/events.py); the function lives in core.
        from ..core.events import decompose_gold_move

        gold_ret = (
            state.close["GLD"].pct_change()
            if "GLD" in state.close
            else state.close["SPY"].pct_change()
        )
        m = state.macro
        d_ry = m["DGS10"].diff() if m is not None and "DGS10" in m else None
        _, dom = decompose_gold_move(gold_ret, d_real_yield=d_ry)
        share = (dom.tail(20) == "rates").mean()
        return pd.Series((share - 0.33) * 3.0, index=idx)
    except (ValueError, TypeError, KeyError, IndexError, np.linalg.LinAlgError):
        return pd.Series(0.0, index=idx)


def bayesian_update(
    prior_mean: float, prior_var: float, obs_mean: float, obs_var: float
):
    """Gaussian conjugate update. Returns (posterior_mean, posterior_var)."""
    p_prior, p_obs = 1.0 / prior_var, 1.0 / obs_var
    post_var = 1.0 / (p_prior + p_obs)
    post_mean = post_var * (p_prior * prior_mean + p_obs * obs_mean)
    return post_mean, post_var


def repricing_probability(state) -> float:
    """P(the market's implied prior itself reprices soon).

    Rises with: recent amplify-regime shocks, critical loop gain,
    elevated weekend fear. This is the reflexive second edge.
    """
    score = 0
    ev = state.events
    if ev is not None and not ev.empty and len(state.close):
        # window in DAYS, not events: the events frame is sparse (only
        # shock days), so tail(20) spanned years and the flag stuck on --
        # the constant-0.45 bug (2026-10-21 E6). "Recent" = the last 20
        # trading days, matching the gain check below.
        cutoff = state.close.index[max(0, len(state.close) - 21)]
        recent = ev[ev.index >= cutoff]
        if (recent["regime"] == "amplify").any():
            score += 1
    g = state.gain
    if (
        g is not None
        and not g.empty
        and "stability" in g.columns
        and (g["stability"].tail(20) == "amplifying").any()
    ):
            score += 1
    oh = state.factors.get("offhours")
    if (
        oh is not None
        and not oh.empty
        and "weekend_fear" in oh.columns
        and oh["weekend_fear"].abs().tail(4).max() > 2.0
    ):
            score += 1
    return min(1.0, 0.2 + 0.25 * score)


def mispricing_report(state) -> pd.DataFrame:
    """One row per assumption: implied vs posterior, edge, conviction."""
    priors = extract_implied_prior(state)
    rp = repricing_probability(state)
    rows = []
    for name, a in priors.items():
        ev_est, ev_std, notes = evidence_for_assumption(state, name)
        post, post_var = bayesian_update(
            a.implied, a.implied_std**2, a.implied + ev_est, ev_std**2
        )
        post_std = float(np.sqrt(post_var))
        edge = post - a.implied
        edge_z = edge / post_std if post_std > 0 else 0.0
        rows.append(
            {
                "assumption": name,
                "label": a.label,
                "implied": round(a.implied, 3),
                "implied_std": round(a.implied_std, 3),
                "evidence_est": round(ev_est, 3),
                "posterior": round(post, 3),
                "posterior_std": round(post_std, 3),
                "edge": round(edge, 3),
                "edge_z": round(float(edge_z), 2),
                "repricing_p": round(rp, 2),
                "bet_score": round(float(edge_z) * rp, 2),
                "source": a.source,
                "evidence_notes": [(t, round(z, 2)) for t, z, _ in notes],
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(
            "bet_score", key=lambda s: s.abs(), ascending=False
        ).reset_index(drop=True)
    return df
