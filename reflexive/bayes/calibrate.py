"""Calibrate the Bayesian evidence sensitivities against labeled cases.

The evidence parameters in mispricing.EVIDENCE_PARAMS (sensitivities and
term weights) started as documented heuristics. This module grid-searches
them against the labeled Oct-2026 Hormuz/Ukraine energy-shock case
(events/oct2026_hormuz_ukraine.md) and reports which settings are
sign-correct.

What the labeled case says (the ground truth we score against):
  - Brent +5% intraday on the Hormuz shipping attacks -> inflation
    expectations rose (oil -> hawkish Fed repricing).
  - PAXG (24/7 gold) FELL 0.04-0.38% over the escalation weekend instead of
    rallying -> the safe-haven bid was overpowered by the expectations
    channel (Factor 4 > Factor 5).
  - Real yields / USD responded hawkishly -> upward pressure on yields
    vs what was priced in.

So on the labeled case the correct outputs are:
  - evidence_for_assumption(state, "real_yield")  > 0  (rates dominated)
  - evidence_for_assumption(state, "inflation")   > 0  (oil -> expectations)
  - real_yield's signal stronger than inflation's (the rates channel was
    the *dominant* tradeable read, not just a positive one).

Honest limitations (read before trusting the output):
  - ONE labeled case. This is a sign-correctness smoke test, not a
    statistical fit. Do not over-interpret small "wins".
  - The case narrative is encoded as factor z-scores by hand (see
    LABELED_Z). The calibration is only as good as that encoding.
  - _channel_pressure_z only passes d_real_yield to decompose_gold_move,
    so "rates" wins by construction whenever the import works. Its output
    is directionally right for this case but the function is crude --
    it cannot distinguish genuine dominance from single-channel measurement.

Usage:
    python -m reflexive.bayes.calibrate          # run grid search + report
    python -m reflexive.bayes.calibrate --write  # also write CALIBRATION.md
"""

from __future__ import annotations

import argparse
import copy
import itertools
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from .mispricing import EVIDENCE_PARAMS, evidence_for_assumption

if TYPE_CHECKING:
    from ..core.state import MarketState

# ---------------------------------------------------------------------------
# Labeled case -> factor z-scores.
#
# Each entry is (assumption, term_title, target_z, rationale). The synthetic
# state is built so that evidence_for_assumption extracts approximately
# these z-scores for each term. Rationale quotes the case file.
# ---------------------------------------------------------------------------
LABELED_Z = [
    # inflation assumption
    (
        "inflation",
        "weekend gold fear (PAXG)",
        -0.5,
        (
            "PAXG fell 0.04-0.38% on the escalation weekend: the naive fear read "
            "was negative even as expectations repriced hawkish."
        ),
    ),
    (
        "inflation",
        "inflation expectation gap",
        2.5,
        (
            "Brent +5% intraday to $105, $110 high: a textbook oil -> inflation-"
            "expectations impulse."
        ),
    ),
    # real_yield assumption
    (
        "real_yield",
        "real 10y yield level",
        1.5,
        "Real yields / USD responded hawkishly to the escalation.",
    ),
    (
        "real_yield",
        "rates-channel pressure",
        2.0,
        (
            "For gold to fall while tankers burned, the expectations channel "
            "(Factor 4) had to overpower safe-haven flow (Factor 5). Set via "
            "price construction so _channel_pressure_z fires positive."
        ),
    ),
]


def _series_with_terminal_z(n: int, target_z: float, seed: int = 7) -> pd.Series:
    """Build a length-n series whose rolling _z() ends near target_z.

    Uses a flat baseline with a terminal impulse sized to land the z-score.
    The exact value is verified, not assumed (see build_labeled_state).
    """
    rng = np.random.default_rng(seed)
    base = rng.standard_normal(n) * 0.1
    # terminal impulse: z ~= impulse / rolling_std; rolling_std ~= 0.1
    base[-1] += target_z * 0.1
    idx = pd.bdate_range("2025-01-01", periods=n)
    return pd.Series(base, index=idx)


def build_labeled_state() -> MarketState:
    """Synthetic MarketState encoding the Hormuz/Ukraine labeled case.

    Factor panels are constructed so each evidence term extracts the
    LABELED_Z target z-score. Price/macro panels are built so
    _channel_pressure_z (rates dominance of gold) fires positive, matching
    the case's Factor-4-over-Factor-5 read.
    """
    from ..core.state import MarketState

    n = 300
    idx = pd.bdate_range("2025-01-01", periods=n)

    # --- factor panels: one series per evidence term, terminal z = target
    zmap = {(a, t): z for a, t, z, _ in LABELED_Z}

    offhours = pd.DataFrame(
        {
            "weekend_fear": _series_with_terminal_z(
                n, zmap[("inflation", "weekend gold fear (PAXG)")], seed=11
            )
        },
        index=idx,
    )
    fundamental = pd.DataFrame(
        {
            "expect_gap_infl": _series_with_terminal_z(
                n, zmap[("inflation", "inflation expectation gap")], seed=12
            ),
            "growth_composite": _series_with_terminal_z(n, 0.0, seed=13),
        },
        index=idx,
    )
    fincond = pd.DataFrame(
        {
            "real_10y": _series_with_terminal_z(
                n, zmap[("real_yield", "real 10y yield level")], seed=14
            ),
            "hy_spread_z": _series_with_terminal_z(n, 0.2, seed=15),
            "d_hy": _series_with_terminal_z(n, 0.0, seed=16),
        },
        index=idx,
    )
    trend = pd.DataFrame(
        {("SPY", "trend_63d"): _series_with_terminal_z(n, 0.0, seed=17)},
        index=idx,
    )
    trend.columns = pd.MultiIndex.from_tuples(trend.columns)
    volatility = pd.DataFrame(
        {
            ("SPY", "vol_z"): _series_with_terminal_z(n, 0.8, seed=18),
            ("SPY", "vol_accel"): _series_with_terminal_z(n, 0.0, seed=19),
        },
        index=idx,
    )
    volatility.columns = pd.MultiIndex.from_tuples(volatility.columns)

    # --- prices: gold driven by real-yield changes (rates dominate by
    # construction); DGS10 rises into the end (hawkish repricing).
    rng = np.random.default_rng(21)
    d_ry = np.concatenate(
        [rng.standard_normal(n - 20) * 0.02, np.linspace(0.02, 0.15, 20)]
    )
    dgs10 = 4.0 + np.cumsum(d_ry) * 0.1
    # gold falls as yields rise: negative beta to d_ry + noise
    gold_ret = -8.0 * d_ry + rng.standard_normal(n) * 0.005
    gld = 100 * np.exp(np.cumsum(gold_ret))
    spy = 100 * np.exp(np.cumsum(rng.standard_normal(n) * 0.01))

    close = pd.DataFrame({"GLD": gld, "SPY": spy}, index=idx)
    macro = pd.DataFrame({"DGS10": dgs10}, index=idx)

    return MarketState(
        close=close,
        macro=macro,
        factors={
            "offhours": offhours,
            "fundamental": fundamental,
            "fincond": fincond,
            "trend": trend,
            "volatility": volatility,
        },
    )


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def score_parameters(params: dict, state) -> dict:
    """Score one parameter setting on the labeled case.

    Returns dict with per-assumption evidence and a total score.
    Higher is better. The score is deliberately coarse: with one labeled
    case, fine distinctions are noise.
    """
    out = {}
    for name in ("real_yield", "inflation"):
        est, std, notes = evidence_for_assumption(state, name, params=params)
        out[name] = {"est": est, "std": std, "notes": notes}

    ry, inf = out["real_yield"], out["inflation"]
    score = 0
    checks = []
    # sign-correctness: the two load-bearing requirements
    if ry["est"] > 0:
        score += 2
        checks.append("real_yield positive (+2)")
    else:
        checks.append("real_yield NOT positive (+0) <-- FAIL")
    if inf["est"] > 0:
        score += 2
        checks.append("inflation positive (+2)")
    else:
        checks.append("inflation NOT positive (+0) <-- FAIL")
    # dominance: the rates channel was THE tradeable read
    if ry["est"] > inf["est"] > 0:
        score += 1
        checks.append("real_yield dominates inflation (+1)")
    # sanity: evidence shouldn't be absurdly noisy
    for name in ("real_yield", "inflation"):
        sens = params[name]["sens"]
        if out[name]["std"] > 5 * sens:
            score -= 1
            checks.append(f"{name} std too large (-1)")
    out["score"] = score
    out["checks"] = checks
    return out


def _param_distance(p: dict, q: dict) -> float:
    """L1 distance between two param dicts (for conservative tie-breaking)."""
    d = 0.0
    for name in p:
        d += abs(p[name]["sens"] - q[name]["sens"]) / max(q[name]["sens"], 1e-9)
        for t in p[name]["weights"]:
            d += abs(p[name]["weights"][t] - q[name]["weights"][t])
    return d


GRID = {
    # (assumption, field, term) -> candidate values
    ("real_yield", "sens", None): [0.10, 0.15, 0.20, 0.25, 0.30],
    ("real_yield", "weights", "rates-channel pressure"): [0.5, 0.75, 1.0, 1.25, 1.5],
    ("real_yield", "weights", "real 10y yield level"): [0.75, 1.0, 1.25],
    ("inflation", "sens", None): [0.10, 0.15, 0.20, 0.25],
    ("inflation", "weights", "weekend gold fear (PAXG)"): [0.5, 1.0, 1.5],
    ("inflation", "weights", "inflation expectation gap"): [0.75, 1.0, 1.25],
}


def grid_search(state, grid=None, verbose=True) -> list[dict]:
    """Grid-search evidence params; return ranked list of (params, result)."""
    grid = grid or GRID
    keys = list(grid.keys())
    results = []
    for combo in itertools.product(*[grid[k] for k in keys]):
        cand = copy.deepcopy(EVIDENCE_PARAMS)
        for (name, field, term), val in zip(keys, combo):
            if field == "sens":
                cand[name]["sens"] = val
            else:
                cand[name]["weights"][term] = val
        res = score_parameters(cand, state)
        # conservative tie-break: prefer params closest to current defaults
        results.append((cand, res, _param_distance(cand, EVIDENCE_PARAMS)))
    # sort by score desc, then distance asc
    results.sort(key=lambda r: (-r[1]["score"], r[2]))
    if verbose:
        print(f"searched {len(results)} combos; best score {results[0][1]['score']}")
    return results


def _fmt_params(p: dict) -> str:
    lines = []
    for name, cfg in p.items():
        lines.append(f"  {name}: sens={cfg['sens']}")
        for t, w in cfg["weights"].items():
            lines.append(f"    {t}: weight={w}")
    return "\n".join(lines)


def run_calibration(write=False) -> dict:
    """Run the grid search, print the report, optionally write CALIBRATION.md."""
    state = build_labeled_state()

    # verify the synthetic state actually encodes what we claim
    print("labeled-state check (extracted z vs target):")
    for name, term, target, _ in LABELED_Z:
        _est, _, notes = evidence_for_assumption(state, name)
        got = next((z for t, z, _ in notes if t == term), None)
        flag = "OK " if got is not None and abs(got - target) < 0.6 else "WARN"
        print(
            f"  [{flag}] {name}/{term}: target {target:+.1f}, extracted {got:+.2f}"
            if got is not None
            else "  [WARN] missing"
        )

    # baseline: current defaults
    base = score_parameters(EVIDENCE_PARAMS, state)
    print(f"\nbaseline (current defaults) score: {base['score']}")
    for c in base["checks"]:
        print(f"  - {c}")

    ranked = grid_search(state)
    best_params, best_res, best_dist = ranked[0]
    print(
        f"\nbest score: {best_res['score']} (distance from defaults: {best_dist:.2f})"
    )
    for c in best_res["checks"]:
        print(f"  - {c}")
    print("\nbest params:")
    print(_fmt_params(best_params))

    changed = best_dist > 1e-9
    if changed:
        print("\nbest differs from current defaults -- review before applying.")
    else:
        print("\nbest == current defaults: heuristics survive the labeled case.")

    report = {
        "baseline_score": base["score"],
        "best_score": best_res["score"],
        "best_params": best_params,
        "best_checks": best_res["checks"],
        "changed": changed,
        "n_combos": len(ranked),
    }
    if write:
        path = Path(__file__).with_name("CALIBRATION.md")
        path.write_text(render_calibration_md(report))
        print(f"\nwrote {path}")
    return report


def render_calibration_md(report: dict) -> str:
    p = report["best_params"]
    lines = [
        "# Evidence-parameter calibration",
        "",
        "Calibrated against the labeled Oct-2026 Hormuz/Ukraine energy-shock",
        "case (`events/oct2026_hormuz_ukraine.md`) via",
        "`reflexive/bayes/calibrate.py`.",
        "",
        "## Method",
        "",
        f"Grid-searched {report['n_combos']} sensitivity x weight combinations.",
        "Scored on sign-correctness: real_yield evidence > 0 (rates channel",
        "dominated), inflation evidence > 0 (oil -> expectations), plus a",
        "dominance bonus when the rates signal exceeds the inflation signal.",
        "Ties broken conservatively toward the pre-existing defaults.",
        "",
        f"Baseline (pre-calibration defaults) score: {report['baseline_score']}.",
        f"Best score: {report['best_score']}.",
        "",
        "## Calibrated parameters",
        "",
        "```python",
        "EVIDENCE_PARAMS = {",
    ]
    for name, cfg in p.items():
        lines.append(f'    "{name}": {{"sens": {cfg["sens"]},')
        lines.append('               "weights": {')
        for t, w in cfg["weights"].items():
            lines.append(f'                   "{t}": {w},')
        lines.append("               }},")
    lines += [
        "}",
        "```",
        "",
        "## Limitations",
        "",
        "- ONE labeled case: this is a sign-correctness smoke test, not a",
        "  statistical fit. Re-run as more labeled cases accumulate.",
        "- The case narrative is hand-encoded as factor z-scores; the",
        "  calibration inherits that encoding's judgment calls.",
        "- `_channel_pressure_z` only measures the rates channel, so it",
        "  fires positive by construction once the import works. Its",
        "  weight tunes how much that (crude) signal matters, not whether",
        "  rates genuinely dominated.",
        "",
        "## Checks",
        "",
    ]
    for c in report["best_checks"]:
        lines.append(f"- {c}")
    lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--write", action="store_true", help="write reflexive/bayes/CALIBRATION.md"
    )
    args = ap.parse_args()
    run_calibration(write=args.write)


if __name__ == "__main__":
    main()
