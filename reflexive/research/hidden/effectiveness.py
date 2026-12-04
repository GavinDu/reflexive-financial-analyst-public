"""Effectiveness proof for hidden news factors.

The gate for this package: does conditioning on cross-asset event
structure actually improve forward-return forecasts on REAL market data?
Positive exploratory log-score is only a screening statistic: no hidden
factor may inform production decisions without independently attested,
preregistered, event-clustered, net-of-cost OOS economic validation.
All outputs remain research-only.

Pipeline (all real data, no look-ahead):
  1. fetch the instrument universe (sequential yfinance)
  2. run_mvp: peer groups, KL(conditional || unconditional), scenarios
  3. anchored walk-forward per focus asset: event-conditioned density vs
     the unconditional baseline, scored by log-likelihood of realized
     forward returns
  4. verdict + markdown report -> research/reports/hidden_effectiveness_<date>.md

Usage:
    python -m reflexive.research.hidden.effectiveness [--years 5]
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .mvp import run_mvp
from .universe import FOCUS_ASSETS, LATENT_UNIVERSE
from .walkforward import summarize_walk_forward, walk_forward_event_score


def run_effectiveness(years: int = 5, horizon: int = 5, step: int = 63,
                      out_dir: str | Path = "research/reports") -> dict:
    """Run the full proof. Returns the result dict (also written to disk)."""
    from data_loader.market import fetch_prices_sequential

    tickers = [t for t in LATENT_UNIVERSE if not t.startswith("^")]
    print(f"[effectiveness] fetching {len(tickers)} tickers, {years}y ...")
    frames = fetch_prices_sequential(tickers, period=f"{years}y")
    close = frames["close"].dropna(axis=1, how="all")
    print(f"[effectiveness] panel: {close.shape[1]} tickers x "
          f"{len(close)} days ({close.index[0].date()}..{close.index[-1].date()})")

    print("[effectiveness] running MVP pipeline ...")
    # An empty list disables news ingestion; omit it to read the configured DB.
    mvp = run_mvp(close=close)

    wf: dict[str, dict] = {}
    from data_loader import NewsDB, default_db_path
    news_db = NewsDB(default_db_path())
    try:
      for asset in FOCUS_ASSETS:
        if asset not in close.columns:
            print(f"[effectiveness] skip {asset}: not in panel")
            continue
        print(f"[effectiveness] walk-forward: {asset} (price-only baseline) ...")
        base = walk_forward_event_score(close, asset, horizon=horizon,
                                        step=step)
        print(f"[effectiveness] walk-forward: {asset} (news-augmented) ...")
        df = walk_forward_event_score(close, asset, horizon=horizon,
                                      step=step, news_db=news_db)
        print(f"[effectiveness] walk-forward: {asset} (news-augmented, shrunk k=20) ...")
        df_s = walk_forward_event_score(close, asset, horizon=horizon,
                                        step=step, shrink_k=20.0,
                                        news_db=news_db)
        wf[asset] = {
            "price_only": summarize_walk_forward(base),
            "news_augmented": summarize_walk_forward(df),
            "news_augmented_shrunk_k20": summarize_walk_forward(df_s),
            "news_incremental": _summarize_incremental(base, df),
            "news_incremental_shrunk_k20": _summarize_incremental(base, df_s),
        }
    finally:
        news_db.close()

    result = {
        "run_at": datetime.now(timezone.utc).isoformat(),
        "years": years, "horizon": horizon, "step": step,
        "n_tickers": close.shape[1],
        "start": str(close.index[0].date()), "end": str(close.index[-1].date()),
        "n_events": mvp["n_events"],
        "n_news_events": mvp.get("n_news_events", 0),
        "source_truth_attested": False,
        "economic_edge_proven": False,
        "promotion_authorized": False,
        "broker_execution_allowed": False,
        "groups": mvp["groups"],
        "kl_report": mvp["kl_report"].to_dict("records")
        if len(mvp["kl_report"]) else [],
        "scenarios": mvp["scenarios"],
        "walkforward": wf,
        "verdict": _verdict(wf),
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    path = out / f"hidden_effectiveness_{stamp}.md"
    path.write_text(_render_report(result))
    result["report_path"] = str(path)
    print(f"[effectiveness] verdict: {result['verdict']}")
    print(f"[effectiveness] report: {path}")
    return result


def _summarize_incremental(base: pd.DataFrame, candidate: pd.DataFrame) -> dict:
    """Paired-fold *diagnostic*, never a verified economic-effectiveness claim.

    Inner-join selection of only common dates can silently exclude poorly
    performing folds. Repeated date keys create Cartesian pseudo-replication.
    This screen refuses both and never promotes research to approved alpha.
    """
    if base.empty or candidate.empty:
        return {"verdict": "INCONCLUSIVE (no matched folds)", "n_folds": 0,
                "economic_edge_proven": False}
    required = {"date", "ll_gain"}
    if not required.issubset(base) or not required.issubset(candidate):
        raise ValueError("effectiveness requires date and ll_gain in both folds")
    a, b = base[["date", "ll_gain"]], candidate[["date", "ll_gain"]]
    if (a["date"].isna().any() or b["date"].isna().any()
            or a["date"].duplicated().any() or b["date"].duplicated().any()
            or not a["date"].is_monotonic_increasing
            or not b["date"].is_monotonic_increasing
            or not a["date"].reset_index(drop=True).equals(
                b["date"].reset_index(drop=True))):
        raise ValueError("effectiveness folds must be identical, ordered, unique dates")
    scores_a = pd.to_numeric(a["ll_gain"], errors="coerce").to_numpy(dtype=float)
    scores_b = pd.to_numeric(b["ll_gain"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(scores_a).all() or not np.isfinite(scores_b).all():
        raise ValueError("effectiveness requires complete finite paired scores")
    delta = scores_b - scores_a
    mean = float(delta.mean())
    # An unadjusted interval is descriptive only; overlapping regimes,
    # same-event cohorts and cross-assets are not independent samples.
    se = float(delta.std(ddof=1) / (len(delta) ** 0.5)) if len(delta) > 1 else None
    lower = mean - 1.96 * se if se is not None else None
    upper = mean + 1.96 * se if se is not None else None
    diagnostic = ("positive_unadjusted" if lower is not None
                  and mean > 0.02 and lower > 0 else
                  "negative_unadjusted" if upper is not None and upper < 0
                  else "inconclusive_unadjusted")
    return {
        "n_folds": len(delta),
        "mean_ll_gain": round(mean, 4),
        "hit_rate": round(float((delta > 0).mean()), 3),
        "ci95_lower": round(lower, 4) if lower is not None else None,
        "ci95_upper": round(upper, 4) if upper is not None else None,
        "delta_values": [float(x) for x in delta],
        "screening_direction": diagnostic,
        "verdict": "RESEARCH_ONLY_UNVALIDATED",
        "economic_edge_proven": False,
        "limitations": [
            "Approximate interval ignores event/regime dependence and asset clustering.",
            "No nested selection, multiple-testing adjustment or attested point-in-time source.",
            "No matched net-of-cost executable alpha or human promotion evidence.",
        ],
    }


def _verdict(wf: dict[str, dict]) -> str:
    """Never pool correlated assets/folds into false independent confidence."""
    if not wf:
        return "NO DATA"
    fragments = []
    for asset, studies in sorted(wf.items()):
        summaries = []
        for spec in ("news_incremental", "news_incremental_shrunk_k20"):
            signal = studies.get(spec, {})
            summaries.append(f"{spec}: {signal.get('screening_direction', 'no_matching_folds')} "
                             f"({signal.get('n_folds', 0)} folds)")
        fragments.append(f"{asset} [" + "; ".join(summaries) + "]")
    return ("RESEARCH_ONLY_UNVALIDATED (cross-asset/effectiveness folds not "
            "independent; no source truth or net-of-cost proof) | " +
            " | ".join(fragments))


def _render_report(r: dict) -> str:
    lines = [
        "# Hidden news factors -- effectiveness proof",
        "",
        f"Run at {r['run_at']} | {r['years']}y of data "
        f"({r['start']}..{r['end']}), {r['n_tickers']} tickers, "
        f"{r['n_events']} events in library, "
        f"{r.get('n_news_events', 0)} from news DB.",
        "",
        "## Verdict",
        "",
        f"**{r['verdict']}**",
        "",
        "## Peer groups (by event-response signature)",
        "",
    ]
    inv: dict[int, list] = {}
    for a, g in r["groups"].items():
        inv.setdefault(g, []).append(a)
    for g, ms in sorted(inv.items()):
        lines.append(f"- group {g}: {', '.join(ms)}")
    lines += ["", "## KL(conditional || unconditional) -- top movers", ""]
    for row in r["kl_report"][:10]:
        lines.append(
            f"- {row['asset']}: KL={row['kl_cond_vs_uncond']}, "
            f"mean shift {row['mean_shift_sigma']:+.2f} sigma")
    lines += ["", "## Walk-forward (anchored, no look-ahead)", "",
              "Two specs: naive conditional KDE, and shrunk toward the",
              "unconditional by ESS (k=20).", ""]
    for asset, specs in r["walkforward"].items():
        for spec, s in specs.items():
            lines.append(
                f"- {asset} [{spec}]: {s['n_folds']} folds, mean ll gain "
                f"{s.get('mean_ll_gain', float('nan')):+.4f}, "
                f"hit rate {s.get('hit_rate', float('nan')):.0%}, "
                f"verdict: {s.get('verdict')}")
    lines += ["", "## Focus-asset scenarios (conditional distribution)", ""]
    for asset, sc in r["scenarios"].items():
        segs = "; ".join(
            f"{x['label']} p={x['probability']:.2f} mean {x['mean_return']:+.2%}"
            for x in sc["scenarios"])
        lines.append(f"- {asset}: {segs}")
    lines += [
        "",
        "## Method notes",
        "",
        "- Events: price-shock detection on factor-neutral returns; "
        "news-DB events included when the news agent has written them.",
        "- Conditioning: kernel-weighted synthetic event by latent-state "
        "distance; conditional density = event-weighted Gaussian KDE.",
        "- Baseline: unconditional Gaussian KDE over the same history.",
        "- Score: log-likelihood of the realized forward return under each "
        "density. News incremental gain = news-augmented score minus price-only "
        "score on matched fold dates.",
        "- Approximate intervals are diagnostic; folds/assets are not fully "
        "independent. This report alone does not authorize production promotion.",
    ]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, default=5)
    ap.add_argument("--out", default="research/reports")
    args = ap.parse_args()
    run_effectiveness(years=args.years, out_dir=args.out)


if __name__ == "__main__":
    main()
