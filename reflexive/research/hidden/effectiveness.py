"""Effectiveness proof for hidden news factors.

The gate for this package: does conditioning on cross-asset event
structure actually improve forward-return forecasts on REAL market data?
A positive verdict here is required before any hidden-factor output
informs the portfolio. Until then, hidden/ stays in research/.

Pipeline (model data; independent point-in-time truth NOT yet proven):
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


def run_effectiveness(
    years: int = 5, horizon: int = 5, step: int = 63,
    out_dir: str | Path = "research/reports", *,
    historical_close: pd.DataFrame | None = None,
    venue_calendar=None, observed_bars=None, news_db=None,
) -> dict:
    """Run descriptive research; never invent historical source receipt clocks.

    Default Yahoo daily bars contain nominal dates, not witnessed EOD price
    availability. Only an independently provided, source-stamped price panel
    may enter the news-augmented walk-forward path. This is still research,
    not independently verified PIT market data, alpha or paper approval.
    """
    from data_loader.market import fetch_prices_sequential

    if historical_close is None:
        tickers = [t for t in LATENT_UNIVERSE if not t.startswith("^")]
        print(f"[effectiveness] fetching {len(tickers)} tickers, {years}y ...")
        frames = fetch_prices_sequential(tickers, period=f"{years}y")
        close = frames["close"].dropna(axis=1, how="all")
    else:
        close = historical_close.copy()
    if close.empty:
        raise ValueError("hidden effectiveness requires nonempty source prices")
    print(f"[effectiveness] panel: {close.shape[1]} tickers x "
          f"{len(close)} days ({close.index[0].date()}..{close.index[-1].date()})")

    print("[effectiveness] running price-only descriptive MVP ...")
    # The present-time NewsDB view must not contaminate an historical
    # effectiveness report that lacks source-witnessed daily bar cutoffs.
    mvp = run_mvp(close=close, news_events=[])
    source_ready = (
        historical_close is not None and venue_calendar is not None
        and observed_bars is not None
    )
    unavailable = {
        "n_folds": 0,
        "verdict": "INCONCLUSIVE (no source-stamped historical EOD panel)",
        "reason_codes": ["missing_observed_price_or_venue_clock"],
        "original_market_pit_attested": False,
        "broker_execution_allowed": False,
        "promotion_authorized": False,
    }

    wf: dict[str, dict] = {}
    owned_db = None
    if source_ready and news_db is None:
        from data_loader import NewsDB, default_db_path
        owned_db = NewsDB(default_db_path())
        news_db = owned_db
    try:
        for asset in FOCUS_ASSETS:
            if asset not in close.columns:
                print(f"[effectiveness] skip {asset}: not in panel")
                continue
            print(f"[effectiveness] walk-forward: {asset} (price-only baseline) ...")
            base = walk_forward_event_score(
                close, asset, horizon=horizon, step=step,
            )
            if source_ready:
                common = {
                    "news_db": news_db,
                    "venue_calendar": venue_calendar,
                    "observed_bars": observed_bars,
                }
                df = walk_forward_event_score(
                    close, asset, horizon=horizon, step=step, **common,
                )
                df_s = walk_forward_event_score(
                    close, asset, horizon=horizon, step=step,
                    shrink_k=20.0, **common,
                )
                news_summary = summarize_walk_forward(df)
                shrunk_summary = summarize_walk_forward(df_s)
                incremental = _summarize_incremental(base, df)
                incremental_shrunk = _summarize_incremental(base, df_s)
            else:
                print("[effectiveness] historical news unavailable: "
                      "no versioned source-stamped EOD receipts")
                news_summary = dict(unavailable)
                shrunk_summary = dict(unavailable)
                incremental = dict(unavailable)
                incremental_shrunk = dict(unavailable)
            wf[asset] = {
                "price_only": summarize_walk_forward(base),
                "news_augmented": news_summary,
                "news_augmented_shrunk_k20": shrunk_summary,
                "news_incremental": incremental,
                "news_incremental_shrunk_k20": incremental_shrunk,
            }
    finally:
        if owned_db is not None:
            owned_db.close()

    result = {
        "run_at": datetime.now(timezone.utc).isoformat(),
        "years": years, "horizon": horizon, "step": step,
        "n_tickers": close.shape[1],
        "start": str(close.index[0].date()),
        "end": str(close.index[-1].date()),
        "n_events": mvp["n_events"],
        "n_news_events": 0,
        "groups": mvp["groups"],
        "kl_report": mvp["kl_report"].to_dict("records")
        if len(mvp["kl_report"]) else [],
        "scenarios": mvp["scenarios"],
        "walkforward": wf,
        "historical_news_pit_status": (
            "INCONCLUSIVE_LOCAL_RECEIPTS_EVENT_CLOCK_PENDING_192" if source_ready
            else "INCONCLUSIVE_NO_SOURCE_STAMPED_EOD_PANEL"
        ),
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


def _validate_incremental_folds(name: str, frame: pd.DataFrame) -> pd.DataFrame:
    """Require measured, ordered, uniquely dated OOS fold evidence.

    Do not coerce text/bool scores or silently drop missing crisis folds.
    The news source's original publisher availability is NOT verified here.
    """
    if (not isinstance(frame, pd.DataFrame)
            or not {"date", "ll_gain"}.issubset(frame.columns)
            or not frame.columns.is_unique
            or not pd.api.types.is_datetime64_any_dtype(frame["date"])
            or getattr(frame["ll_gain"].dtype, "kind", "") not in "iuf"):
        raise ValueError(f"{name} folds require dated typed numeric OOS evidence")
    dates = pd.DatetimeIndex(frame["date"])
    if (dates.hasnans or not dates.is_unique
            or not dates.is_monotonic_increasing):
        raise ValueError(f"{name} OOS fold dates must be unique sorted and complete")
    scores = frame["ll_gain"].to_numpy(dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError(f"{name} OOS fold scores must be finite and complete")
    return frame[["date", "ll_gain"]].reset_index(drop=True)


def _summarize_incremental(base: pd.DataFrame, candidate: pd.DataFrame) -> dict:
    """Compare FULL paired OOS dates, never selected surviving favorable folds.

    A positive modeled density log-score is not original source PIT or
    economically validated alpha. The approximate normal CI also does not
    correct for time/cross-asset clustering, multiple tests or selection.
    """
    base = _validate_incremental_folds("price-only", base)
    candidate = _validate_incremental_folds("news", candidate)
    common = {
        "original_market_pit_attested": False,
        "fold_scores_independently_attested": False,
        "broker_execution_allowed": False,
        "promotion_authorized": False,
        "ci_assumption": "uncorrected_gaussian_iid_research_diagnostic",
    }
    base_dates = pd.DatetimeIndex(base["date"])
    news_dates = pd.DatetimeIndex(candidate["date"])
    if not base_dates.equals(news_dates):
        return {
            **common,
            "verdict": "INCONCLUSIVE (unmatched folds)",
            "reason_codes": ["unmatched_price_news_oos_fold_dates"],
            "n_folds": 0,
            "n_price_only_folds": len(base),
            "n_news_folds": len(candidate),
            "missing_news_folds": int((~base_dates.isin(news_dates)).sum()),
            "unexpected_news_folds": int((~news_dates.isin(base_dates)).sum()),
        }
    if base.empty:
        return {**common,
                "verdict": "INCONCLUSIVE (no matched folds)", "n_folds": 0}
    delta = candidate["ll_gain"].to_numpy(dtype=float) - (
        base["ll_gain"].to_numpy(dtype=float))
    if not np.isfinite(delta).all():
        raise ValueError("paired news OOS gains must be finite and complete")
    mean = float(delta.mean())
    se = float(delta.std(ddof=1) / (len(delta) ** 0.5)) if len(delta) > 1 else float("nan")
    lower, upper = mean - 1.96 * se, mean + 1.96 * se
    verdict = ("INCONCLUSIVE (fewer than 5 folds)" if len(delta) < 5 else
               "EFFECTIVE" if mean > 0.02 and lower > 0 else
               "NOT EFFECTIVE" if upper < 0 else "INCONCLUSIVE")
    return {**common, "n_folds": len(delta),
            "mean_ll_gain": round(mean, 4),
            "hit_rate": round(float((delta > 0).mean()), 3),
            "ci95_lower": round(lower, 4), "ci95_upper": round(upper, 4),
            "delta_values": [float(x) for x in delta], "verdict": verdict}


def _verdict(wf: dict[str, dict]) -> str:
    """Never infer independent global news evidence from pooled asset folds.

    Assets share market events, factor exposure and often identical forecast
    dates. Dividing standard error by sqrt(sum(asset rows)) is not a valid
    cross-asset/event-family CI, even when each local paired series is clean.
    A global positive effectiveness claim requires independently witnessed
    point-in-time sources, matched clustered inference and trial correction,
    none of which this research pipeline establishes.
    """
    if not wf:
        return "NO DATA"
    parts = []
    for asset, result in sorted(wf.items()):
        for spec in ("news_incremental", "news_incremental_shrunk_k20"):
            diagnostic = result.get(spec, {})
            count = diagnostic.get("n_folds", 0)
            if diagnostic.get("verdict") == "EFFECTIVE":
                status = "MODELED_POSITIVE_UNVERIFIED"
            elif diagnostic.get("verdict") == "NOT EFFECTIVE":
                status = "MODELED_NEGATIVE"
            else:
                status = "INCONCLUSIVE"
            parts.append(f"{asset}/{spec}: {status}, matched_folds={count}")
    return (
        "INCONCLUSIVE (original source PIT, cross-asset/event dependence "
        "and model-trial multiplicity not verified) | " + " | ".join(parts)
    )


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
        f"Historical news PIT status: {r['historical_news_pit_status']}",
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
    lines += ["", "## Walk-forward (anchored; original PIT not yet verified)", "",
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
        "- Events: descriptive price-shock model; historical news comparisons "
        "require explicit local receipts and still await #192 first-known "
        "session alignment.",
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
