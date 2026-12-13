"""Research-only CLI adapter for the canonical reflexive evaluation engines.

This module deliberately does not implement a second optimizer or simulator.
It provides a reproducible, offline, JSON-document-facing evaluation surface.
"""
from __future__ import annotations

import csv
import io
import math
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from reflexive.core import strategies
from reflexive.core.state import build_state_from_frames
from reflexive.research.backtest import backtest
from reflexive.research.economics import (
    IncompleteBaselineEvidence,
    compare_net_cost_baselines,
)
from reflexive.research.provenance import (
    build_manifest,
    git_revision,
    write_manifest,
)
from reflexive.research.risk import benchmark_report, risk_report, walk_forward
from reflexive.research.vectorbt_engine import run_vectorbt_backtest

MAX_EOD_PANEL_BYTES = 128 * 1024 * 1024


STRATEGIES = {
    "short-term-shock": strategies.strategy_short_term_shock,
    "weekly-trend": strategies.strategy_weekly_trend,
    "monthly-macro-regime": strategies.strategy_monthly_macro_regime,
    "quarterly-accelerator": strategies.strategy_quarterly_accelerator,
    "yearly-risk-budget": strategies.strategy_yearly_risk_budget,
}


def _read_panel(path: str | Path, *, positive: bool) -> pd.DataFrame:
    # Original header and numeric panel MUST share exactly one bounded
    # local byte snapshot; prevent a second path-open between parses.
    with Path(path).open("rb") as source:
        data = source.read(MAX_EOD_PANEL_BYTES + 1)
    if len(data) > MAX_EOD_PANEL_BYTES:
        raise ValueError("source EOD CSV exceeds research input byte limit")
    with io.TextIOWrapper(
        io.BytesIO(data), encoding="utf-8-sig", newline=""
    ) as reader:
        header = next(csv.reader(reader), [])
    if (len(header) < 2 or len(set(header[1:])) != len(header[1:])
            or any(not symbol or symbol != symbol.strip() or symbol == "CASH"
                   for symbol in header[1:])):
        raise ValueError("duplicate or noncanonical source CSV asset columns")
    frame = pd.read_csv(io.BytesIO(data), index_col=0)
    if frame.empty or not frame.columns.is_unique:
        raise ValueError("CSV must contain at least one unique asset column and two dates")
    try:
        frame.index = pd.to_datetime(frame.index, utc=True, errors="raise")
        frame = frame.astype(float)
    except (ValueError, TypeError) as exc:
        raise ValueError("CSV must have timestamped rows and numeric values") from exc
    if (len(frame) < (2 if positive else 1) or frame.index.hasnans or not frame.index.is_unique
            or not frame.index.is_monotonic_increasing or
            not np.isfinite(frame.to_numpy()).all()):
        raise ValueError("CSV requires finite data on sorted, unique timestamps")
    # Explicitly scoped to one EOD observation per UTC session. A second
    # timestamp on the same date must not masquerade as another daily
    # investment horizon or independently actionable close.
    if not frame.index.normalize().is_unique:
        raise ValueError("EOD CSV requires one timestamp per UTC session")
    if positive and (frame <= 0).any().any():
        raise ValueError("close prices must be strictly positive")
    frame.attrs["analysis_input_sha256"] = sha256(data).hexdigest()
    return frame



def _defined_ratios(report: dict) -> dict:
    """Report an undefined ratio (no downside days, zero volatility) as None.

    RFA JSON refuses non-finite numbers, so a NaN ratio must not reach the
    document. The undefined names are listed instead of silently dropped.
    """
    out = dict(report)
    undefined = sorted(
        key for key, value in out.items()
        if isinstance(value, float) and not math.isfinite(value)
    )
    for key in undefined:
        out[key] = None
    out["undefined_metrics"] = undefined
    return out

def apply(doc: dict, *, prices: str | Path, weights: str | Path | None = None,
          strategy: str | None = None, cost_bps: float = 5.0,
          benchmark: str = "SPY", train_days: int = 756,
          test_days: int = 63,
          manifest_dir: str | Path | None = None,
          engine: str = "canonical") -> dict:
    """Attach a strictly non-trading backtest report to an rfa/1 document.

    End-of-day targets are filled at the next observed close, only after
    the intervening close-to-close return is realized. The new position
    starts earning after that execution close, not on the entry gap.
    Walk-forward train-end decisions follow the same conservative clock.
    No broker or vendor API calls occur.
    """
    if not isinstance(doc, dict) or doc.get("schema") != "rfa/1":
        raise ValueError("backtest requires a versioned rfa/1 research document")
    gate = doc.get("execution_gate", {})
    if not isinstance(gate, dict):
        raise TypeError("backtest requires a valid execution gate")
    for envelope in (doc, gate):
        for field in ("broker_execution_allowed", "promotion_authorized",
                      "paper_risk_on_allowed"):
            if field in envelope and envelope[field] is not False:
                raise ValueError("backtest refuses inherited execution authority")
    if "asof" in doc and (not isinstance(doc["asof"], str)
                          or not doc["asof"].strip()):
        raise ValueError("backtest asof must be a nonblank date string")
    if (type(cost_bps) not in (int, float)
            or not np.isfinite(cost_bps) or cost_bps < 0):
        raise ValueError("cost_bps must be a finite nonnegative number")
    if type(train_days) is not int or type(test_days) is not int:
        raise ValueError("train_days and test_days must be exact integers")
    if (weights is None) == (strategy is None):
        raise ValueError("provide exactly one of weights or strategy")
    if engine not in ("canonical", "vectorbt", "nautilus", "compare"):
        raise ValueError("unsupported offline research backtest engine")
    if engine in ("vectorbt", "nautilus", "compare") and weights is None:
        raise ValueError("optional engine validation requires explicit frozen EOD target weights")
    close = _read_panel(prices, positive=True)
    if benchmark not in close.columns:
        raise ValueError("benchmark ticker must be a column in the price CSV")
    if doc.get("asof"):
        asof = pd.to_datetime(doc["asof"], utc=True)
        if close.index[-1] > asof:
            raise ValueError("price data is later than document asof")

    comparison = None
    if weights is not None:
        target = _read_panel(weights, positive=False)
        if set(target.columns) - set(close.columns):
            raise ValueError("weight CSV contains assets absent from price CSV")
        if target.index[-1] > close.index[-1]:
            raise ValueError("weight signal is dated beyond price history")
        if engine == "compare":
            from reflexive.research.engine_comparison import run_engine_comparison

            multiple = run_engine_comparison(close, target, cost_bps=cost_bps)
            bt = multiple["canonical"]
            comparison = multiple["comparison"]
            mode = "tri_engine_canonical_vectorbt_nautilus_same_frozen_eod"
        elif engine == "vectorbt":
            bt = run_vectorbt_backtest(close, target, cost_bps=cost_bps)
            mode = "vectorbt_1_2_1_eod_target_next_observed_close"
        elif engine == "nautilus":
            # Native extension intentionally imported ONLY for this mode.
            from reflexive.research.nautilus import run_nautilus_backtest

            simulated = run_nautilus_backtest(close, target, cost_bps=cost_bps)
            reference = backtest(close, target, cost_bps=cost_bps)
            observed = simulated["returns"]
            if not observed.index.equals(reference["returns"].index):
                raise ValueError("Nautilus and canonical mark sessions differ")
            gap = (observed - reference["returns"]).abs()
            nav = simulated["equity"]
            if not nav.index.equals(close.index):
                raise ValueError("Nautilus NAV and price sessions differ")
            bt = {
                "returns": observed,
                "stats": {
                    "total_return": float(nav.iloc[-1] / nav.iloc[0] - 1),
                    "annualized": float(observed.mean() * 252),
                    "n_days": len(observed),
                    "n_trades": int(simulated["n_trades"]),
                },
                "nautilus_comparison": {
                    "reference_engine": "canonical_next_observed_close",
                    "actual_engine": "nautilus_trader_1.231.0",
                    "n_compared_sessions": len(gap),
                    "max_abs_daily_return_difference": float(gap.max()),
                    "mean_abs_daily_return_difference": float(gap.mean()),
                    "final_nav_difference_fraction": float(
                        nav.iloc[-1] / nav.iloc[0] - reference["equity"].iloc[-1]),
                    "order_state_report": "aggregate_filled_orders_only",
                    "execution_fidelity": simulated["execution_fidelity"],
                    "fill_quality_attested": False,
                    "parity_certified": False,
                    "promotion_authorized": False,
                    "broker_execution_allowed": False,
                },
            }
            mode = "nautilus_trader_1_231_0_event_bar_model_only"
        else:
            bt = backtest(close, target, cost_bps=cost_bps)
            mode = "vectorized_eod_signal_next_observed_close_fill"
        folds = []
        n_folds = 0
    else:
        if strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy; choose one of {sorted(STRATEGIES)}")
        if train_days < 252 or test_days < 2:
            raise ValueError("require train_days>=252 and test_days>=2")
        wf = walk_forward(
            close, build_state_from_frames, STRATEGIES[strategy],
            train_days=train_days, test_days=test_days,
            cost_bps=cost_bps)
        bt = {"returns": wf["returns"], "stats": wf["stats"]}
        mode = "anchored_oos_next_close_frozen_weights"
        folds, n_folds = wf["folds"], wf["n_folds"]

    returns = bt["returns"]
    benchmark_returns = close[benchmark].pct_change(fill_method=None).reindex(
        returns.index).fillna(0.0)
    out = deepcopy(doc)
    out["broker_execution_allowed"] = False
    out["promotion_authorized"] = False
    out["paper_risk_on_allowed"] = False
    out["backtest"] = {
        "status": "research_only",
        "source": {"prices_csv": str(prices),
                   "weights_csv": str(weights) if weights is not None else None},
        "strategy": strategy,
        "engine": mode,
        "vectorbt_comparison": bt.get("vectorbt_comparison"),
        "nautilus_comparison": bt.get("nautilus_comparison"),
        "multi_engine_comparison": comparison,
        "economic_baseline_report_engine": "canonical_only" if comparison else mode,
        "timing": (
            "signal issued on close t; no event-engine order is submitted before "
            "the next historical bar; actual modeled fill may be on a later bar; "
            "VectorBT/canonical assume observed next-close fills; "
            "Nautilus native and reconstructed commissions are modeled at fill time, not authenticated venue receipts"
        ),
        "limitations": [
            "CSV prices are not independently verified point-in-time adjusted history.",
            "Modeled next-close fills are not verified executable quotes or venue sessions.",
            "No market impact, tax lots, borrow, funding, or observed execution fills.",
            "Nautilus event bars and aggregated fill reports do not establish queue priority, partials, settlement, or signed original source timestamps.",
            "Synthetic, in-sample, or hand-authored signals do not establish profitability.",
        ],
        "cost_bps_per_unit_turnover": float(cost_bps),
        "benchmark": {"ticker": benchmark,
                      **_defined_ratios(benchmark_report(returns, benchmark_returns))},
        "stats": bt["stats"],
        "risk": _defined_ratios(risk_report(returns)),
        "n_folds": n_folds,
        "folds": folds,
        "promotion_authorized": False,
        "broker_execution_allowed": False,
    }
    try:
        baseline_screen = compare_net_cost_baselines(
            close, returns, benchmark=benchmark, cost_bps=cost_bps)
    except IncompleteBaselineEvidence as exc:
        # Missing a required benchmark invalidates an economic comparison,
        # NOT the independently computed research-only backtest.
        baseline_screen = {
            "status": "blocked_incomplete_baselines",
            "screening_verdict": "INCONCLUSIVE",
            "reason_codes": ["economic_baselines_incomplete"],
            "failure_detail": str(exc),
            "matched_oos_sessions": len(returns),
            "comparisons": {},
            "positive_economic_edge_proven": False,
            "promotion_authorized": False,
            "broker_execution_allowed": False,
        }
    out["backtest"]["economic_baseline_screen"] = baseline_screen
    # Reproducibility requires the exact data files, evaluation policy, code
    # revision and an explicit decision timestamp. A source hash is NOT a
    # claim that the vendor price history itself was point-in-time correct.
    files = {"prices": prices}
    if weights is not None:
        files["targets"] = weights
    provenance = build_manifest(
        decision_asof=str(doc.get("asof") or close.index[-1].isoformat()),
        files=files,
        config={"strategy": strategy, "cost_bps": cost_bps,
                "benchmark": benchmark, "train_days": train_days,
                "test_days": test_days, "engine": mode,
                "research_engine_contract": "rfa-backtest-v2-next-close"},
        source_version=git_revision(Path(__file__).resolve().parents[1]))
    for name, source_frame in (
        ("prices", close), ("targets", target if weights is not None else None)
    ):
        if source_frame is not None and (
            provenance["inputs"][name]["sha256"]
            != source_frame.attrs.get("analysis_input_sha256")
        ):
            raise ValueError("backtest source bytes changed since analysis")
    out["backtest"]["provenance"] = {
        "manifest_sha256": provenance["manifest_sha256"],
        "data_sha256": {name: item["sha256"]
                        for name, item in provenance["inputs"].items()},
        "source_version": provenance["source_version"],
        "point_in_time_vendor_data_verified": False,
        "locally_analyzed_bytes_match_manifest": True,
        "manifest_path": str(write_manifest(provenance, manifest_dir))
                         if manifest_dir else None,
    }
    return out
