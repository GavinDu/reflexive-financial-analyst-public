"""Research sandbox: the promotion gate between ideas and the live portfolio.

Rule
----
A candidate feature (new factor, strategy variant, parameter set) may not
influence live portfolio logic until it has BOTH:

1. cleared the quantitative promotion protocol (walk-forward out-of-sample,
   regime-conditioned risk, benchmark-relative performance), and
2. received explicit human approval recorded in the investigation store.

This is the same shape as a compliance review: every change to live logic
carries a frozen evidence chain and a named approver. The set of promoted
features is the live feature set the daily event loop consults.

Status flow
-----------
candidate -> backtested -> in_review -> promoted
                                    \\-> rejected

Guards raise on any out-of-order transition; promotion without an APPROVE
review raises PermissionError.
"""

from __future__ import annotations

import hashlib
import importlib
import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import pandas as pd

from ..bayes.investigate.engine import review_hypothesis
from ..bayes.investigate.models import Case, Evidence, Node, NodeType, ReviewDecision
from ..bayes.investigate.store import Store
from ..core.strategies import strategy_quarterly_accelerator
from .risk import (
    benchmark_report,
    promotion_gates,
    regime_report,
    walk_forward,
)
from .risk import risk_report as _risk_report

risk_report = _risk_report

# Promotion thresholds. Conservative by design: the sandbox exists to say no.
DEFAULT_THRESHOLDS = {
    "min_oos_sharpe": 0.50,  # walk-forward out-of-sample Sharpe
    "max_oos_drawdown": -0.30,  # worst acceptable OOS drawdown
    "min_oos_var95": -0.04,  # daily 95% VaR no worse than -4%
    "min_regime_sharpe": -0.75,  # no regime where it collapses
    "min_information_ratio": 0.0,  # must not lose to the benchmark
    "min_oos_calmar": 0.30,  # return per unit of worst pain
}

CANDIDATE_KINDS = {"factor", "strategy", "params", "universe"}


def _utcnow() -> str:
    return datetime.now(UTC).isoformat()


@dataclass
class Candidate:
    id: str
    name: str
    kind: str  # factor | strategy | params | universe
    target: str  # "reflexive.core.strategies.strategy_weekly_trend"
    params: dict = field(default_factory=dict)
    description: str = ""
    created_at: str = field(default_factory=_utcnow)
    status: str = "candidate"  # candidate|backtested|in_review|promoted|rejected
    report_path: str = ""
    case_id: str = ""


class Registry:
    """File-based candidate registry: research/candidates/<id>.json."""

    def __init__(self, root: str | Path = "research"):
        self.root = Path(root)
        (self.root / "candidates").mkdir(parents=True, exist_ok=True)
        (self.root / "reports").mkdir(parents=True, exist_ok=True)

    def _path(self, cid: str) -> Path:
        return self.root / "candidates" / f"{cid}.json"

    def register(
        self,
        name: str,
        kind: str,
        target: str,
        params: dict | None = None,
        description: str = "",
    ) -> Candidate:
        if kind not in CANDIDATE_KINDS:
            raise ValueError(f"kind must be one of {sorted(CANDIDATE_KINDS)}")
        day = datetime.now(UTC).strftime("%Y%m%d")
        # stable across processes: hashlib, not salted builtin hash()
        digest = hashlib.sha256(f"{name}|{target}".encode()).hexdigest()
        cid = f"{kind[:3].upper()}-{day}-{int(digest[:8], 16) % 10_000:04d}"
        cand = Candidate(
            id=cid,
            name=name,
            kind=kind,
            target=target,
            params=params or {},
            description=description,
        )
        self.save(cand)
        return cand

    def save(self, cand: Candidate) -> None:
        self._path(cand.id).write_text(json.dumps(asdict(cand), indent=2))

    def get(self, cid: str) -> Candidate:
        p = self._path(cid)
        if not p.exists():
            raise KeyError(f"unknown candidate {cid}")
        return Candidate(**json.loads(p.read_text()))

    def list(self, status: str | None = None) -> list[Candidate]:
        out = []
        for p in sorted((self.root / "candidates").glob("*.json")):
            c = Candidate(**json.loads(p.read_text()))
            if status is None or c.status == status:
                out.append(c)
        return out

    def promoted_features(self) -> list[Candidate]:
        """The live feature set: what the daily loop is allowed to use."""
        return self.list(status="promoted")

    def trial_count(self) -> int:
        """Total candidates EVER registered (the multiple-testing budget).

        With k trials at a 5% gate, ~k/20 false promotions are expected;
        promotion reports must cite this count so a lucky 1-in-20
        candidate is visible as such (review 2026-10-23).
        """
        return len(self.list())


def _resolve_target(target: str):
    mod_name, func_name = target.rsplit(".", 1)
    return getattr(importlib.import_module(mod_name), func_name)


def _regime_labels(close: pd.DataFrame, build_state) -> pd.Series:
    """Descriptive regime conditioning via the accelerator's state machine.

    Labels come from rolling factors (point-in-time-ish) and are used only
    for conditioning the report -- never for the trading decision.
    """
    state = build_state(close, None, None)
    w = strategy_quarterly_accelerator(state)
    return w["_state"]


def run_promotion_protocol(
    cid: str,
    close: pd.DataFrame,
    build_state,
    registry: Registry,
    thresholds: dict | None = None,
    train_days: int = 756,
    test_days: int = 63,
    cost_bps: float = 5,
    benchmark_ticker: str = "SPY",
    volume: pd.DataFrame | None = None,
    macro: pd.DataFrame | None = None,
    ohlc: dict | None = None,
    engine: str = "vectorized",
) -> dict:
    """Run the full quantitative protocol for a candidate. Returns the report.

    engine: "vectorized" (fast screening, the default) or "nautilus"
    (event-driven realism + research-to-live parity). Same gates either way.

    Raises on out-of-order status. On success the candidate becomes
    'backtested' with the report frozen on disk.
    """
    if engine not in ("vectorized", "nautilus"):
        raise ValueError(f"engine must be 'vectorized' or 'nautilus', got {engine!r}")
    thresholds = thresholds or DEFAULT_THRESHOLDS
    cand = registry.get(cid)
    if cand.status not in ("candidate", "backtested"):
        raise ValueError(f"cannot backtest candidate in status {cand.status!r}")

    fn = _resolve_target(cand.target)
    weight_fn = partial(fn, **cand.params) if cand.params else fn

    if engine == "nautilus":
        from .nautilus import walk_forward_nautilus

        wf = walk_forward_nautilus(
            close,
            build_state,
            weight_fn,
            ohlc=ohlc,
            volume=volume,
            macro=macro,
            train_days=train_days,
            test_days=test_days,
            cost_bps=cost_bps,
        )
    else:
        wf = walk_forward(
            close,
            build_state,
            weight_fn,
            train_days=train_days,
            test_days=test_days,
            cost_bps=cost_bps,
            volume=volume,
            macro=macro,
        )
    rets = wf["returns"]
    regimes = _regime_labels(close.reindex(rets.index), build_state)
    reg = regime_report(rets, regimes)
    bench_rets = close[benchmark_ticker].pct_change().reindex(rets.index).fillna(0)
    bench = benchmark_report(rets, bench_rets)
    gates = promotion_gates(wf["risk"], reg, bench, thresholds)
    # Model-owned native bars/orders do NOT prove original PIT vendor truth,
    # settlement, fees, broker cash or investable alpha. Fail this separate
    # empirical check regardless of modeled Sharpe or fabricated PASS gates.
    if engine == "nautilus":
        gates.append(
            {
                "gate": "native_cross_fold_account_continuity",
                "value": None,
                "threshold": 1.0,
                "op": ">=",
                "passed": False,
                "reason": "original PIT market, venue fills and broker custody unattested",
            }
        )

    report = {
        "candidate_id": cid,
        "candidate_name": cand.name,
        "target": cand.target,
        "params": cand.params,
        "engine": engine,
        "thresholds": thresholds,
        "n_folds": wf["n_folds"],
        "oos_stats": wf["stats"],
        "oos_risk": wf["risk"],
        "regimes": reg,
        "benchmark": {"ticker": benchmark_ticker, **bench},
        "gates": gates,
        "all_passed": all(g["passed"] for g in gates),
        "research_visibility_only": True,
        "source_truth_attested": False,
        "paper_risk_on_allowed": False,
        "broker_execution_allowed": False,
        "native_modeled_cross_fold_account_continuity": (
            bool(wf.get("modeled_cross_fold_account_continuity", False))
            if engine == "nautilus"
            else None
        ),
        "native_cross_fold_account_continuity_verified": (
            False if engine == "nautilus" else None
        ),
        "cost_bps": cost_bps,
        "evaluated_at": _utcnow(),
    }
    rpath = registry.root / "reports" / f"{cid}.json"
    rpath.write_text(json.dumps(report, indent=2, default=str))
    cand.status = "backtested"
    cand.report_path = str(rpath)
    registry.save(cand)
    return report


def request_approval(
    cid: str, registry: Registry, store: Store, actor: str = "research"
) -> str:
    """Open an approval case for a backtested candidate. Returns case id."""
    cand = registry.get(cid)
    if cand.status != "backtested":
        raise ValueError(f"candidate {cid} is {cand.status!r}, need 'backtested'")
    report = json.loads(Path(cand.report_path).read_text())
    case_id = f"PROMO-{cid}"
    if store.get_case(case_id):
        cand.status = "in_review"
        cand.case_id = case_id
        registry.save(cand)
        return case_id

    gate_lines = "\n".join(
        f"- {g['gate']}: {g['value']} {g['op']} {g['threshold']} "
        f"({'PASS' if g['passed'] else 'FAIL'})"
        for g in report["gates"]
    )
    store.create_case(
        Case(
            id=case_id,
            title=f"Promote feature '{cand.name}' to live portfolio logic",
            description=(
                f"Target: {cand.target} params={cand.params}\n"
                f"OOS Sharpe {report['oos_risk']['sharpe']:.2f}, "
                f"max DD {report['oos_risk']['max_drawdown']:.2%}, "
                f"{report['n_folds']} walk-forward folds.\n"
                f"Gates:\n{gate_lines}\n"
                f"HYP: this feature improves the live portfolio's risk/reward. "
                f"Approval promotes it into the daily loop's live feature set."
            ),
        ),
        actor=actor,
    )
    hyp_id = f"{case_id}-HYP"
    store.add_node(
        Node(
            id=hyp_id,
            case_id=case_id,
            type=NodeType.HYPOTHESIS,
            label=f"Promote {cand.name} to live",
        ),
        actor=actor,
    )
    for g in report["gates"]:
        store.add_evidence(
            Evidence(
                id=f"{case_id}-G-{g['gate']}",
                case_id=case_id,
                title=f"gate {g['gate']}: {'PASS' if g['passed'] else 'FAIL'}",
                source="research-sandbox",
                content_ref=cand.report_path,
                reliability=0.9,
            ),
            actor=actor,
        )
    cand.status = "in_review"
    cand.case_id = case_id
    registry.save(cand)
    return case_id


def record_decision(
    cid: str,
    registry: Registry,
    store: Store,
    decision: str,
    reviewer: str,
    note: str = "",
) -> None:
    """Record the human's decision on a candidate under review."""
    cand = registry.get(cid)
    if cand.status != "in_review" or not cand.case_id:
        raise ValueError(f"candidate {cid} is not under review")
    review_hypothesis(
        store,
        cand.case_id,
        f"{cand.case_id}-HYP",
        ReviewDecision(decision),
        reviewer=reviewer,
        note=note,
        evidence_considered=[
            f"{cand.case_id}-G-{g['gate']}"
            for g in json.loads(Path(cand.report_path).read_text())["gates"]
        ],
        actor=reviewer,
    )
    if ReviewDecision(decision) == ReviewDecision.REJECT:
        cand.status = "rejected"
        registry.save(cand)


def finalize_promotion(cid: str, registry: Registry, store: Store) -> Candidate:
    """Promote a candidate into the live feature set.

    Raises PermissionError unless a human APPROVE review is on record --
    the gate that keeps untested ideas out of the portfolio.
    """
    cand = registry.get(cid)
    if cand.status != "in_review" or not cand.case_id:
        raise PermissionError(f"candidate {cid} is not under review")
    report = json.loads(Path(cand.report_path).read_text())
    if report.get("engine") == "nautilus":
        # The independent source-evidence gate is deliberately impossible
        # to pass from the native simulator's self-generated report.
        raise PermissionError(
            "native simulator is research-only; cannot promote modeled fills"
        )
    reviews = store.list_reviews(cand.case_id)
    approved = any(r.decision == ReviewDecision.APPROVE for r in reviews)
    if not approved:
        raise PermissionError(
            f"candidate {cid} has no APPROVE review on {cand.case_id}; "
            "promotion blocked"
        )
    cand.status = "promoted"
    registry.save(cand)
    return cand
