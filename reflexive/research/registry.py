"""Research sandbox: the promotion gate between ideas and the live portfolio.

Rule
----
A candidate feature (new factor, strategy variant, parameter set) may be
included in REVIEWED RESEARCH REPORTS only after it has BOTH:

1. cleared the quantitative promotion protocol (walk-forward out-of-sample,
   regime-conditioned risk, benchmark-relative performance), and
2. received explicit human approval recorded in the investigation store.

This is a RESEARCH visibility workflow, not a live-deployment certificate.
The daily briefing can cite approved research but no execution adapter may
infer position permission from this registry. External, independently
attested data/models and an execution-side trust authority remain missing.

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
import inspect
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import pandas as pd

from ..bayes.investigate.engine import review_hypothesis
from ..bayes.investigate.models import (Case, Evidence, Node, NodeType,
                                 ReviewDecision)
from ..bayes.investigate.store import Store
from .risk import (benchmark_report, promotion_gates, regime_report,
                   risk_report, walk_forward)
from ..core.strategies import strategy_quarterly_accelerator


# Promotion thresholds. Conservative by design: the sandbox exists to say no.
DEFAULT_THRESHOLDS = {
    "min_oos_sharpe": 0.50,        # walk-forward out-of-sample Sharpe
    "max_oos_drawdown": -0.30,     # worst acceptable OOS drawdown
    "min_oos_var95": -0.04,        # daily 95% VaR no worse than -4%
    "min_regime_sharpe": -0.75,    # no regime where it collapses
    "min_information_ratio": 0.0,  # must not lose to the benchmark
    "min_oos_calmar": 0.30,        # return per unit of worst pain
}

CANDIDATE_KINDS = {"factor", "strategy", "params", "universe"}


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Candidate:
    id: str
    name: str
    kind: str                      # factor | strategy | params | universe
    target: str                    # "reflexive.core.strategies.strategy_weekly_trend"
    params: dict = field(default_factory=dict)
    description: str = ""
    created_at: str = field(default_factory=_utcnow)
    status: str = "candidate"      # candidate|backtested|in_review|promoted|rejected
    report_path: str = ""
    report_sha256: str = ""
    implementation_sha256: str = ""
    case_id: str = ""


class Registry:
    """File-based candidate registry: research/candidates/<id>.json."""

    def __init__(self, root: str | Path = "research"):
        self.root = Path(root)
        (self.root / "candidates").mkdir(parents=True, exist_ok=True)
        (self.root / "reports").mkdir(parents=True, exist_ok=True)

    def _path(self, cid: str) -> Path:
        if (not cid or cid in (".", "..") or ".." in cid
                or "/" in cid or chr(92) in cid or len(cid) > 128):
            raise KeyError("invalid candidate registry identifier")
        return self.root / "candidates" / f"{cid}.json"

    def register(self, name: str, kind: str, target: str,
                 params: dict | None = None, description: str = "") -> Candidate:
        if kind not in CANDIDATE_KINDS:
            raise ValueError(f"kind must be one of {sorted(CANDIDATE_KINDS)}")
        day = datetime.now(timezone.utc).strftime("%Y%m%d")
        # stable across processes: hashlib, not salted builtin hash()
        digest = hashlib.sha256(f"{name}|{target}".encode()).hexdigest()
        cid = f"{kind[:3].upper()}-{day}-{int(digest[:8], 16) % 10_000:04d}"
        cand = Candidate(id=cid, name=name, kind=kind, target=target,
                         params=params or {}, description=description)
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
        """Reviewed research-briefing candidates; NEVER trade authorization.

        Fail closed on post-review source/report changes. A separately
        trusted release authority must approve any future execution.
        """
        out = []
        for candidate in self.list(status="promoted"):
            report = _assert_candidate_integrity(candidate, self)
            if (not report.get("all_passed")
                    or not report.get("gates")
                    or not all(g.get("passed") is True for g in report["gates"])):
                raise PermissionError("promoted candidate quantitative evidence is invalid")
            out.append(candidate)
        return out

    def production_features(self) -> list[Candidate]:
        """Deliberately deny transitive research-to-execution promotion.

        This prototype has no independent source, forecasting, model risk,
        key custody or genuine economic alpha certification. A future
        broker adapter MUST NOT call promoted_features() as authorization.
        """
        raise PermissionError(
            "research-approved candidates are NOT production-certified; "
            "separate independent execution authorization is required")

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


def _implementation_hash(fn) -> str:
    """Hash exactly the callable implementation that produced the report."""
    try:
        source = inspect.getsource(fn).encode("utf-8")
    except (OSError, TypeError) as exc:
        raise PermissionError("candidate source cannot be fingerprinted") from exc
    return hashlib.sha256(source).hexdigest()


def _report_hash(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _assert_candidate_integrity(cand: Candidate, registry: Registry) -> dict:
    """Validate the EXACT approved research artifacts on every use path."""
    if not cand.report_path or not cand.report_sha256 or not cand.implementation_sha256:
        raise PermissionError("missing immutable promotion evidence fingerprint")
    expected = (registry.root / "reports" / f"{cand.id}.json").resolve()
    if Path(cand.report_path).resolve() != expected:
        raise PermissionError("candidate report path outside its registry")
    try:
        if _report_hash(expected) != cand.report_sha256:
            raise PermissionError("promotion report changed since evaluation")
        if _implementation_hash(_resolve_target(cand.target)) != cand.implementation_sha256:
            raise PermissionError("candidate implementation changed since evaluation")
        report = json.loads(expected.read_text())
    except PermissionError:
        raise
    except (OSError, KeyError, ImportError, AttributeError, ValueError) as exc:
        raise PermissionError("candidate evidence missing or invalid") from exc
    expected_spec = hashlib.sha256(json.dumps(
        {"target": cand.target, "params": cand.params, "kind": cand.kind},
        sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if (report.get("candidate_id") != cand.id
            or report.get("implementation_sha256") != cand.implementation_sha256
            or report.get("candidate_spec_sha256") != expected_spec
            or report.get("target") != cand.target
            or report.get("params") != cand.params):
        raise PermissionError("candidate specification or model version changed")
    return report


def _regime_labels(close: pd.DataFrame, build_state) -> pd.Series:
    """Descriptive regime conditioning via the accelerator's state machine.

    Labels come from rolling factors (point-in-time-ish) and are used only
    for conditioning the report -- never for the trading decision.
    """
    state = build_state(close, None, None)
    w = strategy_quarterly_accelerator(state)
    return w["_state"]


def run_promotion_protocol(cid: str, close: pd.DataFrame, build_state,
                           registry: Registry,
                           thresholds: dict | None = None,
                           train_days: int = 756, test_days: int = 63,
                           cost_bps: float = 5,
                           benchmark_ticker: str = "SPY",
                           volume: pd.DataFrame | None = None,
                           macro: pd.DataFrame | None = None,
                           ohlc: dict | None = None,
                           engine: str = "vectorized") -> dict:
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
    implementation_sha256 = _implementation_hash(fn)
    weight_fn = partial(fn, **cand.params) if cand.params else fn

    if engine == "nautilus":
        from .nautilus import walk_forward_nautilus
        wf = walk_forward_nautilus(
            close, build_state, weight_fn, ohlc=ohlc, volume=volume,
            macro=macro, train_days=train_days, test_days=test_days,
            cost_bps=cost_bps)
    else:
        wf = walk_forward(close, build_state, weight_fn, train_days=train_days,
                          test_days=test_days, cost_bps=cost_bps,
                          volume=volume, macro=macro)
    rets = wf["returns"]
    regimes = _regime_labels(close.reindex(rets.index), build_state)
    reg = regime_report(rets, regimes)
    bench_rets = close[benchmark_ticker].pct_change().reindex(rets.index).fillna(0)
    bench = benchmark_report(rets, bench_rets)
    gates = promotion_gates(wf["risk"], reg, bench, thresholds)
    # A persistent *simulated* cash book is useful research evidence, but
    # cannot attest original broker balances, point-in-time vendor prices,
    # fill/fee/settlement custody or true out-of-sample economic alpha.
    # Do not let an engine-returned boolean (or forged numeric PASS gates)
    # authorize promotion. This separate empirical gate fails closed.
    if engine == "nautilus":
        gates.append({
            "gate": "native_cross_fold_account_continuity",
            "value": None, "threshold": 1.0, "op": ">=", "passed": False,
            "reason": "single simulated account is not source-attested PIT cash/fills/settlement or economic alpha",
        })

    report = {
        "candidate_id": cid,
        "implementation_sha256": implementation_sha256,
        "candidate_spec_sha256": hashlib.sha256(json.dumps(
            {"target": cand.target, "params": cand.params,
             "kind": cand.kind}, sort_keys=True,
            separators=(",", ":")).encode()).hexdigest(),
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
        "source_truth_attested": False,
        "economic_alpha_proven": False,
        "research_visibility_only": True,
        "native_cross_fold_account_continuity_verified": (
            bool(wf.get("cross_fold_account_continuity_verified", False))
            if engine == "nautilus" else None
        ),
        "native_modeled_cross_fold_account_continuity": (
            bool(wf.get("modeled_cross_fold_account_continuity", False))
            if engine == "nautilus" else None
        ),
        "paper_risk_on_allowed": False,
        "broker_execution_allowed": False,
        "cost_bps": cost_bps,
        "evaluated_at": _utcnow(),
    }
    rpath = registry.root / "reports" / f"{cid}.json"
    rpath.write_text(json.dumps(report, indent=2, default=str))
    cand.status = "backtested"
    cand.report_path = str(rpath)
    cand.report_sha256 = _report_hash(rpath)
    cand.implementation_sha256 = implementation_sha256
    registry.save(cand)
    return report


def request_approval(cid: str, registry: Registry, store: Store,
                     actor: str = "research") -> str:
    """Open an approval case for a backtested candidate. Returns case id."""
    cand = registry.get(cid)
    if cand.status != "backtested":
        raise ValueError(f"candidate {cid} is {cand.status!r}, need 'backtested'")
    _assert_candidate_integrity(cand, registry)
    report = json.loads(Path(cand.report_path).read_text())
    case_id = f"PROMO-{cid}"
    if store.get_case(case_id):
        cand.status = "in_review"
        cand.case_id = case_id
        registry.save(cand)
        return case_id

    gate_lines = "\n".join(
        f"- {g['gate']}: {g['value']} {g['op']} {g['threshold']} "
        f"({'PASS' if g['passed'] else 'FAIL'})" for g in report["gates"])
    store.create_case(Case(
        id=case_id,
        title=f"Review feature '{cand.name}' for research-only visibility",
        description=(
            f"Target: {cand.target} params={cand.params}\n"
            f"OOS Sharpe {report['oos_risk']['sharpe']:.2f}, "
            f"max DD {report['oos_risk']['max_drawdown']:.2%}, "
            f"{report['n_folds']} walk-forward folds.\n"
            f"Gates:\n{gate_lines}\n"
            f"HYP: this feature may inform future research. "
            f"Approval only lists it in a research-only briefing; "
            f"it never authorizes a trade, paper tilt, or deployment."
        )), actor=actor)
    hyp_id = f"{case_id}-HYP"
    store.add_node(Node(id=hyp_id, case_id=case_id, type=NodeType.HYPOTHESIS,
                        label=f"Promote {cand.name} to live"),
                   actor=actor)
    for g in report["gates"]:
        store.add_evidence(Evidence(
            id=f"{case_id}-G-{g['gate']}", case_id=case_id,
            title=f"gate {g['gate']}: {'PASS' if g['passed'] else 'FAIL'}",
            source="research-sandbox",
            content_ref=cand.report_path,
            reliability=0.9), actor=actor)
    cand.status = "in_review"
    cand.case_id = case_id
    registry.save(cand)
    return case_id


def record_decision(cid: str, registry: Registry, store: Store,
                    decision: str, reviewer: str, note: str = "") -> None:
    """Record the human's decision on a candidate under review."""
    cand = registry.get(cid)
    if cand.status != "in_review" or not cand.case_id:
        raise ValueError(f"candidate {cid} is not under review")
    _assert_candidate_integrity(cand, registry)
    review_hypothesis(store, cand.case_id, f"{cand.case_id}-HYP",
                      ReviewDecision(decision), reviewer=reviewer, note=note,
                      evidence_considered=[f"{cand.case_id}-G-{g['gate']}"
                                           for g in json.loads(
                                               Path(cand.report_path).read_text())["gates"]],
                      actor=reviewer)
    if ReviewDecision(decision) == ReviewDecision.REJECT:
        cand.status = "rejected"
        registry.save(cand)


def finalize_promotion(cid: str, registry: Registry, store: Store) -> Candidate:
    """Add a candidate to reviewed RESEARCH visibility only.

    Human approval plus quantitative fixture gates NEVER imply a
    production model, paper risk-on tilt or live brokerage permission.
    """
    cand = registry.get(cid)
    if cand.status != "in_review" or not cand.case_id:
        raise PermissionError(f"candidate {cid} is not under review")
    # Approval is necessary, not sufficient: a human cannot override failed
    # quantitative gates by mistake. Inconclusive/NaN gates are not passes.
    report = _assert_candidate_integrity(cand, registry)
    if not report.get("all_passed") or not report.get("gates") or not all(
            g.get("passed") is True for g in report["gates"]):
        raise PermissionError(
            f"candidate {cid} has not passed every quantitative gate; "
            "promotion blocked")
    reviews = store.list_reviews(cand.case_id)
    approved = any(r.decision == ReviewDecision.APPROVE for r in reviews)
    if not approved:
        raise PermissionError(
            f"candidate {cid} has no APPROVE review on {cand.case_id}; "
            "promotion blocked")
    cand.status = "promoted"
    registry.save(cand)
    return cand
