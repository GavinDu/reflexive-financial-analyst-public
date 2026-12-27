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
import importlib.util
import json
import math
import os
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import pandas as pd

from rfa_core import CORE_VERSION
from rfa_core import native as _native

from ..bayes.investigate.engine import review_hypothesis
from ..bayes.investigate.models import Case, Evidence, Node, NodeType, ReviewDecision
from ..bayes.investigate.store import Store
from ..core.strategies import strategy_quarterly_accelerator
from .approvals import ApproverPolicy, file_sha256, latest_review
from .risk import (
    benchmark_report,
    promotion_gates,
    regime_report,
    walk_forward,
)
from .risk import risk_report as _risk_report
from .selection_bias import deflated_sharpe_ratio, trial_sharpe_variance

risk_report = _risk_report

# Promotion thresholds. Conservative by design: the sandbox exists to say no.
DEFAULT_THRESHOLDS = {
    "min_oos_sharpe": 0.50,  # walk-forward out-of-sample Sharpe
    "max_oos_drawdown": -0.30,  # worst acceptable OOS drawdown
    "min_oos_var95": -0.04,  # daily 95% VaR no worse than -4%
    "min_regime_sharpe": -0.75,  # no regime where it collapses
    "min_information_ratio": 0.0,  # must not lose to the benchmark
    "min_oos_calmar": 0.30,  # return per unit of worst pain
    # Probability the OOS Sharpe beats the best of all registered trials by
    # luck (deflated Sharpe ratio). The bar rises with the trial count.
    "min_deflated_sharpe": 0.95,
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
    # Provenance bound at evaluation time.
    report_sha256: str = ""
    code_sha256: str = ""
    core_version: str = ""  # of rfa_core, which the code above calls into
    params_sha256: str = ""
    # Paper pipeline lineage (empty for hand-registered candidates).
    paper_key: str = ""
    idea_fingerprint: str = ""
    # Written only by an approval path; binds the approval to exact evidence.
    approval: dict = field(default_factory=dict)

    def after(self, event: str) -> str | None:
        """The status that ``event`` leads to, or None when it can't happen from here."""
        try:
            return _native.next_status(self.status, event)
        except ValueError:
            return None


def _canonical_sha256(value) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode()).hexdigest()


def module_source_sha256(target: str) -> str:
    """SHA-256 of the source file that defines ``target`` (not imported)."""
    mod_name = target.rsplit(".", 1)[0]
    spec = importlib.util.find_spec(mod_name)
    if spec is None or not spec.origin or not os.path.isfile(spec.origin):
        raise ValueError(f"cannot locate source for {target!r}")
    return file_sha256(spec.origin)


class Registry:
    """File-based candidate registry: research/candidates/<id>.json.

    ``trials.jsonl`` is an append-only ledger of every registration and
    evaluation. It is the multiple-testing budget: deleting or overwriting a
    candidate file does not lower the trial count.
    """

    def __init__(self, root: str | Path = "research"):
        self.root = Path(root)
        (self.root / "candidates").mkdir(parents=True, exist_ok=True)
        (self.root / "reports").mkdir(parents=True, exist_ok=True)

    @property
    def ledger_path(self) -> Path:
        return self.root / "trials.jsonl"

    def _path(self, cid: str) -> Path:
        return self.root / "candidates" / f"{cid}.json"

    def append_trial_event(self, event: dict) -> None:
        line = json.dumps({"at": _utcnow(), **event}, sort_keys=True, default=str)
        with self.ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def trial_events(self) -> list[dict]:
        if not self.ledger_path.exists():
            return []
        out = []
        for line in self.ledger_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(json.loads(line))
        return out

    def register(
        self,
        name: str,
        kind: str,
        target: str,
        params: dict | None = None,
        description: str = "",
        paper_key: str = "",
        idea_fingerprint: str = "",
    ) -> Candidate:
        if kind not in CANDIDATE_KINDS:
            raise ValueError(f"kind must be one of {sorted(CANDIDATE_KINDS)}")
        params = params or {}
        day = datetime.now(UTC).strftime("%Y%m%d")
        # stable across processes: hashlib, not salted builtin hash()
        digest = _canonical_sha256([name, target, params])
        base = f"{kind[:3].upper()}-{day}-{digest[:12]}"
        cand = Candidate(
            id=base,
            name=name,
            kind=kind,
            target=target,
            params=params,
            description=description,
            params_sha256=_canonical_sha256(params),
            paper_key=paper_key,
            idea_fingerprint=idea_fingerprint,
        )
        # Never overwrite an existing record (a re-registration used to reset
        # a promoted candidate to 'candidate' and erase a trial).
        for i in range(10_000):
            cand.id = base if i == 0 else f"{base}-{i}"
            try:
                with self._path(cand.id).open("x", encoding="utf-8") as fh:
                    fh.write(json.dumps(asdict(cand), indent=2))
                break
            except FileExistsError:
                continue
        else:  # pragma: no cover - 10k same-day duplicates
            raise RuntimeError("could not allocate a unique candidate id")
        self.append_trial_event(
            {
                "event": "registered",
                "candidate_id": cand.id,
                "kind": kind,
                "target": target,
                "params_sha256": cand.params_sha256,
                "paper_key": paper_key,
                "idea_fingerprint": idea_fingerprint,
            }
        )
        return cand

    def save(self, cand: Candidate) -> None:
        if cand.status == "promoted" and not _binding_complete(cand.approval):
            raise PermissionError(
                "promoted status requires an approval binding; use an approval path"
            )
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

    def write_report(self, cand: Candidate, report: dict) -> Path:
        """Write a frozen report and bind its hash to the candidate."""
        rpath = self.root / "reports" / f"{cand.id}.json"
        body = json.dumps(report, indent=2, default=str).encode()
        rpath.write_bytes(body)
        cand.report_path = str(rpath)
        cand.report_sha256 = hashlib.sha256(body).hexdigest()
        return rpath

    def promoted_features(self, store: Store | None = None) -> list[Candidate]:
        """The live feature set: what the daily loop is allowed to use.

        A candidate counts only while its approval still binds: the report
        on disk hashes to the approved report, the candidate's code hashes to
        the approved code, and (when a store is given) the latest review on
        the bound case is still an APPROVE. Anything else is left out: a
        hand-edited status, a changed report, or changed code drops the
        feature from the live set until it is approved again.
        """
        return [c for c in self.list(status="promoted") if not live_binding_problems(c, store)]

    def record_try(self, record: dict) -> None:
        """Log a version whose returns were seen outside a registered run.

        Quick looks, runs by an AI and tests made before this ledger existed all
        spend the multiple-testing budget. ``record`` is a
        ``reflexive.ideas.contracts.TryRecord`` as JSON. A try that a registered
        candidate already covers names it in ``candidate_id`` and is not counted
        twice. The same ``try_id`` cannot be logged twice.
        """
        try_id = record.get("try_id")
        if not try_id:
            raise ValueError("a try needs a try_id")
        if any(e.get("event") == "try" and e.get("try_id") == try_id
               for e in self.trial_events()):
            raise ValueError(f"try {try_id!r} is already in the ledger")
        self.append_trial_event({**record, "event": "try"})

    def trial_count(self) -> int:
        """Total strategies EVER tried (the multiple-testing budget).

        Every registered candidate, plus every logged try that no registered
        candidate covers.

        With k trials at a 5% gate, ~k/20 false promotions are expected;
        promotion reports must cite this count so a lucky 1-in-20
        candidate is visible as such (review 2026-10-23). Read from the
        append-only ledger; registries from before the ledger fall back to
        counting candidate files.
        """
        events = self.trial_events()
        ids = {e.get("candidate_id") for e in events if e.get("event") == "registered"}
        files = {c.id for c in self.list()}
        extra = {
            e["try_id"]
            for e in events
            if e.get("event") == "try" and e.get("candidate_id") not in (ids | files)
        }
        registered = sum(1 for e in events if e.get("event") == "registered")
        return max(registered, len(files)) + len(extra)

    def trial_sharpes(self) -> list[float]:
        """Per-period OOS Sharpe of every recorded evaluation."""
        out = []
        for e in self.trial_events():
            if e.get("event") == "evaluated" and e.get("sharpe") is not None:
                out.append(float(e["sharpe"]))
        return out


_BINDING_KEYS = ("report_sha256", "reviewer", "review_id", "case_id", "approved_at")


def _binding_complete(binding: dict) -> bool:
    return isinstance(binding, dict) and all(binding.get(k) for k in _BINDING_KEYS)


def live_binding_problems(cand: Candidate, store: Store | None = None) -> list[str]:
    """Reasons a promoted candidate must NOT be live (empty list = live)."""
    problems = []
    b = cand.approval
    if cand.status != "promoted":
        problems.append("not_promoted")
    if not _binding_complete(b):
        return problems + ["approval_binding_missing"]
    try:
        if not cand.report_path or file_sha256(cand.report_path) != b["report_sha256"]:
            problems.append("report_changed_since_approval")
    except OSError:
        problems.append("report_missing")
    if b.get("code_sha256"):
        try:
            if module_source_sha256(cand.target) != b["code_sha256"]:
                problems.append("code_changed_since_approval")
        except (ValueError, OSError, ImportError):
            problems.append("code_missing")
    if b.get("core_version") and b["core_version"] != CORE_VERSION:
        problems.append("core_changed_since_approval")
    if store is not None:
        last = latest_review(store.list_reviews(b["case_id"]))
        if last is None or last.id != b["review_id"]:
            problems.append("approval_superseded_or_missing")
        elif last.decision != ReviewDecision.APPROVE:
            problems.append("latest_review_not_approve")
    return problems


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
    backtested = cand.after("backtest")
    if backtested is None:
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

    # Selection-bias gate: the OOS Sharpe must beat the Sharpe the best of
    # all registered trials would show by luck. A fixed Sharpe bar does not
    # tighten as the daily research loop adds trials; this one does.
    n_trials = max(registry.trial_count(), 1)
    oos = [float(x) for x in pd.Series(rets).astype(float).to_numpy()]
    selection = (
        deflated_sharpe_ratio(
            oos, n_trials, trial_sharpe_variance(registry.trial_sharpes(), len(oos))
        )
        if len(oos) >= 3
        else {"dsr": 0.0, "n_trials": n_trials, "sharpe": None}
    )
    min_dsr = thresholds.get("min_deflated_sharpe", DEFAULT_THRESHOLDS["min_deflated_sharpe"])
    gates.append(
        {
            "gate": "deflated_sharpe",
            "value": float(selection["dsr"]),
            "threshold": float(min_dsr),
            "op": ">=",
            "passed": bool(selection["dsr"] >= min_dsr),
        }
    )
    code_sha = module_source_sha256(cand.target)

    report = {
        "candidate_id": cid,
        "candidate_name": cand.name,
        "target": cand.target,
        "params": cand.params,
        "code_sha256": code_sha,
        "params_sha256": _canonical_sha256(cand.params),
        "trial_count_at_evaluation": n_trials,
        "selection_bias": {
            k: (None if isinstance(v, float) and math.isnan(v) else v)
            for k, v in selection.items()
        },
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
    registry.write_report(cand, report)
    cand.status = backtested
    cand.code_sha256 = code_sha
    cand.core_version = CORE_VERSION
    registry.save(cand)
    sharpe = selection.get("sharpe")
    registry.append_trial_event(
        {
            "event": "evaluated",
            "candidate_id": cid,
            "engine": engine,
            "sharpe": (
                sharpe
                if isinstance(sharpe, float) and not math.isnan(sharpe)
                else None
            ),
            "report_sha256": cand.report_sha256,
        }
    )
    return report


def request_approval(
    cid: str, registry: Registry, store: Store, actor: str = "research"
) -> str:
    """Open an approval case for a backtested candidate. Returns case id."""
    cand = registry.get(cid)
    in_review = cand.after("request_approval")
    if in_review is None:
        raise ValueError(f"candidate {cid} is {cand.status!r}, need 'backtested'")
    report = json.loads(Path(cand.report_path).read_text())
    case_id = f"PROMO-{cid}"
    if store.get_case(case_id):
        cand.status = in_review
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
                f"Report SHA-256: {cand.report_sha256 or 'unrecorded'}\n"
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
    cand.status = in_review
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
    policy: ApproverPolicy | None = None,
) -> None:
    """Record the human's decision on a candidate under review.

    An APPROVE from an automated actor (or, when an allowlist is configured,
    from anyone not on it) is refused here, before it reaches the store.
    """
    cand = registry.get(cid)
    rejected = cand.after("reject")
    if rejected is None or not cand.case_id:
        raise ValueError(f"candidate {cid} is not under review")
    if ReviewDecision(decision) == ReviewDecision.APPROVE:
        (policy or ApproverPolicy.from_env()).check_reviewer(reviewer)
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
        cand.status = rejected
        registry.save(cand)


def finalize_promotion(
    cid: str,
    registry: Registry,
    store: Store,
    policy: ApproverPolicy | None = None,
) -> Candidate:
    """Promote a candidate into the live feature set.

    Raises PermissionError unless the LATEST review on the case is an APPROVE
    by a permitted human reviewer, and the report on disk is still the one
    that was evaluated. The approval is then bound to that report's hash and
    the candidate's code hash; ``Registry.promoted_features`` re-checks the
    binding every time it is read.
    """
    policy = policy or ApproverPolicy.from_env()
    cand = registry.get(cid)
    promoted = cand.after("promote")
    if promoted is None or not cand.case_id:
        raise PermissionError(f"candidate {cid} is not under review")
    report = json.loads(Path(cand.report_path).read_text())
    if report.get("engine") == "nautilus":
        # The independent source-evidence gate is deliberately impossible
        # to pass from the native simulator's self-generated report.
        raise PermissionError(
            "native simulator is research-only; cannot promote modeled fills"
        )
    if cand.report_sha256 and file_sha256(cand.report_path) != cand.report_sha256:
        raise PermissionError(f"report for {cid} changed after evaluation")
    last = latest_review(store.list_reviews(cand.case_id))
    if last is None or last.decision != ReviewDecision.APPROVE:
        raise PermissionError(
            f"candidate {cid} has no standing APPROVE review on {cand.case_id}; "
            "promotion blocked"
        )
    policy.check_reviewer(last.reviewer)
    cand.approval = {
        "report_sha256": file_sha256(cand.report_path),
        "code_sha256": cand.code_sha256 or module_source_sha256(cand.target),
        "core_version": cand.core_version or CORE_VERSION,
        "reviewer": last.reviewer,
        "review_id": last.id,
        "case_id": cand.case_id,
        "approved_at": _utcnow(),
        "gates_all_passed": bool(report.get("all_passed")),
    }
    cand.status = promoted
    registry.save(cand)
    return cand
