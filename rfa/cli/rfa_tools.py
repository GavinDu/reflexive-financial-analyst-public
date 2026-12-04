from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

from rfa.io import dump_doc, load_doc


def _parser(name: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=name)
    p.add_argument("--in", dest="infile", help="input JSON document (default: stdin)")
    return p


def _doc(args):
    return load_doc(args.infile or sys.stdin)


def _mapping(path: str | None) -> dict[str, Any]:
    if not path:
        return {}
    value = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a mapping")
    return value


def book_main(argv=None):
    from rfa import book
    p = _parser("rfa-book")
    p.add_argument("--holdings")
    p.add_argument("--portfolio")
    p.add_argument("--prices")
    a = p.parse_args(argv)
    dump_doc(book.apply(_doc(a), a.holdings, a.portfolio, a.prices))


def policy_main(argv=None):
    from rfa import policy
    p = _parser("rfa-policy")
    p.add_argument("--file", required=True)
    a = p.parse_args(argv)
    dump_doc(policy.apply(_doc(a), a.file))


def regime_main(argv=None):
    from rfa import regime
    p = _parser("rfa-regime")
    p.add_argument("--file", help="YAML/JSON mapping of regime indicators")
    a = p.parse_args(argv)
    dump_doc(regime.apply(_doc(a), _mapping(a.file) if a.file else None))


def scenarios_main(argv=None):
    from rfa import scenarios
    p = _parser("rfa-scenarios")
    p.add_argument("--returns", help="YAML/JSON with assets and returns")
    a = p.parse_args(argv)
    source = _mapping(a.returns) if a.returns else {}
    dump_doc(scenarios.apply(_doc(a), source.get("returns"), source.get("assets")))


def strategic_main(argv=None):
    from rfa import strategic
    p = _parser("rfa-strategic")
    a = p.parse_args(argv)
    dump_doc(strategic.apply(_doc(a)))


def allocate_main(argv=None):
    from rfa import allocate
    p = _parser("rfa-allocate")
    a = p.parse_args(argv)
    dump_doc(allocate.apply(_doc(a)))


def tax_main(argv=None):
    from rfa import tax
    p = _parser("rfa-tax")
    p.add_argument("--mode", choices=["prepare", "evaluate"], required=True)
    p.add_argument("--profile", default=str(tax.DEFAULT_PROFILE))
    p.add_argument("--lots", default=str(tax.DEFAULT_LOTS))
    p.add_argument("--law-dir", default=str(tax.DEFAULT_LAW_DIR))
    p.add_argument("--year")
    a = p.parse_args(argv)
    doc = _doc(a)
    if a.mode == "prepare":
        out = tax.prepare(doc, profile_path=a.profile, lots_path=a.lots,
                           law_dir=a.law_dir, year=a.year)
    else:
        out = tax.evaluate(doc)
    dump_doc(out)


def constrain_main(argv=None):
    from rfa import constrain
    p = _parser("rfa-constrain")
    a = p.parse_args(argv)
    dump_doc(constrain.apply(_doc(a)))


def gate_main(argv=None):
    from rfa import gate
    p = _parser("rfa-gate")
    a = p.parse_args(argv)
    dump_doc(gate.apply(_doc(a)))


def brief_main(argv=None):
    from rfa import brief
    p = _parser("rfa-brief")
    a = p.parse_args(argv)
    dump_doc(brief.apply(_doc(a)))


def hypotheses_main(argv=None):
    from rfa import hypotheses
    p = _parser("rfa-hypotheses")
    p.add_argument("--proposal", required=True,
                   help="JSON file containing structured LLM hypotheses")
    a = p.parse_args(argv)
    proposal = json.loads(Path(a.proposal).read_text())
    dump_doc(hypotheses.apply(_doc(a), proposal))


def bayes_main(argv=None):
    from rfa import bayes
    p = _parser("rfa-bayes")
    a = p.parse_args(argv)
    dump_doc(bayes.apply(_doc(a)))


def question_main(argv=None):
    from rfa import question
    p = _parser("rfa-question")
    p.add_argument("--question", required=True)
    p.add_argument("--news-db")
    p.add_argument("--no-retrieve", action="store_true")
    p.add_argument("--index", type=int, default=0)
    a = p.parse_args(argv)
    dump_doc(question.apply(_doc(a), a.question, index=a.index,
                            db_path=a.news_db, retrieve=not a.no_retrieve))


def answer_main(argv=None):
    from rfa import answer
    p = _parser("rfa-answer")
    a = p.parse_args(argv)
    dump_doc(answer.apply(_doc(a)))


def explore_main(argv=None):
    from rfa import explore
    p = _parser("rfa-explore")
    p.add_argument("--model", default=explore.DEFAULT_MODEL)
    p.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"], default="medium")
    p.add_argument("--max-completion-tokens", type=int, default=9000)
    a = p.parse_args(argv)
    dump_doc(explore.apply(_doc(a), model=a.model, effort=a.effort, max_completion_tokens=a.max_completion_tokens))


def orders_main(argv=None):
    from rfa import orders
    p = _parser("rfa-orders")
    p.add_argument("--quotes", help="point-in-time JSON map of ticker to bid/ask/asof")
    a = p.parse_args(argv)
    doc = _doc(a)
    if a.quotes:
        quotes = json.loads(Path(a.quotes).read_text())
        if not isinstance(quotes, dict):
            raise ValueError("quotes must be an asset-to-quote mapping")
        doc["quotes"] = quotes
    dump_doc(orders.apply(doc))


def execution_gate_main(argv=None):
    from rfa import execution_gate
    p = _parser("rfa-execution-gate")
    a = p.parse_args(argv)
    dump_doc(execution_gate.apply(_doc(a)))


def backtest_main(argv=None):
    """Offline research evaluation, never an execution or approval command."""
    from rfa import backtest as research_backtest
    p = _parser("rfa-backtest")
    p.add_argument("--prices", required=True, help="CSV: datetime index, close prices by ticker")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--weights", help="CSV of end-of-day TARGET weights, not filled positions")
    group.add_argument("--strategy", choices=sorted(research_backtest.STRATEGIES))
    p.add_argument("--cost-bps", type=float, default=5.0)
    p.add_argument("--engine", choices=("canonical", "vectorbt", "nautilus", "compare"),
                   default="canonical",
                   help="research only: compare runs canonical+VectorBT+Nautilus; no venue fill proof")
    p.add_argument("--benchmark", default="SPY")
    p.add_argument("--train-days", type=int, default=756)
    p.add_argument("--test-days", type=int, default=63)
    p.add_argument("--manifest-dir", help="store content-addressed run manifests")
    a = p.parse_args(argv)
    dump_doc(research_backtest.apply(
        _doc(a), prices=a.prices, weights=a.weights, strategy=a.strategy,
        cost_bps=a.cost_bps, benchmark=a.benchmark,
        train_days=a.train_days, test_days=a.test_days,
        manifest_dir=a.manifest_dir, engine=a.engine))


def calibrate_main(argv=None):
    """Offline probability reliability audit: never authorizes trades."""
    from rfa import calibration
    p = _parser("rfa-calibrate")
    sources = p.add_mutually_exclusive_group(required=True)
    sources.add_argument("--forecasts",
                         help="JSON array: issued_at,label_available_at,score,outcome")
    sources.add_argument("--ledger-db",
                         help="research-only immutable as-of forecast evidence SQLite")
    p.add_argument("--train-fraction", type=float, default=0.7)
    p.add_argument("--min-train", type=int, default=80)
    p.add_argument("--min-test", type=int, default=40)
    p.add_argument("--rolling", action="store_true",
                   help="evaluate repeated prior-label-only chronological folds")
    p.add_argument("--test-size", type=int, default=20)
    a = p.parse_args(argv)
    dump_doc(calibration.apply(_doc(a), forecasts=a.forecasts,
                               ledger_db=a.ledger_db,
                               train_fraction=a.train_fraction,
                               min_train=a.min_train,
                               min_test=a.min_test,
                               rolling=a.rolling, test_size=a.test_size))


def manifest_main(argv=None):
    """Write a deterministic research run manifest and optionally audit it."""
    from rfa import manifest
    p = _parser("rfa-manifest")
    p.add_argument("--files", required=True,
                   help="JSON mapping of logical data source to local file")
    p.add_argument("--manifest-dir", required=True)
    p.add_argument("--audit-db", help="optional append-only local audit ledger")
    a = p.parse_args(argv)
    files = json.loads(Path(a.files).read_text())
    if not isinstance(files, dict):
        raise ValueError("--files must be a JSON mapping")
    dump_doc(manifest.apply(_doc(a), files=files,
                            manifest_dir=a.manifest_dir, audit_db=a.audit_db))


def forecast_main(argv=None):
    """Offline 21-session conditional gain/loss distribution; no auto trading."""
    from rfa import forecast
    p = _parser("rfa-forecast")
    p.add_argument("--prices", required=True)
    p.add_argument("--regimes", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--horizon", type=int, default=21)
    p.add_argument("--n-sim", type=int, default=4000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--validate", action="store_true")
    p.add_argument("--min-train", type=int, default=756)
    a = p.parse_args(argv)
    dump_doc(forecast.apply(
        _doc(a), prices=a.prices, regimes=a.regimes, weights=a.weights,
        horizon=a.horizon, n_sim=a.n_sim, seed=a.seed,
        validate=a.validate, min_train=a.min_train))


def research_main(argv=None):
    """Read-only research registry inventory and artifact reports."""
    from rfa import research
    p = _parser("rfa-research")
    p.add_argument("--registry-root", default="research")
    p.add_argument("--candidate-id")
    a = p.parse_args(argv)
    dump_doc(research.apply(_doc(a), registry_root=a.registry_root,
                            candidate_id=a.candidate_id))


def paper_release_main(argv=None):
    """Verify an external reviewer permit for a PAPER-ONLY order replay."""
    import os
    from cryptography.hazmat.primitives import serialization
    from rfa import paper_release
    p = _parser("rfa-paper-release")
    p.add_argument("--manifest", required=True)
    p.add_argument("--risk-snapshot", required=True)
    p.add_argument("--permit", required=True)
    p.add_argument("--operator-policy", required=True)
    p.add_argument("--nonce-ledger", required=True,
                   help="local one-time-use paper permission ledger")
    a = p.parse_args(argv)
    # The verifier only receives the PUBLIC key. Private signing material
    # must be held by a separate human approval service, never in this CLI.
    # The path comes from operator-controlled environment, not proposal JSON.
    pubkey_path = os.environ.get("RFA_PAPER_VERIFIER_PEM")
    key = None
    if pubkey_path:
        try:
            key = serialization.load_pem_public_key(Path(pubkey_path).read_bytes())
        except (OSError, ValueError, TypeError):
            key = None
    dump_doc(paper_release.apply(
        _doc(a), manifest_path=a.manifest,
        risk_snapshot_path=a.risk_snapshot,
        permit_path=a.permit,
        operator_policy_path=a.operator_policy,
        verification_key=key, nonce_ledger_path=a.nonce_ledger))


def vintages_main(argv=None):
    """Read-only numeric macro/market vintage query as-of a decision time."""
    from rfa import vintages
    p = _parser("rfa-vintages")
    p.add_argument("--db", required=True)
    p.add_argument("--kind", choices=["macro", "market"])
    p.add_argument("--series")
    p.add_argument("--source")
    a = p.parse_args(argv)
    dump_doc(vintages.apply(_doc(a), db_path=a.db, kind=a.kind,
                            series=a.series, source=a.source))


def paper_sim_main(argv=None):
    """Offline bar-level research fills; NEVER submits or reconciles brokers."""
    from rfa import paper_simulation
    p = _parser("rfa-paper-sim")
    p.add_argument("--bars", required=True,
                   help="JSON mapping order_id -> later bar quote and volume")
    p.add_argument("--evaluated-at", required=True)
    p.add_argument("--assumptions",
                   help="JSON file of conservative impact/capacity assumptions")
    a = p.parse_args(argv)
    options = json.loads(Path(a.assumptions).read_text()) if a.assumptions else {}
    if not isinstance(options, dict):
        raise ValueError("fill assumptions must be JSON mapping")
    dump_doc(paper_simulation.apply(
        _doc(a), bars=a.bars, evaluated_at=a.evaluated_at,
        assumptions=options))


def monitor_main(argv=None):
    """Typed research observability report; never an execution permission."""
    from rfa import monitoring
    p = _parser("rfa-monitor")
    p.add_argument("--snapshot", required=True)
    p.add_argument("--policy", required=True)
    p.add_argument("--now", help="explicit historical replay clock")
    a = p.parse_args(argv)
    dump_doc(monitoring.apply(
        _doc(a), snapshot_path=a.snapshot, policy_path=a.policy, now=a.now))


def paper_ledger_main(argv=None):
    """Offline paper-only accounting. This command never submits orders."""
    from rfa import paper_ledger
    p = _parser("rfa-paper-ledger")
    p.add_argument("--db", required=True)
    p.add_argument("--operation", required=True,
                   choices=["init", "stage", "fill", "cancel", "settle", "snapshot"])
    p.add_argument("--payload", help="JSON file for a simulation operation")
    a = p.parse_args(argv)
    dump_doc(paper_ledger.apply(
        _doc(a), db_path=a.db, operation=a.operation,
        payload_path=a.payload))


def replay_main(argv=None):
    """Sealed deterministic LOCAL research pipeline recording and verification."""
    from rfa import replay
    p = _parser("rfa-replay")
    p.add_argument("--mode", choices=["record", "verify"], required=True)
    p.add_argument("--directory", help="output directory for sealed replay bundles")
    p.add_argument("--steps", default="constrain,gate,execution_gate",
                   help="comma-separated allowlisted pure pipeline steps")
    p.add_argument("--files", help="JSON mapping of logical source names to files")
    p.add_argument("--bundle", help="sealed replay archive directory")
    p.add_argument("--expected-sha256",
                   help="expected replay manifest digest from separate audit")
    a = p.parse_args(argv)
    if a.mode == "verify":
        if not a.bundle or not a.expected_sha256:
            p.error("verification requires --bundle and --expected-sha256")
        dump_doc(replay.verify(bundle=a.bundle,
                               expected_sha256=a.expected_sha256))
    else:
        if not a.directory:
            p.error("recording requires --directory")
        steps = [name.strip() for name in a.steps.split(",")]
        dump_doc(replay.record(_doc(a), directory=a.directory,
                               steps=steps, files=a.files))


def calendar_main(argv=None):
    """Venue-specific exchange session cutoff; no assumed universal close."""
    from rfa import calendar
    p = _parser("rfa-calendar")
    p.add_argument("--calendar", required=True)
    p.add_argument("--venue", required=True)
    p.add_argument("--session-date", required=True)
    a = p.parse_args(argv)
    dump_doc(calendar.apply(_doc(a), calendar_path=a.calendar,
                            venue=a.venue, session_date=a.session_date))


def approved_paper_stage_main(argv=None):
    """Stage EXACT human-authorized sell-only paper reductions atomically."""
    import os
    from cryptography.hazmat.primitives import serialization
    from rfa import approved_paper_stage

    p = _parser("rfa-approved-paper-stage")
    p.add_argument("--ledger", required=True,
                   help="existing initialized offline paper account SQLite")
    p.add_argument("--manifest", required=True)
    p.add_argument("--risk-snapshot", required=True)
    p.add_argument("--permit", required=True)
    p.add_argument("--operator-policy", required=True)
    a = p.parse_args(argv)
    key = None
    pubkey_path = os.environ.get("RFA_PAPER_VERIFIER_PEM")
    if pubkey_path:
        try:
            key = serialization.load_pem_public_key(Path(pubkey_path).read_bytes())
        except (OSError, ValueError, TypeError):
            key = None
    dump_doc(approved_paper_stage.apply(
        _doc(a), ledger_path=a.ledger, manifest_path=a.manifest,
        risk_snapshot_path=a.risk_snapshot, permit_path=a.permit,
        operator_policy_path=a.operator_policy, verification_key=key))


def vintage_import_main(argv=None):
    """Atomic provider-export ingestion, never reconstructed historical availability."""
    from rfa import vintage_import
    p = _parser("rfa-vintage-import")
    p.add_argument("--db", required=True)
    p.add_argument("--provider-csv", required=True)
    a = p.parse_args(argv)
    dump_doc(vintage_import.apply(_doc(a), db_path=a.db,
                                  provider_csv=a.provider_csv))
