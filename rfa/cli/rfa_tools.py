from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from rfa.io import dump_doc, load_doc
from rfa.source_yaml import load_source_yaml


def _parser(name: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=name)
    p.add_argument("--in", dest="infile", help="input JSON document (default: stdin)")
    return p


def _doc(args):
    return load_doc(args.infile or sys.stdin)


def _mapping(path: str | None) -> dict[str, Any]:
    if not path:
        return {}
    value = load_source_yaml(path, context="RFA sidecar")
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a mapping")  # noqa: TRY004 - preserve the RFA input contract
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
    for field in ("returns", "assets"):
        if field in source and source[field] is None:
            raise ValueError(f"scenario sidecar {field} must not be null")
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
    p.add_argument("--profile", help="default: tax_profile.yaml in your portfolio folder")
    p.add_argument("--lots", help="default: lots.csv in your portfolio folder")
    p.add_argument("--law-dir", help="default: tax_law in your portfolio folder")
    p.add_argument("--year")
    p.add_argument(
        "--rates",
        choices=tax.RATE_SOURCES,
        default="file",
        help="rates on gains: your tax law file, or worked out from your profile",
    )
    a = p.parse_args(argv)
    doc = _doc(a)
    if a.mode == "prepare":
        out = tax.prepare(
            doc,
            profile_path=a.profile,
            lots_path=a.lots,
            law_dir=a.law_dir,
            year=a.year,
            rates=a.rates,
        )
    else:
        out = tax.evaluate(doc)
    dump_doc(out)


def axioms_main(argv=None):
    from datetime import UTC, datetime

    from rfa import axioms

    p = _parser("rfa-axioms")
    p.add_argument("--axioms", default="data/axioms/axioms.yaml")
    p.add_argument("--ledger", default="data/axioms/ledger.yaml")
    p.add_argument(
        "--validate-only",
        action="store_true",
        help="print the registry validation report and exit 1 on errors",
    )
    a = p.parse_args(argv)
    if a.validate_only:
        report = axioms.validate(
            axioms.load_registry(a.axioms), axioms.load_ledger(a.ledger), datetime.now(UTC).date()
        )
        print(json.dumps(report, indent=2))
        raise SystemExit(1 if report["errors"] else 0)
    dump_doc(axioms.apply(_doc(a), a.axioms, a.ledger))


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
    p.add_argument(
        "--proposal",
        required=True,
        help="JSON file containing structured LLM hypotheses",
    )
    a = p.parse_args(argv)
    # Provider-side JSON schema is never a trusted parser. Reuse the
    # audited fail-closed LLM envelope parser for the direct CLI too:
    # bounded input, nested duplicate-key denial and no NaN/Infinity.
    from rfa.explore_contract import bounded_untrusted_json
    from rfa.source_files import read_regular_source

    try:
        raw = read_regular_source(
            a.proposal,
            context="untrusted hypothesis file",
            max_bytes=256 * 1024,
        )
    except ValueError as exc:
        # Preserve the published CLI source-size denial contract while the
        # shared descriptor reader enforces it before any JSON parsing.
        if "exceeds bounded byte limit" in str(exc):
            raise ValueError(
                "untrusted hypothesis file exceeds bounded research payload"
            ) from exc
        raise
    try:
        payload = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("untrusted hypothesis file must be valid UTF-8") from exc
    proposal = bounded_untrusted_json(payload)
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
    dump_doc(
        question.apply(
            _doc(a),
            a.question,
            index=a.index,
            db_path=a.news_db,
            retrieve=not a.no_retrieve,
        )
    )


def answer_main(argv=None):
    from rfa import answer

    p = _parser("rfa-answer")
    a = p.parse_args(argv)
    dump_doc(answer.apply(_doc(a)))


def explore_main(argv=None):
    from rfa import explore

    p = _parser("rfa-explore")
    p.add_argument("--model", default=explore.DEFAULT_MODEL)
    p.add_argument(
        "--effort", choices=["low", "medium", "high", "xhigh", "max"], default="medium"
    )
    p.add_argument("--max-completion-tokens", type=int, default=9000)
    a = p.parse_args(argv)
    dump_doc(
        explore.apply(
            _doc(a),
            model=a.model,
            effort=a.effort,
            max_completion_tokens=a.max_completion_tokens,
        )
    )


def orders_main(argv=None):
    from rfa import orders

    p = _parser("rfa-orders")
    p.add_argument("--quotes", help="point-in-time JSON map of ticker to bid/ask/asof")
    a = p.parse_args(argv)
    doc = _doc(a)
    if a.quotes:
        # Unlike the main rfa/1 document, --quotes is a standalone source.
        # It MUST have the same bounded/duplicate-key/finite parser as stdin.
        from rfa.io import load_json_object

        doc["quotes"] = load_json_object(Path(a.quotes))
    dump_doc(orders.apply(doc))


def execution_gate_main(argv=None):
    from rfa import execution_gate

    p = _parser("rfa-execution-gate")
    a = p.parse_args(argv)
    dump_doc(execution_gate.apply(_doc(a)))


def paper_ledger_main(argv=None):
    """Offline paper-only accounting. This command never submits orders."""
    from rfa import paper_ledger

    p = _parser("rfa-paper-ledger")
    p.add_argument("--db", required=True)
    p.add_argument(
        "--operation",
        required=True,
        choices=["init", "stage", "fill", "cancel", "settle", "snapshot"],
    )
    p.add_argument("--payload", help="JSON file for a simulation operation")
    a = p.parse_args(argv)
    dump_doc(
        paper_ledger.apply(
            _doc(a), db_path=a.db, operation=a.operation, payload_path=a.payload
        )
    )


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
        raise ValueError("--files must be a JSON mapping")  # noqa: TRY004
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


def vintage_import_main(argv=None):
    """Atomic provider-export ingestion, never reconstructed historical availability."""
    from rfa import vintage_import
    p = _parser("rfa-vintage-import")
    p.add_argument("--db", required=True)
    p.add_argument("--provider-csv", required=True)
    a = p.parse_args(argv)
    dump_doc(vintage_import.apply(_doc(a), db_path=a.db,
                                  provider_csv=a.provider_csv))


def calendar_main(argv=None):
    """Read-only venue calendar report, never a trade or approval request."""
    from rfa import calendar

    p = _parser("rfa-calendar")
    p.add_argument("--calendar", required=True)
    p.add_argument("--venue", required=True)
    p.add_argument("--session-date", required=True)
    a = p.parse_args(argv)
    dump_doc(
        calendar.apply(
            _doc(a),
            calendar_path=a.calendar,
            venue=a.venue,
            session_date=a.session_date,
        )
    )
