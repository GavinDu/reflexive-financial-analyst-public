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


def tax_main(argv=None):
    from rfa.tax import stage
    p = _parser("rfa-tax")
    p.add_argument("--mode", choices=["prepare", "evaluate"], required=True,
                   help="prepare: cost vectors before allocate; evaluate: price the proposal before gate")
    p.add_argument("--profile", default="portfolio/tax_profile.yaml")
    p.add_argument("--lots", default="portfolio/lots.csv")
    p.add_argument("--law-dir", default=None)
    a = p.parse_args(argv)
    fn = stage.prepare if a.mode == "prepare" else stage.evaluate
    dump_doc(fn(_doc(a), a.profile, a.lots, a.law_dir))


def axioms_main(argv=None):
    from rfa import axioms
    p = _parser("rfa-axioms")
    p.add_argument("--axioms", default="data/axioms/axioms.yaml")
    p.add_argument("--ledger", default="data/axioms/ledger.yaml")
    p.add_argument("--validate-only", action="store_true",
                   help="print the registry validation report and exit 1 on errors")
    a = p.parse_args(argv)
    if a.validate_only:
        from datetime import date
        report = axioms.validate(axioms.load_registry(a.axioms), axioms.load_ledger(a.ledger), date.today())
        print(json.dumps(report, indent=2))
        raise SystemExit(1 if report["errors"] else 0)
    dump_doc(axioms.apply(_doc(a), a.axioms, a.ledger))


def allocate_main(argv=None):
    from rfa import allocate
    p = _parser("rfa-allocate")
    a = p.parse_args(argv)
    dump_doc(allocate.apply(_doc(a)))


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
