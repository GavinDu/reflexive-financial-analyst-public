"""CLI: python -m investigator.cli [--db PATH] <command> ..."""

from __future__ import annotations

import argparse
import sys

from . import graph as graph_mod
from .demo import build_demo
from .engine import review_hypothesis
from .models import NodeType, ReviewDecision
from .store import Store


def _store(args) -> Store:
    return Store(args.db)


def cmd_demo(args):
    s = _store(args)
    if args.fresh:
        import os

        s.close()
        if os.path.exists(args.db):
            os.remove(args.db)
        s = _store(args)
    cid = build_demo(s)
    print(f"demo case ready: {cid} (db: {args.db})")
    s.close()


def cmd_show(args):
    s = _store(args)
    case = s.get_case(args.case)
    if not case:
        sys.exit(f"unknown case {args.case}")
    print(f"{case.id}: {case.title} [{case.status}]")
    if case.description:
        print(f"  {case.description}")
    for ntype in NodeType:
        nodes = s.list_nodes(case.id, type=ntype.value)
        if not nodes:
            continue
        print(f"\n[{ntype.value}] ({len(nodes)})")
        for n in nodes:
            flag = " [APPROVED]" if n.approved else ""
            print(f"  {n.id}: {n.label}{flag}")
    rels = s.list_relationships(case.id)
    print(f"\n[relationships] ({len(rels)})")
    for r in rels:
        print(
            f"  {r.id}: {r.source_id} -{r.rel_type.value}-> {r.target_id} "
            f"conf={r.confidence:.2f} ev={','.join(r.evidence_ids)} "
            f"by={r.created_by}"
        )
    evs = s.list_evidence(case.id)
    print(f"\n[evidence] ({len(evs)})")
    for e in evs:
        print(
            f"  {e.id}: {e.title} (source: {e.source}, reliability={e.reliability:.2f})"
        )
    revs = s.list_reviews(case.id)
    if revs:
        print(f"\n[reviews] ({len(revs)})")
        for r in revs:
            print(
                f"  {r.id}: {r.hypothesis_id} -> {r.decision.value} "
                f"by {r.reviewer}: {r.note}"
            )
    s.close()


def cmd_trace(args):
    s = _store(args)
    res = graph_mod.trace_backward(s, args.case, args.node)
    print(f"backward trace into {res['target']}: {res['n_paths']} path(s)")
    for i, p in enumerate(res["paths"], 1):
        chain = " <- ".join(p["path"])
        print(f"\n  path {i}: {chain}")
        print(
            f"    starts at {p['starts_at']} ({p['start_type']}), "
            f"supports={p['supports']} contradicts={p['contradicts']}"
        )
        for e in p["edges"]:
            print(
                f"    [{e['rel_type']}] conf={e['confidence']:.2f} "
                f"ev={','.join(e['evidence_ids'])}"
            )
    s.close()


def cmd_compare(args):
    s = _store(args)
    for c in graph_mod.compare_hypotheses(s, args.case):
        state = (
            "APPROVED" if c["approved"] else ("CONTESTED" if c["contested"] else "open")
        )
        print(
            f"{c['hypothesis_id']}: {c['label']} [{state}] "
            f"support={c['n_support']} contradict={c['n_contradict']}"
        )
    s.close()


def cmd_review(args):
    s = _store(args)
    rev = review_hypothesis(
        s,
        args.case,
        args.hypothesis,
        args.decision,
        args.reviewer,
        note=args.note or "",
        evidence_considered=(args.evidence.split(",") if args.evidence else []),
    )
    print(
        f"recorded {rev.id}: {rev.hypothesis_id} -> {rev.decision.value} "
        f"by {rev.reviewer}"
    )
    print(
        "note: approval applies to this hypothesis only; the evidence "
        "chain is not auto-marked proven."
    )
    s.close()


def cmd_audit(args):
    s = _store(args)
    events = s.list_audit(args.case)
    print(f"audit trail for {args.case}: {len(events)} event(s)")
    for e in events:
        print(f"  #{e.id} {e.ts} [{e.actor}] {e.action} {e.details}")
    s.close()


def _parse_kv(spec: str) -> dict:
    out = {}
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        k, _, v = part.partition("=")
        v = v.strip().lower()
        out[k.strip()] = v in ("1", "true", "yes", "present")
    return out


def cmd_belief(args):
    from . import bayes as bayes_mod

    s = _store(args)
    obs = _parse_kv(args.observe)
    if args.do:
        res = bayes_mod.counterfactual(s, args.case, obs, _parse_kv(args.do))
        print(f"counterfactual P(hypothesis | do(...)) for {args.case}:")
        for h, p in res["hypotheses"].items():
            print(f"  {h}: {p:.4f}")
        print(f"  do={res['do']} observed={res['observed']}")
    else:
        res = bayes_mod.belief_state(s, args.case, obs)
        print(f"belief state for {args.case} (observed={res['observed'] or '{}'}):")
        for h, b in res["hypotheses"].items():
            print(
                f"  {h}: prior={b['prior']:.4f} "
                f"posterior={b['posterior']:.4f} shift={b['shift']:+.4f}"
            )
        if res["dropped_cycle_edges"]:
            print(
                "  (dropped cycle edges: "
                + ", ".join(
                    f"{e['source']}->{e['target']}" for e in res["dropped_cycle_edges"]
                )
                + ")"
            )
    if args.voi:
        print("\nvalue of information (investigate these next):")
        for item in bayes_mod.value_of_information(s, args.case, obs):
            print(f"  {item['variable']}: max_shift={item['max_shift']:.4f}")
    s.close()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="investigator")
    ap.add_argument(
        "--db",
        default="investigator.sqlite3",
        help="SQLite file (use a separate file for experiments)",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("demo", help="build the synthetic demo case")
    p.add_argument("--fresh", action="store_true", help="delete the DB file first")
    p.set_defaults(fn=cmd_demo)

    p = sub.add_parser("show", help="inspect a case")
    p.add_argument("case")
    p.set_defaults(fn=cmd_show)

    p = sub.add_parser("trace", help="trace evidence leading to a node")
    p.add_argument("case")
    p.add_argument("node")
    p.set_defaults(fn=cmd_trace)

    p = sub.add_parser("compare", help="compare competing hypotheses")
    p.add_argument("case")
    p.set_defaults(fn=cmd_compare)

    p = sub.add_parser("review", help="record a human review")
    p.add_argument("case")
    p.add_argument("hypothesis")
    p.add_argument(
        "--decision", required=True, choices=[d.value for d in ReviewDecision]
    )
    p.add_argument("--reviewer", required=True)
    p.add_argument("--note", default="")
    p.add_argument(
        "--evidence", default="", help="comma-separated evidence IDs considered"
    )
    p.set_defaults(fn=cmd_review)

    p = sub.add_parser("audit", help="view the audit trail")
    p.add_argument("case")
    p.set_defaults(fn=cmd_audit)

    p = sub.add_parser("belief", help="Bayesian belief over hypotheses")
    p.add_argument("case")
    p.add_argument("--observe", default="", help="e.g. OBS-001=true,OBS-004=false")
    p.add_argument(
        "--do", default="", help="interventional counterfactual, e.g. OBS-001=false"
    )
    p.add_argument(
        "--voi",
        action="store_true",
        help="rank unobserved evidence by value of information",
    )
    p.set_defaults(fn=cmd_belief)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
