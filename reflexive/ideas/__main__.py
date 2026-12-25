"""Screen a file of ideas on paper: ``python -m reflexive.ideas BATCH --tries FILE``."""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

from .contracts import IdeaBatch, TryArchive
from .policy import DiscoveryPolicy
from .screen import BatchScreen, screen_batch
from .tries import tries_from_events


def table(screen: BatchScreen) -> str:
    c = screen.counts
    lines = [
        f"Ideas screened on paper as of {screen.asof}. No returns were read.",
        "",
        (f"Tries so far: {c.strict} ({c.distinct_groups} distinct groups). "
         f"Limit in {c.quarter}: {screen.policy.quarterly_limit}. "
         "Left: " + ", ".join(f"{k} {v}" for k, v in c.left.items()) + "."),
        (f"Passes to expect if every test_now idea is run: {screen.expected_passes:.2f} "
         "(an upper guide)."),
        "",
        ("| # | Idea | Direction | Outcome | Clean years | Expected Sharpe after cut and cost "
         "| Needed to pass | Chance | Different | Score | Reasons |"),
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for i in screen.ideas:
        s = i.sizing
        need = "none" if s.sharpe_needed is None else f"{s.sharpe_needed:.2f}"
        why = ", ".join((*i.reasons, *(f"needs {d}" for d in i.missing_data)))
        lines.append(
            f"| {i.rank} | {i.name} | {i.direction} | {i.outcome} | {s.clean_years:.1f} "
            f"| {s.expected_sharpe_net:.2f} | {need} | {s.pass_chance:.0%} "
            f"| {i.different:.2f} | {i.score:.3f} | {why} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m reflexive.ideas", description=__doc__)
    p.add_argument("batch", type=Path, help="an IdeaBatch JSON file")
    p.add_argument("--tries", type=Path, help="a TryArchive JSON file of earlier tries")
    p.add_argument("--ledger", type=Path, help="the registry's trials.jsonl, if there is one")
    p.add_argument("--quarterly-limit", type=int, help="tries allowed per quarter (default 12)")
    p.add_argument("--asof", type=date.fromisoformat, help="ISO date (default: the batch's own)")
    p.add_argument("--out", type=Path, help="write the full result here; never overwrites")
    a = p.parse_args(argv)
    batch = IdeaBatch.model_validate_json(a.batch.read_text(encoding="utf-8"))
    tries, unlabelled = [], 0
    if a.tries:
        tries += TryArchive.model_validate_json(a.tries.read_text(encoding="utf-8")).tries
    if a.ledger:
        events = [json.loads(x) for x in a.ledger.read_text(encoding="utf-8").splitlines()
                  if x.strip()]
        logged, unlabelled = tries_from_events(events)
        known = {t.try_id for t in tries}
        tries += [t for t in logged if t.try_id not in known]
    policy = DiscoveryPolicy(**({"quarterly_limit": a.quarterly_limit}
                                if a.quarterly_limit is not None else {}))
    screen = screen_batch(
        batch.ideas, asof=a.asof or date.fromisoformat(batch.asof), tries=tries,
        unlabelled_tries=unlabelled, available_data=batch.available_data, policy=policy)
    print(table(screen), end="")
    if a.out:
        with a.out.open("x", encoding="utf-8") as fh:
            fh.write(screen.model_dump_json(indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
