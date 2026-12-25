"""Screening a batch of ideas on paper. No returns are read here.

Order of work: join repeats, apply the gates, size what is left, rank by one
score, then hand out this quarter's tries by direction.

    score = chance of passing x how different it is / tries needed

The score is fixed before any result is seen. ``test_now`` means "worth one of
this quarter's tries"; it starts nothing.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict

from ..research.model_training import NEVER
from ..research.papers.fates import FatePolicy
from .contracts import CONTRACT_VERSION, IdeaRecord, Recipe, TryRecord
from .policy import DiscoveryPolicy
from .rank import Sizing, size_idea
from .repeats import merge_same_ideas, nearest, shared_origins
from .tries import TryCounts, count_tries

Outcome = Literal["test_now", "next_quarter", "watch_forward", "shelve", "drop"]
_ORDER = {"test_now": 0, "next_quarter": 1, "watch_forward": 2, "shelve": 3, "drop": 4}


class ScreenedIdea(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", allow_inf_nan=False)
    idea_id: str
    name: str
    direction: str
    outcome: Outcome
    reasons: tuple[str, ...]
    rank: int
    score: float
    different: float  # 0 = a repeat, 1 = shares nothing with what is known
    nearest: str | None
    tries_needed: int
    sizing: Sizing
    missing_data: tuple[str, ...]
    joined: tuple[str, ...]
    notes: tuple[str, ...]


class BatchScreen(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", allow_inf_nan=False)
    schema_version: Literal["rfa/idea-discovery/1"] = CONTRACT_VERSION
    asof: str
    policy: DiscoveryPolicy
    counts: TryCounts
    ideas: tuple[ScreenedIdea, ...]
    # Passes to expect if every test_now idea is run, with the bar at the count
    # those tries would bring it to.
    expected_passes: float
    same_document: tuple[tuple[str, str], ...]
    book_compared: bool
    returns_were_read: Literal[False] = False
    live_effect: Literal[False] = False
    manifest_sha256: str


def _gates(idea: IdeaRecord, s: Sizing, missing: tuple[str, ...], repeat_of: str | None,
           policy: DiscoveryPolicy) -> tuple[Outcome | None, list[str]]:
    drop, shelve = [], []
    terms = {o.terms for o in idea.origins}
    if "forbidden" in terms:
        drop.append("TERMS_FORBID_USE")
    if "unclear" in terms:
        shelve.append("TERMS_UNCLEAR")
    if idea.clean_from() == NEVER:
        shelve.append("MODEL_CUTOFF_UNKNOWN")
    if repeat_of:
        drop.append("REPEATS_A_TESTED_IDEA")
    if s.expected_gain <= 0:
        drop.append("NO_GAIN_EXPECTED")
    elif s.expected_gain < policy.min_gain_to_cost * s.annual_cost:
        drop.append("GAIN_UNDER_TWICE_COST")
    if missing:
        shelve.append("DATA_MISSING")
    if drop:
        return "drop", drop + shelve
    if shelve:
        return "shelve", shelve
    return None, []


def screen_batch(
    ideas: Iterable[IdeaRecord],
    *,
    asof: date,
    tries: Sequence[TryRecord],
    available_data: Iterable[str],
    book: Mapping[str, Recipe] | None = None,
    unlabelled_tries: int = 0,
    try_returns: Mapping[str, Mapping[str, float]] | None = None,
    policy: DiscoveryPolicy | None = None,
    fate: FatePolicy | None = None,
) -> BatchScreen:
    """Rank a batch on paper. Deterministic: the same inputs give the same order."""
    policy, fate = policy or DiscoveryPolicy(), fate or FatePolicy()
    records, joined = merge_same_ideas(ideas)
    for idea in records:
        if date.fromisoformat(idea.proposed_at) > asof:
            raise ValueError(f"{idea.idea_id} is dated after {asof}")
    counts = count_tries(tries, asof=asof, policy=policy, unlabelled=unlabelled_tries,
                         returns=try_returns)
    held = {d.strip().lower() for d in available_data}
    known = {f"tried:{t.try_id}": t.recipe for t in tries}
    known |= {f"book:{k}": v for k, v in (book or {}).items()}
    tested = {t.recipe.recipe_key(): t.try_id for t in tries}

    rows = []
    for idea in records:
        s = size_idea(idea, asof=asof, n_tries=counts.strict + idea.tries_needed,
                      policy=policy, fate=fate)
        missing = tuple(d for d in idea.recipe.inputs if d not in held)
        near, like = nearest(idea.recipe, known)
        different = round(1.0 - like, 6)
        outcome, reasons = _gates(idea, s, missing, tested.get(idea.recipe.recipe_key()), policy)
        if outcome is None:
            if s.clean_years * 252 < fate.min_holdout_days:
                outcome, reasons = "watch_forward", ["TOO_LITTLE_CLEAN_HISTORY"]
            elif s.pass_chance < policy.min_pass_chance:
                outcome, reasons = "watch_forward", ["CHANCE_OF_PASSING_TOO_LOW"]
        score = round(s.pass_chance * different / idea.tries_needed, 6)
        rows.append([idea, s, missing, near, different, outcome, reasons, score])

    # Hand out the quarter's tries, best score first, within each direction.
    rows.sort(key=lambda r: (-r[7], r[0].idea_id))
    left = dict(counts.left)
    for r in rows:
        if r[5] is None:
            idea = r[0]
            if left[idea.direction] >= idea.tries_needed:
                left[idea.direction] -= idea.tries_needed
                r[5], r[6] = "test_now", ["WORTH_A_TRY"]
            else:
                r[5], r[6] = "next_quarter", ["QUARTER_LIMIT_USED"]
    rows.sort(key=lambda r: (_ORDER[r[5]], -r[7], r[0].idea_id))

    out = tuple(
        ScreenedIdea(
            idea_id=i.idea_id, name=i.name, direction=i.direction, outcome=o,
            reasons=tuple(why), rank=n, score=score, different=diff, nearest=near,
            tries_needed=i.tries_needed, sizing=s, missing_data=missing,
            joined=joined.get(i.idea_id, ()),
            notes=(*(("well known, so partly picked because it kept working",)
                     if i.famous else ()),
                   *(f"not checked: {x}" for x in
                     dict.fromkeys(x for o_ in i.origins for x in o_.not_checked)),
                   *i.notes))
        for n, (i, s, missing, near, diff, o, why, score) in enumerate(rows, 1))
    chosen = [r[0] for r in rows if r[5] == "test_now"]
    after = counts.strict + sum(i.tries_needed for i in chosen)
    expected = sum(size_idea(i, asof=asof, n_tries=max(after, 1), policy=policy,
                             fate=fate).pass_chance for i in chosen)
    body = {
        "schema_version": CONTRACT_VERSION,
        "asof": asof.isoformat(),
        "policy": policy,
        "counts": counts,
        "ideas": out,
        "expected_passes": round(expected, 3),
        "same_document": tuple(shared_origins(records)),
        "book_compared": bool(book),
    }
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"),
                     default=lambda m: m.model_dump(mode="json"))
    return BatchScreen(**body, manifest_sha256=hashlib.sha256(raw.encode()).hexdigest())
