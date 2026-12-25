"""Finding ideas that are the same idea, three ways.

* Same origin: another copy or version of the same document. The records join.
* Same recipe: the same inputs, signal, assets, form and holding period in the
  fixed terms, whatever the summary says.
* Same returns: strategies that moved together at the policy's correlation or
  more (in either direction) after a test count as one group.

``similarity`` is the graded version used for ranking: 1 is a repeat, 0 shares
nothing.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import numpy as np

from .contracts import IdeaRecord, Recipe, TryRecord
from .vocabulary import holding_bucket

# How much each part of a recipe says about how alike two strategies trade.
# The signal and the assets decide most of it.
_WEIGHTS = {"signal": 0.45, "assets": 0.25, "inputs": 0.10, "form": 0.10, "holding": 0.10}
_SAME_FAMILY = 0.6


def _jaccard(a: Sequence[str], b: Sequence[str]) -> float:
    x, y = set(a), set(b)
    return len(x & y) / len(x | y)


def similarity(a: Recipe, b: Recipe) -> float:
    """How alike two recipes are, from 0 to 1. Exactly 1 only for a repeat."""
    if a.recipe_key() == b.recipe_key():
        return 1.0
    signal = 1.0 if a.signal == b.signal else _SAME_FAMILY if a.family == b.family else 0.0
    parts = {
        "signal": signal,
        "assets": _jaccard(a.assets, b.assets),
        "inputs": _jaccard(a.inputs, b.inputs),
        "form": 1.0 if a.form == b.form else 0.0,
        "holding": 1.0 if holding_bucket(a.holding_days) == holding_bucket(b.holding_days)
        else 0.0,
    }
    return round(min(sum(_WEIGHTS[k] * v for k, v in parts.items()), 0.99), 6)


def nearest(recipe: Recipe, others: Mapping[str, Recipe]) -> tuple[str | None, float]:
    """The most similar known strategy and how similar it is."""
    best, score = None, 0.0
    for name in sorted(others):
        s = similarity(recipe, others[name])
        if s > score:
            best, score = name, s
    return best, score


def merge_same_ideas(
    ideas: Iterable[IdeaRecord],
) -> tuple[list[IdeaRecord], dict[str, tuple[str, ...]]]:
    """Join records that are the same idea. Returns (records, joined ids).

    The first record stays and takes over the others' origins. ``IdeaRecord``
    then gives the joined idea the earliest public date (for fading) and the
    latest clean date (for evidence). Records with one origin but different
    recipes stay apart: one paper can hold two ideas.
    """
    out: dict[str, IdeaRecord] = {}
    joined: dict[str, list[str]] = {}
    for idea in ideas:
        key = idea.recipe.recipe_key()
        if key not in out:
            out[key] = idea
            joined[key] = []
            continue
        first = out[key]
        if idea.idea_id == first.idea_id:
            raise ValueError(f"two records use the id {idea.idea_id!r}")
        # Every version read is kept: a later version has a later clean date.
        origins = tuple(dict.fromkeys((*first.origins, *idea.origins)))
        out[key] = IdeaRecord.model_validate({
            **{f: getattr(first, f) for f in type(first).model_fields},
            "origins": origins,
            "famous": first.famous or idea.famous,
            "tries_needed": max(first.tries_needed, idea.tries_needed),
            "proposed_at": max(first.proposed_at, idea.proposed_at),
            "notes": tuple(dict.fromkeys((*first.notes, *idea.notes))),
        })
        joined[key].append(idea.idea_id)
    ids = [i.idea_id for i in out.values()]
    if len(ids) != len(set(ids)):
        raise ValueError("two different ideas share an id")
    return list(out.values()), {out[k].idea_id: tuple(v) for k, v in joined.items() if v}


def shared_origins(ideas: Sequence[IdeaRecord]) -> list[tuple[str, str]]:
    """Pairs of different ideas that rest on the same document."""
    return [(a.idea_id, b.idea_id) for i, a in enumerate(ideas) for b in ideas[i + 1:]
            if a.origin_keys() & b.origin_keys()]


def groups_of_tries(
    tries: Sequence[TryRecord],
    returns: Mapping[str, Mapping[str, float]] | None = None,
    *,
    min_correlation: float = 0.9,
    min_common_days: int = 60,
) -> list[tuple[str, ...]]:
    """Group tries that are the same bet, by recipe and by returns.

    ``returns`` maps a try id to {ISO date: daily return}. Tries without returns
    are grouped by recipe alone. Correlation needs ``min_common_days`` shared
    dates; with fewer, the pair stays apart and so counts in full.
    """
    parent = {t.try_id: t.try_id for t in tries}
    if len(parent) != len(tries):
        raise ValueError("two tries share an id")

    def root(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def join(a: str, b: str) -> None:
        ra, rb = sorted((root(a), root(b)))
        parent[rb] = ra

    first_with: dict[str, str] = {}
    for t in tries:
        join(first_with.setdefault(t.recipe.recipe_key(), t.try_id), t.try_id)
    series = {k: v for k, v in (returns or {}).items() if k in parent}
    names = sorted(series)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            days = sorted(set(series[a]) & set(series[b]))
            if len(days) < min_common_days:
                continue
            x = np.array([series[a][d] for d in days], dtype=float)
            y = np.array([series[b][d] for d in days], dtype=float)
            if not (np.isfinite(x).all() and np.isfinite(y).all()) or x.std() == 0 or y.std() == 0:
                continue
            if abs(float(np.corrcoef(x, y)[0, 1])) >= min_correlation:
                join(a, b)
    out: dict[str, list[str]] = {}
    for t in tries:
        out.setdefault(root(t.try_id), []).append(t.try_id)
    return [tuple(v) for v in out.values()]
