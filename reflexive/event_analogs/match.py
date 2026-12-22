"""How alike two events are, fact by fact, and which matches stand apart.

Similarity is the weighted share of the studied event's stated facts that the
past event also had. No weight is learned from returns, so a match can never
have been chosen for its outcome.

* A fact that is rare in the library counts for more than a common one.
* Leaving a fact out of the studied event means "not specified", so a past
  event is not marked down for having it; it is listed as an extra. State the
  fact as false, or put it in ``must_not_have``, to rule it out.
* Two events that both lack something are not alike because of it.
* A stated fact unknown for the past event lowers the coverage instead.
* Event facts and backdrop facts have separate budgets, so a long list of
  market numbers cannot drown out what actually happened.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .contracts import DecomposedEvent, FactSchema, StudyBoundary, StudyPolicy
from .facts import check_event
from .panel import PricePanel


@dataclass(frozen=True)
class Scored:
    index: int
    similarity: float
    coverage: float
    shared: tuple[str, ...]
    differing: tuple[str, ...]
    extra: tuple[str, ...]


class FactTable:
    """Events encoded once as columns of numbers; NaN means unknown."""

    def __init__(self, schema: FactSchema, events: Sequence[DecomposedEvent]):
        self.schema = schema
        self.dims = schema.dimensions
        self.ids = [d.dimension_id for d in self.dims]
        self._col = {k: j for j, k in enumerate(self.ids)}
        self._codes: dict[tuple[int, str], int] = {}
        self.kind = np.array([d.kind for d in self.dims])
        self.is_event = np.array([d.role == "event" for d in self.dims])
        self.scale = np.array([d.scale or 1.0 for d in self.dims])
        self.default = np.array(
            [0.0 if d.absent_means == "false" else np.nan for d in self.dims])
        shape = (len(events), len(self.dims))
        # The same events twice: as the past, and as events being studied.
        self.asked = np.array([self.encode(e) for e in events]).reshape(shape)
        self.rows = np.where(np.isnan(self.asked), self.default, self.asked)

    def encode(self, event: DecomposedEvent) -> np.ndarray:
        """The stated facts only; everything else stays unknown."""
        check_event(self.schema, event)
        row = np.full(len(self.dims), np.nan)
        for f in event.facts:
            j = self._col[f.dimension_id]
            row[j] = (self._codes.setdefault((j, f.value), len(self._codes))
                      if isinstance(f.value, str) else float(f.value))
        return row

    def weights(self, q: np.ndarray, library: np.ndarray) -> np.ndarray:
        """Rarity of the studied value among events known earlier.

        A flag is weighed by how rare it is to be set, a category by how rare
        this value is. Numbers all weigh the same.
        """
        n = len(library)
        wanted = np.where(self.kind == "flag", 1.0, q)
        with np.errstate(invalid="ignore"):
            count = (library == wanted).sum(axis=0) if n else np.zeros(len(q))
        rare = np.log((n + 2) / (count + 1)) + 0.1
        return np.where(self.kind == "number", 1.0, rare)

    def score(self, q: np.ndarray, library: np.ndarray, policy: StudyPolicy):
        """(similarity, coverage, agreement matrix) of ``q`` against each row."""
        w = self.weights(q, library)
        flag, number = self.kind == "flag", self.kind == "number"
        known = ~np.isnan(q) & ~np.isnan(library)
        # Neither event has it: not evidence of likeness.
        relevant = known & ~(flag & (q == 0) & (library == 0))
        with np.errstate(invalid="ignore"):
            near = np.clip(1 - np.abs(library - q) / (2 * self.scale), 0, 1)
            agree = np.where(number, near, (library == q).astype(float))
        agree = np.where(relevant, agree, np.nan)
        total = np.zeros(len(library))
        budget = np.zeros(len(library))
        for block, share in ((self.is_event, policy.event_weight),
                             (~self.is_event, 1 - policy.event_weight)):
            use = relevant & block
            mass = (use * w).sum(axis=1)
            got = np.where(use, np.nan_to_num(agree) * w, 0).sum(axis=1)
            ok = mass > 0
            total[ok] += share * got[ok] / mass[ok]
            budget[ok] += share
        # Some of what happened must be comparable, not just the backdrop.
        event_mass = (relevant & self.is_event).any(axis=1)
        sim = np.where(event_mass & (budget > 0), total / np.maximum(budget, 1e-12), 0.0)
        has = ~np.isnan(q) & ~(flag & (q == 0))
        denom = (has * w).sum()
        cov = ((known & has) * w).sum(axis=1) / denom if denom > 0 else np.zeros(len(library))
        return np.clip(sim, 0, 1), np.clip(cov, 0, 1), agree

    def allowed(self, q: np.ndarray, library: np.ndarray, boundary: StudyBoundary,
                times: Sequence) -> np.ndarray:
        """Rows inside the limits a person set."""
        ok = np.ones(len(library), dtype=bool)
        for d in boundary.must_share:
            j = self.col(d)
            if np.isnan(q[j]):
                raise ValueError(f"must_share fact {d} is not set on the studied event")
            ok &= library[:, j] == q[j]
        for d in boundary.must_not_have:
            j = self.col(d)
            if self.kind[j] != "flag":
                raise ValueError(f"must_not_have works on flags, not {d}")
            ok &= library[:, j] != 1
        for lim in boundary.limits:
            j = self.col(lim.dimension_id)
            if self.kind[j] != "number":
                raise ValueError(f"limits work on numbers, not {lim.dimension_id}")
            with np.errstate(invalid="ignore"):
                ok &= (library[:, j] >= lim.low) & (library[:, j] <= lim.high)
        if boundary.not_before is not None:
            ok &= np.array([t >= boundary.not_before for t in times], dtype=bool)
        return ok

    def col(self, dimension_id: str) -> int:
        if dimension_id not in self._col:
            raise ValueError(f"{dimension_id} is not in the fact schema")
        return self._col[dimension_id]


def rank(table: FactTable, q: np.ndarray, rows: np.ndarray, allowed: np.ndarray,
         policy: StudyPolicy) -> list[Scored]:
    """Matches above the floor, closest first. An empty list is a real answer."""
    if not len(rows):
        return []
    sim, cov, agree = table.score(q, rows, policy)
    keep = np.flatnonzero(allowed & (sim >= policy.min_similarity) & (cov >= policy.min_coverage))
    keep = sorted(keep, key=lambda i: (-sim[i], -i))[: policy.max_analogs]
    ids = np.array(table.ids)
    extra = (table.kind == "flag") & np.isnan(q) & (rows == 1)
    return [Scored(int(i), float(sim[i]), float(cov[i]),
                   tuple(ids[np.nan_to_num(agree[i], nan=-1) >= 0.5]),
                   tuple(ids[np.nan_to_num(agree[i], nan=1) < 0.5]), tuple(ids[extra[i]]))
            for i in keep]


def anchor_index(panel: PricePanel, known_at, policy: StudyPolicy) -> int | None:
    """The close returns are measured from: the last before, or first after, the news."""
    return (panel.last_before(known_at) if policy.anchor == "before_event"
            else panel.first_after(known_at))


def separate(anchors: Sequence[int], horizon: int) -> list[int | None]:
    """Greedy pass in the given order: None if kept, else who it overlaps.

    Two windows of ``horizon`` sessions that share a session are one episode,
    however many headlines it produced.
    """
    kept: list[int] = []
    out: list[int | None] = []
    for i, a in enumerate(anchors):
        clash = next((k for k in kept if abs(anchors[k] - a) < horizon), None)
        out.append(clash)
        if clash is None:
            kept.append(i)
    return out
