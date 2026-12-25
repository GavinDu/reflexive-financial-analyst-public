"""Counting tries: one count over all sources, plus who used it.

The strict count (every version whose returns anyone has seen) feeds the pass
rule through ``Registry.trial_count``. The count of distinct groups is shown
beside it and decides nothing.

The count can only hold what is recorded. A look at returns that nobody writes
down is invisible to it.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from datetime import date

from pydantic import BaseModel, ConfigDict

from .contracts import TryRecord
from .policy import DiscoveryPolicy
from .repeats import groups_of_tries


class TryCounts(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    strict: int  # decides
    distinct_groups: int  # shown beside it
    unlabelled: int  # registered strategies that name no source
    by_source: dict[str, int]
    by_direction: dict[str, int]
    quarter: str
    quota: dict[str, int]
    used: dict[str, int]
    left: dict[str, int]


def quarter_of(day: date) -> str:
    return f"{day.year}Q{(day.month - 1) // 3 + 1}"


def tries_from_events(events: Iterable[Mapping]) -> tuple[list[TryRecord], int]:
    """(labelled tries, registered strategies that no try covers) from the ledger."""
    tries: list[TryRecord] = []
    registered: list[str] = []
    for e in events:
        if e.get("event") == "try":
            body = {k: v for k, v in e.items() if k in TryRecord.model_fields}
            tries.append(TryRecord.model_validate_json(json.dumps(body)))
        elif e.get("event") == "registered":
            registered.append(str(e.get("candidate_id")))
    covered = {t.candidate_id for t in tries if t.candidate_id}
    return tries, sum(1 for c in registered if c not in covered)


def count_tries(
    tries: Sequence[TryRecord],
    *,
    asof: date,
    policy: DiscoveryPolicy | None = None,
    unlabelled: int = 0,
    returns: Mapping[str, Mapping[str, float]] | None = None,
) -> TryCounts:
    """Counts by source and direction, and what is left of this quarter's limit."""
    policy = policy or DiscoveryPolicy()
    late = [t.try_id for t in tries if date.fromisoformat(t.tried_at) > asof]
    if late:
        raise ValueError(f"tries dated after {asof}: {late}")
    groups = groups_of_tries(tries, returns, min_correlation=policy.same_returns_correlation)
    quarter = quarter_of(asof)
    start = policy.limit_start()
    now = [t for t in tries if quarter_of(date.fromisoformat(t.tried_at)) == quarter
           and date.fromisoformat(t.tried_at) >= start]
    quota = policy.quotas()
    used = Counter(t.direction for t in now)
    return TryCounts(
        strict=len(tries) + unlabelled,
        distinct_groups=len(groups) + unlabelled,
        unlabelled=unlabelled,
        by_source=dict(sorted(Counter(t.source_id for t in tries).items())),
        by_direction=dict(sorted(Counter(t.direction for t in tries).items())),
        quarter=quarter,
        quota={k: int(v) for k, v in quota.items()},
        used={k: int(used.get(k, 0)) for k in quota},
        left={k: max(int(v) - int(used.get(k, 0)), 0) for k, v in quota.items()},
    )
