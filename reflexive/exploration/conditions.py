"""Performance by condition: where a strategy works and where it must not run.

Each ``ConditionSeries`` labels every session with a state known before
that session (a regime, a volatility bucket, news intensity, ...). For each
(variable, value) bucket, on the candidate's own calendar:

* ``excess``: candidate net minus the B1-sized baseline. A bucket SUPPORTS
  the strategy when the excess is significantly positive.
* ``net``: the candidate's own net return. A bucket HARMS the strategy when
  the net is significantly negative: it loses money there, not just lags.
* buckets with fewer than ``min_bucket_days`` sessions are UNTESTED, and so
  are sessions whose label is ``unknown`` or missing. Untested is not safe:
  a verdict lists them so the default for them stays off.

P-values come from the same centred block bootstrap as the fate rule, run
on the bucket's sessions in date order (regimes are persistent, so most
blocks are contiguous; where a bucket is fragmented the test is
approximate). Each direction is Holm-adjusted across every tested bucket of
every variable, because looking at many buckets is itself a search.

Buckets found this way describe the evidence they were found on. A
precondition discovered here is a hypothesis about the next period, which
is why ``evolution`` re-tests a gated variant only on later data.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

from ..research.selection_bias import block_bootstrap_pvalue, holm_adjust, max_drawdown
from ._align import Aligned
from .contracts import ConditionSeries
from .policy import ExplorationPolicy

BucketStatus = Literal["supports", "harms", "neutral", "untested"]


class ConditionBucket(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    variable: str
    value: str
    n_days: int
    share_of_days: float
    mean_net_daily: float | None
    mean_excess_daily: float | None
    max_drawdown: float | None
    p_excess_positive: float | None
    p_excess_positive_holm: float | None
    p_net_negative: float | None
    p_net_negative_holm: float | None
    status: BucketStatus


def analyse_conditions(
    al: Aligned, conditions: Sequence[ConditionSeries], policy: ExplorationPolicy
) -> list[ConditionBucket]:
    variables = [c.variable for c in conditions]
    if len(variables) != len(set(variables)):
        raise ValueError("one condition series per variable")
    n = len(al.dates)
    excess = al.net - al.baseline
    staged: list[dict] = []
    seed = policy.seed + 5000
    for series in sorted(conditions, key=lambda c: c.variable):
        labels = series.as_map()
        per_day = [labels.get(d, "unknown") for d in al.dates]
        for value in sorted(set(per_day)):
            mask = np.array([v == value for v in per_day], dtype=bool)
            k = int(mask.sum())
            row = {
                "variable": series.variable, "value": value, "n_days": k,
                "share_of_days": k / n if n else 0.0,
                "mean_net_daily": float(al.net[mask].mean()) if k else None,
                "mean_excess_daily": float(excess[mask].mean()) if k else None,
                "max_drawdown": max_drawdown(al.net[mask]) if k else None,
                "p_excess_positive": None, "p_net_negative": None,
                "tested": value != "unknown" and k >= policy.min_bucket_days,
            }
            if row["tested"]:
                seed += 2
                row["p_excess_positive"] = float(block_bootstrap_pvalue(
                    excess[mask], block=policy.bucket_block_days,
                    n_boot=policy.n_boot, seed=seed)["p_value"])
                row["p_net_negative"] = float(block_bootstrap_pvalue(
                    -al.net[mask], block=policy.bucket_block_days,
                    n_boot=policy.n_boot, seed=seed + 1)["p_value"])
            staged.append(row)

    tested = [r for r in staged if r["tested"]]
    pos = holm_adjust([r["p_excess_positive"] for r in tested]) if tested else []
    neg = holm_adjust([r["p_net_negative"] for r in tested]) if tested else []
    for r, p, q in zip(tested, pos, neg, strict=True):
        r["p_excess_positive_holm"], r["p_net_negative_holm"] = p, q

    out = []
    for r in staged:
        tested_flag = r.pop("tested")
        p = r.setdefault("p_excess_positive_holm", None)
        q = r.setdefault("p_net_negative_holm", None)
        if not tested_flag:
            status: BucketStatus = "untested"
        elif q is not None and q < policy.alpha:
            status = "harms"
        elif p is not None and p < policy.alpha:
            status = "supports"
        else:
            status = "neutral"
        out.append(ConditionBucket(**r, status=status))
    return out
