"""Compare a candidate with each strategy already in production.

For every production strategy, on the shared calendar:

* ``corr``: daily correlation of net returns.
* tail behaviour: the candidate's mean return on that strategy's worst
  ``tail_quantile`` of days, and the correlation on those days only. A
  diversifier that also loses on the bad days is not a diversifier.
* ``p_better``: is the candidate's net return higher than this strategy's
  (paired block bootstrap)? Answers "could it replace it?".
* ``p_adds``: does a fixed small blend ``(1 - w) * prod + w * candidate``
  beat the strategy alone? Answers "does it add to it?". The weight is a
  policy constant, never fitted, so the test is not tuned to the data.
* ``drawdown_worsening``: how much deeper the blend's worst drawdown is.

Both p-value families are Holm-adjusted across the production book. The
relation is then one of:

* ``better_substitute``: similar exposure (corr above ``max_corr_complement``)
  and significantly better;
* ``complement``: low correlation, the blend is significantly better and the
  drawdown does not get worse beyond the limit;
* ``redundant``: correlation above ``redundant_corr`` and not better;
* ``worse``: similar exposure and lower Sharpe;
* ``unrelated``: none of the above.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

from ..research.selection_bias import block_bootstrap_pvalue, holm_adjust, max_drawdown
from ._align import Aligned
from .policy import ExplorationPolicy

Relation = Literal["better_substitute", "complement", "redundant", "worse", "unrelated"]


class ProductionComparison(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    strategy_id: str
    n_days: int
    corr: float | None
    tail_days: int
    candidate_mean_on_tail_days: float | None
    production_mean_on_tail_days: float | None
    tail_corr: float | None
    candidate_sharpe_annualized: float | None
    production_sharpe_annualized: float | None
    p_better: float
    p_better_holm: float
    p_adds: float
    p_adds_holm: float
    drawdown_worsening: float | None
    relation: Relation


def _sharpe(x: np.ndarray) -> float | None:
    if len(x) < 3:
        return None
    sd = float(np.std(x, ddof=1))
    return float(np.mean(x) / sd * math.sqrt(252)) if sd > 0 else None


def _corr(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def compare_with_production(al: Aligned, policy: ExplorationPolicy) -> list[ProductionComparison]:
    rows = []
    for k, (sid, prod) in enumerate(sorted(al.production.items())):
        cand = al.net
        n = len(cand)
        corr = _corr(cand, prod)
        if n:
            cut = float(np.quantile(prod, policy.tail_quantile))
            tail = prod <= cut
        else:
            tail = np.zeros(0, dtype=bool)
        better = block_bootstrap_pvalue(
            cand - prod, block=policy.fate.block_days, n_boot=policy.n_boot,
            seed=policy.seed + 10 + k,
        )
        w = policy.blend_weight
        blend = (1 - w) * prod + w * cand
        adds = block_bootstrap_pvalue(
            blend - prod, block=policy.fate.block_days, n_boot=policy.n_boot,
            seed=policy.seed + 1000 + k,
        )
        dd = max_drawdown(prod) - max_drawdown(blend) if n else None
        rows.append({
            "strategy_id": sid,
            "n_days": n,
            "corr": corr,
            "tail_days": int(tail.sum()),
            "candidate_mean_on_tail_days": float(cand[tail].mean()) if tail.any() else None,
            "production_mean_on_tail_days": float(prod[tail].mean()) if tail.any() else None,
            "tail_corr": _corr(cand[tail], prod[tail]) if tail.sum() >= 3 else None,
            "candidate_sharpe_annualized": _sharpe(cand),
            "production_sharpe_annualized": _sharpe(prod),
            "p_better": float(better["p_value"]),
            "p_adds": float(adds["p_value"]),
            "drawdown_worsening": dd,
        })
    if not rows:
        return []
    better_adj = holm_adjust([r["p_better"] for r in rows])
    adds_adj = holm_adjust([r["p_adds"] for r in rows])
    out = []
    for r, pb, pa in zip(rows, better_adj, adds_adj, strict=True):
        out.append(ProductionComparison(
            **r, p_better_holm=pb, p_adds_holm=pa, relation=_relation(r, pb, pa, policy)
        ))
    return out


def _relation(r: dict, p_better: float, p_adds: float, policy: ExplorationPolicy) -> Relation:
    corr = r["corr"]
    similar = corr is not None and corr > policy.max_corr_complement
    if similar and p_better < policy.alpha:
        return "better_substitute"
    if (
        corr is not None
        and abs(corr) <= policy.max_corr_complement
        and p_adds < policy.alpha
        and r["drawdown_worsening"] is not None
        and r["drawdown_worsening"] <= policy.max_drawdown_worsening
    ):
        return "complement"
    if corr is not None and corr > policy.redundant_corr:
        return "redundant"
    cs, ps = r["candidate_sharpe_annualized"], r["production_sharpe_annualized"]
    if similar and cs is not None and ps is not None and cs < ps:
        return "worse"
    return "unrelated"
