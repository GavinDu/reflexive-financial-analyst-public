"""Sizing an idea before any test: chance of passing the existing rules.

The chance is worked out from the rules as they stand (``FatePolicy``) and the
repo's own multiple-testing function. Two of the rules are modelled:

1. the deflated Sharpe ratio must reach ``dsr_min`` given the number of tries;
2. the return must beat the same assets held at the same average exposure at
   level ``alpha``.

The smaller of the two chances is used. The real rules ask for more (cost
stress, corrections across the batch, not repeating the main book), so this is
an upper guide for ORDERING ideas, never evidence about one.
"""

from __future__ import annotations

import math
from datetime import date
from statistics import NormalDist

from pydantic import BaseModel, ConfigDict

from ..research.model_training import NEVER
from ..research.papers.fates import FatePolicy
from ..research.selection_bias import expected_max_sharpe, trial_sharpe_variance
from .contracts import IdeaRecord
from .policy import DiscoveryPolicy
from .sources import source

_N = NormalDist()
_YEAR = 252


class Sizing(BaseModel):
    """What is expected of an idea after the cut, and what it would need."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", allow_inf_nan=False)
    claimed_sharpe: float | None
    expected_sharpe_gross: float
    expected_sharpe_net: float
    expected_active_sharpe_net: float  # over the same assets held at the same exposure
    annual_volatility: float
    annual_cost: float
    expected_gain: float
    clean_from: str  # "never" when a model behind the signal has an unknown cutoff
    clean_years: float
    sharpe_needed: float | None  # None when there is no clean history at all
    pass_chance: float
    notes: tuple[str, ...]


def clean_start(idea: IdeaRecord, asof: date, policy: DiscoveryPolicy) -> date:
    """The idea's clean date; index additions only ever use the last ten years."""
    start = idea.clean_from()
    if any(source(o.source_id).claim_class == "index_addition" for o in idea.origins):
        year = asof.year - policy.index_addition_years
        day = 28 if (asof.month, asof.day) == (2, 29) else asof.day
        start = max(start, date(year, asof.month, day))
    return start


def sharpe_needed(years: float, n_tries: int, fate: FatePolicy | None = None) -> float | None:
    """Net annual Sharpe ratio needed to pass the deflated Sharpe check today.

    Uses the smallest spread between past results that the rule allows (its
    sampling floor), as every run so far has. Feeding in the spread of the past
    results themselves raises this number.
    """
    fate = fate or FatePolicy()
    days = int(years * _YEAR)
    if days < 3:
        return None
    luck = expected_max_sharpe(max(n_tries, 1), trial_sharpe_variance([], days))
    z = _N.inv_cdf(fate.dsr_min)
    # Solve (s - luck) * sqrt(days - 1) = z * sqrt(1 + s^2 / 2) for normal returns.
    s = luck
    for _ in range(100):
        s = luck + z * math.sqrt(1 + s * s / 2) / math.sqrt(days - 1)
    return s * math.sqrt(_YEAR)


def _chance(true: float, needed: float, years: float) -> float:
    daily = true / math.sqrt(_YEAR)
    error = math.sqrt((1 + daily * daily / 2) / max(years * _YEAR - 1, 1))
    return _N.cdf((daily - needed / math.sqrt(_YEAR)) / error)


def size_idea(
    idea: IdeaRecord,
    *,
    asof: date,
    n_tries: int,
    policy: DiscoveryPolicy | None = None,
    fate: FatePolicy | None = None,
) -> Sizing:
    """Cut the claim, take off costs, and work out the chance of passing."""
    policy, fate = policy or DiscoveryPolicy(), fate or FatePolicy()
    c = idea.claim
    notes: list[str] = []
    vol = c.annual_volatility
    if vol is None:
        vol = policy.default_volatility
        notes.append("volatility assumed")
    claimed = c.sharpe_gross
    if claimed is None and c.t_stat is not None and c.sample_years is not None:
        claimed = c.t_stat / math.sqrt(c.sample_years)
        notes.append("Sharpe ratio worked out from the t-statistic")
    # An idea from several sources keeps the smallest share any of them allows.
    rates = [policy.keep_rate(source(o.source_id).claim_class) for o in idea.origins]
    keep = None if any(r is None for r in rates) else min(r for r in rates if r is not None)
    if claimed is None or keep is None:
        gross = policy.unsized_sharpe
        notes.append("no usable size in the source: small default used")
    else:
        gross = claimed * keep
    annual_cost = c.annual_turnover * policy.cost_bps / 1e4
    net = gross - annual_cost / vol
    if c.active_sharpe_gross is not None:
        active = c.active_sharpe_gross * (keep if keep is not None else 0.0) - annual_cost / vol
    elif idea.recipe.form == "long_short":
        active = net  # held against cash
    else:
        # Missing information must not help an idea.
        active = min(policy.unsized_sharpe - annual_cost / vol, net)
        notes.append("gain over simply holding the assets not given: small default used")
    start = clean_start(idea, asof, policy)
    years = max((asof - start).days, 0) / 365.25
    needed = sharpe_needed(years, n_tries, fate)
    chance = 0.0
    if needed is not None:
        chance = _chance(net, needed, years)
        bar = _N.inv_cdf(1 - fate.alpha) / math.sqrt(years)
        chance = min(chance, _chance(active, bar, years))
    return Sizing(
        claimed_sharpe=None if claimed is None else round(claimed, 4),
        expected_sharpe_gross=round(gross, 4), expected_sharpe_net=round(net, 4),
        expected_active_sharpe_net=round(active, 4),
        annual_volatility=vol, annual_cost=round(annual_cost, 6),
        expected_gain=round(gross * vol, 6), clean_from="never" if start == NEVER else start.isoformat(),
        clean_years=round(years, 2),
        sharpe_needed=None if needed is None else round(needed, 3),
        pass_chance=round(chance, 4), notes=tuple(notes))
