"""What a proposed trade is for: the improvement it brings, or the limit it repairs.

The gate and the axioms compare a trade's cost with its benefit. The benefit is the
improvement over today's holdings, not the level of return the portfolio already has. Two
kinds of trade are needed whatever they earn, so the cost comparison is waived for them:

- ``tail_loss_over_budget``: today's holdings lose more in the bad scenarios than the
  budget allows, and the proposal brings that back inside.
- ``outside_target_mix``: today's holdings are outside the bands of the target mix, and the
  proposal is inside them.

Both are worked out here from the holdings, scenarios and policy. What a proposal says
about itself (``risk_budget_repair``) is never used.
"""

from __future__ import annotations

import math

from reflexive.research.target_mix import outside_band, target_bounds
from rfa_core import native as _native


def _number(value: object) -> float:
    if type(value) not in (int, float):
        raise ValueError("expected a finite number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError("expected a finite number") from exc
    if not math.isfinite(number):
        raise ValueError("expected a finite number")
    return number


def _weights(doc: dict) -> tuple[list[str], list[float], list[float]]:
    """Assets, today's weights and proposed weights, in the proposal's order."""
    proposal = doc["proposal"]
    assets, new = proposal["assets"], [_number(w) for w in proposal["weights"]]
    held = {}
    for row in doc["book"]["positions"]:
        if row["ticker"] in held:
            raise ValueError("the book lists an asset twice")
        held[row["ticker"]] = _number(row["weight"])
    if len(new) != len(assets) or set(held) != set(assets):
        raise ValueError("book and proposal list different assets")
    return assets, [held[a] for a in assets], new


def improvement(doc: dict) -> float:
    """Expected return gained by the trade, as a fraction of the portfolio, before costs.

    Worked out from the strategic stage's expected returns when they are there. Otherwise
    the proposal's ``expected_benefit`` is read, which has to be stated as an improvement.
    A proposal that only gives the portfolio's own expected return has no measure of it.
    """
    declared = doc["proposal"].get("expected_benefit")
    strategic = doc.get("strategic") or {}
    if "mu" not in strategic:
        return _number(declared)
    assets, now, new = _weights(doc)
    mu = strategic["mu"]
    if strategic.get("assets") != assets or type(mu) is not list or len(mu) != len(assets):
        raise ValueError("expected returns do not match the proposal")
    gained = _native.trade_improvement([_number(m) for m in mu], now, new)
    if declared is not None and abs(_number(declared) - gained) > 1e-8:
        raise ValueError("the stated benefit is not the one worked out here")
    return gained


def tail_loss(assets: list[str], weights: list[float], rows: list, alpha: float) -> float:
    """Average loss in the worst scenarios, by the same rule as the final risk check."""
    cash = assets.index("CASH")
    losses = _native.scenario_losses(weights, cash, [[_number(x) for x in r] for r in rows])
    return _native.target_risk(
        weights, cash, losses, None, min_cash=0.0, max_single=1.0, max_gross=1.0,
        max_tail_loss=1.0, tail_confidence=alpha, min_scenarios=1,
    )[3]


def repairs(doc: dict) -> list[str]:
    """The limits this trade puts right. A repair that can't be shown is not one."""
    out = []
    try:
        assets, now, new = _weights(doc)
        policy = doc["policy"].get("allocation", doc["policy"])
    except (KeyError, TypeError, ValueError, AttributeError):
        return out
    try:
        scenarios, budget = doc["scenarios"], _number(policy["es_budget"])
        alpha = _number(policy.get("alpha", 0.95))
        if scenarios["assets"] == assets:
            before, after = (
                tail_loss(assets, w, scenarios["returns"], alpha) for w in (now, new)
            )
            if _native.restores_loss_budget(before, after, budget):
                out.append("tail_loss_over_budget")
    except (KeyError, TypeError, ValueError, AttributeError):
        pass
    try:
        if policy.get("target_weights") is not None:
            band = target_bounds(
                assets, policy["target_weights"], policy.get("target_band")
            )
            if outside_band(now, *band) and not outside_band(new, *band):
                out.append("outside_target_mix")
    except ValueError:
        pass
    return out
