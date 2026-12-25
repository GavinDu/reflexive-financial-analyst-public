"""The four fake-skill checks for one strategy, beside its verdict.

Every strategy verdict answers four questions (docs/research/skill-checks.md):

1. ``no_change``: does trading on the signal beat sitting still in the
   strategy's own average position? After cost; same block bootstrap as the fate
   rule.
2. ``shuffled``: would the same trades have done as well on other days? The
   positions are slid along the calendar, whole days together.
3. ``simplest``: does it earn anything beyond the same flow fed the simplest
   input alone? The part of its return that moves with the plain version is
   taken out first; what is left must still be a gain.
4. ``smallest_effect``: how large an edge would the pass rules have found four
   times out of five? A "no" says nothing about anything smaller.

From ``paper-fate/3`` on they decide: an approval becomes "not yet" if any of the
first three failed or, with ``FatePolicy.check_not_run="blocks"``, was not run.
Under earlier versions they are reported, and ``decision_if_checks_decided``
shows what they would have done. The checks can only take an approval away, never
give one. ``smallest_effect`` never stops anything: it measures the test.

From ``paper-fate/6`` on the reported trading must also be enough for the positions
(``skill_checks.least_trading``). If it isn't, cost is missing from the return, so the
first three are "not run", as for positions that don't add up to the return.

Used by the exploration verdict and by the daily paper run, so both paths give
the same answer on the same evidence.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from ..selection_bias import block_bootstrap_pvalue
from ..skill_checks import (
    beyond,
    held_still,
    least_trading,
    never_moves,
    signal_part,
    slide_pvalue,
    smallest_visible_gain,
    smallest_visible_sharpe,
    volatility_scale,
)
from ..skill_contracts import (
    SkillCheck,
    SkillChecks,
    SkillPanel,
    SkillPolicy,
    SmallestEffect,
)
from .fates import Fate, FatePolicy, FateRecommendation

_YEAR = 252
# Reported trading may fall this far short of the least the positions need: a flow
# that counts drift after cost lands a little lower.
_TRADING_SLACK = 0.01
_OVERLAY = "a risk overlay claims lower risk, not a better return"


def _off(status: str, reason: str) -> SkillCheck:
    word = "Does not apply" if status == "not_applicable" else "Not run"
    return SkillCheck(status=status, reason=reason, text=f"{word}: {reason}.")


def _pct(x: float) -> str:
    return f"{x * 100:+.1f}%"


def _rows(panel: SkillPanel, dates: Sequence[str]) -> np.ndarray | None:
    at = {d: i for i, d in enumerate(panel.dates)}
    if any(d not in at for d in dates):
        return None
    return np.array([at[d] for d in dates], dtype=int)


def _panel_problem(panel: SkillPanel | None, rows, w, r, gross, tolerance) -> str:
    if panel is None:
        return "the backtest flow gave no positions (SkillPanel)"
    if rows is None:
        return "the positions do not cover every day of the evidence"
    if not len(rows):
        return "there are no days of evidence"
    if np.abs((w * r).sum(axis=1) - gross).max() > tolerance:
        return "the positions do not add up to the strategy's returns"
    return ""


def _trading_problem(panel: SkillPanel, rows, w, r, turnover) -> str:
    """Totals are compared, not days: a flow may book a trade on the day it is made or
    on the day it first earns."""
    dates = [panel.dates[i] for i in rows]
    need = float(least_trading(w, r, dates=dates, instruments=panel.instruments).sum())
    told = float(np.sum(turnover))
    if told >= need * (1 - _TRADING_SLACK) - 1e-6:
        return ""
    return (f"the reported trading ({told:.2f} times capital) is less than the positions "
            f"need (at least {need:.2f}), so trading cost is missing")


def run_skill_checks(
    *,
    decision: str,
    approving: bool,
    otherwise: str,
    dates: Sequence[str],
    gross,
    turnover,
    baseline,
    cost_bps: float,
    n_trials: int,
    trial_sharpe_variance: float,
    family_size: int,
    fate_policy: FatePolicy,
    panel: SkillPanel | None = None,
    overlay: bool = False,
    policy: SkillPolicy | None = None,
) -> SkillChecks:
    """The four results for one strategy.

    ``decision`` is the verdict before the checks and ``approving`` whether it lets
    the strategy go forward to a person; ``otherwise`` is what it becomes when the
    checks stop it. ``fate_policy`` says whether they decide and what a check that
    was not run does. ``baseline`` is net of cost.
    ``family_size`` is the number of strategies that share ``alpha`` in the batch.
    """
    policy = policy or SkillPolicy()
    g, t = np.asarray(gross, dtype=float), np.asarray(turnover, dtype=float)
    base = np.asarray(baseline, dtype=float)
    c = cost_bps / 1e4
    net = g - t * c
    n = len(net)

    rows = w = r = None
    if panel is not None and (rows := _rows(panel, dates)) is not None:
        w = np.asarray(panel.positions, dtype=float).reshape(len(panel.dates), -1)[rows]
        r = np.asarray(panel.asset_returns, dtype=float).reshape(len(panel.dates), -1)[rows]

    def boot(x, seed: int) -> float:
        return float(block_bootstrap_pvalue(
            x, block=policy.block_days, n_boot=policy.n_boot, seed=policy.seed + seed)["p_value"])

    problem = _panel_problem(panel, rows, w, r, g, policy.tolerance)
    if not problem and fate_policy.checks_reported_trading:
        problem = _trading_problem(panel, rows, w, r, t)
    if overlay:
        still = shuffled = simplest = _off("not_applicable", _OVERLAY)
    elif problem:
        still = shuffled = simplest = _off("not_run", problem)
    else:
        if never_moves(w):
            still = shuffled = SkillCheck(
                status="failed", p_value=1.0, gain_annual=0.0,
                text="The positions never change, so there is no signal to test.")
        else:
            still = _no_change(net, held_still(w, r), boot, policy)
            shuffled = _shuffled(w, r, policy)
        simplest = _simplest(panel, rows, net, c, boot, policy)

    checks = (still, shuffled, simplest)
    stopping = {"failed"} if fate_policy.check_not_run == "allowed" else {"failed", "not_run"}
    stops = approving and any(x.status in stopping for x in checks)
    return SkillChecks(
        no_change=still, shuffled=shuffled, simplest=simplest,
        smallest_effect=_smallest(net, base, n_trials, trial_sharpe_variance, family_size,
                                  fate_policy, overlay, policy),
        n_days=n, panel_sha256=panel.sha256() if panel is not None else "", policy=policy,
        decision_if_checks_decided=otherwise if stops else decision,
        would_change_decision=stops,
        decides=fate_policy.checks_decide,
    )


def check_codes(checks: SkillChecks) -> tuple[str, ...]:
    """Reason codes for the checks that failed or were not run."""
    return (*(f"SKILL_CHECK_FAILED:{n}" for n in checks.failed),
            *(f"SKILL_CHECK_NOT_RUN:{n}" for n in checks.missing))


def reasons_after_checks(reasons: Sequence[str], checks: SkillChecks) -> tuple[str, ...]:
    """The reasons of an approval once the checks have had their say.

    Stopped: what stopped it comes first. Let through although a check was not
    run (``check_not_run="allowed"``): that is said last.
    """
    codes = check_codes(checks)
    return (*codes, *reasons) if checks.would_change_decision else (*reasons, *codes)


def apply_checks(rec: FateRecommendation, checks: SkillChecks) -> FateRecommendation:
    """The last step from ``paper-fate/3`` on; earlier versions pass through unchanged.

    The answers and the digest of the positions go into the recommendation, so an
    approval, which is bound to the recommendation's hash, is bound to them too.
    """
    if not checks.decides:
        return rec
    metrics = {**rec.metrics, "skill_checks": {
        "no_change": checks.no_change.status,
        "shuffled": checks.shuffled.status,
        "simplest": checks.simplest.status,
        "panel_sha256": checks.panel_sha256,
        "fate_before_checks": rec.fate.value,
    }}
    if rec.fate == Fate.DISCARD:
        return rec.model_copy(update={"metrics": metrics})
    stopped = checks.would_change_decision
    return rec.model_copy(update={
        "metrics": metrics,
        "fate": Fate.DISCARD if stopped else rec.fate,
        "reason_codes": reasons_after_checks(rec.reason_codes, checks),
        "requires_human_approval": not stopped,
    })


def _no_change(net, still, boot, policy: SkillPolicy) -> SkillCheck:
    diff = net - still
    p, gain = boot(diff, 1), float(diff.mean() * _YEAR)
    ok = p < policy.alpha
    return SkillCheck(
        status="passed" if ok else "failed", p_value=p, gain_annual=gain,
        compared_with="the strategy's own average position, never changed",
        text=(f"Trading on the signal made {_pct(gain)} a year against sitting still in its "
              f"average position, after cost (p {p:.2f})."
              + ("" if ok else " Luck could explain it.")))


def _shuffled(w, r, policy: SkillPolicy) -> SkillCheck:
    out = slide_pvalue(w, r, min_shift=policy.min_shift_days, max_shifts=policy.max_shifts)
    if not out["n_slides"]:
        return _off("not_run", "too few days to slide the positions")
    p, gain = out["p_value"], float(signal_part(w, r).mean() * _YEAR)
    ok = p < policy.alpha
    return SkillCheck(
        status="passed" if ok else "failed", p_value=p, gain_annual=gain,
        compared_with=f"the same positions on other days, {out['n_slides']} slides",
        text=(f"The same positions on other days did as well {p:.0%} of the time "
              f"({out['n_slides']} slides, whole days kept together)."))


def _simplest(panel: SkillPanel, rows, net, cost: float, boot, policy: SkillPolicy) -> SkillCheck:
    s = panel.simplest
    if s is None:
        return _off("not_run", "the flow named no simplest input")
    if s.is_whole_signal:
        return _off("not_applicable", f"the strategy is one plain input already ({s.description})")
    plain = np.asarray(s.gross, dtype=float)[rows] - np.asarray(s.turnover, dtype=float)[rows] * cost
    rest, share = beyond(net, plain)
    p, gain = boot(rest, 2), float(rest.mean() * _YEAR)
    alone = float(plain.mean() * _YEAR) * volatility_scale(net, plain)
    ok = p < policy.alpha
    return SkillCheck(
        status="passed" if ok else "failed", p_value=p, gain_annual=gain,
        compared_with=f"{share:.2f} times {s.description}",
        text=(f"Beyond {s.description}, it made {_pct(gain)} a year (p {p:.2f}); that input alone "
              f"made {_pct(alone)} at the same volatility."
              + ("" if ok else " The plain input may be doing the work.")))


def _smallest(net, base, n_trials, variance, family_size, fate: FatePolicy, overlay: bool,
              policy: SkillPolicy) -> SmallestEffect:
    if overlay:
        return SmallestEffect(status="not_applicable", power=policy.power,
                              text=f"Does not apply: {_OVERLAY}.")
    alpha = fate.alpha / max(family_size, 1)
    gain = smallest_visible_gain(net - base, block=fate.block_days, alpha=alpha,
                                 power=policy.power) if len(net) else math.nan
    sharpe = smallest_visible_sharpe(
        net, n_trials=n_trials, sharpe_variance=variance, dsr_min=fate.dsr_min,
        power=policy.power) if len(net) >= 3 else math.nan
    if not (math.isfinite(gain) and math.isfinite(sharpe)):
        return SmallestEffect(status="not_run", power=policy.power,
                              text="Not run: too few days, or returns that never move.")
    return SmallestEffect(
        status="measured", power=policy.power, gain_annual=gain, sharpe_annual=sharpe, alpha=alpha,
        text=(f"The pass rules would find a true gain of {gain * 100:.1f}% a year over the "
              f"baseline, and a true Sharpe ratio of {sharpe:.2f}, {policy.power:.0%} of the "
              "time. Anything smaller can be missed."))
