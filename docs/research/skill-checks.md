# Four checks that catch fake skill (2026-12-23)

A backtest can look good although its signal does nothing. Every strategy verdict now answers four questions beside the decision. The answers are reported only: **no pass rule reads them, and no verdict changed.**

| Check | The question | How it is measured |
|---|---|---|
| `no_change` | Does trading on the signal beat sitting still? | the strategy, after cost, against its own average position held all the way through; same block bootstrap as the fate rule |
| `shuffled` | Would the same trades have done as well on other days? | the positions are slid along the calendar, up to 1,000 ways, whole days together; the p-value is the share of slides that do at least as well |
| `simplest` | Does it earn anything beyond one plain input? | the same flow fed the simplest input alone; the part of the return that moves with it is taken out, and what is left must still be a gain |
| `smallest_effect` | How large an edge could the test have seen? | the yearly gain over the baseline and the yearly Sharpe ratio that the pass rules would find 80% of the time |

Each of the first three is `passed`, `failed`, `not_run` (something was not supplied) or `not_applicable` (a risk overlay, or a strategy that already is one plain input). `decision_if_checks_decided` shows what the verdict would be if the checks counted: an approval becomes `keep_watching` when one of the three failed or was not run. They could only ever take an approval away.

## What your backtest flow adds

One `SkillPanel` per strategy (`reflexive/research/skill_contracts.py`, schema `schemas/research-exploration/skill-panel.v1.schema.json`): the weight in each instrument that earned each day's return, those returns, and the `SimplestInput` series. Choose the simplest input before looking at any result.

```python
explore(..., skill_panels={spec.spec_id: panel})                  # exploration
SimulatedEvaluator(world, simplest=lambda cand: SimplestRule(...))  # daily paper run
```

A panel that does not add up to the strategy's own returns is refused. Without a panel the first three read `not_run`; the fourth needs none. In the daily paper run the four results are in each candidate's report. The recommendation, and the hash an approval is bound to, are as before.

## Wrong calls on made-up worlds

300 worlds per row, five years of days, six assets, clustered volatility, 5 bps a side, one try. "Goes forward" is the present fate rule (integrate or keep independent). No market data.

| World | Truth | Goes forward today | Would go forward if the checks decided |
|---|---|---|---|
| nothing, long and short | no skill | 1% | 1% |
| nothing, long only | no skill | 0% | 0% |
| repo's news bench, nothing planted | no skill | 0% | 0% |
| one asset simply does better, held all along | no signal | **44%** | **0%** |
| a price trend does all the work, the clever part is noise | no skill of its own | **89%** | **1%** |
| real signal, Sharpe about 0.6 | skill | 39% | 35% |
| real signal, Sharpe about 1.1 | skill | 70% | 67% |
| real signal, Sharpe about 1.5 | skill | 94% | 94% |
| news bench, small planted effect (Sharpe about 0.9) | skill | 71% | 57% |
| news bench, larger planted effects | skill | 100% | 100% |

- **What they add.** Plain luck is already handled by the present rule. What gets through is a good mix or one plain input dressed up as a signal, and the checks catch nearly all of it.
- **What they cost.** Some small real effects are lost, at worst 14 points here. Part of that news effect sits in names the signal likes all the time, which `no_change` counts as a fixed mix.
- **Each check does its own job.** `no_change` and `shuffled` catch the good mix; only `simplest` catches the plain input. A single one is not enough.
- **On its own, `simplest` is weak.** It lets 14% of long-only noise through, because holding a rising market does earn something beyond an unrelated input.
- **The fourth is about right.** It put the smallest visible gain at 13.7% a year for these worlds. A true gain of 13.2% was found 74% of the time and 19.0% was found 95%.

**The way of shuffling matters.** On 1,000 worlds with no effect, a 5% test should call 5% skill:

| Shuffle | per unit of risk (used here) | plain gain |
|---|---|---|
| slide whole days | 4.5% | 4.7% |
| shuffle single days | 6.3% | 6.1% |
| shuffle each name on its own | 6.7% | **18.9%** |

One change was made after a first look. `simplest` began as "beats the plain input at equal volatility". That compares two noisy series and threw out many small real effects (the small news effect went from 71% to 29%). Taking the plain input's share out first keeps the same protection.

## Which verdicts would change

None on record.

- **Real prices:** 16 strategies tested, no approval among them, and the checks can only remove one.
- **Made-up paper batch of Dec 20, run again:** all 180 decisions and reasons are the same as before. Its two approvals are real planted effects, and both pass every check.
- **The November to April idea, from its stored daily series:** 0.9% a year better than sitting still (p 0.28), and other days do as well 18% of the time. The test could see 4.6% a year or more; for the 12-month trend it was 4.2%. So those two "no"s do not rule out a smaller effect.

Stored records still load. 174 stored verdicts, 24 run reports, 51 proposed children, 3 digests and both idea screens give the hashes they gave before. `exploration/1` still leaves the checks out.

## Limits

- `no_change` counts a fixed preference as no signal, even a good one. A strategy that claims only the right mix fails it honestly.
- `shuffled` is approximate for a signal that repeats on a calendar: a slide of a whole year puts a seasonal rule back where it was.
- `simplest` is only as good as the plain input you name.
- The worlds above are simpler than markets. They show that the checks work as meant, not how often a real idea is fake.

Sources: arXiv 2611.12141 (no-change benchmark, sign-randomised null, ingredient controls, detection limits) and arXiv 2612.03979 (shuffled articles, matched models). Code: `reflexive/research/skill_checks.py` (statistics), `reflexive/research/papers/skill.py` (the four answers). Run outputs and scripts: project files `skill-checks-20261223/` (not in the repository).
