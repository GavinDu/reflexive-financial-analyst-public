# Four checks that catch fake skill (2026-12-23)

A backtest can look good although its signal does nothing. Every strategy verdict answers four questions. Since `paper-fate/3` and `exploration/3` (2026-12-23) the first three decide: **a strategy that fails one is not put up for approval.** Under earlier versions they are reported only.

| Check | The question | How it is measured |
|---|---|---|
| `no_change` | Does trading on the signal beat sitting still? | the strategy, after cost, against its own average position held all the way through; same block bootstrap as the fate rule |
| `shuffled` | Would the same trades have done as well on other days? | the positions are slid along the calendar, up to 1,000 ways, whole days together; the p-value is the share of slides that do at least as well |
| `simplest` | Does it earn anything beyond one plain input? | the same flow fed the simplest input alone; the part of the return that moves with it is taken out, and what is left must still be a gain |
| `smallest_effect` | How large an edge could the test have seen? | the yearly gain over the baseline and the yearly Sharpe ratio that the pass rules would find 80% of the time |

Each of the first three is `passed`, `failed`, `not_run` (something was not supplied) or `not_applicable`.

## What a check does to an approval

| Answer | Exploration verdict | Daily paper run |
|---|---|---|
| all three passed | stays `candidate_for_approval` | stays integrate or keep independent |
| one failed | `keep_watching`, `SKILL_CHECK_FAILED:<check>` | discard, same code |
| one not run, `check_not_run="blocks"` (default) | `keep_watching`, `SKILL_CHECK_NOT_RUN:<check>` | discard, same code |
| one not run, `check_not_run="allowed"` | stays an approval, the code is added to its reasons | same |
| one does not apply | no effect | no effect |

- **They only take an approval away.** A verdict that is not an approval keeps its decision and its reasons.
- **A risk overlay** claims less risk, not a better return, so none of the three applies. It is judged by the overlay test alone, as before.
- **A strategy that already is one plain input** (a trend rule, a calendar rule) skips `simplest` only. It must still beat sitting still and other days.
- **`smallest_effect`** never stops anything. It says how much a "no" is worth.
- **A stopped approval** stays visible: `unconditional.fate`, or `metrics.skill_checks.fate_before_checks` in the daily run, holds the fate before the checks. It grows no gate, overlay or robustness children.
- **The approval gate** refuses a recommendation from `paper-fate/3` or later that carries no check answers or a failed one. The answers and the digest of the positions are part of the recommendation, so an approval is bound to them.

The setting is `FatePolicy.check_not_run`, one for both paths:

```python
ExplorationPolicy()                                                    # the default: a missing check blocks
ExplorationPolicy(fate=FatePolicy(check_not_run="allowed"))            # a missing check is only named
ExplorationPolicy(version="exploration/2")                             # the rule before, with paper-fate/2
```

`exploration/3` goes only with `paper-fate/3`, `exploration/4` ([no-main-book.md](no-main-book.md)) with `paper-fate/4`, `exploration/5` ([news-sources-and-scoring.md](news-sources-and-scoring.md)) with `paper-fate/5`, `exploration/6` (now the default, [reported-trading.md](reported-trading.md)) with `paper-fate/6`, and earlier versions only with earlier ones, so a verdict's version always says whether the checks decided. Nothing on record is decided again.

## What your backtest flow adds

One `SkillPanel` per strategy (`reflexive/research/skill_contracts.py`, schema `schemas/research-exploration/skill-panel.v1.schema.json`): the weight in each instrument that earned each day's return, those returns, and the `SimplestInput` series. Choose the simplest input before looking at any result.

```python
explore(..., skill_panels={spec.spec_id: panel})                  # exploration
SimulatedEvaluator(world, simplest=lambda cand: SimplestRule(...))  # daily paper run
```

A missing baseline or main book can be filled in; positions and the plain input can't: [stand-ins.md](stand-ins.md).

A panel that does not add up to the strategy's own returns is refused. Since `paper-fate/6` the trading you report must also be enough for the positions ([reported-trading.md](reported-trading.md)). Without a panel the first three read `not_run`; the fourth needs none. `SimulatedEvaluator` and `ProviderEvaluator` build the positions themselves and need only `simplest`. Supply it the first time: the daily run does not test an idea twice, so an idea stopped for a missing check stays stopped there.

## Wrong calls on made-up worlds, when the checks were designed

300 worlds per row, five years of days, six assets, clustered volatility, 5 bps a side, one try. "Goes forward" is integrate or keep independent. No market data.

| World | Truth | `paper-fate/2` | With the checks deciding |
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

- **What they add.** Plain luck is already handled by `paper-fate/2`. What gets through is a good mix or one plain input dressed up as a signal, and the checks catch nearly all of it.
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

## Wrong calls again, on worlds not used to design them (2026-12-23)

The design, seeds and world sizes were written down before any result, and nothing in the checks was changed afterwards. 300 worlds per row, run through the shipped `paper-fate/2` and `paper-fate/3`. The first ten rows repeat the earlier kinds with fresh seeds; the rest are new kinds.

| World | Truth | `paper-fate/2` | `paper-fate/3` |
|---|---|---|---|
| nothing, long and short | no skill | 0% | 0% |
| nothing, long only | no skill | 0% | 0% |
| news bench, nothing planted | no skill | 0% | 0% |
| one asset simply does better, held all along | no signal | **42%** | **1%** |
| a price trend does all the work | no skill of its own | **89%** | **2%** |
| real signal, Sharpe about 0.6 | skill | 35% | 31% |
| real signal, Sharpe about 1.1 | skill | 72% | 70% |
| real signal, Sharpe about 1.6 | skill | 94% | 93% |
| news bench, small planted effect | skill | 65% | 53% |
| news bench, larger planted effect | skill | 100% | 100% |
| *new:* nothing, 12 names, three years, weekly | no skill | 2% | 2% |
| *new:* a good mix that slides from one good name to another | no signal | **53%** | **3%** |
| *new:* a one-day reversal does all the work, and is named | no skill of its own | **21%** | **2%** |
| *new:* the same, but an unrelated plain input is named | no skill of its own | **21%** | **21%** |
| *new:* best of 20 noise strategies, sent in as the only one | no skill | 9% | 8% |
| *new:* real signal, alternate years only | skill | 74% | 70% |
| *new:* real signal on top of a trend that also works | skill | 70% | 61% |
| *new:* real signal, long only, 12 names, weekly | skill | 82% | 82% |
| *new:* real signal, changes about once a quarter | skill | 77% | 71% |

- **It holds up.** Good mixes and dressed-up plain inputs fall from 21-89% to 1-3%.
- **It costs some real skill**, at worst 12 points (the small news effect) and 9 on top of a trend.
- **Two things still get through.** Naming the wrong plain input switches `simplest` off in effect. Tries that nobody reports are not caught here; counting them is the trial ledger's job.

**What a missing check costs.** With `check_not_run="allowed"`, a strategy sent in without its positions is judged as under `paper-fate/2`: the 42%, 89% and 53% are back. With positions but no plain input named, the good mixes stay out (1-3%) and the dressed-up trend is back at 85%. With `"blocks"` neither gets through, and neither does any real strategy until its flow supplies them.

## Verdicts on record, decided again (2026-12-23)

**None changes.** Because the checks only take approvals away, only stored approvals can move. Each was run again on its own made-up world with its positions supplied; the old rule gave the stored answer every time.

| On record | Verdicts | Approvals | Stopped by the checks |
|---|---|---|---|
| strategies on real prices | 16 | 0 | 0 |
| paper batch of 20 Dec, made up | 180 | 2 | 0 |
| news exploration of 19 Dec, made-up prices | 24 | 1 | 0 |
| news in the daily paper run of 15 Dec, made-up prices, three versions | 216 | 71 | 0 |

Every other stored verdict is a no already. All of these approvals are effects planted on purpose. None was stored with its positions, so a rerun that leaves them out would be stopped under `"blocks"`.

204 stored verdicts, 27 run reports, 67 proposed children, 3 digests and both idea screens load with the hashes they had. `exploration/2` rewrites the three stored batch reports byte for byte.

## Results on record when the checks were added

- **Real prices:** 16 strategies tested, no approval among them, and the checks can only remove one.
- **Made-up paper batch of Dec 20, run again:** all 180 decisions and reasons are the same as before. Its two approvals are real planted effects, and both pass every check.
- **The November to April idea, from its stored daily series:** 0.9% a year better than sitting still (p 0.28), and other days do as well 18% of the time. The test could see 4.6% a year or more; for the 12-month trend it was 4.2%. So those two "no"s do not rule out a smaller effect.

## Limits

- `no_change` counts a fixed preference as no signal, even a good one. A strategy that claims only the right mix fails it honestly.
- `shuffled` is approximate for a signal that repeats on a calendar: a slide of a whole year puts a seasonal rule back where it was.
- `simplest` is only as good as the plain input you name.
- The worlds above are simpler than markets. They show that the checks work as meant, not how often a real idea is fake.

Sources: arXiv 2611.12141 (no-change benchmark, sign-randomised null, ingredient controls, detection limits) and arXiv 2612.03979 (shuffled articles, matched models). Code: `reflexive/research/skill_checks.py` (statistics), `reflexive/research/papers/skill.py` (the four answers). Run outputs and scripts: project files `skill-checks-20261223/` and `checks-decide-20261223/` (not in the repository).
