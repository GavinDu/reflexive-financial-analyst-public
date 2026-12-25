# Running a backtest with inputs missing (2026-12-23)

A new backtest needs a comparison series, your main book, the positions the strategy held and one plain input. The first two can now be filled in when nobody supplied them. The last two can't, and leaving them out still blocks an approval.

It is off unless you ask for it:

```python
from reflexive.research.stand_in_contracts import StandIns

explore(..., skill_panels={spec.spec_id: panel}, stand_ins=StandIns())           # no baseline, no production
load_provider_world(..., holdings_dataset=None, stand_ins=StandIns())            # daily paper run on provider prices
```

| Missing | What stands in | What it may decide |
|---|---|---|
| comparison series (`baseline`) | equal weight in the strategy's own instruments at its average net position, cash if it is market neutral: the B1 rule the paper evaluators already use | everything a supplied one does. It is computed from the positions and returns you supplied, not made up |
| main book (`production`, or the holdings dataset) | the synthetic holdings: a random long-only book in the same instruments | **nothing**; it is reported only |
| the strategy's own daily positions | nothing | the three checks read `not_run`, which blocks |
| the plain input (`simplest`) | nothing | that check reads `not_run`, which blocks |

`SimulatedEvaluator` and `simulate_daily` already make up the holdings and compute the baseline, and record the positions themselves. They need only `simplest`, as before.

## Why the made-up book decides nothing

The fate rule asks three things of the main book: does the strategy improve it, is it a different bet, is it the same bet. A random book answers all three by luck. So with a made-up book:

- a strategy with an edge of its own is `keep_independent`, never `integrate`, with `STANDALONE_EDGE` and `SYNTHETIC_MAIN_BOOK` as its reasons;
- it is never rejected as `REDUNDANT_WITH_MAIN`;
- nothing follows from comparing it with the made-up strategy: no overlay proposal, no never-use rule, no `evolve_and_retest`;
- `integrate_into_main` refuses it;
- another draw of the book (`StandIns(seed=...)`) never moves a verdict.

An approval then means "has an edge on its own". What it adds to your real book is not known, and the headline says so.

## Why two inputs are never filled

- **Positions.** The synthetic holdings are a book, not this strategy's trades. They don't add up to its returns, and the checks refuse them.
- **The plain input.** The pass rule already asks whether the strategy beats the baseline. Using the baseline as the plain input asks the same question twice, and a dressed-up price trend gets through (table below). Name the plain input before you look at any result. When the baseline truly is the plain version, for example for a sizing model, name it yourself with `SimplestInput`.

## What a verdict says

`ExplorationVerdict.stand_ins` lists each input that was filled, whether it was `derived` or `synthetic`, and the digest of the series used. It is absent when nothing was filled, so earlier verdicts keep their dumps and hashes. In the daily run, `EvidenceBundle.main_is_synthetic` and `metrics.main_is_synthetic` say it. A flow that brings its own made-up book marks it with `ProductionStrategy(synthetic=True)` and gets the same treatment.

## When it refuses

- An input that was supplied and is broken, or a dataset that is named and missing, fails as before. Only an absent one is filled.
- The baseline needs a `SkillPanel` that adds up to the strategy's returns on every day and lists every instrument of `spec.universe`. An equal weight of only the names a strategy chose is not its market. If the universe is a label and not a list of instruments, supply the baseline.
- Without positions that cover every day and add up, there is nothing to hold the made-up book in. A missing book then stays missing, and the checks block.
- On provider prices, a strategy whose signal or plain input reads the main book is refused (`HOLDINGS_NOT_PROVIDED`).
- A production book is either real or synthetic, not a mix.

## Measured on made-up worlds (2026-12-23)

The rules, seeds and world sizes were written down before any result. The 19 kinds of world of [skill-checks.md](skill-checks.md), 300 worlds each, through `explore()` with `paper-fate/3`. No market data. The share that goes forward to you:

| World | Truth | Both supplied | Both filled in | No book, no stand-in | *Not allowed:* baseline as the plain input |
|---|---|---|---|---|---|
| nothing, four kinds | no skill | 0-2% | 0-2% | 0-2% | 0-2% |
| a good mix, two kinds | no signal | 1%, 3% | 1%, 3% | 1%, 1% | 1%, 3% |
| a price trend does all the work | no skill of its own | 2% | 2% | 2% | **84%** |
| a one-day reversal does all the work | no skill of its own | 2% | 2% | 2% | **21%** |
| the same, wrong plain input named | no skill of its own | 21% | 21% | 21% | 21% |
| best of 20 noise strategies | no skill | 8% | 8% | 6% | 9% |
| real signal, Sharpe about 0.6, 1.1, 1.6 | skill | 31%, 70%, 93% | 31%, 70%, 93% | 24%, 52%, 70% | 32%, 69%, 93% |
| real signal, alternate years only | skill | 70% | 70% | 39% | 70% |
| real signal on top of a trend | skill | 61% | 61% | 42% | 64% |
| real signal, long only, 12 names | skill | 82% | 82% | **19%** | 82% |
| real signal, changes about once a quarter | skill | 71% | 71% | 54% | 71% |
| news bench, small and larger effect | skill | 53%, 100% | 53%, 100% | 40%, 96% | 53%, 100% |

- **Filling both in changes no answer** in 5,700 worlds: the same strategies go forward, fake and real.
- **Five other made-up books** moved none of the 1,140 verdicts they were tried on. Had the book been allowed to decide, it would have thrown out 10 of the 5,700 as redundant.
- **Without positions or without a plain input** none of those 1,140 went forward, filled in or not.
- **Leaving the book out without a stand-in is worse than it looks.** The rule then holds the strategy against an empty book and can reject it as `REDUNDANT_WITH_MAIN` when its own drawdown is deep, about 20% or more. That stopped 595 of the 5,700, and 582 of those were real effects. **Fixed later the same day** in `paper-fate/4`: a missing book decides nothing, as a made-up one does ([no-main-book.md](no-main-book.md)). The column above shows `paper-fate/3`.

"Both supplied" uses a book that has nothing to do with the strategy. A real book that already holds the same bet would stop some of these as redundant, and a made-up one can't.

**Verdicts on record:** none changes, because nothing is filled unless a run asks. The 180 made-up paper-batch verdicts, the 24 news exploration verdicts and the 216 daily news verdicts were run again and match, down to the bytes of the stored reports. The 16 real-price verdicts were not rerun; none is an approval and none was filled.

Run outputs and scripts: project files `stand-ins-20261223/` (not in the repository). Code: `reflexive/research/stand_ins.py`, `reflexive/exploration/stand_ins.py`, contracts in `reflexive/research/stand_in_contracts.py`.
