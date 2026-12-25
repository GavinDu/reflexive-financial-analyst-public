# Reported trading must be enough for the positions (2026-12-25)

A strategy that trades every day pays for it every day. The pass rules take that cost from the `turnover` your backtest flow reports. Until now nothing compared that number with the positions, so a flow that left trading out got its cost for free.

Since `paper-fate/6` and `exploration/6` (the defaults), the reported trading must be enough to get from each day's positions to the next.

| Reported trading | First three fake-skill checks | An approval |
|---|---|---|
| at least 99% of what the positions need | answered as before | as before |
| less, `check_not_run="blocks"` (default) | `not_run`, with both numbers in the reason | stopped, `SKILL_CHECK_NOT_RUN:<check>` |
| less, `check_not_run="allowed"` | `not_run`, same reason | stays, the code is added to its reasons |

It is `not_run` and not `failed`, because the strategy was not judged on its true cost. A verdict that is not an approval keeps its decision and its reasons. Report the true trading and run it again.

## What the positions need

`skill_checks.least_trading` gives the smallest trading that can lead from one day's positions to the next, as a share of capital, buys plus sells. It always errs on the low side, so an honest flow passes however it counts:

- **Price moves shift weights.** Some flows count the change of the weights, others the change after yesterday's price moves. The smaller of the two counts, for each instrument.
- **The day of a trade.** A flow may book it on the day it is made or on the day it first earns. So the totals over the evidence are compared, not single days.
- **Gaps.** The first day, and a day after a missing weekday, count as no trading, because the positions just before are not in the panel. A market holiday counts as a gap too.
- **Several columns of one instrument** (`AAPL` and `AAPL@open`). A move between them needs no trade, so the closest pair of columns counts.

`SimulatedEvaluator` and `ProviderEvaluator` count the trading themselves and always reach it. Only a flow of your own has something to check: `StrategyReturns.turnover`, or `EvidenceBundle.turnover` in the daily run.

## Measured on made-up series (2026-12-25)

12 strategies, 504 days each, 5 bps a side. Each trades a lot and has a small edge that its true cost eats up.

| Trading reported | Approved before | Named by the new check |
|---|---|---|
| all of it | 0 of 12 | 0 of 12 |
| half of it | 2 of 12 | 12 of 12 |
| none | **12 of 12** | 12 of 12 |

Three honest ways to count (weights, weights after price moves, weights after price moves and cost) were never named.

**Verdicts on record: none changes.** The 180 made-up paper-batch verdicts, the 24 news exploration verdicts and the 216 daily news verdicts were run again. Decision, reasons and fate are the stored ones under both `/5` and `/6`, with the same 74 approvals. The 16 real-price verdicts were not rerun: none is an approval, and the check can only take one away.

## Versions

`exploration/6` goes only with `paper-fate/6`. Earlier versions stay available and give the answers, dumps and hashes they gave. Nothing on record is decided again.

## Limits

- **It finds missing trades, not wrong prices.** `cost_bps` is still yours to choose.
- **The floor is low on purpose.** Trades inside one day, and trades across a gap, are not seen. Weekly positions sent in as one row a week are not checked at all, since every row follows a gap.
- **A risk overlay is not checked,** because the three checks don't apply to it.
- **The simplest input's own `turnover` can't be checked:** its positions are not in the panel. Reporting too little there makes the plain input look better, which is harder on the strategy, not easier.

Code: `reflexive/research/skill_checks.py` (`least_trading`), `reflexive/research/papers/skill.py`. Tests: `tests/test_reported_trading.py`. Run outputs and scripts: project files `icaif-2025-20261225/` (not in the repository).
