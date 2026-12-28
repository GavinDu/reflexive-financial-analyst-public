# Finding what causes big market moves (2026-12-28)

`reflexive/causes/` starts from the big moves, traces back to causes that were known before them, checks each cause against ordinary days, and turns the ones that hold into claims about dates to come.

It is research only. A report carries `causal_proof_established=False` and `live_effect=False`, and there is no tilt and no order anywhere in the module. Following the rule for this repository, the module defines contracts and computes on records passed to it. It collects and stores nothing.

## 1. The chain

```
PriceBar ──► MarketSeries ──► BigMove (3 times its own normal day)
                                   │
CauseList (written first) ──► check_scheduled / check_news_topics ──► CauseReport
CauseOccurrence, TopicCounts ──┘   │                                      │ confirmed only
                                   ▼                                      ▼
CauseOccurrence, BeliefState ──► case_file ──► CaseFile      forward_count ──► hypothesis registry
                                 (what was known before,     causal_edge ──► CausalEdgeHypothesis
                                  and the story before it)                    ("proposed")
```

JSON Schemas are in `schemas/cause-discovery/`. The math is in the Rust core (`crates/rfa-core/src/causes.rs`) and draws nothing at random.

## 2. Rules that decide the answer

| Question | Rule |
|---|---|
| When is a move big? | At 3 times the instrument's own normal daily move, taken from the 60 sessions before it. A flat 3% or 5% would fire all the time on bitcoin and almost never on a dollar fund. A second hit within five sessions belongs to the first. |
| What can be a cause? | Something on a list written before the check. Every cause on it counts, so none can be dropped after the result. The report holds the list and its fingerprint. |
| What is it compared with? | Ordinary days of the same weekday in the same quarter. So days when the cause came and nothing happened count against it. |
| How is chance measured, for scheduled dates? | Exactly: any other days of that weekday and quarter could have been picked. |
| And for news topics? | By sliding the topic's whole history in time, because loud days come in runs. |
| When is it confirmed? | When it passes at 5% after counting the whole list (Holm) and the last years point the same way. Otherwise it is "not shown", which isn't "no effect". |
| Two listed causes on one day? | The day is set aside for both. |
| When is news loud? | When a day's count beats all but 2 of the same weekdays in the 52 weeks before. Ranks only, so a change of scale can't matter. |
| Which paper counts? | Those dated from the session before up to the day before the move. The same day's paper may be reporting the move. Sessions within five of an earlier big move are left out for the same reason. |

**The order of story and move**, in a case file:

- `order_known`: its date was fixed in advance, or it was out before the last close, or it came while the market was shut (15 minutes or more before the open) and the move came mostly at the open.
- `order_unknown`: story and move fall in the same stretch. Daily prices can't tell which came first.
- `too_late`: out after the session, dated without a clock time, or a report of the price move itself.

## 3. What it found so far

One run on real prices, on 26 December 2026: eight kinds of scheduled dates (1,701 since 2005) against nine markets (SPY, QQQ, IWM, TLT, HYG, UUP, GLD, USO, BTC-USD). The list, the rules and the files were locked before any cause was compared with a price.

**None of the eight is confirmed.** Days with one of them are 29% of sessions and 31% of the sessions on which a big move began.

| Cause | Days | Big moves | Usual for such days | Chance alone | After counting all eight |
|---|---|---|---|---|---|
| Consumer prices (CPI) | 202 | 21 | 12.2 | 2.0% | 16% |
| Fed decision | 149 | 13 | 7.3 | 5.4% | 38% |
| Jobs report | 258 | 21 | 17.8 | 30% | 100% |
| Producer prices (PPI) | 222 | 15 | 12.9 | 37% | 100% |
| Quarter end | 86 | 4 | 5.9 | 84% | 100% |
| European Central Bank decision | 190 | 12 | 15.3 | 85% | 100% |
| Fed minutes | 148 | 4 | 9.2 | 98% | 100% |
| Options expiry | 231 | 8 | 17.3 | 99% | 100% |

This module gives the same counts as that run for every cause, period and market. The run drew chance at random 200,000 times; the module works it out exactly, and the two agree within the noise of the draws.

**How far to trust it.** On the same prices, with real dates moved to wrong weeks, no false cause was confirmed in 20,000 tries. A cause that makes big moves 3 times likelier would be found 77 to 97% of the time, and one at 2 times 20 to 54%. So consumer prices and Fed decisions aren't cleared, and an effect of 3 times or more is unlikely for any of the eight.

These eight are not to be run again with other settings, since that would be picking the version that works. A check of five news topics is locked and has not been run.

## 4. What it can't do

- **Prove a cause.** It can show that a cause came first and that big moves were likelier with it, in years already past. The claims about coming dates are the real test.
- **Test a story from the same day.** Daily prices can't order it. That needs dated news with clock times and prices within the day.
- **Test something that happened a few times.** Fewer than 20 days gives `not_enough_evidence`.
- **Say what was a surprise**, unless a forecast that stood before the release is supplied with it.

## 5. Limits of the records

- A topic's counts are usually built later from newspaper archives, so old values can change.
- `backfill` occurrences were collected after the fact and may favour what turned out to matter. A cause that rests on them stays `proposed` until live ones repeat it.
- One list holds one kind of cause, because each kind has its own way of measuring chance.
