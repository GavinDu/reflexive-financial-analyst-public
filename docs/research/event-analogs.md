# Event decomposition and historical analogs (2026-12-22)

`reflexive/event_analogs/` breaks an event into many single facts, finds the past events that share them, follows what those events did to prices over time, and reads off four things: how far history speaks to this event, where it stops, what the event could do to your holdings, and which instruments stand out.

It is research only. A study carries `live_effect=False`; a pick carries `status="analysis_only"`, a tilt of 0 and `broker_execution_allowed=False`. Following the rule for this repository, the module defines contracts and computes on records passed to it. It collects and stores nothing.

## 1. The chain

```
Claim / NewsEvent / prices ──► EventFact[] ──► DecomposedEvent (past, or possible with assumed facts)
                                                     │  FactSchema: the axes of the fact space
              StudyBoundary (limits you set) ──► match: share of the stated facts a past event also had
                                                     │  only events whose whole price window had closed
                                                     ▼
                               separate episodes (overlapping windows count once)
                                                     │
              ImpactPath: 1, 2, 3, 5, 10 sessions, against random dates from the same period
                                                     │
      SupportedBoundary · BookOutcome (your holdings, assets kept together) · HistoryCheck · Pick[]
```

One call: `study_event(event, history, prices, holdings, schema=..., data_kind=..., boundary=..., policy=...)` returns an `EventStudy`. JSON Schemas are in `schemas/event-analogs/`.

## 2. How it differs from what was here

`reflexive/research/hidden` already finds past events under similar conditions, but it compares the *market state* (latent factors) and requires every factor to be known. It cannot tell a strike from a ceasefire on two similar days. This module compares *what happened*; market state is a second, smaller part of the comparison (30% by default). The two stay separate, since `hidden` is outside the module map.

`AllocationImplication` is unchanged. Turning a pick into a weight still needs a registered hypothesis and the promotion gate.

## 3. Rules that decide the answer

| Question | Rule |
|---|---|
| What may a fact be? | Something known by the event's own time. A market reaction is an outcome, never a fact, and provider sentiment and severity scores are not used because they may have been set after the move. Backdrop numbers come from closes before the event. |
| What makes two events alike? | The weighted share of the studied event's stated facts that the past event also had. Rare facts weigh more. No weight is learned from returns. A fact you leave out means "not specified"; state it as false to rule it out. |
| Who sets the edges of the event? | You, with `StudyBoundary`: facts that must be shared, flags that must be absent, limits on numbers, an earliest date. |
| What counts as separate evidence? | Matches whose price windows overlap are one episode; the closest is kept. |
| When is there no answer? | `no_close_analog` when nothing reaches the floor (0.5 alike, on 60% of the facts). `too_few_episodes` below nine separate episodes, the least that supports an 80% range. The single cases are still listed with what followed each. |
| How is the range built? | From order statistics of the separate episodes, with no bell curve assumed. With nine cases the lowest to the highest holds the next one about 80% of the time, if the next event is like them. |
| What is "normal"? | Random non-overlapping dates from the same period, so a violent year is compared with itself. |
| When may it say favor or avoid? | Only if the instrument differs from random dates after counting every instrument tested (Holm, 5%), **and** the method, replayed on past events that each see only their own past, beat an ordinary-day forecast on at least 20 separate events. Otherwise the most it says is a lean, marked as weak. |
| What does each fact contribute? | `influence` redoes the match without each fact in turn and reports how the book outcome moves. |

Every outcome assumes the event happens. How likely it is belongs to `ImpliedProbability` or `BeliefState`.

Error rates on synthetic worlds (100 worlds each, 80 events, one instrument moved over five sessions, daily noise 1%):

| Planted move | Direction found | Wrong instrument or sign |
|---|---|---|
| 0% | 1% (false) | 1% |
| -1% | 7% | 1% |
| -2% | 55% | 4% |
| -3% | 99% | 5% |
| -6% | 100% | 5% |

## 4. Worked example: the US strikes Iran again

Studied as of the close on 5 November 2026, the last day of prices in this repository.

**The data is real, with three limits.** Prices are the committed Yahoo closes in `research/runs/2026-11-05/`. News is the `daily-news-data-1` archive, 16 December 2025 onwards, which was mostly collected later and dated by publication, so its choice of stories may carry hindsight. The 57 US-Iran events were read from headlines by Claude, and 38 events on other subjects came from word rules, with misreadings removed by hand. Both steps used headlines alone, before any return was computed, and nobody else has reviewed them. Bitcoin's daily close is a few hours after the stock market's, so its first-session numbers can miss part of a late-evening move. The book is the fictional one in `portfolio/` (36% IAU, 24% BTC, 40% cash).

1. **Facts.** Stated: US, Iran, a US strike; the conflict in a lull. Read from prices: VIX 28, S&P 500 5.9% below its high, plus six other market numbers.
2. **Past events.** 95 in the library, 94 with a closed window. 15 were US strikes on Iran, which form 9 separate episodes. The strike of 3 November is left out because its window was still open.
3. **Impact over time.** Mean move over the nine episodes, measured from the last close before the news:

| | 1 session | 2 | 3 | 5 | Range at 5 (about 80%) | Down at 5 |
|---|---|---|---|---|---|---|
| IAU (gold) | -0.9% | -1.7% | -2.1% | -1.6% | -12.0% to +5.0% | 6 of 9 |
| BTC | -0.2% | -1.4% | -0.5% | -0.5% | -17.0% to +6.6% | 4 of 9 |
| SPY | +0.1% | +0.3% | +0.4% | +0.4% | -2.5% to +5.5% | 5 of 9 |
| QQQ | +0.3% | +0.7% | +0.5% | +0.2% | -4.7% to +8.4% | 4 of 9 |
| TLT | -0.3% | -0.3% | -0.7% | -0.4% | -2.3% to +1.3% | 6 of 9 |

4. **Boundary.** The nine share the US, Iran and the strike. None had a VIX near 28 (theirs ran from 15 to 22), so history does not cover a strike into a market already this stressed.
5. **The book.** After five sessions: -5.9% to +2.4%, median +0.1%, down in 4 of 9. The worst was the strike known on 1 June (gold -5%, BTC -17%).
6. **Picks.** None. No instrument differs from random dates (the smallest p is 0.22, before counting seven instruments), and the method could be replayed on only 5 separate past events, where it did not beat an ordinary-day forecast.

Two other events were asked on the same data. A US-Iran deal that reopens the strait matches 4 separate episodes, so it lists those cases and gives no range. A Chinese blockade of Taiwan is at most 0.39 like anything in the archive, so the answer is `no_close_analog`.

**How far to trust it.** The range is a fair summary of nine cases from one war in one year, and no more. The direction columns are not evidence of a direction.

## 5. What would make it stronger

- **More history.** One year gives 9 episodes of the most frequent event there is. A direction needs at least 20 replayable events per kind, which means years of dated events.
- **Claims instead of word rules.** `facts_from_claims` takes the `Claim` record (subject, predicate, object, polarity), which is already one fact per record. Word rules are not good enough: 39 of the 81 events they raised outside the Middle East were previews, opinion or unrelated stories and had to be dropped by hand.
- **An oil price.** The library is mostly about oil supply and there is no oil instrument in the committed prices.
