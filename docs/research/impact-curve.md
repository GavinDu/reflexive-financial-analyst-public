# When the effect of an event grows, peaks and fades (2026-12-31)

`reflexive/event_analogs/curve.py` measures how the effect of one kind of event on several markets changes day by day. It takes the place of reading a fixed list of horizons. It is analysis only: no tilt, no orders. The rules are in the Rust core (`crates/rfa-core/src/impact.rs`). Following the rule for this repository, it computes on records passed to it, and collects and stores nothing.

## 1. What was wrong with fixed horizons

| Where | Fault | Now |
|---|---|---|
| `shock_decay_study` | The labels were the wrong way round. The return was measured from the close *after* the shock and its sign was dropped. A fall of 5% that stayed read "absorb". A fall of 5% that came all the way back read "persist", or "amplify" if it came back with more. "Amplify" raises `repricing_probability`. | Measured from the close before the shock, sign kept. |
| Same | One shock is too little. Over 20 sessions an ordinary move is larger than a shock of 2.5 daily moves, so a price moving by pure chance got "amplify" 57% of the time, 37% of those after moving the other way. | With the fix chance still gives 29% "amplify", 38% "absorb" and 33% "persist", so a label describes one case and predicts nothing. The docstring says so. |
| `event_analogs` | The answer is read at 5 sessions whatever the event, and from the close *before* the news, so the jump nobody can catch counts as a gain. That is right for "what would this do to my book" and wrong for "what is still ahead". | Unchanged there. This module answers the second question and starts at the first close after the news. |
| Same | Events whose windows overlap are dropped, all but one. | Their days are separated from each other here. |

Trend horizons (`TREND_HORIZONS`) and the forecast ledger's 5, 20 and 60 sessions are about something else and stay.

## 2. How it works

1. **Extra moves.** Each market's daily return less beta times the broad market, in units of its own normal daily move. Beta and the normal move come from the 120 sessions before.
2. **Effect of each day.** Least squares over the whole history, with one unknown for each day after the news (0 to 20) and each kind of event. When events overlap, every day's move is shared out among them. When nothing overlaps this is a plain average. If one kind's days are nearly always another's, the answer is `cannot_be_separated`.
3. **One shared path.** The idea to test is that a few sectors move in proportion over time: one path, with a size for each sector. `in_step` is the share of all daily changes that one path explains. It is compared with chance, not assumed.
4. **What is read off the path.** The day of fastest change, the peak, what is left on the last day, the first day with half gone, and the stretch of 3 or more days that changes fastest for its length.
5. **Does it last?** `lasts` when what is left on the last day is more than chance gives, `fades` when it isn't and half or more of the peak has gone. This is a result. It never decides which events are measured.
6. **Could you have acted on it?** The fastest point is known only afterwards. So for each event the stretch, the sectors and the direction come from earlier events alone, and that event is then taken with them, after costs. When the expected gain doesn't cover the cost it stays out. The old fixed 5 sessions is shown next to it.
7. **Chance.** The whole calendar is slid in time and everything is done again, 999 times, the search for the best stretch included. A slide keeps the gaps between events. Every kind on the list counts (Holm).

**The fastest point is not where to get in.** On the day of fastest change you need to be in already. You get in the evening before the fast stretch starts and out when it ends. If the fastest day is day 0, the move is over before anyone can act on it, and there is no edge however large it is.

**An event that becomes a rule** is two events: the announcement (`one_off`) and the day the rule takes effect (`lasting_rule`), each its own kind. Sorting old events by whether they lasted would use the answer to choose the question. A lasting effect is also not the same as a lasting gain: a price that jumps once and stays there `lasts`, and holding it earns nothing more.

## 3. What published work says

| Finding | Source |
|---|---|
| 1.68 million news events, 2023 to 2026: by the close of the news day prices had moved 2.8 times as far as they stood 20 days later. In days 6 to 20 results, guidance and payouts went on by 0.1 to 0.35%, macro stories gave back 0.34%. The authors call what is left after a news event thin next to costs. | [Kargarzadeh and others, 2026](https://www.alphaxiv.org/abs/2608.14014) |
| 24 kinds of company news: from 6% of the first day's move added to 24% taken back over 90 days, most of it by day 40. | [Kwon and Tang, 2025](https://www.restud.com/extreme-categories-and-overreaction-to-news/) |
| Daily news predicts returns for 1 to 2 days, news added up over a week for a quarter. | [Heston and Sinha, 2016](https://www.federalreserve.gov/econres/feds/news-versus-sentiment-predicting-stock-returns-from-news-stories.htm) |
| The slow drift after company results has been gone in large shares since 2006. | [Martineau, 2021](https://cfr.ivo-welch.info/published/papers/martineau2021rest.pdf) |
| News that changes the odds of a policy: energy shares peak about four weeks later and are still higher after 65 sessions. Seven elections only. | [Amburgey, 2025](https://www.alphaxiv.org/abs/2504.02731) |
| Fed surprises: prices drift the same way for about 15 days after the meeting, in most industries. | [Neuhierl and Weber, 2018](https://nber.org/system/files/working_papers/w24748/w24748.pdf) |
| The longer the window, the more of a measured effect can be the error of the market model. | [Goldsmith-Pinkham and Lyu, 2025](https://www.alphaxiv.org/abs/2511.15123) |

So "days or weeks for most events, longer for policy" fits. Two cautions: most of the move is over by the first close, and an effect that stops growing usually stays in the price instead of fading.

## 4. Error rates

On real daily prices of nine US sector funds against the S&P 500 fund, 22 December 1998 to 22 December 2026, with **made-up event dates**. No real event was looked at. One event in four came within 10 sessions of another. "Gain" is a planted extra return of a market-hedged basket, spread evenly over the days shown.

| Events | Planted gain, days | Edge claimed | Clear peak claimed | Net gain an event: this way | Fixed 5 sessions |
|---|---|---|---|---|---|
| 40 | none | 5% (false) | 5% (false) | -0.11% | -0.14% |
| 40 | 1%, days 1 to 10 | 57% | 80% | 0.20% | 0.06% |
| 40 | 2%, days 1 to 10 | 100% | 100% | 1.40% | 0.62% |
| 65 | none | 5% (false) | 5% (false) | -0.10% | -0.15% |
| 65 | 0.5%, days 1 to 10 | 19% | 34% | -0.05% | -0.09% |
| 65 | 1%, days 1 to 10 | 87% | 99% | 0.32% | 0.11% |
| 80 | none | 4% (false) | 4% (false) | -0.10% | -0.14% |
| 80 | 0.5%, days 1 to 10 | 21% | 53% | -0.05% | -0.07% |
| 80 | 1%, days 1 to 10 | 95% | 99% | 0.38% | 0.15% |
| 80 | 1%, days 8 to 15 | 98% | 100% | 0.42% | -0.15% |

One kind, tested at 5%, 400 calendars for each "none" row and 100 to 200 for the others, 199 slides each. An earlier batch of 300 calendars with 80 events and no gain gave 8% false edges, so read these as about 5%, give or take 2.

With 65 events or more a gain of 1% is usually found, and one of 0.5% usually missed. When there is a gain, the measured stretch keeps about two to three times what the fixed 5 sessions keep, and far less than was planted, because it has to learn the days and the sectors first. Under 30 events no edge is judged at all (10 to learn from, 20 to try it on).

## 5. Limits

- Overlapping effects are taken to add up. Two events that make each other stronger are not modelled.
- One path a kind. A kind that mixes good and bad news averages to nothing, so define kinds by direction, from facts known at the time.
- Daily closes. What happens within the first day is not seen.
- History is one history. A chance of 5% here is over calendars, not over other histories.
- Each kind measured on real events is a try. It needs rules fixed in advance and the owner's word.

## 6. First real run: Fed surprises (2026-12-30)

Rules were locked first, then run once. Scheduled Fed decisions since June 1999 after which the 2-year yield moved 0.02 points or more in the San Francisco Fed's event window; nine sector funds against the S&P 500 fund.

| | Tighter | Looser |
|---|---|---|
| Events, and tried unseen | 64, 54 | 71, 61 |
| Net gain an event: this way | -0.20% | -0.18% |
| Net gain an event: fixed 5 sessions | -0.16% | -0.35% |
| Chance alone does as well | 86% | 89% |

**No edge, and no clear effect after the first close.** Sectors moving in proportion was not shown either: one path explains 40% and 24% of the moves, and chance gives that 3% and 97% of the time, before counting two kinds. A gain of 1% an event would have been found about 83% of the time, one of 0.5% about 11%. This is not to be run again with other settings.

## 7. Use

```python
strike = ImpactKind(kind_id="us_strike", description="...", nature="one_off",
                    facts={"actor.us": True, "action.strike": True})
report = measure_impact([strike], events, prices, broad_market="SPY", data_kind="real")
where_now(report.results[0], days_since=3)  # no_edge, too_early, now or over
```

JSON Schemas are in `schemas/event-analogs/` (`impact-kind`, `curve-policy`, `impact-curve-report`).
