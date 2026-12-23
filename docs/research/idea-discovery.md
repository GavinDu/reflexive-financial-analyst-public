# Idea discovery (2026-12-23)

`reflexive.ideas` lets a strategy idea come from any source, not only a paper, and ranks ideas on paper before any test is run. It reads no prices and no returns, starts no backtest and changes no pass rule.

```
python -m reflexive.ideas research/ideas/batch-2026-12-23.json \
    --tries research/ideas/tries-to-2026-12-22.json
```

## What it does

1. **One record for every idea** (`IdeaRecord`): origin, claim, who pays, recipe, tries needed. The recipe uses fixed terms (`vocabulary.py`). An unknown term is refused, so rewording cannot make an old idea new.
2. **Clean date**: the first usable day comes after the source's data, its publication and any later results we have seen. `IdeaRecord.to_ref` hands that date to the existing hold-out rule. It refuses an idea whose text was not saved and hashed, or whose terms are unclear. A pretrained model behind the signal moves the date past its training cutoff ([model-training-dates.md](model-training-dates.md)).
3. **Repeats**: same document, same recipe, or returns correlated at 0.9 or more in either direction. A joined idea keeps the earliest public date and the latest clean date.
4. **Gates**: terms forbid the use, data missing, expected gain under twice its cost, or a repeat of a tested idea.
5. **Rank**: chance of passing x how different it is / tries needed. All clean years count.
6. **Tries**: the strict count is every version whose returns anyone has seen, by source and direction. It feeds `Registry.trial_count()` through the new `Registry.record_try`. The count of distinct groups is shown beside it and decides nothing.
7. **Limit**: `DiscoveryPolicy.quarterly_limit`, 12 by default, split 5 older research, 3 forced flows, 3 positioning and macro, 1 spare. Change that one number (or pass `--quarterly-limit`) and the split follows. Tries before 2026-12-23 raise the bar but do not use up the limit.

An AI may propose an idea, but only one that rests on another source. It never decides an outcome.

## How the chance of passing is worked out

The claim is cut by kind of source (published: half; bank product: a quarter; crowd backtest: size ignored), and 5 bps a side is taken off for cost, the same as the Dec 22 runs. The chance is then the smaller of two:

- reaching the deflated Sharpe threshold in `FatePolicy`, at the current number of tries;
- beating the same assets held at the same average exposure, at `FatePolicy.alpha`.

The real rules also test cost at twice the assumed level, correct across the batch and refuse a copy of the main book, so the chance is an upper guide. Below 5% an idea is watched forward instead of tested. That 5% is a setting (`min_pass_chance`), chosen before the batch was screened.

## The first batch, on paper

Fifteen ideas, picked from the original papers and screened with the 14 strategies tested on real prices on 2026-12-22 on the count. The table was made before any backtest. The commodity index roll row was corrected later the same day, after its full paper was read; no returns were computed for it. The first two were tested later on 2026-12-23 and neither passed: [idea-backtests-20261223.md](idea-backtests-20261223.md). "Different" is measured against those 14 only, because the real book's recipes are not in the repo. "Expected Sharpe" is before the comparison with simply holding the assets.

| # | Idea | Direction | Outcome | Clean years | Expected Sharpe after cut and cost | Needed to pass | Chance | Different | Score | Reasons |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Hold stocks November to April, cash May to October | older_research | test_now | 24.0 | 0.42 | 0.70 | 9% | 0.80 | 0.070 | WORTH_A_TRY |
| 2 | Follow each fund's own 12-month trend | older_research | test_now | 14.6 | 0.47 | 0.90 | 5% | 0.80 | 0.043 | WORTH_A_TRY |
| 3 | Hold the stronger asset, or cash when both are falling | older_research | watch_forward | 9.5 | 0.52 | 1.11 | 3% | 0.80 | 0.027 | CHANCE_OF_PASSING_TOO_LOW |
| 4 | Hold stocks only around the turn of the month | forced_flows | watch_forward | 18.7 | 0.32 | 0.79 | 2% | 0.80 | 0.017 | CHANCE_OF_PASSING_TOO_LOW |
| 5 | Buy the strongest sector funds, short the weakest | older_research | watch_forward | 27.3 | 0.22 | 0.65 | 1% | 0.55 | 0.006 | CHANCE_OF_PASSING_TOO_LOW |
| 6 | Hold less of the market after volatile months | older_research | watch_forward | 10.7 | 0.24 | 1.05 | 0% | 0.53 | 0.002 | CHANCE_OF_PASSING_TOO_LOW |
| 7 | Trade ahead of funds returning to their stock and bond mix | forced_flows | watch_forward | 0.9 | 0.34 | 3.55 | 0% | 0.70 | 0.001 | TOO_LITTLE_CLEAN_HISTORY |
| 8 | Leave stocks when the yield curve warns of a bear market | positioning_macro | shelve | 24.6 | 0.32 | 0.69 | 3% | 0.85 | 0.028 | DATA_MISSING, needs treasury-yields |
| 9 | Follow large speculators in S&P 500 futures | positioning_macro | shelve | 26.2 | 0.16 | 0.67 | 0% | 0.85 | 0.004 | DATA_MISSING, needs futures-positions |
| 10 | Hold stocks into scheduled Federal Reserve decisions | spare | shelve | 13.3 | 0.22 | 0.94 | 0% | 0.75 | 0.003 | DATA_MISSING, needs fomc-calendar |
| 11 | Hold commodities when open interest is growing | positioning_macro | shelve | 14.5 | 0.17 | 0.90 | 0% | 0.90 | 0.003 | DATA_MISSING, needs futures-daily-prices, needs futures-open-interest |
| 12 | Buy commodities hedgers are short, short the ones they hold | positioning_macro | shelve | 13.4 | 0.15 | 0.93 | 0% | 0.90 | 0.002 | DATA_MISSING, needs futures-daily-prices, needs futures-positions |
| 13 | Short Treasuries before auctions, hold them after | forced_flows | drop | 15.5 | 0.06 | 0.87 | 0% | 0.85 | 0.001 | GAIN_UNDER_TWICE_COST, DATA_MISSING, needs treasury-auction-calendar |
| 14 | Hold large stocks in the week options expire | forced_flows | drop | 13.1 | 0.05 | 0.95 | 0% | 0.80 | 0.000 | GAIN_UNDER_TWICE_COST |
| 15 | Trade ahead of index funds rolling their commodity futures | forced_flows | drop | 2.5 | -0.40 | 2.17 | 0% | 0.90 | 0.000 | GAIN_UNDER_TWICE_COST, DATA_MISSING, needs futures-contract-curve |

What it says:

- **Two ideas are worth a try today**, and testing both has about a 13% chance of producing one pass. Halved claims land near 0.4 to 0.5, while the rule needs 0.7 to 1.1 for the years available.
- **All four positioning and macro ideas wait for data** that is free but not held: weekly futures positions, futures prices and open interest, and the three-month Treasury yield. Even with the data, none is above 3%.
- **The commodity index roll is dropped.** It first showed a 98% chance, because the abstract's Sharpe ratio of 4.39 was paired with our own guess of 3% volatility. In the full paper 4.39 is gold and silver only, scaled as if traded all year, at a volatility of 0.13% a year on a calendar basis. All 19 markets gave 2.75 at 1.35%, before costs, and 5 bps a side takes more than the halved gain. Later work also finds the effect mostly gone: [Irwin, Sanders and Yan (2023)](https://ideas.repec.org/a/wly/apecpp/v45y2023i2p1025-1050.html) for 2012 to 2019, and a 2024 Imperial College master's thesis that reran the trade for 2010 to 2024. Those later results leave 2.5 clean years. Futures prices by contract month are not worth buying for this idea.
- **The auction cycle and option-expiry ideas are dropped on cost.** For option expiry no size could be read, so the small default was used.

Many turnover and volatility figures are estimates; each record lists its own under `claim.estimated`. The second-ranked idea sits just above the 5% line, so a small change in those estimates would move it to watch.

## Limits to know about

- **Past results are kept out of the bar.** The deflated Sharpe rule can use the spread of past tries' Sharpe ratios. Earlier exploration runs passed only their number, which gives the lowest bar the rule allows. With 14 tries and ten clean years that bar is 1.07. Feeding in the spread of the 14 real results would make it 2.41, or 1.30 without the three lead-lag strategies that lost to cost. `record_try` stores the Sharpe ratio for the reader and `trial_sharpes()` still ignores it, so nothing changed here. Which spread to use is an open decision. Note that `papers.pipeline` does feed in the Sharpe ratios it has evaluated itself.
- **Unrecorded looks are invisible.** The count holds only what someone writes down.
- **Famous ideas are partly picked because they kept working**, and an AI that proposes them may have seen later results in its training. The records are marked `famous`; the bias cannot be removed.
- **Only two ideas in the batch can go to a test.** Their source excerpts are saved and hashed. For the other 13 `to_ref` refuses.

## Sources

41 sources and what we do with each now (`sources.py`):

| Group | Start | Next | Later | Skip |
|---|---|---|---|---|
| Published research | Working papers: arXiv, SSRN, NBER, central banks; Factor libraries: Open Source Asset Pricing, JKP | Strategy catalogs such as Quantpedia; Research that funds publish | Academic and practitioner journals | Bank and broker research |
| People and crowds | – | – | Contests; Investor clubs; Reddit and social media; Conferences and universities | Alpha capture: scoring the trade ideas brokers send; Outside managers; Crowdsourced signals; Expert networks |
| Company and government filings | – | Annual and quarterly reports; Insider trades | Fund holdings (13F); Patents, court records, contracts, drug approvals | Congress members' trades |
| Market data, positioning and flows | Daily prices and volume; Forced flows: rebalancing, month end, index changes; Futures positioning (CFTC) | Short interest and share lending | Options prices; Crypto: chain activity, funding rates | Order books and tick data; Crowding reports from prime brokers |
| Macro, events and news | Macro data as first released | Prediction markets | Central bank text; Scored news feeds | – |
| Alternative data | – | – | Search and web attention | Card spending and web-scraped prices, jobs, reviews; Satellite and location data; Data marketplaces |
| Banks and product makers | – | – | Strategies that banks sell as indexes; New specialized funds | – |
| Inside the firm | Failed tests and past trades | AI agents that propose ideas; Published strategy code | – | Automated formula search |

## Files

| File | Holds |
|---|---|
| `reflexive/ideas/contracts.py`, `vocabulary.py` | the record, the try, the batch file and the fixed terms |
| `reflexive/ideas/policy.py` | every setting |
| `reflexive/ideas/repeats.py`, `rank.py`, `tries.py`, `screen.py` | the checks, the ranking, the count and the screen |
| `schemas/idea-discovery/` | JSON Schemas of the contracts |
| `research/ideas/` | the first batch, the 14 earlier tries, and all 16 tries after the first two tests |

Data collectors stay outside this repository.
