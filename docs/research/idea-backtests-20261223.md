# First two ideas backtested (2026-12-23)

Neither passed. Both get `keep_watching`: no usable edge, no capital. They are tries 15 and 16 on real prices, and 2 of the 12 for the quarter.

The rules were written down before any return was computed. One version of each was run, as recorded in `research/ideas/batch-2026-12-23.json`, with the pass rules unchanged (`paper-fate/2`, `exploration/2`). Prices are Yahoo daily bars to 2026-12-22. The main book is made up.

| | Stocks November to April, else cash | 12-month trend, seven funds |
|---|---|---|
| Code | `sandbox_candidates/half_year_season.py` | `sandbox_candidates/trend_monthly.py` |
| Clean period | Jan 2003 to Dec 2026 | Jun 2012 to Dec 2026 |
| Compared with | half in SPY all year | the same funds at the same average net holding (35%) |
| Growth a year, after cost | 6.2% against 5.8% | 2.3% against 1.6% |
| Sharpe | 0.51 against 0.67 | 0.48 against 0.62 |
| Sharpe needed | 0.70 | 0.90 |
| Worst drop | -37% against -31% | -15% against -6% |
| Gain over the comparison, p after correction | 0.59 | 0.59 |
| Gain without its two best years | none (2008, 2023) | negative (2020, 2022) |
| Years ahead of the comparison | 12 of 24 | 7 of 15 |
| Chance that luck does as well | 20% (winters and summers swapped) | 21% (positions slid along the returns) |

With the spread of past results also fed to the Sharpe bar (the open decision in [idea-discovery.md](idea-discovery.md)) both verdicts are the same.

## What to know

- **Season.** Since November 2012 the gain is zero. At the paper's own 0.5% a trade it is gone.
- **Trend.** Long positions made 3.4% a year and shorts lost 0.8%. The paper used 58 futures; these seven funds behave like about four separate bets.
- **Ranking inputs.** The season's volatility was put at 10% and was 14%. The trend was ranked as if compared with cash, but it held 35% net long on average, so the rule compared it with the funds. Its trading, scaled to the volatility, was about 40% above the estimate, which leaves its chance on the 5% line. Neither changes a verdict.
- **The clean period is not fully clean.** Both ideas are famous partly because they kept working, and later results on both were known in general terms when this was run. That bias helps the ideas, and they still did not pass.

## What this can't show

- That the effects are absent. An even chance of beating the comparison needed a true gain of about 3.7% a year (season) or 2.8% (trend).
- The trend on futures, which the paper used.
- Interest on cash (none is paid here, on either side), fees to borrow shares, and taxes.
- A Sharpe ratio above the cash rate. No cash-rate series is held, so the ratios here are measured against zero and look better than they would.

## Checks

Holdings did not change when later prices were removed. A separate recount with shares and cash gives Sharpe 0.51 and 0.46; the trend is a little lower there because holdings drift inside the month and are then traded back at a cost.

Run outputs, rules and scripts: project files `idea-backtests-20261223/` (not in the repository).
