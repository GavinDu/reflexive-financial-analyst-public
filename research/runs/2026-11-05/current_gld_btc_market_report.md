# Current GLD versus BTC versus market situations

**Data through:** 2026-11-05 close/latest available row. **Portfolio basis:** fictional liquid book of $250,000: $90,000 IAU, $60,000 BTC, and $100,000 cash. Market observations are historical; portfolio scenario arithmetic has been recomputed for synthetic inputs.

## Current read

The current regime is not a clean “gold versus Bitcoin” rotation. It is a stressed, high-volatility market in which both assets are below their highs, but BTC has absorbed the larger drawdown and the larger recent downside move.

IAU, the synthetic gold holding, is approximately **24.2% below its trailing-window high** and is down **1.9% over one month, 8.4% over three months, and 21.3% over one year**. BTC is approximately **39.2% below its trailing-window high** and is down **7.7% over one month and 6.7% over three months**, although it remains up **12.4% over one year**. SPY is down **5.0% over one month and 5.0% over three months**, with a current drawdown of about **5.9%**. QQQ is weaker than SPY, down **11.1% over one month** and **14.8% below its trailing-window high**.

The current daily-volatility estimate is about **21.7% annualized for IAU, 32.7% for BTC, and 11.9% for SPY** over the last year. One-year return correlation is approximately **0.37 between IAU and BTC, 0.47 between IAU and SPY, and 0.42 between BTC and SPY**. That means the two assets are not independent hedges in a broad risk event; they can converge when liquidity and deleveraging dominate. BTC is still the higher-beta and higher-volatility position.

The latest Yahoo Finance rows show a VIX proxy near **28.2** and a 10-year nominal Treasury proxy near **4.84%**. FRED’s latest published 10-year inflation-indexed yield observation was **2.65% on November 3, 2026**.[1] [2] This is an adverse combination for long-duration speculative assets: real yields remain high, while equity volatility is elevated. The World Gold Council’s Q3 report provides an offsetting structural factor for gold: central-bank buying reached **321 tonnes in Q3**, taking year-to-date buying to **675 tonnes**, while gold ETFs added **211 tonnes** in Q3.[3]

![Current GLD/BTC/market comparison](current_gld_btc_market.png)

## What each situation means now

For these liquid-book calculations, only held IAU and BTC positions are
revalued; cash is held flat. SPY is market context, not a portfolio holding, so
its scenario return is not included in the portfolio arithmetic.

### 1. Liquidity crash or forced deleveraging

This is the most dangerous near-term scenario for BTC. The initial pattern is usually “sell what can be sold,” so gold is not guaranteed to rise immediately. BTC has the highest expected loss because its realized volatility is almost three times SPY’s and materially higher than IAU’s. In this scenario I would treat IAU as a possible second-stage defensive asset, not as an immediate crash hedge.

Applying illustrative IAU −8% and BTC −35% returns to their held weights
produces a synthetic liquid-book impact of −11.28%, or −$28,200. The SPY −25%
assumption is benchmark context only. This is a scenario calculation, not a
forecast.

### 2. Inflation or fiscal-confidence shock

This is the scenario most favorable to gold relative to BTC and equities. Gold can benefit from inflation-tail hedging, reserve diversification, fiscal concerns, and lower confidence in fiat purchasing power. BTC may benefit over a longer horizon if liquidity remains available, but it can still fall first if the shock raises yields and forces risk reduction.

Applying illustrative IAU +12% and BTC −10% returns to their held weights
produces a synthetic liquid-book impact of +1.92%, or +$4,800. The SPY −8%
assumption is benchmark context only.

### 3. Disinflation and rate-cut recovery

This is the most balanced positive case. If real yields fall without a credit accident, SPY and BTC can recover, while gold can also rise if the dollar weakens or reserve demand remains strong. Applying illustrative IAU +8% and BTC +15% returns to their held weights produces a synthetic liquid-book impact of +6.48%, or +$16,200. The SPY +15% assumption is benchmark context only.

### 4. Risk-on recovery led by growth assets

A broad recovery would likely help BTC more than gold on a percentage basis, especially if QQQ and liquidity-sensitive assets lead. Gold could still hold up because its structural demand drivers are not the same as the equity cycle, but it may lag if real yields and the dollar remain firm. Applying illustrative IAU +5% and BTC +20% returns to their held weights produces a synthetic liquid-book impact of +6.60%, or +$16,500. The SPY +12% assumption is benchmark context only.

## Portfolio conclusion

The fictional liquid book is 40% cash, 36% IAU, and 24% BTC. It demonstrates portfolio sensitivity to gold and Bitcoin under the stated assumptions.

The current data favors this interpretation: BTC is the asset carrying the larger drawdown and higher short-term risk, while gold is also weak in the current window but has stronger structural support from official-sector and ETF demand. The immediate risk to the book is not that BTC is too large; it is that a liquidity crash temporarily makes both gold and BTC fall together. The cash allocation is what prevents that convergence from becoming a portfolio-level shock.

The Bayesian status should remain **paper-only**. The current tape distinguishes the assets, but it does not establish a sufficiently stable causal signal for automatic reallocation. The most decision-relevant next observation is whether volatility falls while real yields and the dollar decline. That would favor a recovery regime. If volatility stays elevated and real yields rise, BTC remains the more vulnerable holding and gold’s defensive behavior should be judged over several sessions rather than one day.

## Method and limitations

Prices were retrieved through Yahoo Finance using adjusted close for IAU, SPY, QQQ, TLT, HYG, and UUP, and spot close for BTC-USD. Returns use approximately 21, 63, 126, 252, and 756 trading-day observations where available. Drawdown is measured from the trailing downloaded sample’s running high. The scenario returns are explicit illustrative assumptions and are not model forecasts. They exclude taxes, transaction costs, mortgage liabilities, and the unknown BTC venue and cost basis.

**References**

[1]: https://fred.stlouisfed.org/series/DFII10 "FRED 10-year inflation-indexed Treasury yield"
[2]: https://www.cboe.com/us/indices/dashboard/vix/ "Cboe VIX Index dashboard"
[3]: https://www.gold.org/goldhub/research/gold-demand-trends/gold-demand-trends-q3-2026 "World Gold Council Gold Demand Trends Q3 2026"
[4]: https://finance.yahoo.com/quote/IAU/history/ "Yahoo Finance IAU historical data"
[5]: https://finance.yahoo.com/quote/BTC-USD/history/ "Yahoo Finance BTC-USD historical data"
[6]: https://finance.yahoo.com/quote/SPY/history/ "Yahoo Finance SPY historical data"
