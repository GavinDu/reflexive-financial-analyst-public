# Drive news sentiment and ticker impact

Analyzed **385 unique deduplicated events** in `news/news.sqlite3`. The Drive sync reported 389 valid records; four duplicate dedup keys collapsed to 385 stored rows.

Coverage: **2026-10-21 through 2026-10-24**, **6 sources**, **211 unique tickers**.

## Sentiment distribution

- Negative: **129 (33.5%)**; positive: **251 (65.2%)**; neutral: **5 (1.3%)**.
- Mean sentiment: **+0.129**; median: **+0.200**.
- Severity×reliability-weighted mean sentiment: **+0.121**.
- Mean severity: **0.608**; mean reliability: **0.847**.

| Bucket | Events | Share |
|---|---:|---:|
| Strong bearish | 26 | 6.8% |
| Bearish | 81 | 21.0% |
| Near neutral | 43 | 11.2% |
| Bullish | 175 | 45.5% |
| Strong bullish | 60 | 15.6% |

## Top affected tickers

Ranked by number of unique events mentioning the ticker. The weighted sentiment column adjusts each event by severity and source reliability.

| Ticker | Events | Negative share | Weighted sentiment | Severity×reliability exposure |
|---|---:|---:|---:|---:|
| SPY | 37 | 45.9% | +0.007 | 19.86 |
| BZ=F | 33 | 60.6% | -0.218 | 16.55 |
| MSFT | 27 | 22.2% | +0.275 | 14.26 |
| TLT | 27 | 63.0% | -0.079 | 14.26 |
| DXY | 21 | 38.1% | +0.090 | 10.70 |
| BTC/USD | 20 | 35.0% | +0.095 | 9.68 |
| GOOGL | 19 | 10.5% | +0.378 | 9.56 |
| ROBOT | 19 | 31.6% | +0.219 | 9.24 |
| NVDA | 18 | 44.4% | -0.081 | 10.00 |
| META | 16 | 18.8% | +0.168 | 8.78 |
| CL=F | 16 | 50.0% | -0.178 | 8.49 |
| EUR/USD | 15 | 60.0% | +0.035 | 7.67 |
| SMH | 13 | 53.8% | -0.214 | 7.16 |
| MU | 12 | 58.3% | -0.187 | 6.29 |
| QQQ | 11 | 54.5% | -0.240 | 6.61 |

## Interpretation

The aggregate signal is **net positive** after severity and reliability weighting. Ticker mention counts measure attention/exposure, not realized price impact; they should not be interpreted as trade recommendations without aligned point-in-time returns.

![Sentiment and ticker impact chart](drive_news_sentiment_analysis.png)
