# Question-driven RFA run results

Run date: 2026-11-05

Three questions were run historically through:

```text
rfa-book --portfolio portfolio/portfolio.yaml
  -> rfa-question
  -> rfa-answer
  -> rfa-bayes
```

The sanitized repository retains the Q1 and Q2 output artifacts. The Q3 source
artifact is excluded; its short historical summary below is not a rerun or a
reproducible output. Retained outputs remain `paper_only` and
`human_review_required`.

## Current book mapping

The fictional portfolio YAML contains (historical outputs have been sanitized, not rerun):

| Holding | Market value | Weight | Interpretation |
|---|---:|---:|---|
| IAU | $90,000 | 36% | Synthetic gold proxy |
| BTC-USD | $60,000 | 24% | Synthetic spot Bitcoin proxy |
| CASH | $100,000 | 40% | Synthetic cash |

There is no direct SPX position. The tool maps SPX to `SPY` only as a tradable index proxy and reports that distinction explicitly.

## Question 1

**Question:** Why do gold and SPX go up a lot in the future market?

- Parsed kind: `asset_driver_outlook`.
- Extracted entities: `IAU/GLD`, `SPX/SPY`.
- Local news matches: 2.
- Bayesian nominal winner: macro/liquidity-supported upside.
- Winner margin: 0.1302.
- Confidence: low.
- Action: paper only.

Conclusion: Gold and SPX upside is a hypothesis, not a forecast. The tool requests rates, inflation expectations, dollar, liquidity, credit, earnings breadth, valuation, and price evidence before treating the move as durable.

## Question 2

**Question:** Is the AI concern still there?

- Parsed kind: `theme_risk`.
- Extracted entity group: `AI`, `NVDA`, `MSFT`, `GOOGL`, `QQQ`, `SMH`.
- Local news matches: 7.
- Bayesian nominal winner: transient/fundamentally validated concern (`H2`).
- Winner margin: 0.0000.
- Confidence: low.
- Action: paper only.

Conclusion: AI concern remains a live research risk, but the local news sample cannot establish whether it is persistent, selective, or already priced in. The next evidence should include valuation, capex, margins, guidance, competition, sector breadth, concentration, flows, and options positioning.

## Question 3

**Question:** If the market crashes, what will happen for the current holdings of BTC, gold, and SPX?

- Parsed kind: `market_crash_scenario`.
- Extracted entities: `BTC-USD`, `IAU/GLD`, `SPX/SPY`.
- Evidence type: explicit liquidity/crash scenario assumptions plus current book mapping.
- Bayesian nominal winner: strong transmission to BTC and SPX with relatively defensive gold (`H1`).
- Winner margin: 0.1000.
- Confidence: low.
- Action: paper only.

Conclusion: In a generic liquidity crash, BTC is the most vulnerable of the listed assets, SPX is exposed to de-risking, and gold may be relatively defensive. Gold can still sell off initially if investors sell liquid assets to raise cash. This is a stress scenario, not a prediction of the next crash.

## Why confidence is low

The question tool currently retrieves matching local NewsDB events, but it does not yet fetch live prices, macro series, options, ETF flows, earnings, or on-chain data. Those are emitted as explicit evidence requests. The Bayesian evaluator therefore verifies the structure and available evidence but does not claim that the conclusions are proven.
