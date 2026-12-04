# BTC Policy-Probability Repricing: Liquidation-Threshold Simulation

Reference BTC price: **$75,931.78** (Yahoo Finance BTC-USD, 2026-11-08 UTC).
Horizon: **14 days**; paths per scenario: **50,000**; fictional portfolio BTC exposure: **$60,000 spot**.

> This is a paper stress test, not a forecast or an executable trading instruction. The portfolio file contains no BTC borrowing or margin terms, so the fictional spot position has no liquidation price by itself.

## Isolated long liquidation bands

| Leverage | Maintenance margin | Approx. liquidation price | Decline from reference |
|---:|---:|---:|---:|
| 2x | 0.50% | $38,157 | 49.7% |
| 3x | 0.75% | $51,004 | 32.8% |
| 5x | 1.00% | $61,359 | 19.2% |
| 10x | 1.50% | $69,379 | 8.6% |

## Probability of threshold breach within 14 days

| Scenario | Policy shock | 2× | 3× | 5× | 10× | Median terminal BTC |
|---|---:|---:|---:|---:|---:|---:|
| Mild | -4% | 0.0% | 0.0% | 6.3% | 54.8% | $71,663 |
| Base | -8% | 0.0% | 2.4% | 35.5% | 89.5% | $66,690 |
| Severe | -12% | 0.7% | 22.3% | 69.7% | 100.0% | $60,837 |

## Interpretation

The policy-probability repricing matters to BTC mainly through a broader risk/liquidity channel, not because the modeled data-center policy directly changes Bitcoin cash flows. The most vulnerable modeled cohort is 10× long leverage, with its threshold only about 8.6% below the reference price; 5× leverage is roughly 20% below reference, while 2× and 3× leverage require much deeper declines.

These are threshold-crossing probabilities, not liquidation-volume estimates. A real liquidation cascade requires venue-level open interest, mark prices, maintenance tiers, funding, collateral composition, and liquidation/insurance-fund data. The next RFA improvement should attach those observations to the event-causality ledger and estimate whether BTC weakness is policy-linked, a general risk-off move, or crypto-specific deleveraging.

## Data and limitations

- Reference price is a read-only Yahoo Finance BTC-USD series, not an executable quote or venue mark price.
- Entry prices are assumed equal to the reference price; older leveraged cohorts have different thresholds.
- The scenario shock sizes and follow-through distributions are stress assumptions, not historically calibrated likelihoods.
- No conclusion here authorizes adding leverage, borrowing, or placing an order.
