# Paper batch, 20 Dec 2026: sandbox candidates and what the pipeline lacks

Seven sandbox candidates built from a batch of 29 papers and run through `reflexive.exploration` on synthetic worlds.
Results, per-paper verdicts and the run scripts are kept outside the repository (project files,
`paper-batch-20261220/`), because they rest on synthetic prices. Every honest verdict was `insufficient_evidence`.

| Module | Paper | What it is |
|---|---|---|
| `recalibrated_var_target` | arXiv 2611.19452 | book sized by a recalibrated 1% VaR (stand-in: EW moment-matched Beta map on PITs) |
| `fhs_es_target` | arXiv 2612.02999 | book sized by a skewed, fat-tailed ES (stand-in: filtered historical simulation) |
| `regime_gate` | arXiv 2612.15400, 2612.17275 | book gated or scaled by a two-state HMM stress probability; `vol_scale` is the continuous alternative |
| `ridge_var_leadlag` | arXiv 2612.21755, 2612.23754 | long-short on shrunk VAR(1) forecasts: flat ridge, data-built network penalty, pooled own lag |
| `es_risk_parity` | arXiv 2612.13479 | risk parity on ES contributions vs variance contributions (stand-in for the fundamental matrix) |
| `power_law_kelly` | arXiv 2609.22612 | Kelly sizing of one asset under a power-law-in-age model; `plugin=True` is rolling Kelly |
| `power_law_reversion` | arXiv 2611.13962 | buys below a fitted power-law trend; exists to test the paper's warning that reversion is unidentified |

Each module is self-contained (numpy and pandas only; the boundary test forbids imports between sandbox modules) and uses
only data up to each close; `tests/test_paper_batch_20261220_candidates.py` checks the sandbox rules and recomputes weights
on truncated panels to catch look-ahead. A stand-in is a simpler method with the paper's idea, not the paper's estimator.

## Gaps found
1. No risk-forecast contract (per-date VaR/ES/PIT with horizon and level) or its scoring; 11 papers in the batch are risk or
   monitoring methods that can only be judged through P&L today.
2. The fate rule asks for a higher mean than the baseline, so an overlay that lowers drawdown and ES at the same Sharpe scores
   "no usable edge". Overlays need a risk-matched comparison.
3. One flat `cost_bps`: no execution-cost model by schedule, size or volume, and no volume field in use.
4. No screening contract for cross-asset relations (pair tests with multiple-testing control), and no pair/hedge contract.
5. The DSR trial count counts specs, not distinct bets; near-duplicate specs (correlation >= 0.9) should count once.
