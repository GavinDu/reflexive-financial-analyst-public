# Issue #9 — preregistered OOS research protocol (no alpha claim)

Status: **research protocol only**, not a completed historical experiment.
This specification must be frozen before collecting evaluation outcomes.

- Universe: GLD/IAU, VOO/SPY, a documented Treasury proxy, cash/USD and
  BTC only when matching as-of histories and clocks exist. Record each
  universe entry/exit date and prohibit survivorship-based retroselection.
- Horizon: 21 ETF trading sessions; BTC observations must be aligned to
  the explicitly documented ETF decision/execution clock.
- Decision clock: after the documented close and publication/ingestion
  cutoffs; earliest eligible fill is the next executable market session.
- Outcome: 21-session net portfolio return, realized drawdown, and
  loss probability. Store adjusted corporate actions, point-in-time
  revisions and source receipts.
- Fold construction: purged chronological, non-overlapping test blocks.
  Purge at least the forward label horizon; embargo is configured and
  recorded. Freeze folds before scoring.
- Baselines on IDENTICAL folds: unconditional/base rate, volatility aware,
  regime conditioned, buy/hold, equal weight, inverse volatility,
  volatility target and conservative CVaR.
- Candidate families: reflexivity, news, analog, Bayesian and regime
  features; each receives a null/no-signal ablation and temporal placebo.
- Economics: commissions, spreads, slippage, turnover, taxes where
  applicable, funding, and explicit crypto/ETF execution differences.
  Unsupported cost inputs fail closed rather than defaulting to zero.
- Statistical review: paired temporal block-bootstrap confidence intervals,
  trials count and multiple-comparison adjustments, regime/asset stress,
  calibration, net Sharpe/Sortino/Calmar, drawdown, ES/CVaR and breaches.
- Promotion rule: INCONCLUSIVE/INSUFFICIENT_DATA is a failure to prove
  alpha. No simulated, retrospectively labeled or fixture data can pass
  as observed investment performance.

**Challenger:** No genuine source-attested as-of data, original fills or
validated net-cost OOS run is attached to this change. Issue #9 remains open.
