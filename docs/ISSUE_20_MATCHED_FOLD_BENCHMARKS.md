# Atomic #20 — matched 21-session OOS benchmark methodology

This is a **research-only**, Python 3.12, deterministic evaluator. The
versioned experiment freezes asset names, panel SHA-256 (self-declared),
21-session OOS fold indices, prior training cutoff, next-action index,
execution lag, commission/spread/slippage/impact bps per unit turnover,
registered candidate-trial count, bootstrap block length, seed and sample
requirements. Every candidate and B0/B1/B2 baseline must have the exact
same folds with no missing observations. The candidate is **not** treated
as an order or approved strategy.

Reported fold-level net return uses `(1 + gross_return) *
(1 - turnover * cost_bps / 10000) - 1`, not L2/L3 fills.
The best ex-post baseline is disclosed. The candidate must beat **all**
three B0/B1/B2 baselines by paired circular-block-bootstrap lower bound,
with Bonferroni adjustment for all declared candidate trials, to receive
`EVIDENCE_OF_LIFT`. If a baseline clearly beats the candidate, verdict
is `NO_LIFT`; ambiguous, short or zero-alpha samples are `INCONCLUSIVE`.
Per-model fold net mean, compounded OOS fold drawdown and worst-fold tail
loss are descriptive; they are not daily Sharpe or order-based realized ES.

The methodology **cannot authenticate** the panel hash or registered
trial count, reconstruct how B0/B1/B2 signals were generated or certify
chronological source availability. Real licensed PIT observations, data
vintages, multiple-selection trial audit and independent original fills
remain #25/#26/#9. Any synthetic positive result is explicitly not market
alpha, paper trading approval, or broker authorization. Audit against
canonical, VectorBT and Nautilus runs can consume their *independently
validated* matched fold exports, but no engine is silently substituted here.

Review / closure: adversarial property fixtures, exact-commit Python 3.12
CI, skeptical quant review, focus-scope squash merge.
