# Atomic #41 — independent final-target CVaR arithmetic

Pure research/Python 3.12 only. This module recomputes **equal-probability
empirical CVaR (expected shortfall of losses)** from the provided final asset
weights and fully aligned scenario rows, including a fractional boundary
scenario. It never substitutes a caller's declared CVaR for its own result.
Finite numeric inputs, coherent fully invested weights, explicit zero-return
cash, strict typed policy limits, quote presence and age, concentration, gross
leverage and a minimum scenario sample are checked with stable reason codes.

**Picky quant boundaries:** This evaluates supplied scenario/quote *values*
but does not certify their source truth, market first-availability, statistical
independence, tail-model validity, liquidity, settlement, tax-lot viability or
order intent. A successful numeric screen always returns
`new_risk_authorized=false` and `broker_execution_allowed=false`; it is
NOT a de-risk instruction, not a production gate, and not human risk approval.
Parent #17 must still wire exact final CLI/order boundary, independent
source/quote checks and kill-switch risk controls. Live orders are forbidden.

Focused acceptance: adversarial mathematical fixtures, strict policy,
no input mutation, exact-head Python 3.12 CI, skeptical review and squash
merge of an independently testable three-file PR.
