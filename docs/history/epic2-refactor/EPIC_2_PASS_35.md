# EPIC #2 — principal quant architect challenger pass 35

Date: 2026-11-12. Only **Python 3.12** supported. Scope #3, #6 and #12.

## Confirmed local advisory risk-policy loophole

The versioned `RiskPolicyV1` schema permitted implicit Pydantic coercion
of untrusted numeric strings, and its lower-bounded `min_cash` could
accept IEEE Infinity before serialization. The separate independent
`screen_new_risk` function validated measured risk against caller-supplied
maximums without enforcing its published **absolute** versioned safe ranges.
A caller could submit gross leverage cap 100 or negative cash floor and
still receive `numeric_screen_passed=true` despite violating the intended
P0 safety policy. The deny-only broker boundary was not bypassed, but the
advisory report was misleading.

## P35 engineering correction and adversarial check

- `RiskPolicyV1` is strict, immutable, rejects IEEE NaN/Infinity, refuses
  quoted numeric/bool coercion, and rejects blank `policy_owner`. Schema
  versioning and hard broker disable are unchanged. The source is still an
  untrusted local document until externally signed and assigned an owner.
- The independent risk screen enforces absolute documented policy ceilings:
  quote freshness [0,86400] seconds and integral, gross leverage [0,2],
  concentration [0,1], scenario CVaR [0,1], participation [0,1] and
  turnover [0,2]. The cash floor must be nonnegative and observed
  `cash_after_orders` may not be negative; every invalid policy produces
  `independent_risk_policy_out_of_bounds`, and negative actual cash produces
  `cash_floor_breached`.
- New `tests/test_risk_policy_adversarial.py` exercises coercion, NaN/
  Infinity, negative cash under forged policy, excessive or fractional
  quote age, overly broad caps and a legitimate screen that nonetheless
  never authorizes any broker or risk-on execution.

## Quant architect's residual findings / proposed governance

These maximums are a **software floor**, not an adequate portfolio-specific
limit selection. They do not establish issuer authenticity, permission to
raise an operator limit, liquidation feasibility, correlation or jump-risk
stress, calibration confidence, or independent quote/holdings custody.
The caller can still tighten/widen values *within* the global cap, so this
advisory tool must never be reused as a protected release permit.

Proposed design: external KMS-signed `RiskPolicyV2` binding owner,
independent reviewer, strategy/universe/venue/currency, per-regime and
horizon-specific stress/ES, borrow and liquidity limits, creation and expiry
timestamps, revision/nonce, policy lineage, revocation, immutable digests.
The final risk engine verifies authenticated inputs and recalculates
incremental concentration, marginal ES, all-in net cash and orders under
independent custody, records idempotent kill-switch reasons and controlled
de-risk exceptions, with backup/recovery and operational drills. Require
genuine PIT net-of-cost OOS proof and independent security/quant approval.

**Verdict:** #3/#6/#12 PARTIAL; Epic #2 OPEN, PR #1 DRAFT. No live broker
writes, no risk-increasing approved paper execution.

**P35 exact-head engineering CI:** [GitHub Actions 43368362254](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43368362254) SUCCESS on SHA `1c14642`: **668 passed, 1 skipped, 9 warnings**, scoped Ruff, designated mypy and 34 CLI audit entry points passed. This proves software regression checks, not observed broker risk or original-source statistical calibration.
