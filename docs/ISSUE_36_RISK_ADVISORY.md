# Atomic #36 — independent advisory numeric risk screen

This extracts the bounded research risk policy and deliberately **non-authorizing**
numeric risk screen from the broad #17/#6 workstreams. `RiskPolicyV1`
is strict and immutable and fingerprints normalized policy content.
`screen_new_risk` emits deterministic reason codes for missing, stale,
unknown, nonfinite or breached risk evidence; it always returns
`new_risk_authorized = false` and `broker_execution_allowed = false`.

The screen **does not** independently recompute scenario loss from portfolio
weights and cannot trust a caller-supplied calibration, reconciliation,
liquidity or quote attestation. `numeric_screen_passed` is descriptive only.
A permissive caller-supplied dict is not an authorized policy: the result
never grants trading authority. Actual final order/portfolio recomputation,
read-only risk reduction, validated quotes and a separate human-signed
approval remain #17/#6/#27.

Only Python 3.12 is supported. Acceptance requires adversarial tests,
exact-head CI, skeptical code review, and a focused merged PR.
