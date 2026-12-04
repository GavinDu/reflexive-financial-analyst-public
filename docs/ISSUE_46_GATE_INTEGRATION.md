# Issue #46 — Final-target gate wiring, not risk authorization

The real `rfa-gate`, `rfa-orders` and `rfa-execution-gate` now reuse #41
`assess_final_target` on **the final proposed weights**, aligned 21-session
(or other explicitly chosen horizon) scenario returns, bid/ask market evidence,
strict risk bounds, independent prior-book turnover and time constraints.

- Numeric CVaR recomputes the exact equal-scenario tail fraction. A claimed
  optimistic CVaR, forged turnover or changed post-LP weight vector cannot
  hide under `proposal.cvar`. Missing/stale quotes, negative cash, stale book,
  mismatched universe and unreviewed halt status fail closed.
- The planner and last-hop execution screen **call the gate again**, not the
  document's caller-written `gate.act` or `execution_gate.paper_plan_valid`.
  There is no path here that calls a broker API. Even a successful screen has
  `act=false`, `new_risk_authorized=false`,
  `broker_execution_allowed=false` and
  `order_submission_authorized=false`.
- A numerically accepted paper-only plan is a **read-only simulation
  candidate**, not a queued or approved paper order. De-risk-only is a
  classification for a human to review, never an implicit emergency sell.
- Require an explicit `policy.final_target_risk` compatible with
  `FinalTargetRiskPolicy`; `policy.gate.halt_new_risk=false` must be
  stated explicitly to obtain even a research screen pass.

## Skeptical principal quant review / limitations

**No source custody:** A research document can falsify its policy, historical
scenarios, book, price, timestamps or cash balances, so passing local checks
never attests observation or authorizes orders. Book and price samples must be
attested externally before deployment (#25–#27). Cash reconciliation is
book-value based; no separate tax lot, settlement, pending fill or cross-venue
reconciliation is promised. The initial gate deliberately rejects incomplete
or nonreconciled values. A separate policy-signing, kill-switch/reduction,
liquidity and broker-intent control is still required (#17, #3, #6, #10).

**Statistical limits:** Empirical CVaR on supplied 40-row synthetic scenarios
is a test of code invariants, not a reliable tail-loss forecast or alpha
estimate. Gaps, correlated regimes and transaction costs remain unsolved.
Native NautilusTrader (event-driven) and VectorBT (vectorized comparator)
remain pinned in Python 3.12 CI. This PR makes no market performance claim.

### Acceptance and regression

`tests/test_gate_integration_atomic.py` exercises direct API and installed
script parity, forged approvals, forged CVaR and turnover, stale and NaN quotes,
broken book/cash, overconcentration, leverage/shorts, disaligned scenarios,
de-risk classification and hard no-authority invariants. Existing order
fixture tests gain versioned risk inputs, no longer treat `gate.act=true`
from an arbitrary JSON document as sufficient evidence.

Review must ensure the gate never claims production approval, do not merge
until exact-head Python 3.12 core and pinned native engine jobs pass.
