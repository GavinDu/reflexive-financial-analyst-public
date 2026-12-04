# Epic #2 atomic #71 — complete-book valuation at final-target risk gate

## Confirmed numerical defect

The shared independent `rfa.gate._book_prior` previously reconciled
per-position market values and cash only if `all("market_value" in p
for p in positions)`. Missing any *one* market value skipped all valuation
checks, while a supplied asset-weight vector and NAV could still pass
the numeric advisory screen. The modeled paper-order path may separately
reject some unsupported transactions, but this incomplete as-of holdings
inventory must not create an apparent successful independent portfolio
risk-screen result.

## Separately testable fix

Every asset including CASH now requires an explicitly supplied finite
nonnegative `market_value`. Their sum must reconcile to supplied portfolio
NAV within `max($0.01, NAV * 1e-8)`, and individual value-derived weights
must match the corresponding book weights within `1e-7`. Existing risk
gate reason code `missing_or_invalid_final_target_evidence` is preserved
for incomplete/invalid holdings. Direct Python and installed `rfa-gate`
adversarial tests prove fail-closed behavior; `rfa-orders` and
`rfa-execution-gate` remain non-authorizing and may not construct an
order plan after such an upstream failure. A complete synthetic book
continues to pass its research *numeric* risk screen without approving
a trade. All code remains Python 3.12 only.

## Principal quant skeptical limitations

A self-declared `market_value` is not a broker/custodian snapshot.
Reconciling it against a self-declared NAV does **not** independently prove
ownership, borrow status, settlement, execution prices, source timing or
true asset liquidity. The missing quantity/share ledger and tax-lot rules
remain parent #17/#6/#10 and original broker evidence #26 work.
Quote/source vintage attestation remains #25; signed policy and independent
human release remain #27. No live or risk-increasing paper order permission
is added, and model research remains unverified for net economic alpha.
