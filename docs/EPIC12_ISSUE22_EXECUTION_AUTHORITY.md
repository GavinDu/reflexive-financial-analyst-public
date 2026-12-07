# EPIC #12 — Issue #22 execution authority and kill-switch boundary

## Execution modes

`reflexive.research.execution.authority.ExecutionMode` defines only:
- `OFFLINE_SIMULATION`
- `HISTORICAL_BACKTEST`
- `PAPER_TRADING`

There is deliberately no `LIVE` mode. Unknown mode strings are rejected by the strict typed request model. A request that asks for broker release or sets `broker_execution_enabled=true` is rejected.

## Paper-order release gate

`authorize_order_release` is the only API in this module that can mint a paper-order permit. It requires:
- Explicit `PAPER_TRADING` mode.
- The `paper_order_release` capability.
- Explicit operator approval plus a content-addressed approval receipt.
- Central risk approval plus a content-addressed risk-decision receipt.
- Reconciled portfolio and outstanding orders plus a reconciliation receipt digest.
- Fresh market data plus a snapshot digest.
- A cleared global kill switch.
- No live credentials present in the paper execution context.

The resulting immutable permit binds all four evidence digests and the current kill-switch receipt, is paper-only, carries a content checksum and expires within 60 seconds. These hashes are integrity references supplied by the caller, not digital signatures or independent attestations. `verify_paper_order_permit(permit, now=..., kill_switch_history=...)` rechecks the checksum, current validity window and the complete current kill-switch chain. The permit binds the exact latest cleared receipt; any subsequent activation invalidates it. Tampering, future-dated use, expired use, broker permission or mode confusion fail closed.

Existing `rfa.orders` and `rfa.execution_gate` continue to generate/recompute candidate paper plans only. They are not broker order submission paths and keep `broker_execution_allowed=false`. No live broker adapter or live order-release capability is added by this issue.

## Kill-switch lifecycle

The kill switch starts active. Every order-release request carries the complete typed kill-switch history; the release gate verifies its hash chain and denies an active latest state. Activating it is fail-safe and does not require prior approval. Clearing it requires all three explicit conditions:
- Operator approval.
- Healthy risk service.
- Reconciled portfolio and outstanding orders.

Every transition is immutable, generation-numbered and SHA-256 chained to the previous receipt. Duplicate state transitions, broken history, tampering and clock regression are rejected. Clearing does not mint an execution permit; a separate fresh paper-order request and permit are still required.

## Security boundary

This module contains no broker SDK, network client, credential loader or live secret. Paper authorization rejects contexts that report live credentials present. CI and fixtures remain credentialless and offline.

## Limitations

A local hash chain detects accidental or unsophisticated alteration but is not a digital signature, trusted timestamp authority or external operator identity proof. The operator approval boolean is a software contract input, not an identity-provider authentication result. Production deployment would require separately governed identity, custody, audit storage and operational controls. No live execution is authorized.

## Qualification

The issue requires CPython 3.13 GitHub Actions qualification, full Ruff, compilation, warnings-as-errors pytest, deterministic offline E2E and independent review on the exact PR head SHA.
