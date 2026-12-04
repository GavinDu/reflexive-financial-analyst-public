# Epic #2 atomic #99 — typed market quote evidence at the paper-order boundary

## Reproduced discrepancy

The paper ladder already enforces strictly typed finite modeled `lot_size`/`tick_size` (#77), but `rfa.orders._valid_quote` still parsed bid and ask via Python `float()`. Thus `True` or `"200.05"` could silently be treated as a genuine observed bid or offer. This is inconsistent with the independently typed risk and backtest source contracts; it could produce a candidate research-only limit order from a fabricated untyped quote sidecar.

## Narrow fix

Require each bid and ask to be a literal Python `int` or `float`, never bool, string or other coercive value, before numeric conversion. Preserve the existing strict finite/positive, spread and observation-age checks. For the integrated API and CLI, the *independent final-target gate* rejects malformed quote evidence before the per-asset planner runs, returning `not_ready`, `independent_final_target_gate_did_not_pass` and zero orders; it must never be bypassed to obtain a lower-level block reason. A separate direct quote-adapter regression proves `_valid_quote` independently rejects coercive bid/ask inputs as `invalid_bid_ask` even if used in a later research context. All malformed plans fail the independent last-hop `paper_plan_valid` screen. Actual installed `rfa-orders --quotes` and direct API tests cover boolean, string and invalid types, with finite fractional-price control and unchanged no-broker-authorization flags.

Python 3.12 only. Genuine pinned NautilusTrader native EOD and vectorbt target-percent tests remain independent comparison engines and are not original venue receipts.

## Principal quant challenger limitations

This checks the **shape and range** of a caller-provided quote, not original vendor venue provenance, first-known market timestamp, validated order-book depth or a tradable spread. A syntactically correct 199.95/200.05 quote could still be backfilled, late, stale at the venue or invented. Complete authenticated first-available source snapshots #25, original broker/venue ACK/fill/fee/custody receipts #26, signed independent human release #27 and full #10/#17 economic/policy controls are still OPEN. No paper-risk increase or live broker order write is permitted.
