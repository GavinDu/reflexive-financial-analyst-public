# Epic #2 atomic #65 — finite paper-order execution limits

Code inspection of `rfa.orders.apply` found an unsafe numerical gap:
`max_spread_bps=Infinity` passed the previous strictly-positive-only
validation, making any quote spread "acceptable" in the local paper
plan. NaN spread was already rejected, but `max_book_age_hours` was
not validated for finite, positive values. Infinite `min_trade_notional`
also passed its nonnegative check. Integer `max_quote_age_seconds`
also silently cast booleans/floats/strings. Existing open-order reservations
silently coerced booleans and numeric strings.

This focused hardening rejects nonfinite or coercive execution and pending
order values before creating any proposed paper intents. A skeptical quant
challenge additionally found that finite `1e308` spread/book-age limits could
defeat local checks; this slice adds conservative inclusive **sanity ceilings**:
max quote age 24h (86,400 seconds), max book age 72h and max spread 1,000 bps.
These local ceilings are engineering guardrails and **not** a signed
owner-approved venue policy; the independent final-target quote screen can be
stricter. Missing/invalid
execution controls produce `missing_or_invalid_execution_policy`; invalid
pending order books produce `malformed_existing_open_order`; valid finite
inputs and cash reservations preserve existing behavior. Actual installed
CLI, direct Python API and independent advisory execution-gate tests must pass
on Python 3.12, with genuine pinned NautilusTrader and VectorBT CI.

## Principal quant caveat

A finite but **unreasonably permissive** risk threshold remains possible
when the caller controls an unsigned `policy` document. This patch is
numeric hygiene, NOT independent policy authorization, authenticated
broker state, or proof of venue quote availability. Policy ownership/signed
hash controls belong to #3/#12/#27, original as-of quotes #25 and actual
broker/custodian reservations and receipts #26. Existing #59 synthetic event
ledger is not original broker evidence. Parent #10/#6 and Epic #2 remain open.
No live or risk-increasing paper trading is authorized.
