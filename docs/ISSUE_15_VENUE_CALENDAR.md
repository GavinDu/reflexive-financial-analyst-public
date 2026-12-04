# #15 — Source-stamped EOD venue calendars (research-only)

Extracted from the existing P68 draft for an independently reviewable PR.

A calendar's **nominal** close is never a broker fill, price observation or
claim that liquidity exists. `VenueCalendar` requires an explicit instrument
→ venue registry and a versioned, source-received schedule with open/closed
statuses and local hours. Unknown tickers, unscheduled business days, later
calendar revisions and ambiguous DST local times fail closed.

`next_scheduled_close` determines the next nominal session based only on a
calendar manifest recorded before the signal; U.S. exchange-session timelines
require an explicit closed holiday entry and honor early closes. For BTC,
`CRYPTO_UTC` specifies a **synthetic UTC daily bar convention** only, not a
24-hour venue guarantee.

`next_observed_close` accepts a separately supplied, explicitly sourced
daily bar available no later than the research as-of time. It rejects a
missing first next-session bar, duplicate bars, inappropriate timestamps,
invalid price or a bar first available only after the replay cutoff. It
does NOT turn a price observation into a broker-executable fill.

## Adversarial quant-architect review

- DST Friday/next Monday and U.S. half-day/holiday test fixture verifies
  local 16:00 vs 13:00 under different UTC offsets without one universal
  time. All dates are **synthetic fixtures**, not independently attested
  calendar source data.
- Missing weekday or holiday status fails instead of skipping to a
  conveniently profitable later session. Sparse missing quotes fail rather
  than forward-filling.
- An instrument cannot inherit a default session venue. 24/7 BTC daily
  aggregation is visibly distinct from exchange hours and market depth.
- Future-data revisions are excluded from an earlier signal timestamp.

**Engineering done requires** exact-commit Python 3.12 CI, skeptical review,
and a focused PR merged into main. Real historical source truth remains
[external evidence #25](https://github.com/Synthetic-RFA/reflexive-financial-analyst/issues/25).
This is a foundation for #4/#9/#10, not demonstrated alpha or trading approval.

## Additional principal-quant challenger requirement

A schedule row supplied by untrusted configuration is not sufficient to
register an unknown trading venue. A fixed explicit v1 whitelist now
rejects `MARS`/other unsupported venue names even if an attacker supplies
plausible hours. XNYS/XNAS/ARCX are *calendar conventions*; broker/exchange
execution entitlement and instrument listing provenance remain out of scope.
