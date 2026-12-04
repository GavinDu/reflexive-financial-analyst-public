# Epic #2 atomic #93 — direct tri-engine EOD session clock integrity

## Identified inconsistency

The public pure `paired_engine_audit` already verifies exact matched timestamp indices, finite return/NAV curves and modeled accounting, but only enforced unique *timestamps*. Two intraday records on the same UTC date can form a sorted, unique six-row source and appear as a six-session “daily” comparison if supplied with three internally consistent modeled curves. Both real pinned native engine adapters separately reject that as more than one EOD bar per UTC session. A direct audit was weaker than the model contracts it compared, potentially mislabeling engine agreement.

## Focused repair

Before comparing modeled return/NAV streams, normalize the source clock to UTC calendar days (for offset-aware indexes), or nominal session days (for naive indexes), and fail with a specific ValueError if any day appears twice. No observations are silently removed/resampled. A pure-function adversarial test supplies **three perfectly matched** synthetic ledger streams with duplicate same-day but distinct sorted timestamps, covering UTC, New York and naive indexes. Existing exact-date/engine-divergence control tests continue to assert complete sessions, measured differences rather than fabricated engine parity, and `broker_execution_allowed=false`. Python 3.12 only; original installed tests exercise genuine pinned NautilusTrader (event-driven modeled EOD) and vectorbt (vectorized screen).

## Quant challenger limits

This guards *daily-model frequency*, not first-known availability or exchange-specific session labels. Naive timestamps remain nominal and unverified, and a single UTC date does not establish session validity, auction tradability, settlement or return calendar/funding conventions. In particular BTC 24/7 and Treasury/instrument-specific market schedules require a typed venue instrument registry and distinct clock models under parent #10. Original provider PIT #25, broker/venue receipts #26, independent release #27 and empirically paired after-cost OOS alpha #9 remain unresolved. An audit PASS is a local arithmetic/clock check only, never a promotion or trade authorization.
