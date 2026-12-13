# #197 — Post-decision source-observed gross return label (research-only)

> Ported into main for epic #72 (2026-12-13). Version pins and runner notes below are historical: `pyproject.toml` and `.github/workflows/tests.yml` on main win. Main's calendar reads only vendor-attested bars with complete source-vintage evidence, and paired labels are checked by `reflexive/research/hidden/paired_post_decision_labels.py`.

**Why this exists.** A news-conditioned decision made at 16:05 cannot buy
at the already-passed 16:00 closing print and earn the subsequent
close[t] → close[t+5] price return. That is a forward-return *forecast*
target, not an executable fill from an after-close decision.

`reflexive.research.hidden.post_decision_labels.build_post_decision_label`
defines a narrow, independently testable **observation protocol**:

1. The input EOD `ObservedClose` has a venue-scheduled observed timestamp,
   a first-available source receipt not later than `decision_asof`, a
   finite positive price matching the exact observed source price panel
   and a source ID. If a newer bar was already available, the decision's
   selected input bar is stale and refused.
2. Every supplied observation is a single venue-EOD timestamp, with
   timezone-aware sorted unique daily venue dates. A source-received
   `VenueCalendar` must record all relevant open/closed sessions,
   weekends, U.S. holidays, half days, and DST shifts. A fabricated
   unscheduled day or missing holiday fails closed.
3. The **first** scheduled future venue source-observed bar after the
   decision is selected as the *research entry observation*. The next
   **five elapsed observed venue sessions** must each have a matching
   locally available `ObservedClose`. Missing/duplicate/future/forged
   entries, intermediate bars, or exit bars are errors, never filled with
   zero or skipped to a profitable later day. This convention is not
   interchangeable with the five-session event response that *includes*
   its event day in #177.
4. The result records the source close and availability times, the
   actual decision time, separately observed entry and exit, their
   availability receipts, venue calendar hash, session/source identifiers,
   gross price ratio, a local canonical digest of exactly seven used
   receipt objects (decision + entry + five later sessions), and
   *non-authorizing* flags. A local SHA256 hash is **not** provider-signed
   original history, exchange market depth or external custody.

For the synthetic U.S.-equity fixture, a Nov 25 2026 16:05 New York
decision uses **Friday Nov 27 13:00** as the first potential observed
bar after Thursday's explicit Thanksgiving market closure, then five
more sessions through **Dec 4**. A different decision-bar price has no
effect on that postdecision gross ratio if the future observed
entry/exit and receipts are unchanged. A March 6–9 daylight saving
fixture checks the UTC close shifts from 21:00 to 20:00 while the
venue-local 16:00 schedule stays invariant.

## Principal quant challenger — release gates still unmet

- This function intentionally does **not** place NautilusTrader orders,
  assume a vectorbt fill, or claim an observed market price was tradable
  at its reported close. The price-to-price ratio has no fees, spread,
  slippage, borrow, funding, cash settlement, or realized fill evidence.
- It is **not yet wired into the hidden-factor OOS fold**. Parent #194
  must use identical post-decision labels for both candidate and baseline,
  embargo/purge prior training labels, handle #177 event maturity and
  #191/#192 first-known source clocks, and compare conservative simulated
  fills using actual pinned NautilusTrader/vectorbt implementations.
- Original market/news first-known truth (#25), broker custody/order/fill
  receipts (#26) and separate human security/risk/model approval (#27)
  remain external to this engineering subtask.
- All code and tests target **CPython 3.13.5 only**. Until GitHub Actions
  runner availability is repaired (#196), zero-step failed jobs are **not**
  passing or failing Python tests. Exact-head full pytest, Ruff, real
  pinned NautilusTrader and vectorbt comparison, and independent reviewer
  approval are required before squash-merging #198 or closing #197.
