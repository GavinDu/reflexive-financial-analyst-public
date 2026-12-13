# EPIC #2 — P56 principal quant architect: strictly clocked offline order replay

Date: 2026-11-13. Python **3.12 ONLY**. Issues #7/#10/#12.

## Confirmed event-causality ambiguity

P53's acknowledgement-aware paper replay prevents early reservation
release and models in-flight fills correctly, but a list of paper events
with no original event/first-received clocks could be reordered to
present a cancel, replace or fill as earlier than its actual receipt.
Local atomic `CANCEL`/`REPLACE` semantic shortcuts were still
available within the same untyped list. Such a list cannot be
presented as a production-candidate venue event timeline.

## P56 implementation

- Introduce opt-in `clocked_ack_protocol=True` for the pure
  `replay_events` engine. Each `PaperEvent` must carry explicit
  timezone-aware `source_event_at` and `first_received_at`.
  Reject claimed source event after receipt, repeated or backwards
  receipt clocks, missing/naive/malformed dates, and any caller
  using string/boolean-coercible protocol settings.
- In clocked protocol, **forbid** legacy immediate `CANCEL` and
  `REPLACE` shortcuts. Require separate `CANCEL_REQUEST/ACK/REJECT`
  and `REPLACE_REQUEST/ACK/REJECT` with correlation IDs.
  A request alone never releases cash, share inventory or fills.
- In ordinary legacy replay, refuse supplied time claims instead
  of quietly discarding them. Output explicitly identifies the
  protocol check and keeps `source_timestamp_attested=false`,
  `exchange_acknowledgements_attested=false` and both paper
  permission / broker execution authority false.
- Negative tests cover source-after-receipt, naive/invalid clocks,
  duplicate first receipt instants, legacy immediate cancel/replace,
  incomplete cancel state and boolean/text coercion. Positive
  clocked SUBMIT -> CANCEL_REQUEST -> in-flight FILL -> CANCEL_ACK
  verifies cash and share conservation without permission promotion.

## Picky principal quant architect verdict

This is a **causal consistency check of caller-supplied timestamps**,
NOT a trusted exchange/event source. There is no original cryptographic
issuer signature, custody-protected first receipt clock, venue
nanosecond sequencing, clock-skew policy, per-order wire-level ACK
attribution, actual quote/fee/cash settlement, or independent human
release gate. Exchange events with identical microsecond timestamps
are rejected until an authoritative sequence counter or finer clock
resolves their order. Production must supply source-signed exchange/
broker messages, globally unique order and revision IDs, first-
receipt custody, WORM root, replay/recovery and broker reconciliation,
then verify against observed 21-session after-cost OOS evidence.

**Disposition:** #7/#10/#12 PARTIAL, #9 BLOCKED, Epic #2 OPEN,
PR #1 DRAFT/UNMERGED, no live broker writes or approved risk-on
paper. Full Python 3.12 exact-head core and optional-native CI needed.


### Exact-code Python 3.12 CI verification

[P56 GitHub Actions run 43493557358](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43493557358) **SUCCESS** at the exact P56 code checkpoint: **964 core passed, 3 optional skipped**; **39 real installed pinned VectorBT 1.2.1 + NautilusTrader 1.231.0 integration tests passed**. Ruff, designated mypy and 34-CLI/121-internal-module audit green. P56 challenger evidence: Opt-in strictly ordered first-receipt clock and explicit ACK protocol; unsafe immediate CANCEL/REPLACE not allowed in clocked mode. This is local software test evidence only, not signed data/vendor/broker custody or qualified independent human approval. A final documentation-only squash is separately verified at its exact SHA.
