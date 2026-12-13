# EPIC #2 — Principal quant architect adversarial review: Pass 26

Date: November 12, 2026. Scope #5 (forecast evidence), #7 (run audit), #12
(contracts/incident handling). Supported Python runtime: **3.12 only**.

## P26-01 — first-recorded clock not bound to forecast/label payload

The immutable Pydantic evidence ledger correctly hashed forecast/outcome
JSON, but its SQL `recorded_at` column was not included in the protected
digest and `calibration_records` filtered rows by that unprotected time
*before* verifying them. A privileged or corrupted SQLite record could
backdate an original forecast before a known outcome or make an outcome
invisible to an older query, changing retrospective calibration eligibility.
Exact duplicate imports were accepted based on matching payload alone.

### Implemented local controls

- Store a local SHA-256 receipt on **both** forecast and outcome rows that
  covers the record ID, full payload hash and actual first-recorded clock.
  Validate canonical typed JSON and the forecast row's event/issued-at
  metadata against its persisted payload.
- Refuse historical reads, duplicates, appends and new labels if *any*
  ledger evidence row has inconsistent receipt, timestamp, payload or
  forecast-to-outcome identity. Only after the complete offline archive
  is checked may an as-of cutoff select eligible evidence.
- Fail closed on orphaned outcomes (including out-of-band SQL FK bypass).
  Populated old ledgers without time-bound receipts are quarantined rather
  than being retroactively signed; empty legacy tables can migrate.
- Add adversarial negative fixtures for backdated and hidden rows, changed
  issued/event columns, exact duplicate retries, corrupted outcome digests,
  orphaned labels and migration. Existing issuer/hindsight and calibration
  fixtures must pass unchanged.

### Principal quant architect challenge and unresolved gates

This ledger does not attest that a model actually issued the forecast then:
a privileged DB operator can replace whole SQLite files and recompute local
hashes. This is deliberately an **offline, correctness-first O(N) scan** and
requires a benchmarked indexed/protected as-of materializer before scale.
Independent signer/key custody, vendor/source timestamp receipts, external
WORM anchors, original forecast submissions and label providers, model/data
artifact lineage, source truth and real economic OOS inference are absent.
An outcome source listed inside a Pydantic field is not authenticated.
Chronological CI cannot establish market alpha or trading permissions.

**Challenger verdict: #5/#7/#12 PARTIAL, #9 BLOCKED, #11 RESEARCH ONLY.
Keep EPIC #2 OPEN and PR #1 DRAFT. No risk-on paper or live broker writes.**
