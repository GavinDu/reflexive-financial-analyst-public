# EPIC #2 — Principal Quant Architecture Challenger Pass 38

Date: 2026-11-13. **Python 3.12 only**. Scope: #4 PIT market/macro
revisions, #7 audit replay, #12 input integrity.

## Finding: an as-of filter could conceal corrupted numeric vintage history

The numeric `VintageStore.asof` previously checked the import-batch
metadata but only validated row receipts for observations matching the
requested kind/source/series. It then skipped records whose first local
recording time exceeded the requested cutoff BEFORE deeply verifying
their canonical payload. In contrast to the forecast/outcome ledger's
all-row check, an off-filter or future malformed vintage could remain
undetected during a historical replay or unrelated append. A privileged
local writer could also insert duplicate revision identities or rewrite
timestamp metadata and its local SHA receipt without detection of
cross-row append chronology.

## P38 engineering correction

- Introduce `VintageStore._verify_archive`, scanning **every** persisted
  numeric observation and every batch receipt before filtered as-of
  answers or new append transactions.
- Validate local time-bound SHA receipts, canonical JSON payload, typed
  `VintageValue`, row/payload source identity, strictly UTC-normalized
  first-recorded clocks, observation/publication/fetch no later than
  local recording, monotone event-ID/recorded-time order, and unique
  original revision identifiers per source/series/observation.
- Reject new actual numeric vintage observations after the store's
  ingestion clock. No artificial future observation can be backfilled
  into earlier materialized history.
- Adversarial tests forge a future off-filter row, rehash a row's
  metadata while keeping the payload identity different, insert a
  duplicate revision with a valid receipt, reverse an event timestamp
  while updating the receipt, and append a future observation. They also
  test valid revision updates and byte-identical earlier as-of replay.

## Skeptical challenger — limitations and proposed production design

The new scan is O(number of retained observations) per local query and
mutation, deliberately correctness-first. A production implementation
needs an incremental verifiable Merkle/WORM checkpoint and independent
batch/row append proofs rather than full SQLite scans. SHA-256 local
consistency is **not independent source truth**: an editor with database
write access can rewrite the entire archive, all receipt hashes, and
clock values in concert. `vintage_import_batches` currently records a
batch digest and row counts, NOT a durable complete per-row membership
map. The next design should bind every imported row to its batch at
first receipt, retain original issuer-signed raw payload bytes and
first-seen availability timestamps, record source corporate actions,
ETF session calendars/half-days, FRED vintage release IDs, 24×7 BTC
sessions and venue holidays, and WORM-anchor a monotone hash-linked
ingestion stream outside SQLite. Quarantine populated pre-manifest
archives until original row membership and clocks are independently
verifiable; never synthesize an original availability or external signer.

**Verdict:** #4/#7/#12 PARTIAL, #9 BLOCKED, #11 RESEARCH_ONLY.
Research-only numerical PIT hygiene is stronger, but no production
PIT certification, model promotion, broker writes or approved
risk-increasing paper execution is established.

**P38 exact-code CI:** [Actions 43406682339](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43406682339) **SUCCESS** at P38 SHA `a56cd0c` — 720 passed, 1 skipped, 9 warnings, scoped Ruff/mypy and CLI safety audit green. The [final P38–P40 code CI](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43408030383) **SUCCESS** at SHA `aa29e84` — 757 passed, 1 skipped, 9 warnings. Documentation follow-up requires its own final-head confirmation.

**Challenger CI regression:** The first P38 run had **719 passed, 1 skipped, 1 failed** because archive-wide receipt tampering was correctly blocked but the error had been generalized from the pre-existing `vintage receipt integrity failure` string. Preserve the old public error contract for raw receipt mismatches while continuing to use `vintage archive integrity failure` for canonical/identity/chronology discrepancies. This failed intermediate SHA is not accepted; exact replacement-head CI is required.
