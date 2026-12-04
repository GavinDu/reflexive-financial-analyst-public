# EPIC #2 — Principal Quant Architect Challenger Pass 41

Date: November 13, 2026. **Python 3.12 ONLY**. Issue #4 source PIT
revisions, #7 original decision audit, #12 operational test coverage.

## Confirmed P38 residual: a batch digest had no row membership evidence

`VintageStore.append_many` kept the source-file checksum, ordered export
payload digest, number inserted/idempotent and a local time-bound receipt,
but **not** the exact row IDs and exact original contents attached to the
batch. Once a different revision was imported, a privileged local actor
could delete/replace a row referenced by an old batch while the batch
header and its checksum still appeared individually valid. On a re-import
the caller supplied a new ordered list, but the archive had no permanent
per-ordinal membership receipt with which to challenge it.

## P41 implemented software-level correction

- Record `vintage_import_members` for **each import row, including
  idempotent pre-existing versions**, inside the same `BEGIN IMMEDIATE`
  transaction as original numeric revision rows and the batch receipt.
  Members contain batch SHA, source-export ordinal, original event ID,
  actual insertion state, exact original payload SHA and time-bound
  per-row receipt. DB triggers forbid casual update/delete.
- On **every** historical `asof` and append, independently traverse
  all batch members; rebuild the source-export payload digest from the
  canonical original row bytes **in original input order**; verify
  member count, insertion count, sequential ordinal, unchanged payload
  and first-seen receipt, original record not newer than import,
  inserted rows genuinely recorded at import and complete batch digest.
  Reject orphan member receipts as well as missing or substituted rows.
- Preserve exact idempotent retry semantics and distinct new export
  batches referencing prior revisions without inventing new observations.
  Old populated batch archives with missing original member receipts
  **must quarantine**, not be backfilled from mutable current rows.
- Adversarial tests cover deleted/substituted/reordered members,
  insertion-state mutation, all-idempotent batches, restart/retry,
  imported batch recovery and legacy quarantine.

## Picky quant architect residual designs and release blockers

This is a locally self-consistent SQLite import journal, not authenticated
original vendor feed/source files or a true immutable external WORM
receipt. A privileged actor can rewrite all payloads, dates and hashes
together or remove whole batches and members without an external anchored
tip. Original source bytes were hashed at parse time but are not stored
as licensed raw source evidence. Batch header and membership checks are
currently O(N) per historical read/append and need an incremental
authenticated Merkle tree + independent signed checkpoint for scale.
Future improvements: preserve original raw export in secure licensed
archive; attach signed first-known exchange/venue clock, provider
revision ID, macro release calendar and holiday/half-day/24x7 BTC session
policy; bind every model input to an externally authenticated manifest
root; source-vintage discrepancy incident and quarantine playbook;
prove replay under tampered/deleted entire archive using outside-of-DB
anchors; periodic operator-access/signing key rotation tests.

**Verdict:** #4/#7/#12 PARTIAL; #9 BLOCKED and #11 RESEARCH_ONLY.
No paper risk-on or live execution authorized. Epic #2 OPEN, PR #1
draft, only Python 3.12.

**Verified P41 code CI:** [GitHub Actions 43416722800](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43416722800) **SUCCESS** at SHA `742aade`: **767 passed, 1 skipped, 9 warnings**, Ruff, scoped mypy and CLI safety audit passed. The first failing P41 revision was corrected before acceptance; the combined P41–P42 code at [SHA `8521306`](https://github.com/Synthetic-RFA/reflexive-financial-analyst/commit/8521306d057f8ec64a2651596e93aa449ca97316) has [SUCCESS CI 43417091411](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43417091411): **774 passed, 1 skipped**. A documentation-only final head will be independently checked.

**Adversarial CI reviewer correction:** The first P41 run on SHA `14e8d14` had 758 passed, 1 skipped and 9 failures. Eight were pre-existing public diagnostic contracts for missing original observations or tampered import-batch header receipts, which the new generic membership error wrongly shadowed. P41 now preserves those original specific errors and reserves `vintage import membership integrity failure` for altered ordered members. The ninth old test expected the store to permit a *standalone replacement append* after the original imported vintage was maliciously deleted; with durable batch-member proof this must now fail **before** creating any replacement row. The old test was corrected to demand immediate refusal and no added data. The failed intermediate SHA is not accepted; replacement exact-head CI required.
