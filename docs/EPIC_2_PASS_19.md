# EPIC #2 — Principal quantitative architect challenger pass 19

Date: November 12, 2026. Assistant-run adversarial engineering review,
NOT independent human data-governance, source-vendor or model-risk approval.

## P19-01 — unbound 'first known' news receipt (#4/#7)

Historical news revision payloads were hashed, but their `recorded_at`
(local availability time), `dedup_key`, and stored `event_id` were not
inside the checksum. Privileged metadata tampering, for example disabling
the SQLite UPDATE trigger and backdating `recorded_at`, did not alter
`payload_sha256` and could make later observations appear earlier.

**Repair:** one shared local receipt-envelope digest over schema, record
kind, source identity, exact `recorded_at` string and payload SHA-256;
verify BEFORE cutoff selection and on idempotent upsert. A modified
timestamp is rejected even if the payload SHA remains the same.
Ordinary SQLite no-update/no-delete triggers remain in place.

## P19-02 — unbound 'first known' macro/market vintage (#4/#7)

Vintage observations likewise hashed their values and release fields
without binding the independent SQLite `recorded_at` field or the
stored identity columns. A privileged data edit could rewrite the
system's first-observed availability without changing the observation
payload digest. The same shared receipt contract now protects every
as-of selection and every same-series retry; any mismatch fails closed.

## P19-03 — unsafe automatic migration would fabricate provenance (#4/#12)

A legacy populated archive lacks credible original time-bound receipt
hashes. Do not manufacture new receipts from the current mutable
database and call them historically observed. Populated legacy tables
without receipt envelopes are quarantined and require manual,
source-controlled reimport; empty legacy schemas are upgraded.
This is a documented **breaking change** for old unbound archives.
Keep a read-only copy of any quarantined originals for investigation.

## Security, epistemic and validation boundaries

A local SHA-256 over a row's receipt envelope protects against
accidental changes and an attacker who only alters fields. An attacker
controlling the entire SQLite archive can recompute this digest and
rewrite its history. This is not a verified trusted timestamp, a signed
vendor message or a WORM/custodial record. External release and
ingestion attestations, independent chronological hash-chain pinning,
exchange calendars, corporate actions, genuine PIT price books and
reproducible decision-to-order replay remain open.

#3/#5/#6/#8/#10/#12 PARTIAL; #4/#7 improved but PARTIAL;
#9 BLOCKED pending real matched net-cost OOS lift; #11 RESEARCH-ONLY.
Keep Epic #2 OPEN and PR #1 DRAFT. No broker writes or risk-increasing
paper orders.

## P19-04 — replay archived files did not belong to its decision (#7/#12)

The existing `record_bundle(doc, attachments={...})` recorded arbitrary
files in a locally hash-pinned folder, while the immutable decision
input did not mention or bind those files. An analyst could attach
a perfectly valid PIT price file to a decision that was actually
calculated from different data, then present an apparently complete
source archive. This is a provenance **linkage** failure, not a
cryptographic SHA collision.

**Repair:** replay bundle schema v2 requires the exact
`doc["replay_source_receipts"]` map from source label to SHA-256 of
every archived attachment. Missing, extra, changed or swapped sources
fail closed; verification independently rechecks the binding against
the pinned decision doc. Symlinked attachments, an oversized total
archive or more than 32 attachments are rejected. Old v1 bundles
with unbound files cannot be certified by the new verifier; retain
them for investigation, not as verified decision lineage.

**Important limitation:** Self-declared receipt hashes do not prove
that the stage function actually read the supplied source bytes.
They establish only that those bytes were *declared by the decision*
and archived unchanged. A cryptographically valid manifest built
from fabricated data remains fabricated. Real source custody, a
traced computation DAG and external WORM pins are still required.

## Expanded CI lint resolution

The first multi-version tests on the time-bound receipts passed (396
tests, 1 skipped), but the newly expanded `vintages.py` Ruff gate
caught old import-order and UTC/ISO normalization idioms. These were
updated for the documented Python 3.11+ support without weakening
checks. A later exact-SHA full CI run is required for final approval.

## P19-05 — self-consistent audit hashes can hide invalid event chronology (#7/#12)

The local append-only audit verifier checked sequence/link/hash equality,
but did not verify chronological UTC order or canonical dict payload
semantics. An attacker with SQL INSERT rights could add a new event
with a correct SHA and previous hash but an *earlier* recorded time,
and `AuditLog.verify()` would return `verified=True`. Likewise,
a correctly recomputed digest over noncanonical/invalid payload data
would be accepted. The next append trusted the latest tip without
checking whether earlier links remained valid.

**Repair:** verify enforces UTC-normalized timestamp ordering, nonblank
string event types and canonical JSON object payloads, in addition to
sequence and hash continuity. The append transaction verifies its
existing chain before accepting any new event, so a local row edit or
a forged backward event cannot be extended into a seemingly current
audit history. An empty audit no longer claims successful verification.

**Boundary:** This remains a local hash chain: a privileged attacker
could replace the whole store and recompute a valid chronology.
Externally pinned WORM tip, operator custody, signed time attestations,
retention and independent restoration remain open P0 requirements.

## P19-06 — runtime CLI/source binding parity (#8/#7)

The prior replay tests verified Python API reconstruction and a CLI
invocation without any source files. The new end-to-end adversarial
CLI fixture records a file-inventory source, checks its predeclared
SHA-256 in the input decision, compares the CLI manifest SHA against
the direct Python `record_bundle` output, and replays the archived
bundle from the CLI. The same CLI rejects an unbound source inventory.
This validates the invoked offline adapter path, not a full dynamic
call graph, a real original source, or a complete execution trace.
