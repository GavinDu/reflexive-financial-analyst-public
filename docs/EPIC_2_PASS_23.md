# EPIC #2 — principal quant architect challenger pass 23

Date: 2026-11-12. Issues #4/#7/#12. Skeptical assistant-run engineering review;
not independent qualified data-provider, custody, model or risk/security approval.

## P23 finding: batch replay receipt could certify missing historical data

The PIT macro/market `VintageStore.append_many` fast path trusted a matching
`batch_sha256` and returned `already_imported=True` without inspecting
the original observation rows. After an out-of-band deletion or mutation of
`vintage_values`, an exact CSV retry would still claim historic provenance.
A new import cannot safely "heal" the original first-known timestamp either.

**Repair:** source batch receipts now locally bind original import timestamp,
count breakdown, payload and source-file digests, and batch identity. On exact
replay, verify the receipt and all original source revisions *in a readonly
path*, including original timestamp not later than the batch. Missing,
conflicting, duplicated, or replaced originals block replay. The writer also
verifies its latest batch and observation receipts when checking clock order.

## Migration and adversarial testing

Populated old batch tables lacking bound receipts are QUARANTINED; do not
retroactively forge original timestamps. Empty legacy tables can be migrated.
New tests challenge deletion, later replacement, tampered import timestamp,
counts/payload checksum, valid idempotent read-only replay, and migration.

## Strict reviewer disposition

#4 remains PARTIAL (not vendor-attested original first-known news/market/FRED/
corporate-action/calendars); #7 remains PARTIAL (local row+batch hashes are
not immutable externally anchored WORM or complete computation lineage);
#12 remains PARTIAL (recovery, incident custody, external policy authority).
Both actual market historical PIT truth and net-of-cost OOS alpha remain
unproven. **No paper risk-on or live broker writes. Keep Epic #2 and PR #1
OPEN/DRAFT.** Separate vendor/broker attestation, signed clock escrow,
full source-to-feature consumption DAG, protected WORM audit and human
model/risk/security review before considering release.
