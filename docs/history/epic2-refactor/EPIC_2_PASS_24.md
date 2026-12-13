# EPIC #2 — Principal quant architect challenger pass 24

Date: 2026-11-12. Python runtime scope and PIT historical audit controls.
Reviewer: independent skeptical assistant pass, not independent human
quant/risk/security/governance approval.

## Explicit user runtime constraint

- **Python 3.12.x only:** `pyproject.toml` requires `>=3.12,<3.13`,
  release classifier advertises 3.12, CI runs ONE Python 3.12 job without
  any version matrix, and the runtime is checked before installing tests.
- A Python 3.12 runtime contract regression test ensures CI and package
  metadata cannot silently diverge. Older (3.11) and newer (3.13+) versions
  are deliberately not supported or verified.
- The previous pass-23 exact SHA `4d9f767` had both matrix checks green; this
  pass replaces them with a 3.12-only exact-SHA verification. Warnings do not
  count as independent economic validation.

## Principal quant challenger — P24-01 source-metadata read integrity

Pass-23 verified import batch receipts on append/reimport, but a READ-ONLY
historical as-of query could accept intact observation rows while an older
`vintage_import_batches` metadata row had been changed (with the original
batch trigger disabled by a privileged operator). This silently returns a
historical dataset from an archive with inconsistent import provenance.

Change: `VintageStore.asof()` now verifies every local batch receipt before
returning PIT observations; `asof_frame()` inherits the same fail-closed
control. Two regression fixtures corrupt the batch counts/import time and
assert both historical snapshot and feature frame refuse the archive. This
is deliberately conservative: even an earlier as-of time is denied when
batch metadata at a later point is inconsistent.

## Remaining acceptance gaps

A local SHA is not a vendor's authenticated first-seen time and does not
protect against a privileged adversary who can fully rewrite/re-hash a DB.
The full source-to-feature dependency graph, corporate actions, exchange
calendar, genuine broker reconciliation, WORM custody, externally approved
risk policy, 21-session matched net-after-cost OOS alpha, incident drills,
and real human approvals still need separately supplied evidence. The
historical `asof_frame` reference code scans row and batch archives per
cutoff; a production-sized store needs a vetted indexed/batched bitemporal
materializer with equivalent invariants and operational performance tests.

**Verdict:** #4, #7, #12 PARTIAL; #9 BLOCKED, #11 RESEARCH ONLY.
EPIC #2 OPEN and PR #1 DRAFT / UNMERGED. No live broker writes, no
risk-increasing paper release, no deployment authorization.
