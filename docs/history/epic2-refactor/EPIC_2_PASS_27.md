# EPIC #2 — principal quant architect challenger pass 27

Date: November 12, 2026. #4 data integrity, #7 provenance, #12 news
security/ops. Python 3.12 is the **only** supported runtime.

## New concrete issue: mutable current news snapshot bypasses revision integrity

The news loader retains an append-only revision archive, but current-day
`NewsDB.query()` still read mutable `news_events` rows directly. Unlike
historical PIT query, it did not verify that current rows were equal to
the latest local revision. A corrupted or privileged local write to
headline, sentiment or source metadata could silently alter reports,
factor summaries and current briefings; deleting a current row could
make nonempty source history appear empty. Exact provider retries were
allowed to return early without checking that current rows still agreed.

### Implementation

- Added `_verify_current_view()`: compare **every** current row with the
  last locally received append-only revision, checking receipt SHA and
  typed identity across the whole revision archive; fail closed for
  changed/missing/duplicate current rows or tampered older revisions.
- Call it on current **and** historical queries, count, and under
  transaction locks before upsert or batch upsert. Do not silently heal
  a damaged current table on a duplicate provider import.
- Adversarial fixtures alter headline, sentiment, source, delete current
  rows, backdate an old revision, and check historical-asof invariance
  after a legitimate later news revision.
- This deliberately raises on a corrupted current table even for
  earlier as-of reads; this research reference favors evidence certainty
  over availability. The whole-archive scan is not a production-sized
  incremental index, and a trusted archive recovery process is required.

### Strict reviewer verdict

**#4/#7/#12 PARTIAL.** Local checksums and news input validation cannot
prove the source provider, original first-seen timestamp, or absence of
adversarial prompt injection in downstream LLM interpretation. A
privileged actor who can replace and recompute the whole database
remains out of scope. Never follow article instructions as executable
tool policy or transform raw news into calibrated causal likelihoods.

Next design: signed first-observed vendor receipts and externally pinned
WORM log, news provenance DAG with original bytes/versioned source
families, independently verified headline dedup, input-to-decision
consumption proof, read-optimized integrity index and incident restore.
No automatic risk-on or broker orders. Epic #2 stays OPEN; PR #1 DRAFT.
