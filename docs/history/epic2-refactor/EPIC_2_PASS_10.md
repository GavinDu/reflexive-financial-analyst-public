# Epic #2 — Principal Quant Architect Challenger Pass 10
**Date:** November 12, 2026
**Review outcome:** BLOCK PRODUCTION; EPIC OPEN; DRAFT PR ONLY.

## Objective and reviewer independence limitation

The reviewer independently challenged the implementation's PIT invariants
using adversarial code cases rather than trusting module comments or
positive-only fixture tests. This is a *separate skeptical assistant/code
review pass*, **not** externally signed human model-risk, market-data,
broker, or security verification.

## Implemented and fault-injection challenged

### P10-01 — backdated news revision changes prior replay (#4 / P0)

An original story is first recorded Nov 7 and unavailable to a Nov 5
decision. A writer then rolls its clock back to Nov 5 and appends a
changed revision. The historical query selected the new revision as
previously known, retroactively changing a Nov 5 factor or posterior.
The old `NewsDB.upsert` inserted mutable current state and append-only
history, but **did not enforce monotonically ordered ingestion time**.

**Fix:** `BEGIN IMMEDIATE` transaction and monotone actual `recorded_at`
check against the latest archived revision; a rollback raises before
touching current state or history. `NewsDB.upsert_many` writes as a
single atomic batch. Migration to revisions uses transactionally guarded
ingestion time. Pydantic fields are revalidated on the write boundary,
not trusted because the object happens to be typed.
Exact unchanged retries are idempotent and preserve the original
revision timestamp.

**Challenger re-review:** constructor-time clock comparison would
incorrectly deny opening the database with a historical replay clock
even for a *pure read*. The guard was narrowed to mutation and actual
legacy migration, and a cross-reopen regression proves reads work while
clock-backdated writes still fail.

### P10-02 — structurally valid type can contain forged news fields (#4/#12)

`NewsEvent.model_copy(update=...)` bypasses Pydantic validation.
Before this patch, a purported typed event could persist an invalid
sentiment or inconsistent source identity and provenance. A source
could also claim publication after fetch and still be stored.

**Fix:** revalidate from a JSON dump on commit, enforce nonempty source,
headline, dedup key and publication <= fetch <= *actual* local
ingestion time; reject changes in persistent dedup identity. In
`upsert_many`, a second corrupt record rolls back the first valid
record and all proposed revisions. This is **software validation**;
no independent publisher authentication is implied.

### P10-03 — naive historical times and incorrect latest-news query (#4)

The news model silently assigned UTC to timezone-naive strings.
That can misplace a release across U.S. DST, half-day or normal close.
Latest-query SQL compared ISO offset strings lexicographically and
applied `LIMIT` before entity selection, so eligible stories might
be omitted or incorrectly time-bounded.

**Fix:** source publication/fetch timestamps must explicitly specify
their timezone offset. Normalize internally to UTC, filter latest
publication windows and entities as timestamps before `limit`.
Date-only ingestion now fails with a clear source contract error.

**Compatibility:** existing legacy records lacking timezone offsets
will need an operator-reviewed migration/quarantine; inferring their
original timezone is explicitly forbidden. Older scripts must emit
offset-aware timestamps. Query remains a correctness-first reference
implementation: a production indexed query must preserve identical
chronological filtering semantics under large archives.

### P10-04 — all-idempotent provider batches break vintage clock (#4 / P0)

The numeric `VintageStore` only checked the timestamp on its last
new vintage row. A later fully idempotent provider export could record
an import receipt with a newer time but no new observation; subsequent
backdated writers would still pass the row-only check.

**Fix:** check the latest ingestion times of both vintage observations
and import-batch receipts. A batch receipt advances the archive's
clock trust boundary even if it inserted no new values. The persistence
writer revalidates Pydantic objects to reject unvalidated field copies.
Fault-injection checks source import and historical as-of invariance.

## What the tests demonstrate — and do not

These tests provide precise invariants for local SQLite updates,
timestamp validation, and reproducible reads. They do **not** prove
any user's local clock is tamper-proof, a publisher's timestamps are
truthful, all source events were captured, or an original price/news
export was signed by a vendor. Privileged database replacement and
backdated vendor assertions are outside this code's authority.

## Issue-by-issue challenger decision

| Issue | Status | Next essential acceptance evidence |
|---|---|---|
| #3 Isolation/authorization | PARTIAL | Protected signer and human authority; revocation and broker boundary |
| #4 Bitemporal market/news | PARTIAL, better deterministic integrity | Vendor-attested original first-seen news, macro releases, ETF actions, exchange calendars, trusted clock |
| #5 Bayesian forecasts | PARTIAL | Original signed forecasts/outcomes and nested OOS calibration |
| #6 Portfolio risk | PARTIAL | Independently marked stressed exposure/market liquidity, trusted final kill switch |
| #7 Audit/replay | PARTIAL | Externally pinned immutable receipt and byte-exact decision-to-fill reconstruction |
| #8 Public API/CLI | PARTIAL | Runtime parity and canonical typed source/trade semantics |
| #9 Economic validation | BLOCKED | Real preregistered matched repeated OOS net-of-cost proof and multiplicity controls |
| #10 Paper execution | PARTIAL/BLOCKED | Actual quote, partial-fill, settlement/cost and account reconciliation |
| #11 Latent/causal factors | RESEARCH ONLY | PIT causal tests, ablation, placebo, independently observed incremental lift |
| #12 Operations and typed contracts | PARTIAL | Scope expansion, incident drills, key custody, trusted monitoring and source policy |

## Proposed production-grade follow-through

1. Install an **external immutable evidence receipt service**, independent
   of the model and news-loader service. Hash and sign original vendor
   messages and acquired-at UTC timestamps; preserve source revisions and
   coverage windows for every decision. A local hash is not a timestamp
   authority. Migrate legacy naive-time records only with reviewed
   source evidence, not hardcoded UTC.
2. Run full **trading-session and provider release acceptance tests**
   on actual licensed market prices, corporate actions, macro vintages,
   and source news. Prove the Nov 5 replay is unchanged after Nov 7
   imports; run stress tests on offset-aware DST/early-close sessions.
3. Preregister a genuinely ex-ante, nested, clustered multi-asset,
   real net-cost OOS evaluation of the proposed reflexive and hidden
   factors versus strongest baselines. Keep insufficient or negative
   economic evidence **inconclusive/blocked**, never alpha approved.
4. Test venue-observed paper fills and controlled operations under
   independent account reconciliation, signed risk policy, emergency
   kill/cancel, and incident recovery. Obtain human model-risk/security
   and data-owner signoffs before any production claim.

**Hard stop:** No live broker writes or risk-increasing paper release.
Keep the draft PR and Epic #2 open until independently verified gates
are actually met.
