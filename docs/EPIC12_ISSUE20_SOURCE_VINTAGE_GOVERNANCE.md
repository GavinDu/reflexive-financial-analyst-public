# EPIC #12 / Issue #20 — Source-vintage and licensing governance

## Purpose

RFA must distinguish an observation's event time from the time the source
published it, the time it first became available, the time RFA ingested it,
and the decision time at which research consumed it. A local download timestamp
is not proof of a vendor's historical first-known timestamp.

This module provides a provider-neutral, content-addressed contract. It does
not claim that a provider's clock, entitlement or license has been independently
verified merely because a receipt was created.

## Canonical source-vintage contract

`data_loader.source_vintage.SourceVintage` records:

- `source_id`, `source_version`, `observation_id`, and `revision_id`
- `event_time` and optional `source_published_at`
- optional `first_available_at` and local `ingested_at`
- license identifier, pinned license-terms digest, redistribution and
  attribution permissions
- canonical content digest and a checksum binding the complete receipt
- explicit vendor first-availability attestation and evidence digest

All timestamps used for point-in-time selection must be timezone-aware and
are normalized to UTC. Contradictory clock ordering, malformed hashes, missing
identity, duplicate revision identity and ambiguous latest revisions fail
closed.

For panel observations, `source_id` identifies the provider/vendor and
`source_version` identifies the source dataset/API vintage. Price
`instrument_id` and macro `series_id` are validated against the canonical
`observation_id = "<instrument-or-series>|<UTC event_time ISO string>"
namespace. The identifier component must be non-empty and cannot contain the
`|` delimiter; mismatches fail closed rather than relying on an opaque,
undocumented string convention.

`SourceUseReceipt` binds a selected source revision to an explicit
`decision_asof`. The selection policy distinguishes:

- `vendor_attested`: the vendor's first-availability timestamp has evidence.
- `local_first_observed`: RFA only knows that it had ingested the record by
  this time. This is not vendor first-known history.

Point-in-time selection requires vendor attestation by default. Local
first-observed selection is an explicit opt-in reserved for deterministic
synthetic fixtures.

## Macro vintages

`align_macro_to_daily(..., point_in_time=True)` requires both:

1. Explicit vintage records containing source identity, observation identity,
   event/publication/first-available/ingestion timestamps, revision, license,
   content digest and value.
2. An explicit timezone-aware `decision_asof_index`.

The selector chooses the latest revision of each observation available at
each decision time, then the latest observation period available to that
decision. It does not backfill future releases. Provider mixing is rejected
unless a provider is explicitly selected.

`align_macro_to_daily(..., point_in_time=False)` is an explicit legacy
same-day forward-fill opt-out. Its output is marked non-attested and must not
be used as point-in-time research evidence.

`make_synthetic_macro_vintage_records` creates deterministic monthly
synthetic fixtures. Their availability basis is explicitly
`synthetic_local_first_observed`, not vendor-attested.

`require_macro_redistributable` checks the selected receipts' license,
terms digest, redistribution permission and attribution obligation before
export.

## Price panels and state construction

`make_synthetic_price_vintage_records` creates a content-bound receipt for
each synthetic instrument/session observation.
`validate_price_vintage_panel` verifies that every panel value matches its
receipt and was available by the supplied decision time.

`build_state_from_frames` defaults to `require_point_in_time=True`.
It rejects price panels without per-observation source vintages and rejects
non-empty macro inputs without vintage receipts. The live daily snapshot
workflow explicitly passes `require_point_in_time=False`; it remains a
current provider snapshot, not a historically point-in-time-qualified
research dataset. Its provenance records this limitation.

The yfinance and ordinary FRED fetchers currently create local provider-panel
receipts only. They explicitly mark vendor first availability as unknown and
license permissions as unknown/restricted. They do not become point-in-time
eligible merely by being downloaded.

## News revisions

`NewsEvent` now carries source version/revision, optional vendor first-known
timestamp and evidence, license identifier/terms digest, redistribution
permission and attribution requirement. These fields are persisted in both
the current SQLite view and append-only revision payloads.

- `NewsDB.query_source_use_receipts(available_asof=...)` returns
  content-addressed source-use receipts for a decision-time snapshot.
- Unattested news records retain `first_available_at=None`; their actual
  append-only database ingestion receipt determines local first-observed time.
- `NewsDB.query_for_distribution(..., attribution_provided=True)` refuses
  redistribution unless license rights and attribution obligations are met.
- `top_news_events()` uses the distribution query and carries source version,
  revision, availability and license metadata into the briefing; unknown or
  restricted news is not exported.
- Legacy rows migrate with unknown license and unattested availability; they
  cannot silently acquire redistribution rights.

## Market-calendar observations and consumed files

`ObservedClose` preserves source version/revision, publication and ingestion
clocks, license metadata and availability evidence. Its point-in-time lookup
requires vendor first-availability attestation by default. Explicit local
fixture mode uses the immutable ingestion timestamp and never treats an
unattested provider availability claim as a vendor first-known time.

`read_consumed_eod_csv` records local file/content hashes, source identity,
ingestion time, and explicit unknown vendor availability and license defaults.
Optional source/license metadata is included in the receipt checksum.
`require_consumed_panel_redistributable` checks redistribution and attribution
before downstream export.

## Report-level provenance

The daily briefing includes a bounded `data_provenance` summary for price and macro inputs: source/provider identity, source version, point-in-time status or availability policy, source receipt digest, number of source-use receipts and an aggregate SHA-256 over canonical use-receipt metadata. The machine-readable briefing result carries the same summary. It does not print raw provider payloads or credentials.

Synthetic local-first-observed data is labeled distinctly from vendor-attested first availability; the report does not promote a synthetic receipt into vendor attestation.

## Operational boundaries and limitations

- No live ALFRED or vendor-vintage retrieval is enabled by this implementation.
  The offline vintage alignment contract accepts normalized provider vintage
  records; provider-specific ingestion, entitlement verification and licensing
  review remain separate work.
- FRED observation downloads and yfinance adjusted history do not attest
  historical first-known availability. The RFA state builder drops unvintaged
  macro data in point-in-time mode and rejects unvintaged price panels.
- A local receipt proves what RFA parsed and hashed, not the truth of a vendor
  timestamp, data entitlement, market venue or execution permission.
- Unknown license metadata is non-redistributable by default. A pinned terms
  digest records which terms were asserted; it is not legal advice or an
  independent legal opinion.
- Synthetic receipts qualify deterministic software behavior only. They do
  not qualify production data, broker connectivity or live execution.

## Qualification

Issue #20 must pass the repository's CPython 3.13 GitHub Actions gates,
warnings-as-errors pytest, Ruff, source-vintage regression tests, deterministic
synthetic E2E and independent quant/data-governance review on the exact PR
head SHA before merge.


## Local first-observed clock correction

For unattested records, `first_available_at` remains unknown. The source-use
selector uses the immutable local ingestion timestamp as the conservative
availability boundary and revision-ordering clock. Provider `fetched_at` and
synthetic source-publication estimates cannot override this boundary. Vendor-
attested records continue to use the vendor first-availability timestamp and
evidence digest. Regression tests cover late ingestion and conflicting fetch/
ingestion ordering.


Macro vintage values are verified against a canonical content digest over the
series identifier, UTC observation timestamp and normalized numeric value.
As-of alignment uses an availability-time sweep so revisions become visible
only at their own verified effective first-available-and-ingestion (or explicit synthetic ingestion)
clock, without rescanning the entire history for every decision timestamp.
