# Data provider contract

This repository defines **what data looks like**; providers own **the data**.
No dataset, public or private, is committed here. A feed plugs in by
implementing a small read-only interface and being named in a local config
file that is never committed.

Code: `data_loader/providers/`. JSON Schemas for non-Python producers:
`schemas/data-contract/`. Tests: `tests/test_data_providers.py`.

```
provider (any repo, any storage)        this repository                     analyst core
┌──────────────────────────────┐  read  ┌─────────────────────────────┐ load ┌──────────┐
│ immutable snapshots + records│ ─────> │ DataProvider contract        │ ───> │ NewsDB / │
│ e.g. daily-news-data-1 clone │        │ schema validation, as-of     │      │ Vintage- │
│ e.g. private package         │        │ selection, conformance check │      │ Store    │
└──────────────────────────────┘        └─────────────────────────────┘      └──────────┘
```

The core keeps reading `NewsDB` (and `VintageStore`) exactly as before. The
provider layer is the one bridge into those stores.

## Data model

Contract version `rfa/data-contract/1`.

### DatasetDescriptor: what a dataset is

| Field | Type | Rule |
|---|---|---|
| `provider_id`, `dataset_id` | slug | lowercase `a-z 0-9 . _ -`, max 128 |
| `record_kind` | `news_event` \| `observation` | selects the record model |
| `record_schema_version` | int | must equal the version this code supports |
| `title`, `description`, `cadence` | text | descriptive only |
| `visibility` | `private` (default) \| `public` | private records never go into public artifacts |
| `license_id` | text | `unknown` by default |
| `redistribution_allowed` | bool | only for `public` datasets with a known license |

### SnapshotManifest: one immutable delivery

| Field | Type | Rule |
|---|---|---|
| `snapshot_id` | text | unique per dataset; never reused |
| `generated_at` | UTC datetime | **knowledge time**: when this pipeline could first see the records |
| `window_start`, `window_end` | UTC datetime, optional | collection window; both or neither; must close by `generated_at` |
| `status` | `complete` \| `partial` \| `empty` | unknown provider statuses map to `partial`, never `complete` |
| `native_status` | text | provider's own status string, kept verbatim |
| `record_count` | int | must equal the records delivered; `empty` iff 0 |
| `content_sha256` | sha256 | digest of the snapshot's raw bytes |
| `source_revision` | text, optional | e.g. the provider repo commit |
| `supersedes` | list of snapshot ids | explicit replacement of earlier snapshots |
| `source_status`, `limitations` | object, list | provider coverage notes, kept verbatim |
| `producer` | text, optional | which of the provider's sources collected it; only the same source replaces its own snapshot of a window |
| `scorer` | object, optional | what scored the news stories: `method` (`rule`, `model`, `person`), `name`, `version`, `training_cutoff` ([research/news-sources-and-scoring.md](research/news-sources-and-scoring.md)) |

### Records

Record kinds reuse the models the core already validates, so each record
type has one implementation:

| Kind | Model | Notes |
|---|---|---|
| `news_event` | `data_loader.news.NewsEvent` | rejects unknown fields; scores bounded; provenance and license fields |
| `observation` | `data_loader.vintages.VintageValue` | numeric series with observation, publication and fetch times |
| `content_item` | `ContentItem` | immutable content revision, first-available/fetched/ingested clocks, source/origin IDs, content digest and license/retention controls |
| `claim` | `Claim` | typed subject-predicate-object proposition linked to one content revision, with polarity and extractor version |
| `stance_observation` | `StanceObservation` | versioned endorse/reject/neutral/unclear stance linked to a claim and the originating content |
| `price_bar` | `PriceBar` | one session's prices for one instrument; session close, publication and fetch clocks; raw, split-adjusted or total-return |
| `implied_probability` | `ImpliedProbability` | market-implied probability (Π) for one registered hypothesis; exact or proxy mapping; mid, last, settlement or model method |
| `holding_position` | `HoldingPosition` | one position in one account at a valuation time; datasets of this kind must be private |
| `source_profile` | `SourceProfile` | a source's class and the starting weight a person set for it; learned weights are research output, not provider data |
| `instrument_profile` | `InstrumentProfile` | what an instrument is (asset family, type, currency, valuation calendar, liquidity) and how far it may go: `research`, `portfolio` or `implementation`; a level below `implementation` must say why |

A `Snapshot` validates the manifest and records together: record count,
record type, every record's `fetched_at <= generated_at`, and for news every
`published_at` inside the collection window.

## Belief-game, causal-graph and allocation records

The last four record kinds are what the belief-game, causal-graph and
allocation research consumes. The repository defines their shapes only;
which vendor or venue supplies them, and where the data lives, is the
provider's concern.

- `PriceBar`: a bar cannot be published before its session closes or fetched
  before it is published; high, low, open and close must be consistent.
  `first_usable_at` is the later of publication and fetch.
- `ImpliedProbability`: a `mid` needs both bid and ask and must lie between
  them. A `proxy` mapping or a `model` method must carry a `method_note`, so
  the belief-gap test can treat it as weaker evidence.
- `HoldingPosition`: always private; `synthetic` marks example books.
- `SourceProfile`: the person-set prior in (0, 1] per source class and
  optional topic.

Research outputs built from these records (belief state P, B and Π, learned
source weights, belief-game fits and allocation implications) are typed in
`reflexive/research/belief_contracts.py`. They are not provider data. An
allocation implication carries no tilt until its signal passes promotion, is
capped at 5 percentage points after that, and always has
`broker_execution_allowed` false.

## Time, vintages and versioning

* **Three clocks.** `published_at` is when the world produced the fact,
  `fetched_at` when the provider saw it, `generated_at` when the snapshot was
  sealed. A backtest may only use a record once `generated_at <= decision time`.
* **Snapshots are immutable.** A correction is a new snapshot. Two snapshots
  of the same window from the same `producer` (or from none named) resolve to
  the later one; different producers are both kept. `supersedes` makes any
  other replacement explicit. `select_snapshots_asof(manifests, asof)` applies
  these rules and drops anything generated after `asof`.
* **A story counts once.** `earlier_copies(events)` finds the same story from
  several sources; `sync-news` and `load_news_asof` use it.
* **Revisions in the store.** When synced, each news event's
  `source_revision_id` is its snapshot id. `NewsDB` keeps every revision
  with its own ingestion time and skips byte-identical repeats.
* **Schema versions.** Additive, optional fields keep the version. Anything
  that changes meaning or makes old payloads invalid bumps
  `record_schema_version` for that kind (or the contract version for
  manifests), and providers declare which version they emit.

## Public-belief content, claims and stances

The contract adds record schema version 1 for `content_item`, `claim` and
`stance_observation`. These are separate dataset kinds; they are not an
untyped text extension to news events.

- `ContentItem` identifies a stable `content_id` and immutable `revision_id`.
  Corrections create a new revision and may name `supersedes_revision_id`;
  prior revisions remain addressable. `parent_content_id`,
  `quoted_content_id` and `reposted_from_content_id` preserve relationship
  edges without treating copies as independent origins.
- `published_at` is publication time, `available_at` is provider-attested
  first availability, `fetched_at` is provider fetch time, and optional
  `ingested_at` is the RFA ingestion clock. A historical decision may not
  use a record before all applicable clocks, including the containing
  snapshot's `generated_at`. Provider availability must never be substituted
  for actual RFA ingestion time.
- Missing first-availability or known license metadata fails closed for
  point-in-time research eligibility. Content is private and non-redistributable
  by default. Redistribution requires public visibility and a known license;
  consumers can check `public_export_eligible` before emitting content into
  public artifacts. Attribution and retention constraints travel with each
  content revision.
- `Claim` stores a typed subject/predicate/object proposition, polarity,
  confidence and extractor version, and must reference a known content
  revision. `StanceObservation` stores a versioned stance on that claim;
  its content, source and origin must agree with the claim provenance.
- `origin_id` is the stable clustering key for common information origin.
  Reposts and quotes retain their relationship metadata; they must not be
  counted as independent origins merely because they have different URLs.
- `select_content_asof` selects the latest immutable revision that was
  actually usable by a cutoff. It applies both the snapshot knowledge time and
  each record's first-usable time, so late-delivered corrections cannot rewrite
  an earlier replay.
- `validate_research_graph` checks revision uniqueness, supersession lineage,
  content relationships, claim references, stance references and provenance
  consistency for a complete selected cohort. Reposts must retain the
  original information-origin key.

The records are schemas and synthetic-test contracts only. This change does
not collect social/video data, infer audience demographics, implement a
sentiment model, or create a predictive feature. Schema files are generated
from the Pydantic models by `python -m data_loader.providers schema
schemas/data-contract`.

## Provider interface

```python
class DataProvider(Protocol):
    provider_id: str
    def datasets(self) -> Sequence[DatasetDescriptor]: ...
    def list_snapshots(self, dataset_id, *, since=None, until=None) -> Sequence[SnapshotManifest]: ...
    def read_snapshot(self, dataset_id, snapshot_id) -> Snapshot: ...
```

* `list_snapshots` returns manifests oldest first, filtered on `generated_at`.
* `read_snapshot` returns the same manifest it listed, the same bytes every
  time, and raises `ProviderError` for an unknown id.
* Providers are read-only. They never write into this repository.

`check_provider_conformance(provider)` checks all of the above and returns a
report of every violation. Run it in the provider's own test suite; that is
how a private provider proves compatibility without exposing data here.

## Writing a private provider

```python
# my_private_feeds/flows.py  (lives in your private repo, not here)
from data_loader.providers import DatasetDescriptor, ProviderError, Snapshot, SnapshotManifest

class FlowsProvider:
    provider_id = "private-desk"

    def __init__(self, path):
        self.path = path
        self.descriptor = DatasetDescriptor(
            provider_id="private-desk", dataset_id="flows",
            record_kind="observation", record_schema_version=1,
            title="Private flow index",  # visibility defaults to private
        )

    def datasets(self):
        return (self.descriptor,)

    def list_snapshots(self, dataset_id, *, since=None, until=None): ...
    def read_snapshot(self, dataset_id, snapshot_id): ...

def make_provider(path):
    return FlowsProvider(path)
```

```python
# in the private repo's tests
from data_loader.providers import check_provider_conformance
def test_flows_provider_conforms():
    report = check_provider_conformance(make_provider("tests/fixtures/flows"))
    assert report.ok, report.summary()
```

## Wiring providers in

Create a config file outside version control (`providers.local.json`,
`providers.local.yaml` and `/providers/` are git-ignored) and point
`RFA_DATA_PROVIDERS` at it:

```json
{
  "providers": [
    {"factory": "data_loader.providers.news_snapshots:NewsSnapshotDirectoryProvider",
     "options": {"root": "~/data/daily-news-data-1"}},
    {"factory": "my_private_feeds.flows:make_provider",
     "options": {"path": "~/private/flows"}, "enabled": true}
  ]
}
```

Each factory is imported and called with its `options`, so only load config
files you wrote yourself.

```bash
export RFA_DATA_PROVIDERS=~/rfa/providers.local.json
python -m data_loader.providers list      # providers, datasets, snapshot counts
python -m data_loader.providers check     # conformance (add --all-snapshots)
python -m data_loader.providers sync-news daily-news-data-1 market-news-daily   # live store
python -m data_loader.providers sync-news daily-news-data-1 market-news-daily \
    --db replay.sqlite3 --asof 2026-12-10T08:48:00Z                # fresh replay store
python -m data_loader.providers schema schemas/data-contract   # regenerate JSON Schemas
```

An as-of sync refuses a non-empty database, so an older view can never
overwrite newer revisions in the live store.

### Observations into `VintageStore`

`observation` datasets load into `VintageStore` through
`data_loader.providers.observation_sync`:

```bash
python -m data_loader.providers sync-observations my-desk closes --db vintages.sqlite3
python -m data_loader.providers sync-observations my-desk closes \
    --db replay.sqlite3 --asof 2026-12-10T21:00:00Z        # fresh replay store
```

* **Live sync** stamps new revisions with the store's own ingestion clock and
  refuses a snapshot generated after that clock.
* **Replay store** (`--asof`) must start empty. It records each snapshot at its
  own `generated_at`, so `VintageStore.asof(t)` returns what was knowable at
  any `t` up to the cutoff; snapshots generated later are never read.
* **Corrections** are new `revision_ref`s for the same observation; both
  versions stay, so a late correction never rewrites an earlier replay. Reusing
  a `revision_ref` for a different value fails closed.
* **Supersession.** A replay still applies a superseded snapshot (it was
  knowable before its replacement). A live sync skips a snapshot that a later
  one already replaced, and refuses a snapshot older than one already synced.
  A replacement must restate or revise every observation it replaces, because
  the store cannot retract a value.
* **Idempotent.** Re-running a sync changes nothing. Each synced snapshot gets
  an append-only provenance receipt (provider, dataset, snapshot, content
  digest, provider revision, licence, knowledge clock, import batch) in the
  same SQLite file; `sync_receipts()` verifies them.
* Refusals raise `ObservationSyncError` with a stable `code`:
  `wrong_record_kind`, `replay_store_not_empty`, `snapshot_from_future`,
  `snapshot_tampered`, `receipt_tampered`, `revision_conflict`,
  `retraction_unsupported`, `late_snapshot_out_of_order`,
  `partial_snapshot_refused` (with `--require-complete`), `store_rejected`.

## The news snapshot adapter

`NewsSnapshotDirectoryProvider(root)` reads a local checkout laid out as
`data/YYYY/MM/DD/<name>_YYYYMMDDHHMMSS.json`, each file being
`{"metadata": {...}, "events": [...]}`, which is the layout of
`daily-news-data-1`. It:

* maps `metadata.generated_at` and `collection_window_*` to the manifest and
  keeps `status`, `source_status` and `limitations` verbatim;
* rejects a file whose `validated_event_count` disagrees with its events;
* maps an optional boolean `metadata.backfill` to the manifest's `backfill`
  flag, for a late collection of a past window (see `NEWS_BACKFILL.md`);
* maps `metadata.producer` and an optional `metadata.scorer` to the manifest;
  where a file names no scorer, a list by producer fills it in;
* uses the file name as the snapshot id, and adds the day (`<name>@YYYY-MM-DD`)
  when the file is kept under another day than the one in its name;
* validates every event against `NewsEvent` and drops producer-local `id`s;
* sets `source_version` to the provider id and `source_revision_id` to the
  snapshot id, records the checkout commit on the manifest, and marks the
  dataset private with `license_id="unknown"` and no redistribution;
* never copies data into this repository.

`data_loader.drive_news` predates this contract and still writes straight to
`NewsDB`; it can move behind the same interface later.

## Not yet covered

* A record kind for published opinions or claims (social media, analyst
  views) for the hypothesis-evidence research track. It would be added as a
  new `RecordKind` with its own model and version, without touching existing
  kinds.
