# News backfill and the data a paper verdict needs

The paper fate rule (`reflexive/research/papers/fates.py`) needs 252 counted
holdout sessions before it will judge an idea. On 2026-12-16 the
`daily-news-data-1` archive (commit 50daf6c) gave 22. This page lists the
dates and data formats needed to reach 252 by backfilling history, and how a
backfilled snapshot is read.

Machine-readable files are in `docs/examples/news-backfill/`:

| File | What it holds |
| --- | --- |
| `backfill-dates.json` | the 253 trading sessions, the 242 weekdays that need a news file, and the start dates for prices and holdings |
| `news_snapshot.sample.json` | one news snapshot, checked by the tests against the real reader |
| `prices.sample.json` | closing-price records, checked against `VintageValue` |
| `holdings.sample.json` | main-flow holdings records, checked against `VintageValue` |

## How a day counts

From `reflexive/research/papers/simulation.py`:

- A session's return counts only if the session before it was *fresh*: some
  news became known on one of the `max_staleness_days` (3) calendar days
  before that session. News known on the session's own day first counts at
  the next session.
- An event's knowledge time is the later of its `published_at` and its
  snapshot's `generated_at`. A file collected today therefore counts as news
  known today, however old the stories in it are.
- **Backfill snapshots** (`"backfill": true` in metadata) are the exception:
  their events count from `published_at`. Their `generated_at` must still be
  the real collection time. Never date `generated_at` in the past to make a
  file count.
- The world's provenance records `backfill_events` and
  `first_live_delivery`, so a result that leans on backfilled news can be told
  apart from one built on live deliveries.

Backfilled news is only as good as its scoring. Score each story
(`sentiment`, `severity`, `reliability`, `event_type`, `entities`) from the
story's own text, without knowing what the market did afterwards. Hindsight in
those fields makes a backtest look better than the idea is. A model can't
promise that, so a backfilled story that a model scored is marked and a verdict
on real prices can't rest on it
([research/news-sources-and-scoring.md](research/news-sources-and-scoring.md)).

## Dates

### News

One backfill snapshot per weekday in `news_weekdays_needed`, holding the
stories published on that UTC day:

- every weekday from 2025-12-12 to 2026-10-30;
- the weekdays the live archive missed: 2026-11-03, 11-04, 11-23, 11-26,
  11-30, 12-01, 12-02, 12-03, 12-04, 12-11 and 12-14.

One file per weekday, holidays included, keeps every session fresh, including
the session after a Monday holiday. Weekend files are optional.

### Trading sessions

The 253 NYSE sessions from 2025-12-15 to 2026-12-16; returns on the last 252
count. Holidays left out: 2025-12-25; 2026-01-01, 01-19, 02-16, 04-03, 05-25,
06-19, 07-03, 09-07 and 11-26. This list was written by hand; check it against
the exchange calendar before relying on it. The synthetic simulation uses a
plain weekday calendar, which this range also covers.

### Prices and holdings

- **Prices:** a close for every ticker on every NYSE session from about
  2024-12-11 to the run date. The 12-month momentum idea needs 252 sessions
  before the first counted day; news-only ideas need closes from 2025-12-15.
- **Holdings:** main-flow weights as they actually were, from 2025-12-15 to
  the run date.
- Unlike news, price and holdings snapshots written today can carry today's
  `generated_at`: the evaluator reads them as of the run date, and a past
  close is the same whenever it is fetched.

## News snapshot format

Read by `data_loader/providers/news_snapshots.py`; each event is validated
against `NewsEvent` in `data_loader/news.py`.

### File

- Path: `data/YYYY/MM/DD/<name>_YYYYMMDDHHMMSS.json`. The file name without
  `.json` is the snapshot id, with `@YYYY-MM-DD` added when the folder's day is
  not the one in the name. Put a backfill file under the day it covers.
- Published files are immutable. A correction is a new file.
- Body: `{"metadata": {...}, "events": [...]}`.

### metadata

| Key | Rule |
| --- | --- |
| `generated_at` | required; ISO-8601 with an explicit UTC offset; the real collection time |
| `collection_window_start`, `collection_window_end` | ISO-8601 with offset, given together; every event's `published_at` must fall inside; the window must close by `generated_at` |
| `status` | `complete`/`final` → complete; `partial`/`partial_not_final` → partial; a file with no events is empty |
| `validated_event_count` | optional; if present it must equal the number of events |
| `backfill` | optional JSON boolean, default `false`; `true` for a late collection of a past window |
| `producer` | optional text: which source collected the file. A later file of the same producer and window replaces the earlier one; another producer's is kept beside it |
| `scorer` | optional: what scored the stories, for example `{"method": "model", "name": "...", "version": "...", "training_cutoff": "2026-05-31"}`. `method` is `rule`, `model` or `person` |
| `source_status`, `limitations` | optional notes (object, list of strings) |

Other keys are ignored.

### Each event (unknown fields are rejected)

Required:

- `published_at`: ISO-8601 with an explicit offset. Date-only or offset-free
  times are rejected.
- `source`: for example `"Reuters"`. Use one spelling per source.
- `headline`
- `event_type`: one of `macro`, `policy`, `geopolitical`, `energy`,
  `earnings`, `credit`, `market_structure`, `tech`.
- `sentiment` (-1 to 1), `severity` (0 to 1), `reliability` (0 to 1): JSON
  numbers, never strings or booleans.
- `dedup_key`: for example `"reuters|2026-01-15|chipmaker-raises-forecast"`.
- `fetched_at`: ISO-8601 with offset, no earlier than `published_at` and no
  later than `generated_at`. If left out it defaults to the current time and
  then fails that check, so always write it.

Optional: `url`, `summary`, `entities`, `source_version`,
`source_revision_id`, `license_id`, `vendor_first_available_at`,
`vendor_first_available_attested`, `availability_evidence_sha256`,
`license_terms_sha256`, `redistribution_allowed`, `attribution_required`.
`id` is ignored.

### Tickers in `entities`

- Only strings matching `^[A-Z][A-Z0-9.=\-^]{0,9}$` (`TICKER_RE`) feed the
  signal. Put the ticker (`"NVDA"`) in `entities`; a company name
  (`"Nvidia"`) is ignored.
- Currency codes, index symbols, futures (`=F`), FX pairs (`=X`) and `^`
  symbols are never traded.
- The same strings must be used as `series` in the price and holdings data,
  and in any `tickers=[...]` list passed to `simulate_daily` or
  `build_world`. Without a list, the code takes up to 12 names mentioned at
  least twice.

## Price and holdings format

Read by `reflexive/research/papers/provider_evaluator.py` through
`data_loader/providers/observation_sync.py`. Each record is a
`data_loader.vintages.VintageValue`. The repository has no reader for price
or holdings files yet: a provider (see `docs/DATA_PROVIDERS.md`) has to serve
them as observation snapshots. The sample files wrap records in
`{"metadata": ..., "records": [...]}` as a suggested layout for that provider;
the record fields are the contract.

### Dataset and snapshot

- `record_kind` `observation`, `record_schema_version` 1.
- A real `license_id`: `""`, `unknown` and `unverified` are rejected.
- Prices and holdings are separate datasets.
- Each snapshot has `generated_at` (with offset), status `complete` (partial
  snapshots are refused) and a record count equal to its records.
- A snapshot that replaces an earlier one must restate every value. Values can
  be revised but not withdrawn.

### Record

| Field | Rule |
| --- | --- |
| `kind` | `"market"` |
| `source` | vendor or flow name, not blank |
| `series` | the ticker |
| `observation_time` | the session close, with offset, e.g. `2026-01-15T21:00:00Z` |
| `published_at`, `fetched_at` | with offset; `fetched_at` no earlier than `published_at` and no later than the snapshot's `generated_at` |
| `value` | prices: the close, positive and finite; holdings: the weight as a fraction |
| `revision_ref` | not blank; a correction keeps source, series and time with a new `revision_ref` |
| `unit`, `adjustment` | optional; `adjustment` defaults to `raw_unadjusted` |

### Panel rules

- Prices: a close for every ticker on every session; one gap rejects the
  run. Returns are close to close, so use split- and dividend-adjusted closes
  and say so in `adjustment`.
- Holdings: a weight applies from that date's close until the next record for
  the ticker; a record dated between sessions applies from the next session.
  A ticker left out of a later record keeps its old weight, so write `0` to
  close a position. The sum of absolute weights must stay at or below 1.0 on
  every session, and every held ticker must be priced.

## Not covered yet

- No evaluator combines real news with real prices: the provider evaluator
  refuses ideas that read news (`NEWS_NOT_PROVIDED`). Until it does, backfilled
  news drives the synthetic simulation only.
- No reader for price or holdings files ships with the repository.
