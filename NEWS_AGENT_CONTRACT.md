# News Agent Contract

You are the **news agent**. You own fetching market-relevant news and
extracting it into the news DB. The core analyst framework **never** fetches
news — it only reads what you write. This document is the complete contract
between us.

## Snapshot providers

A news producer that publishes immutable snapshot files (for example the
`daily-news-data-1` repository) does not need to write the DB itself: it is
read through the provider contract in [docs/DATA_PROVIDERS.md](docs/DATA_PROVIDERS.md)
and loaded with `python -m data_loader.providers sync-news`. Each snapshot's events must still
validate against `NewsEvent` exactly as described below.

## The database

- Path: `news/news.sqlite3` (repo root). Override with env var `NEWS_DB_PATH`.
- The file and its parent dir are created on first write. Never move it.
- Table `news_events`, one row per market-relevant event. Full schema is
  defined by the `NewsEvent` Pydantic model in `data_loader/news.py` —
  **that model is the source of truth**, not this document.

## How to write

```python
from data_loader import NewsDB, NewsEvent, EventType

db = NewsDB()  # default path; or NewsDB("news/news.sqlite3")
db.upsert(
    NewsEvent(
        published_at="2026-10-18T14:30:00+00:00",  # when it broke, UTC
        source="Reuters",
        url="https://...",
        headline="Brent spikes 5% as Hormuz tanker attacks resume",
        summary="Two tankers struck near the Strait of Hormuz; Brent +5% intraday.",
        entities=["BZ=F", "SPY"],  # tickers/codes, [] if none
        event_type=EventType.ENERGY,
        sentiment=-0.6,  # market-impact framing: -1 risk-off .. +1 risk-on
        severity=0.8,  # expected market-moving magnitude 0..1
        reliability=0.9,  # source + corroboration trust 0..1
        dedup_key="reuters|2026-10-18|brent-spikes-hormuz-tanker-attacks",
    )
)
db.close()
```

`upsert` dedups on `dedup_key`: re-writing the same story updates the row,
it never duplicates. Use `db.upsert_many([...])` for batches.

## Validate before you write

Run every extraction batch through the validator **before** upserting:

```python
from data_loader import validate_news_events

report = validate_news_events(raw_dicts)   # your extracted JSON objects
print(report.summary())
if not report.ok:
    ...fix report.invalid, re-run...
db.upsert_many(report.valid)
```

Or from the shell:

```bash
python -m data_loader validate events.json   # exit 0 = clean, 1 = problems
```

The validator checks types, required fields, score bounds
(sentiment ∈ [-1,1], severity/reliability ∈ [0,1]), the event_type enum,
and **rejects unknown fields** — if you need a new field, stop and ask
instead of inventing one. Fix everything under `report.invalid`; only
`report.valid` is safe to write.

## What counts as an event

Write an event when a reasonable portfolio manager would want to know before
the next open. Skip: opinion columns, listicles, already-priced routine
data (unless the surprise is large — then severity carries it), rumors from
a single unverified social account.

## Extraction rules

- **One story = one row.** The same story from 3 outlets → one row, best
  source, and raise `reliability` for corroboration. `dedup_key` =
  `{source-slug}|{YYYY-MM-DD}|{headline-slug}`.
- **Sentiment is market-impact framing, not tone.** A hawkish Fed surprise
  is negative for equities even if the article sounds upbeat. Sign it by
  expected direction of risk assets.
- **Severity calibration:** 0.1–0.3 routine (scheduled data, minor beats);
  0.4–0.6 notable (real repricing pressure, big surprises); 0.7–0.9
  market-moving (Hormuz attacks, emergency Fed moves); 1.0 reserved for
  genuine regime breaks. When unsure, go lower — the core down-weights
  severity anyway.
- **Reliability calibration:** 0.9 tier-1 wire (Reuters/Bloomberg/FT/WSJ)
  or officially confirmed; 0.7 reputable outlet, single source; 0.5 thin
  sourcing or machine-translated; below 0.5 do not write the row.
- **Entities:** map to tickers in the core universe where possible
  (`SPY TLT GLD UUP HYG IAU BZ=F DX-Y.NYB ^VIX`); free-form codes otherwise
  (`FED`, `CPI`, `OPEC`). Empty list is fine for diffuse macro stories.
- **Event types:** `macro`, `policy`, `geopolitical`, `energy`, `earnings`,
  `credit`, `market_structure`, `tech`. Pick the *dominant* one.
- **Timestamps:** always UTC ISO. `published_at` = when it broke, not when
  you fetched it.

## Cadence

- Daily sweep finishing **before 7:30 AM ET** (the core briefing runs 8:00).
- Intraday top-up for anything severity ≥ 0.7 — don't wait for the sweep.

## Prohibitions

- Do not modify anything under `reflexive/` except through the `NewsDB`
  writer API. Do not add columns, rename fields, or delete rows.
- Do not invent schema fields — if you need a new one, stop and ask; the
  core validates every row against `NewsEvent` and rejects unknown fields.
- Do not backfill ancient history unless asked; the core reads the last
  7–30 days.

## How the core uses your rows

- `daily_sentiment` → severity-weighted daily sentiment → Factor 4
  (`news_sentiment`, merged into the expectations factor).
- `top_news_events` → the briefing's Events section (severity ≥ 0.35).
- Empty or missing DB → the core degrades gracefully and says so in the
  briefing. You are never on the critical path for the briefing to run.
