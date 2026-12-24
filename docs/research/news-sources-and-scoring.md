# Several news sources, and who scored the stories (2026-12-24)

Three things kept news strategies from a fair test. Separate sources for one day replaced each other, files that share a name could not be read, and nothing said which stories a model had scored long after they came out.

## Which news is kept

| Case | Before (`snapshot-selection/1`) | Now (`snapshot-selection/2`) |
|---|---|---|
| The same source collects the same window again | the later snapshot replaces the earlier | same |
| Another source collects that window | it replaces the first one too | **both are kept** |
| No source named on either | the later replaces the earlier | same |
| `supersedes` names an earlier snapshot | replaced | same |

The source is `producer` on the snapshot manifest, read from the file's metadata. A snapshot generated after the decision time is never used, as before.

**A story counts once.** Two events are the same story when they share a `dedup_key`, or share an address or a headline and came out within 18 hours of each other (`data_loader/providers/stories.py`). A trailing publisher name, case and punctuation don't matter. The window is shorter than a day, so a daily column with a fixed title is a new story every day. The copy known on the earliest day is kept. The same story under another headline is not recognised and still counts twice.

**Files may share a name.** One late run writes the same file name under many days. The snapshot id is still the file name; when the file is kept under another day than the one in its name, the day is added: `<name>@2026-03-02`. The id depends on the file's own path only. Ids of late collections are therefore new, and a `NewsDB` that already holds some records one more revision of those stories at its next sync.

## Who scored it

`SnapshotManifest.scorer` says what gave the stories their scores: a `rule` (a formula or word list), a `model` or a `person`, with a name, a version and, for a model, its training cutoff. A file can say it in its metadata:

```json
"scorer": {"method": "model", "name": "some-model", "version": "2026-08-01", "training_cutoff": "2026-05-31"}
```

The files of `daily-news-data-1` don't say, so the reader holds a list by producer (`PRODUCER_SCORERS`). It was checked against the archive's own scripts: only the `gpt` files were scored by a model. The version of that model was never written down.

A story is marked **scored after the fact** when a model scored it later than the moment it counts from. That happens only with `backfill: true`, where a story counts from its publication. It is not marked when

- it counts from its delivery on, whoever scored it: the scorer can't have known what came later;
- a rule or a person scored it;
- the model's training cutoff is before the day the story came out. Leave the cutoff out when the model could read later pages while it scored.

## What the pass rules do

Since `paper-fate/5` and `exploration/5` (the defaults), one marked story behind the signal means the evidence can't be judged:

- the daily paper run says `discard` with `NEWS_SCORED_AFTER_THE_FACT`, as it does for too few days;
- an exploration says `insufficient_evidence` with the same reason.

It neither passes nor fails, because the error can go either way ([model-training-dates.md](model-training-dates.md)). The numbers are still reported.

The mark reaches the rules as `news_scoring` on `EvidenceBundle` and `StrategyReturns`: how many stories the signal read, how many a model scored, how many after the fact, and how many nobody spoke for. `SimulatedEvaluator` fills it in for a strategy that reads news on real prices. On made-up prices it stays out, since no model can know those. **Your own backtest flow has to pass it** (`papers.simulation.news_scoring` counts it). Evidence without it is judged as before, and the verdict then shows no `news_scoring`.

To test a news strategy anyway, leave the marked stories out: `load_news_asof(..., leave_out_after_the_fact=True)`.

`exploration/5` goes only with `paper-fate/5`. Earlier versions stay available and give the answers, dumps and hashes they gave. Nothing on record is decided again.

## Measured (archive of 2026-12-23, `7460153`)

24 of its 1,002 files break the schema, and the reader still refuses an archive that holds such a file. The counts are for the other 978, with 9,701 stories.

| | Before | Now |
|---|---|---|
| Snapshots used | 328 | 977 |
| Stories kept | 1,951 | 9,576 |
| of which scored by GPT | 496 | 450 |
| of which after the fact | 38 | 42 |

- 125 stories are left out now: 7 in one true re-collection and 118 repeats. GPT stories are fewer because the GPT files repeat each other, and because another source had some of them first.
- 1,455 of the 1,951 stories kept before were scored by a word list and article tone, not by GPT.
- 208 GPT stories were delivered more than two days after they came out, in files without `backfill: true`. They count from their delivery on 16 and 17 December. That is safe, but it makes old news look new on those two days.

**Verdicts on record.** Run again: the 180 made-up paper-batch verdicts, the 24 news exploration verdicts (with the old selection) and the 216 daily news verdicts. All 420 have the same decision, fate and reasons under version 4 and version 5. With the new selection the 24 news worlds hold more news, so they are other worlds: 13 of 24 decisions differ. Where an effect was planted, 7 of 12 go forward (1 before); where there is none, 0 of 12 (0 before). No strategy was run on real prices for this change. The stored real-price verdicts were not rerun; their records carry no mark, so version 5 would read them as version 4 does.
