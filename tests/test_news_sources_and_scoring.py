"""Several news sources for one day, files that share a name, and who scored the stories.

Every story, price and series is made up; files are written to tmp_path.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data_loader.news import NewsDB, NewsEvent
from data_loader.providers import (
    NewsScorer,
    NewsSnapshotDirectoryProvider,
    ProviderError,
    SnapshotManifest,
    check_provider_conformance,
    earlier_copies,
    select_snapshots_asof,
    sync_news_to_db,
)
from data_loader.providers.contract import replaced_snapshots
from reflexive.exploration.policy import ExplorationPolicy
from reflexive.research.model_training import NewsScoring
from reflexive.research.papers.fates import Fate, FatePolicy
from reflexive.research.papers.simulation import (
    SimplestRule,
    SimulatedEvaluator,
    build_world,
    load_news_asof,
)
from reflexive.research.registry import Candidate
from tests import test_exploration_module as em
from tests.test_no_main_book import _rec
from tests.test_paper_simulation import NEWS_TARGET, _idea
from tests.test_stand_ins import POLICY, N, _bundle, _run, _supplied, _world

DATASET = "market-news-daily"
LATER = datetime(2026, 12, 31, tzinfo=UTC)


def _story(day: str, slug: str, hour: int = 14, **over) -> dict:
    return {
        "published_at": f"{day}T{hour:02d}:00:00Z", "source": "Made Up Wire",
        "url": f"https://example.invalid/{slug}", "headline": f"Made up story about {slug}",
        "summary": "Made up.", "entities": ["AAA"], "event_type": "macro",
        "sentiment": 0.5, "severity": 0.5, "reliability": 0.8,
        "fetched_at": f"{day}T{hour:02d}:30:00Z", "dedup_key": f"wire|{day}|{slug}",
    } | over


def _file(root: Path, name: str, day: str, stories: list[dict], producer: str | None = "alpha",
          generated: str = "2026-12-16T10:00:00Z", **meta) -> Path:
    folder = root / "data" / day[:4] / day[5:7] / day[8:]
    folder.mkdir(parents=True, exist_ok=True)
    body = {"generated_at": generated, "collection_window_start": f"{day}T00:00:00Z",
            "collection_window_end": f"{day}T23:59:59Z", "status": "complete",
            "backfill": True} | meta
    if producer is not None:
        body["producer"] = producer
    path = folder / f"{name}.json"
    path.write_text(json.dumps({"metadata": body, "events": stories}), encoding="utf-8")
    return path


def _keys(news) -> list[str]:
    return [k.event.dedup_key.split("|")[-1] for k in news]


# -- several sources for one window ---------------------------------------------

def _manifest(sid: str, hour: int, producer: str | None = None, **over) -> SnapshotManifest:
    return SnapshotManifest(**{
        "provider_id": "p", "dataset_id": "d", "snapshot_id": sid,
        "generated_at": f"2026-12-02T{hour:02d}:00:00Z",
        "window_start": "2026-12-01T00:00:00Z", "window_end": "2026-12-01T23:59:59Z",
        "status": "complete", "record_count": 1, "content_sha256": "0" * 64,
        "producer": producer} | over)


def _ids(manifests, asof=None, **kw) -> list[str]:
    return [m.snapshot_id for m in select_snapshots_asof(manifests, asof, **kw)]


def test_only_the_same_source_replaces_its_own_snapshot_of_a_window():
    ms = [_manifest("a1", 1, "alpha"), _manifest("b1", 2, "beta"), _manifest("a2", 3, "alpha")]
    assert _ids(ms) == ["b1", "a2"]
    assert replaced_snapshots(ms) == {"a1": "a2"}
    # Before the second collection was made, the first one was what there was.
    assert _ids(ms, "2026-12-02T02:30:00Z") == ["a1", "b1"]
    # The rule as it was before 2026-12-24: the last snapshot took the whole day.
    assert _ids(ms, rule="snapshot-selection/1") == ["a2"]


def test_snapshots_that_name_no_source_count_as_one_and_supersedes_still_works():
    ms = [_manifest("x1", 1), _manifest("x2", 2)]
    assert _ids(ms) == _ids(ms, rule="snapshot-selection/1") == ["x2"]
    ms = [_manifest("a1", 1, "alpha"), _manifest("b1", 2, "beta", supersedes=("a1",))]
    assert _ids(ms) == ["b1"]


def test_the_reader_keeps_every_source_of_a_day(tmp_path):
    day = "2026-03-02"
    _file(tmp_path, "one_20261216100000", day, [_story(day, "rates")], "alpha")
    _file(tmp_path, "two_20261216110000", day, [_story(day, "chips")], "beta",
          "2026-12-16T11:00:00Z")
    _file(tmp_path, "one_20261216120000", day, [_story(day, "rates", sentiment=-0.5)], "alpha",
          "2026-12-16T12:00:00Z")
    p = NewsSnapshotDirectoryProvider(tmp_path)
    news, prov = load_news_asof(p, DATASET, LATER)
    assert sorted(_keys(news)) == ["chips", "rates"]
    assert {k.event.sentiment for k in news} == {0.5, -0.5}  # alpha's second look counts
    assert [x["producer"] for x in prov] == ["beta", "alpha"]
    assert _keys(load_news_asof(p, DATASET, LATER, rule="snapshot-selection/1")[0]) == ["rates"]
    # Nothing that was collected later is used earlier.
    assert _keys(load_news_asof(p, DATASET, datetime(2026, 12, 16, 10, 30, tzinfo=UTC))[0]) \
        == ["rates"]


# -- one story, several copies ---------------------------------------------------

def _event(day: str, slug: str, hour: int = 14, **over) -> NewsEvent:
    return NewsEvent.model_validate(_story(day, slug, hour, **over))


def test_what_counts_as_the_same_story():
    first = _event("2026-03-02", "rates", headline="Stocks fall as rates rise again")
    same = {
        "key": _event("2026-03-02", "rates", 20, url="", headline="Rewritten since"),
        "address": _event("2026-03-02", "x", url=first.url, headline="Another title altogether"),
        "headline, other outlet": _event(
            "2026-03-03", "y", 7, source="Times", headline="STOCKS fall, as rates rise again - Times"),
    }
    other = {
        "the next day's column": _event("2026-03-03", "z", 14, headline=first.headline),
        "shared words": _event("2026-03-02", "w", headline="Stocks fall as oil prices rise again"),
        "another part after a dash": _event(
            "2026-03-02", "v", headline="Stocks fall as rates rise again - what to buy"),
    }
    for name, ev in same.items():
        assert earlier_copies([first, ev]) == [None, 0], name
    for name, ev in other.items():
        assert earlier_copies([first, ev]) == [None, None], name
    short = [_event("2026-03-02", s, headline="Morning Bid") for s in ("a", "b")]
    assert earlier_copies(short) == [None, None]


def test_more_news_never_changes_an_earlier_answer():
    evs = [_event("2026-03-02", s, h) for s, h in
           (("a", 1), ("b", 2), ("a", 3), ("c", 4), ("b", 5), ("a", 6))]
    full = earlier_copies(evs)
    assert full == [None, None, 0, None, 1, 0]
    assert all(earlier_copies(evs[:n]) == full[:n] for n in range(len(evs)))


def test_a_story_from_two_sources_moves_the_signal_once(tmp_path):
    day, head = "2026-03-02", "Made up maker raises its forecast"
    _file(tmp_path, "one_20261216100000", day, [_story(day, "a", headline=head)], "alpha")
    _file(tmp_path, "two_20261216110000", day,
          [_story(day, "b", 9, headline=f"{head} - Times", source="Times", sentiment=0.1)], "beta",
          "2026-12-16T11:00:00Z")
    p = NewsSnapshotDirectoryProvider(tmp_path)
    news, _ = load_news_asof(p, DATASET, LATER)
    assert _keys(news) == ["b"]  # the copy that was known first
    with NewsDBAt(tmp_path / "news.sqlite3") as db:
        report = sync_news_to_db(p, DATASET, db)
        assert (report.events_read, report.events_repeated, report.events_submitted) == (2, 1, 1)
        assert db.count() == 1
        sync_news_to_db(p, DATASET, db)
        assert db.count() == 1


class NewsDBAt:
    def __init__(self, path):
        self.db = NewsDB(path, clock=lambda: LATER)

    def __enter__(self):
        return self.db

    def __exit__(self, *_):
        self.db.conn.close()


# -- files that share a name ------------------------------------------------------

def test_one_run_may_write_the_same_file_name_under_many_days(tmp_path):
    days = ("2026-03-02", "2026-03-03", "2026-12-16")
    for d in days:
        _file(tmp_path, "news_20261216100000", d, [_story(d, d, 9)],
              collection_window_end=f"{d}T09:30:00Z")
    p = NewsSnapshotDirectoryProvider(tmp_path)
    ids = {m.window_start.date().isoformat(): m.snapshot_id for m in p.list_snapshots(DATASET)}
    # A file filed under the day in its name keeps the plain name as its id.
    assert ids == {"2026-03-02": "news_20261216100000@2026-03-02",
                   "2026-03-03": "news_20261216100000@2026-03-03",
                   "2026-12-16": "news_20261216100000"}
    for d, sid in ids.items():
        (record,) = p.read_snapshot(DATASET, sid).records
        assert record.dedup_key.endswith(d) and record.source_revision_id == sid
    assert check_provider_conformance(p, max_snapshots_per_dataset=None).ok
    # The other files don't matter to an id.
    alone = tmp_path / "alone"
    _file(alone, "news_20261216100000", days[0], [_story(days[0], "x")])
    assert [m.snapshot_id for m in NewsSnapshotDirectoryProvider(alone).list_snapshots(DATASET)] \
        == [ids[days[0]]]


def test_two_files_that_would_get_one_id_are_refused(tmp_path):
    for folder in ("a", "b"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "news.json").write_text("{}")
    with pytest.raises(ProviderError, match="two files have the snapshot id 'news'"):
        NewsSnapshotDirectoryProvider(tmp_path, pattern="*/*.json").list_snapshots(DATASET)


# -- who scored the stories --------------------------------------------------------

def _scored(tmp_path, **meta):
    day = "2026-03-02"
    _file(tmp_path, "news_20261216100000", day, [_story(day, "rates")], **meta)
    news, prov = load_news_asof(NewsSnapshotDirectoryProvider(tmp_path), DATASET, LATER)
    return news[0], prov[0]


@pytest.mark.parametrize(("meta", "method", "marked"), [
    ({"producer": "gpt"}, "model", True),
    ({"producer": "gpt", "backfill": False}, "model", False),  # counts from its delivery
    ({"producer": "google-news-rss"}, "rule", False),
    ({"producer": "gdelt-gkg-backfill-general"}, "rule", False),
    ({"producer": "somebody new"}, None, False),
    ({"producer": None}, None, False),
    # What the file says wins over the list in the code.
    ({"producer": "gpt", "scorer": {"method": "person", "name": "editor"}}, "person", False),
    ({"producer": "new", "scorer": {"method": "model", "name": "m"}}, "model", True),
    # A model trained before the story came out can't have known what followed.
    ({"scorer": {"method": "model", "name": "m", "version": "3", "training_cutoff": "2026-03-01"}},
     "model", False),
    ({"scorer": {"method": "model", "name": "m", "version": "3", "training_cutoff": "2026-03-02"}},
     "model", True),
])
def test_a_story_scored_by_a_model_after_the_fact_is_marked(tmp_path, meta, method, marked):
    k, prov = _scored(tmp_path, **meta)
    assert (k.scorer and k.scorer.method.value) == method
    assert (prov.get("scorer") or {}).get("method") == method
    assert k.after_the_fact is marked


def test_the_marked_stories_can_be_left_out(tmp_path):
    day = "2026-03-02"
    _file(tmp_path, "a_20261216100000", day, [_story(day, "seen", 9), _story(day, "only")], "gpt")
    _file(tmp_path, "b_20261216100000", day,
          [_story(day, "again", 20, url="https://example.invalid/seen", sentiment=0.1)],
          "google-news-rss")
    p = NewsSnapshotDirectoryProvider(tmp_path)
    news, _ = load_news_asof(p, DATASET, LATER)
    # Of two copies known the same day, the one that was not scored after the fact is kept.
    assert [(k.event.sentiment, k.after_the_fact) for k in news] == [(0.5, True), (0.1, False)]
    news, _ = load_news_asof(p, DATASET, LATER, leave_out_after_the_fact=True)
    assert _keys(news) == ["again"]


def test_a_scorer_must_make_sense(tmp_path):
    with pytest.raises(ValueError, match="only a model"):
        NewsScorer(method="rule", name="word list", training_cutoff="2026-01-01")
    with pytest.raises(ValueError, match="one exact version"):
        NewsScorer(method="model", name="m", training_cutoff="2026-01-01")
    with pytest.raises(ProviderError, match="scorer"):
        _scored(tmp_path, scorer={"method": "magic", "name": "m"})
    p = NewsSnapshotDirectoryProvider(
        tmp_path / "data", producer_scorers={"alpha": {"method": "model", "name": "m"}})
    assert p._scorers["alpha"].name == "m" and p._scorers["gpt"].method.value == "model"
    with pytest.raises(ValueError, match="after the fact was scored by a model"):
        NewsScoring(stories=2, by_model=0, after_the_fact=1, not_stated=0)


# -- what the pass rules do with it -------------------------------------------------

CLEAN = NewsScoring(stories=40, by_model=10, after_the_fact=0, not_stated=0)
MARKED = NewsScoring(stories=40, by_model=10, after_the_fact=1, not_stated=0)


def test_the_fate_rule_does_not_judge_marked_news():
    x = np.random.default_rng(5).normal(0.0015, 0.006, N)
    plain, clean, marked = (_bundle(x, news_scoring=s) for s in (None, CLEAN, MARKED))
    assert _rec(plain).fate == _rec(clean).fate == Fate.INTEGRATE
    rec = _rec(marked)
    assert rec.fate == Fate.DISCARD and rec.reason_codes == ("NEWS_SCORED_AFTER_THE_FACT",)
    assert rec.metrics == _rec(plain).metrics  # the numbers are still reported
    # The rule before does not read the mark, and evidence without it hashes as it did.
    assert _rec(marked, "paper-fate/4").reason_codes == _rec(plain).reason_codes
    assert '"news_scoring"' not in json.dumps(FatePolicy().model_dump())
    assert len({b.sha256() for b in (plain, clean, marked)}) == 3


def test_without_the_mark_the_new_version_answers_as_the_one_before():
    rng = np.random.default_rng(8)
    for i in range(12):
        ev = _bundle(rng.normal(rng.choice([0.0, 0.0008, 0.002]), 0.008, N),
                     main=rng.normal(0.0003, 0.008, N))
        old, new = _rec(ev, "paper-fate/4"), _rec(ev)
        assert old.model_copy(update={"policy_version": "paper-fate/6"}) == new, i


def test_an_exploration_says_the_evidence_is_not_enough():
    w, r = _world(edge=0.013)
    before = ExplorationPolicy(version="exploration/4", n_boot=499,
                               fate=FatePolicy(version="paper-fate/4", n_boot=499))

    def verdict(scoring, policy=POLICY):
        returns = em._returns
        try:
            em._returns = lambda *a, **k: returns(*a, **k).model_copy(
                update={"news_scoring": scoring} if a[1] == "candidate" else {})
            return _run(w, r, stand_ins=None, policy=policy, **_supplied(w)).verdicts[0]
        finally:
            em._returns = returns

    plain, clean, marked = (verdict(s) for s in (None, CLEAN, MARKED))
    assert plain.decision == clean.decision == "candidate_for_approval"
    assert "news_scoring" not in plain.model_dump() and clean.news_scoring == CLEAN
    assert marked.decision == "insufficient_evidence" and not marked.requires_human_approval
    assert marked.reason_codes[0] == "NEWS_SCORED_AFTER_THE_FACT"
    assert verdict(MARKED, before).decision == "candidate_for_approval"


def test_the_evaluator_counts_the_stories_when_the_prices_are_real(tmp_path):
    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-03-02", periods=20)]
    for i, d in enumerate(days):
        who = "gpt" if i < 3 else "google-news-rss"
        _file(tmp_path, "news_20261216100000", d,
              [_story(d, f"{d}-aaa"), _story(d, f"{d}-zzz", entities=["ZZZ"])], who)
    news, _ = load_news_asof(NewsSnapshotDirectoryProvider(tmp_path), DATASET, LATER)
    dates = pd.bdate_range("2025-01-01", "2026-12-16")
    rets = np.random.default_rng(0).normal(0, 0.01, (len(dates), 2))
    close = pd.DataFrame(100 * np.cumprod(1 + rets, axis=0), index=dates, columns=["AAA", "BBB"])
    kw = {"asof": date(2026, 12, 16), "tickers": ["AAA", "BBB"], "mode": "asof"}
    world = build_world(news, real_close=close, **kw)
    assert world.news_scoring == NewsScoring(stories=20, by_model=3, after_the_fact=3, not_stated=0)

    def evidence(target, w=world):
        cand = Candidate(id="c", name="c", kind="strategy", target=target, params={})
        return SimulatedEvaluator(w, simplest=lambda _: SimplestRule("itself"))(cand, _idea("n1"))

    assert evidence(NEWS_TARGET).news_scoring == world.news_scoring
    # A strategy that reads no news is not touched, and no model knew a made-up price.
    trend = "reflexive.research.sandbox_candidates.ts_momentum.weights"
    assert evidence(trend).news_scoring is None
    assert build_world(news, **kw).news_scoring is None
    assert evidence(NEWS_TARGET, build_world(news, **kw)).news_scoring is None


def test_the_window_is_shorter_than_a_day():
    from data_loader.providers.stories import REPEAT_WINDOW
    assert timedelta(hours=17) < REPEAT_WINDOW < timedelta(hours=23)
