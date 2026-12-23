"""When pretrained models were trained, and what that does to evidence."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from reflexive.ideas.contracts import IdeaBatch
from reflexive.ideas.screen import screen_batch
from reflexive.research.belief_contracts import BeliefState
from reflexive.research.model_training import (
    NEVER,
    PretrainedModel,
    model_exposure,
    models_clean_from,
)
from reflexive.research.papers.intake import IdeaSpec, PaperRef, screen_ideas

REPO = Path(__file__).resolve().parents[1]
DATES = ("2025-06-27", "2025-06-30", "2025-07-01", "2025-07-02")


def _model(**kw):
    base = {"name": "some-llm", "version": "2025-06-30", "used_for": "signal",
            "training_cutoff": "2025-06", "release_date": "2025-08-01",
            "dates_from": "vendor's model page, made up for this test"}
    return PretrainedModel(**{**base, **kw})


def test_a_month_means_its_last_day_and_the_cutoff_day_itself_is_not_clean():
    assert _model().clean_from() == date(2025, 7, 1)
    assert _model(training_cutoff="2025-06-15").clean_from() == date(2025, 6, 16)
    assert _model(training_cutoff="2024-02").clean_from() == date(2024, 3, 1)


def test_an_unknown_cutoff_is_never_clean_even_with_a_release_date():
    m = _model(training_cutoff=None)
    assert m.clean_from() == NEVER
    e = model_exposure([m], DATES)
    assert (e.status, e.clean_days, e.clean_from) == ("cutoff_unknown", 0, None)
    assert e.reason_code == "MODEL_CUTOFF_UNKNOWN"


@pytest.mark.parametrize(("bad", "match"), [
    ({"version": "latest"}, "exact version"),
    ({"release_date": "2025-05-01"}, "released before"),
    ({"dates_from": " "}, "where the model's dates were read"),
    ({"training_cutoff": "June 2025"}, "YYYY-MM"),
    ({"training_cutoff": "2025-13"}, "real month"),
])
def test_records_that_cannot_be_right_are_refused(bad, match):
    with pytest.raises(ValueError, match=match):
        _model(**bad)


def test_exposure_counts_clean_days_and_keeps_not_stated_apart_from_none():
    e = model_exposure([_model()], DATES)
    assert (e.status, e.clean_days, e.n_days, e.clean_from) == ("partly_clean", 2, 4, "2025-07-01")
    assert model_exposure([_model()], DATES[2:]).status == "clean"
    assert model_exposure([_model()], DATES[:2]).status == "not_clean"
    unsaid = model_exposure(None, DATES)
    assert unsaid.status == "not_stated" and unsaid.clean_days is None
    assert model_exposure((), DATES).status == "no_model"
    # An LLM method with no model recorded has an unknown cutoff.
    assert model_exposure(None, DATES, needs_model=True).status == "cutoff_unknown"
    assert model_exposure((), DATES, needs_model=True).status == "cutoff_unknown"


def test_the_worst_model_decides_and_readers_are_only_shown():
    early, late = _model(), _model(version="b", training_cutoff="2025-07-01")
    assert models_clean_from([early, late]) == date(2025, 7, 2)
    reader = _model(used_for="source_digest", training_cutoff=None, version="unknown",
                    release_date=None, dates_from="")
    assert models_clean_from([reader]) is None
    e = model_exposure((), DATES, readers=[reader])
    assert e.status == "no_model" and e.reason_code is None
    assert e.readers_that_may_know == ("some-llm@unknown",)


def _idea(**kw):
    ref = PaperRef(source="arxiv", paper_id="2001.00001", version="v1", title="t",
                   published_at="2020-01-15T00:00:00+00:00",
                   retrieved_at="2026-12-01T00:00:00+00:00", sample_end="2019-12-31",
                   content_sha256="a" * 64)
    return IdeaSpec(**{"paper": ref, "idea_summary": "news tone", "method_kind": "rule",
                       "required_datasets": ("prices",), "asset_universe": ("AAA",),
                       "rebalance_days": 1, "free_parameters": 1, **kw})


def _screen(idea, asof=date(2026, 12, 23)):
    return screen_ideas([idea], asof=asof, available_datasets=["prices"])[0]


def test_paper_screen_starts_the_holdout_after_the_cutoff():
    plain = _idea()
    assert plain.holdout_start() == plain.paper.holdout_start() == date(2020, 1, 15)
    scored = _idea(models=(_model(),))
    assert scored.holdout_start() == date(2025, 7, 1)
    assert scored.fingerprint() == plain.fingerprint()  # the same idea either way
    assert _screen(scored).passed
    assert _screen(scored, date(2025, 12, 1)).reasons == ("INSUFFICIENT_POST_PUBLICATION_HISTORY",)


@pytest.mark.parametrize("kw", [
    {"models": (_model(training_cutoff=None),)},
    {"method_kind": "llm"},
])
def test_paper_screen_does_not_select_an_unknown_cutoff(kw):
    res = _screen(_idea(**kw))
    assert not res.selected and "MODEL_CUTOFF_UNKNOWN" in res.reasons


def test_idea_clean_date_moves_and_an_unknown_cutoff_shelves_the_idea():
    batch = IdeaBatch.model_validate_json(
        (REPO / "research/ideas/batch-2026-12-23.json").read_text(encoding="utf-8"))
    idea = next(i for i in batch.ideas if i.idea_id == "half-year-season")

    def with_models(*models):
        body = {**idea.model_dump(mode="json"), "models": [m.model_dump() for m in models]}
        return type(idea).model_validate_json(json.dumps(body))

    def screened(i):
        return screen_batch([i], asof=date(2026, 12, 23), tries=[],
                            available_data=batch.available_data).ideas[0]
    known, unknown = with_models(_model()), with_models(_model(training_cutoff=None))
    assert known.clean_from() == date(2025, 7, 1) > idea.clean_from()
    assert known.to_ref(retrieved_at="2026-12-23T00:00:00+00:00").holdout_start() == date(2025, 7, 1)
    assert screened(known).sizing.clean_from == "2025-07-01"
    shelved = screened(unknown)
    assert shelved.outcome == "shelve" and "MODEL_CUTOFF_UNKNOWN" in shelved.reasons
    assert shelved.sizing.clean_from == "never" and shelved.sizing.clean_years == 0
    with pytest.raises(ValueError, match="no period is clean"):
        unknown.to_ref(retrieved_at="2026-12-23T00:00:00+00:00")
    # The model that merely proposed the idea moves nothing.
    proposer = with_models(_model(used_for="idea", training_cutoff=None))
    assert proposer.clean_from() == idea.clean_from()
    assert screened(proposer).outcome == screened(idea).outcome


def test_belief_reading_says_whether_it_is_clean():
    def state(models, day=2):
        return BeliefState(hypothesis_id="h", asof=datetime(2025, 7, day, tzinfo=UTC),
                           b_log_odds=0.1, effective_origins=3, attention=1, disagreement=0,
                           missingness=0, series_version="1", stance_method_version="1",
                           models=models)
    llm = _model(used_for="belief")
    assert state(None).clean_of_model_training is None
    assert state(()).clean_of_model_training is True
    assert state((llm,)).clean_of_model_training is True
    late = _model(used_for="belief", training_cutoff="2025-07-02")
    assert state((late,)).clean_of_model_training is False
    assert state((late,), day=3).clean_of_model_training is True
    assert state((_model(used_for="belief", training_cutoff=None),)).clean_of_model_training is False
