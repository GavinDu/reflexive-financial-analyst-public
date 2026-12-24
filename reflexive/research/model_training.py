"""When a pretrained model stopped learning, and what that does to evidence.

A model trained on data up to some date may already know what happened before
it. Scores it gives to older news, or beliefs it reads out of older text, are
then not a fair test, even when the text itself is point in time. Swapping in a
later-trained version of the same model changes its past forecasts, and the
error can go either way (arXiv 2609.20554), so it cannot be corrected for: the
period has to be left out.

``PretrainedModel`` records which model was used, at which exact version, and
its two dates. The rules:

* Evidence is clean only AFTER the training cutoff. The first clean day is the
  day after it.
* A cutoff that is not known makes nothing clean. A release date does not
  replace it.
* A cutoff belongs to one exact version. A moving name ("latest") has no
  cutoff.

What the model was used for decides whether the rule bites:

* ``signal``, ``news_digest``, ``belief``: its output is part of what is being
  tested, so its cutoff moves the clean date.
* ``source_digest`` (it read the paper), ``idea`` (it proposed the idea): its
  output is a text that people can check, and the test is run by code. Its
  cutoff is shown beside the verdict but moves nothing.

``NewsScoring`` is the same question for scored news, asked of each story instead
of the whole period: was it scored by a model after the moment it counts from?
The data contract says who scored a snapshot (``SnapshotManifest.scorer``), and
the evaluator that places the news counts the stories. From ``paper-fate/5`` on
one such story behind a signal means the evidence can't be judged
(docs/research/news-sources-and-scoring.md).

Shapes and rules only; no data, no model is ever called here.
"""

from __future__ import annotations

import calendar
import re
from collections.abc import Iterable, Sequence
from datetime import date, timedelta
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ModelUse = Literal["signal", "news_digest", "belief", "source_digest", "idea"]
# Uses whose output is itself part of the evidence.
IN_THE_EVIDENCE: frozenset[str] = frozenset({"signal", "news_digest", "belief"})

# The clean date of anything that rests on a model whose cutoff is unknown.
NEVER = date.max

_MONTH = re.compile(r"^(\d{4})-(\d{2})$")
_NOT_A_VERSION = {"latest", "unknown", "default", "current", "stable", "n/a", "none"}


def _day(value: str, name: str, *, last: bool) -> date:
    """An ISO date, or a month as vendors publish it (its last or first day)."""
    if m := _MONTH.fullmatch(value):
        year, month = int(m.group(1)), int(m.group(2))
        if not 1 <= month <= 12:
            raise ValueError(f"{name} is not a real month: {value!r}")
        return date(year, month, calendar.monthrange(year, month)[1] if last else 1)
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be YYYY-MM-DD or YYYY-MM") from exc


class PretrainedModel(BaseModel):
    """One pretrained model or LLM, at one exact version, and when it was trained."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    name: str = Field(min_length=1, max_length=120)
    # The exact version or snapshot. "unknown" when nobody wrote it down.
    version: str = Field(min_length=1, max_length=120)
    used_for: ModelUse
    # Last date of anything the model was trained on. A month means its last
    # day. None = not known, which makes no period clean.
    training_cutoff: str | None = None
    release_date: str | None = None
    # Where the dates were read, in plain words or as an address.
    dates_from: str = Field(default="", max_length=400)

    @model_validator(mode="after")
    def _check(self):
        cutoff = release = None
        if self.training_cutoff is not None:
            cutoff = _day(self.training_cutoff, "training_cutoff", last=False)
            if self.version.strip().lower() in _NOT_A_VERSION:
                raise ValueError("a training cutoff belongs to one exact version; name it, "
                                 "or leave the cutoff out")
        if self.release_date is not None:
            release = _day(self.release_date, "release_date", last=True)
        if cutoff and release and cutoff > release:
            raise ValueError("a model cannot be released before its training cutoff")
        if (cutoff or release) and not self.dates_from.strip():
            raise ValueError("say in dates_from where the model's dates were read")
        return self

    @property
    def label(self) -> str:
        return f"{self.name}@{self.version}"

    @property
    def in_the_evidence(self) -> bool:
        return self.used_for in IN_THE_EVIDENCE

    def clean_from(self) -> date:
        """First day this model cannot have been trained on (``NEVER`` if unknown)."""
        if self.training_cutoff is None:
            return NEVER
        return _day(self.training_cutoff, "training_cutoff", last=True) + timedelta(days=1)


def models_clean_from(models: Iterable[PretrainedModel] | None) -> date | None:
    """The latest clean date of the models in the evidence.

    ``None`` when there are none, ``NEVER`` when any cutoff is unknown.
    """
    dates = [m.clean_from() for m in models or () if m.in_the_evidence]
    return max(dates) if dates else None


ExposureStatus = Literal[
    "not_stated",       # the record does not say whether a model was used
    "no_model",         # it says that none is in the evidence
    "clean",            # every day is after every cutoff
    "partly_clean",     # some days are not
    "not_clean",        # none is
    "cutoff_unknown",   # a model is in the evidence and its cutoff is not known
]
NOT_CLEAN_REASONS: dict[str, str] = {
    "partly_clean": "MODEL_TRAINED_ON_EVIDENCE_PERIOD",
    "not_clean": "MODEL_TRAINED_ON_EVIDENCE_PERIOD",
    "cutoff_unknown": "MODEL_CUTOFF_UNKNOWN",
}


class ModelExposure(BaseModel):
    """How much of the evidence the models behind it may have been trained on."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    schema_version: Literal["rfa/model-exposure/1"] = "rfa/model-exposure/1"
    status: ExposureStatus
    clean_from: str | None
    n_days: int
    clean_days: int | None  # None when nobody said which models were used
    models: tuple[PretrainedModel, ...] = ()
    # Models that read the paper or proposed the idea and may have seen the
    # evidence period. Shown; they move nothing.
    readers_that_may_know: tuple[str, ...] = ()
    text: str

    @property
    def reason_code(self) -> str | None:
        return NOT_CLEAN_REASONS.get(self.status)


def model_exposure(
    models: Sequence[PretrainedModel] | None,
    dates: Sequence[str],
    *,
    needs_model: bool = False,
    readers: Sequence[PretrainedModel] = (),
) -> ModelExposure:
    """Grade evidence on ``dates`` (ISO, ascending) against the models behind it.

    ``needs_model`` is for a method that is itself an LLM: if none is recorded,
    its cutoff counts as unknown rather than as "no model".
    """
    n = len(dates)
    inside = tuple(m for m in models or () if m.in_the_evidence)
    aside = (*readers, *(m for m in models or () if not m.in_the_evidence))
    know = tuple(dict.fromkeys(
        m.label for m in aside if n and m.clean_from().isoformat() > dates[0]))
    start = models_clean_from(inside)
    clean_from: str | None = None
    clean: int | None = n
    if not inside and needs_model:
        status: ExposureStatus = "cutoff_unknown"
        clean, text = 0, ("The method is an LLM, but no model is recorded, so its training "
                          "cutoff is unknown and no day counts as clean.")
    elif not inside and models is None:
        status, clean = "not_stated", None
        text = "The record does not say whether a pretrained model is behind the evidence."
    elif not inside:
        status, text = "no_model", "No pretrained model is behind the evidence."
    elif start == NEVER:
        unknown = ", ".join(m.label for m in inside if m.clean_from() == NEVER)
        status, clean = "cutoff_unknown", 0
        text = f"The training cutoff of {unknown} is unknown, so no day counts as clean."
    else:
        assert start is not None
        clean_from = start.isoformat()
        clean = sum(1 for d in dates if d >= clean_from)
        status = "clean" if clean == n else "partly_clean" if clean else "not_clean"
        text = (f"{clean} of {n} days fall after the training cutoff of every model behind "
                f"the evidence; clean from {clean_from}.")
    return ModelExposure(status=status, clean_from=clean_from, n_days=n, clean_days=clean,
                         models=tuple(models or ()), readers_that_may_know=know, text=text)


class NewsScoring(BaseModel):
    """Who scored the news stories behind a return series, and when."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    schema_version: Literal["rfa/news-scoring/1"] = "rfa/news-scoring/1"
    stories: int = Field(ge=0)  # that reach the signal, each counted once
    by_model: int = Field(ge=0)
    # Scored by a model later than the moment the story counts from, so the model
    # may have known what the price did next.
    after_the_fact: int = Field(ge=0)
    not_stated: int = Field(ge=0)  # nobody said what scored them

    @model_validator(mode="after")
    def _check(self):
        if self.after_the_fact > self.by_model:
            raise ValueError("a story scored after the fact was scored by a model")
        if self.by_model + self.not_stated > self.stories:
            raise ValueError("more stories scored than there are")
        return self


__all__ = [
    "IN_THE_EVIDENCE",
    "NEVER",
    "ModelExposure",
    "ModelUse",
    "NewsScoring",
    "PretrainedModel",
    "model_exposure",
    "models_clean_from",
]
