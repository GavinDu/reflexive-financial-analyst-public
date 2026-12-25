"""Contracts for finding strategy ideas. Shapes and rules only; no data, no I/O.

One ``IdeaRecord`` describes one idea, wherever it came from: a paper, a flow
that must happen on a known date, a filing pattern, a forum post, one of our
own past tests or an AI. It holds four things in fixed terms.

* ``Origin``: where the idea came from, which version was read and which later
  results we have already seen. ``IdeaRecord.clean_from`` follows from it: the
  first day of data that nobody used to find or pick the idea.
* ``Claim``: what the source says, before any cut.
* ``Recipe``: inputs, signal, assets, form and holding period, in the fixed
  terms of ``vocabulary``. Two ideas with the same recipe are the same idea,
  however they are worded.
* ``models``: any pretrained model or LLM behind the signal, and the one that
  proposed the idea. One behind the signal moves ``clean_from`` past its
  training cutoff; with an unknown cutoff there is no clean day at all.
* ``who_pays``: why the effect might last. It is kept for the reader and earns
  no points, because a good story has not predicted which ideas survive.

``TryRecord`` is one version of a strategy whose returns somebody has seen. It
is what the multiple-testing count is made of (``Registry.record_try``).

Nothing here says that an idea works. ``IdeaRecord.to_ref`` hands the idea to
the existing pipeline as a ``PaperRef``, whose hold-out rule then keeps the
unclean period out of the evidence.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..research.model_training import NEVER, PretrainedModel, models_clean_from
from ..research.papers.intake import PaperRef, SourceKind
from .vocabulary import ASSETS, DATASETS, SIGNALS, canonical_signal, holding_bucket

CONTRACT_VERSION = "rfa/idea-discovery/1"

_FROZEN = ConfigDict(frozen=True, strict=True, extra="forbid", allow_inf_nan=False)
_SLUG = re.compile(r"^[a-z0-9][a-z0-9.-]{0,79}$")
_SHA = re.compile(r"^[0-9a-f]{64}$")

# Where a try is spent. The quarterly limit is shared out over these, so that no
# single source of ideas can use the whole budget.
Direction = Literal["older_research", "forced_flows", "positioning_macro", "spare"]
Terms = Literal["allowed", "personal_use", "unclear", "forbidden"]
Form = Literal["long_short", "long_only_timing", "long_only_selection", "sizing"]


def _iso(value: str, name: str) -> date:
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an ISO date") from exc


def _slug(value: str, name: str) -> str:
    if not _SLUG.fullmatch(value):
        raise ValueError(f"{name} must be a lower-case slug")
    return value


def _digest(body: object) -> str:
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def normalize_ref(ref: str) -> str:
    """One spelling for the same document: no scheme, no www, no arXiv version."""
    out = ref.strip().lower()
    out = re.sub(r"^https?://", "", out)
    out = re.sub(r"^(www|dx)\.", "", out).split("#", 1)[0].rstrip("/")
    out = re.sub(r"^doi\.org/", "doi:", out)
    m = re.search(r"(?:arxiv\.org/(?:abs|pdf|html)/|^arxiv:)(\d{4}\.\d{4,5})", out)
    if m:
        return f"arxiv:{m.group(1)}"
    m = re.search(r"nber\.org/(?:system/files/working_)?papers/(w\d+)", out)
    if m:
        return f"nber:{m.group(1)}"
    m = re.search(r"ssrn\.com/(?:sol3/papers\.cfm\?abstract_id=|abstract=)(\d+)", out)
    if m:
        return f"ssrn:{m.group(1)}"
    return out


class SourceChannel(BaseModel):
    """One place that ideas come from (``sources.SOURCES``)."""

    model_config = _FROZEN
    source_id: str
    group: str
    name: str = Field(min_length=1, max_length=120)
    call: Literal["start", "next", "later", "skip"]
    # How much of a claimed Sharpe ratio is kept before ranking (``DiscoveryPolicy``).
    claim_class: Literal["published", "bank_product", "crowd", "index_addition", "unsized"]

    @model_validator(mode="after")
    def _check(self):
        _slug(self.source_id, "source_id")
        return self


class Origin(BaseModel):
    """One document or dataset the idea came from, as it was read."""

    model_config = _FROZEN
    source_id: str  # a key of ``sources.SOURCES``
    kind: SourceKind
    ref: str = Field(min_length=3, max_length=400)  # address or identifier
    # Other copies of the same document (journal page, second working paper).
    also_at: tuple[str, ...] = Field(default=(), max_length=10)
    title: str = Field(min_length=1, max_length=400)
    first_public_at: str  # earliest public date of any version
    version_date: str  # date of the version that was read
    data_end: str | None = None  # last date of the source's own data
    # Last date of any LATER results we have seen (an update, a library, a blog).
    results_seen_through: str | None = None
    terms: Terms
    # Hash of the text that was read. An idea can be ranked without it, but it
    # cannot go to a test: ``IdeaRecord.to_ref`` refuses.
    content_sha256: str | None = None
    # What the source page did not show us, in plain words.
    not_checked: tuple[str, ...] = Field(default=(), max_length=10)

    @model_validator(mode="after")
    def _check(self):
        _slug(self.source_id, "source_id")
        first = _iso(self.first_public_at, "first_public_at")
        if _iso(self.version_date, "version_date") < first:
            raise ValueError("the version read cannot be older than the first public date")
        for name in ("data_end", "results_seen_through"):
            v = getattr(self, name)
            if v is not None:
                _iso(v, name)
        if self.kind not in ("own_archive", "ai_proposal") and self.data_end is None \
                and "sample period" not in self.not_checked:
            raise ValueError("data_end is missing: give it, or list 'sample period' in "
                             "not_checked")
        if self.content_sha256 is not None and not _SHA.fullmatch(self.content_sha256):
            raise ValueError("content_sha256 must be a SHA-256 hex digest")
        return self

    def keys(self) -> frozenset[str]:
        return frozenset(normalize_ref(r) for r in (self.ref, *self.also_at))

    def clean_from(self) -> date:
        """After the source's data, its publication and any later results we saw."""
        dates = (self.version_date, self.data_end, self.results_seen_through)
        return max(date.fromisoformat(d) for d in dates if d)


class Claim(BaseModel):
    """What the source says, before any cut. Annual figures, before costs."""

    model_config = _FROZEN
    statement: str = Field(min_length=10, max_length=1000)
    sharpe_gross: float | None = None
    # Return over the same assets held at the same average exposure, divided by
    # its volatility (an appraisal or information ratio).
    active_sharpe_gross: float | None = None
    # Used to size the claim when the source gives no Sharpe ratio.
    t_stat: float | None = None
    sample_years: float | None = Field(default=None, gt=0, le=200)
    annual_volatility: float | None = Field(default=None, gt=0, le=3)
    # Traded fraction of capital per year, buys plus sells.
    annual_turnover: float = Field(ge=0, le=2000)
    # Which of these numbers are our own estimates, not the source's.
    estimated: tuple[str, ...] = Field(default=(), max_length=10)
    size_note: str = Field(default="", max_length=600)

    @model_validator(mode="after")
    def _check(self):
        known = set(type(self).model_fields)
        if unknown := set(self.estimated) - known:
            raise ValueError(f"estimated names unknown fields: {sorted(unknown)}")
        return self


class Recipe(BaseModel):
    """The strategy in fixed terms. The wording of a summary never enters here."""

    model_config = _FROZEN
    signal: str
    inputs: tuple[str, ...] = Field(min_length=1, max_length=8)
    assets: tuple[str, ...] = Field(min_length=1, max_length=len(ASSETS))
    form: Form
    holding_days: int = Field(ge=1, le=2520)
    # Settings. Another setting is another try, not another idea.
    params: dict[str, float | int | str | bool] = Field(default_factory=dict)
    # Tradable stand-ins. Another ticker for the same assets is not a new idea.
    instruments: tuple[str, ...] = Field(default=(), max_length=200)

    @field_validator("signal")
    @classmethod
    def _signal(cls, value: str) -> str:
        return canonical_signal(value)

    @field_validator("inputs", "assets")
    @classmethod
    def _known(cls, value: tuple[str, ...], info) -> tuple[str, ...]:
        known = DATASETS if info.field_name == "inputs" else ASSETS
        clean = sorted({v.strip().lower() for v in value})
        if unknown := [v for v in clean if v not in known]:
            raise ValueError(f"unknown {info.field_name}: {unknown}; "
                             "use the terms in reflexive.ideas.vocabulary")
        return tuple(clean)

    @property
    def family(self) -> str:
        return SIGNALS[self.signal]

    def _body(self) -> dict:
        return {"signal": self.signal, "inputs": list(self.inputs),
                "assets": list(self.assets), "form": self.form,
                "holding": holding_bucket(self.holding_days)}

    def recipe_key(self) -> str:
        """Same idea, whatever the wording, the ticker or the setting."""
        return _digest(self._body())

    def variant_key(self) -> str:
        """Same idea at the same setting: this is what one try is."""
        return _digest({**self._body(), "holding_days": self.holding_days,
                        "params": self.params,
                        "instruments": sorted(i.upper() for i in self.instruments)})


class IdeaRecord(BaseModel):
    """One idea, from any source, written down before any return is looked at."""

    model_config = _FROZEN
    schema_version: Literal["rfa/idea-discovery/1"] = CONTRACT_VERSION
    idea_id: str
    name: str = Field(min_length=3, max_length=160)
    direction: Direction
    origins: tuple[Origin, ...] = Field(min_length=1, max_length=10)
    claim: Claim
    recipe: Recipe
    who_pays: str = Field(min_length=3, max_length=600)
    proposed_by: Literal["human", "llm", "hybrid"]
    proposed_at: str
    tries_needed: int = Field(default=1, ge=1, le=20)
    # The idea is well known, so it was partly picked because it kept working.
    # That cannot be removed; it is carried to the verdict as a note.
    famous: bool = False
    notes: tuple[str, ...] = Field(default=(), max_length=20)
    # None = not stated, () = no model was used.
    models: tuple[PretrainedModel, ...] | None = Field(default=None, max_length=10)

    @model_validator(mode="after")
    def _check(self):
        _slug(self.idea_id, "idea_id")
        at = _iso(self.proposed_at, "proposed_at")
        for o in self.origins:
            if date.fromisoformat(o.version_date) > at:
                raise ValueError("an origin is dated after the idea was written down")
        if self.proposed_by == "llm" and all(o.kind == "ai_proposal" for o in self.origins):
            raise ValueError("an idea an AI proposes must rest on at least one other source")
        return self

    def origin_keys(self) -> frozenset[str]:
        return frozenset().union(*(o.keys() for o in self.origins))

    def first_public(self) -> date:
        """The earliest public date: how long others have had to trade it away."""
        return min(date.fromisoformat(o.first_public_at) for o in self.origins)

    def clean_from(self) -> date:
        """The start of usable evidence: the latest clean date of any origin or model.

        ``NEVER`` when a model behind the signal has an unknown training cutoff.
        """
        origins = max(o.clean_from() for o in self.origins)
        return max(origins, models_clean_from(self.models) or origins)

    def to_ref(self, *, retrieved_at: str) -> PaperRef:
        """The first origin as the record the test pipeline already takes.

        Later results we have seen count as part of the source's own sample, so
        the pipeline's existing hold-out rule keeps them out of the evidence.
        """
        o = self.origins[0]
        if o.content_sha256 is None:
            raise ValueError("the text that was read must be saved and hashed before a test")
        if o.terms in ("forbidden", "unclear"):
            raise ValueError("the source's terms do not clearly allow this use")
        if self.clean_from() == NEVER:
            raise ValueError("a model behind the signal has an unknown training cutoff, "
                             "so no period is clean")
        return PaperRef(
            source=o.kind, paper_id=self.idea_id, version=o.version_date, title=o.title,
            published_at=f"{o.version_date}T00:00:00+00:00", retrieved_at=retrieved_at,
            sample_end=self.clean_from().isoformat(), content_sha256=o.content_sha256)


class TryRecord(BaseModel):
    """One version of a strategy whose returns somebody has seen."""

    model_config = _FROZEN
    schema_version: Literal["rfa/idea-discovery/1"] = CONTRACT_VERSION
    try_id: str
    tried_at: str
    source_id: str
    direction: Direction
    recipe: Recipe
    # A quick look counts as much as a full run.
    seen_in: Literal["pipeline_run", "quick_look", "ai_run"]
    idea_id: str | None = None
    # Set when a registered candidate already spent this try.
    candidate_id: str | None = None
    net_sharpe: float | None = None  # annualized, after costs, for the reader
    n_days: int | None = Field(default=None, ge=1)
    result: str = Field(default="", max_length=300)

    @model_validator(mode="after")
    def _check(self):
        _slug(self.try_id, "try_id")
        _slug(self.source_id, "source_id")
        _iso(self.tried_at, "tried_at")
        return self


class IdeaBatch(BaseModel):
    """A file of ideas to screen together, and what data is held to test them."""

    model_config = _FROZEN
    schema_version: Literal["rfa/idea-discovery/1"] = CONTRACT_VERSION
    batch_id: str
    asof: str
    available_data: tuple[str, ...] = Field(max_length=100)
    ideas: tuple[IdeaRecord, ...] = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def _check(self):
        _slug(self.batch_id, "batch_id")
        _iso(self.asof, "asof")
        if unknown := sorted(set(self.available_data) - set(DATASETS)):
            raise ValueError(f"unknown available_data: {unknown}")
        return self


class TryArchive(BaseModel):
    """Tries made before the ledger recorded them, kept as a file."""

    model_config = _FROZEN
    schema_version: Literal["rfa/idea-discovery/1"] = CONTRACT_VERSION
    note: str = Field(default="", max_length=2000)
    tries: tuple[TryRecord, ...] = Field(max_length=5000)
