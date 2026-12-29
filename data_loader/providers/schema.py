"""Provider-neutral data model for every dataset the analyst core consumes.

The public repository owns *shapes*, never *data*. A dataset is described by a
:class:`DatasetDescriptor`; a provider publishes it as a sequence of immutable
:class:`Snapshot` objects, each carrying a :class:`SnapshotManifest` (identity,
knowledge time, collection window, completeness and provenance) plus typed
records. Record shapes reuse the canonical models that the core already
validates against, so there is one implementation per record type:

* ``news_event``  -> :class:`data_loader.news.NewsEvent`
* ``observation`` -> :class:`data_loader.vintages.VintageValue`
* ``price_bar``, ``implied_probability``, ``holding_position``,
  ``source_profile`` -> models defined in this module for the belief-game,
  causal-graph and allocation research

Point-in-time rule: a record is knowable only from its snapshot's
``generated_at``. ``published_at`` says when the world produced the fact;
``generated_at`` says when *this pipeline* could have seen it.
"""

from __future__ import annotations

import math
import re
from datetime import UTC, date, datetime
from enum import Enum
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    field_validator,
    model_validator,
)

from data_loader.news import NewsEvent
from data_loader.vintages import VintageValue

CONTRACT_VERSION = "rfa/data-contract/1"

_SLUG = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,127}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_UNKNOWN_LICENSES = {"", "unknown", "unverified"}


class RecordKind(str, Enum):
    """Record families a provider may publish."""

    NEWS_EVENT = "news_event"
    OBSERVATION = "observation"
    CONTENT_ITEM = "content_item"
    CLAIM = "claim"
    STANCE_OBSERVATION = "stance_observation"
    PRICE_BAR = "price_bar"
    IMPLIED_PROBABILITY = "implied_probability"
    HOLDING_POSITION = "holding_position"
    SOURCE_PROFILE = "source_profile"
    INSTRUMENT_PROFILE = "instrument_profile"


# Bump a kind's version only when its record model changes incompatibly.
RECORD_SCHEMA_VERSIONS: dict[RecordKind, int] = {
    RecordKind.NEWS_EVENT: 1,
    RecordKind.OBSERVATION: 1,
    RecordKind.CONTENT_ITEM: 1,
    RecordKind.CLAIM: 1,
    RecordKind.STANCE_OBSERVATION: 1,
    RecordKind.PRICE_BAR: 1,
    RecordKind.IMPLIED_PROBABILITY: 1,
    RecordKind.HOLDING_POSITION: 1,
    RecordKind.SOURCE_PROFILE: 1,
    RecordKind.INSTRUMENT_PROFILE: 1,
}


class Visibility(str, Enum):
    """Whether a dataset's records may appear in public artifacts."""

    PUBLIC = "public"
    PRIVATE = "private"


class SnapshotStatus(str, Enum):
    """Provider-neutral completeness of one snapshot."""

    COMPLETE = "complete"
    PARTIAL = "partial"
    EMPTY = "empty"


def _aware_utc(value: Any, field: str) -> Any:
    if value is None:
        return None
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"{field} must be an ISO-8601 timestamp") from exc
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ValueError(f"{field} requires an explicit UTC offset")
    return value.astimezone(UTC)


def _slug(value: str, field: str) -> str:
    if not isinstance(value, str) or not _SLUG.fullmatch(value):
        raise ValueError(
            f"{field} must be a lowercase slug (a-z, 0-9, '.', '_', '-'), "
            "at most 128 characters"
        )
    return value



class ClaimPolarity(str, Enum):
    ASSERTED = "asserted"
    NEGATED = "negated"
    UNCERTAIN = "uncertain"


class Stance(str, Enum):
    ENDORSES = "endorses"
    REJECTS = "rejects"
    NEUTRAL = "neutral"
    UNCLEAR = "unclear"


class ContentItem(BaseModel):
    """One immutable source-content revision with separate knowledge clocks."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    content_id: str = Field(min_length=1, max_length=256)
    revision_id: str = Field(min_length=1, max_length=256)
    source_id: str
    origin_id: str = Field(min_length=1, max_length=256)
    published_at: datetime
    available_at: datetime
    fetched_at: datetime
    ingested_at: datetime | None = None
    content_sha256: str
    text: str = Field(min_length=1, max_length=100_000)
    language: str = "und"
    canonical_url: str | None = None
    parent_content_id: str | None = None
    quoted_content_id: str | None = None
    reposted_from_content_id: str | None = None
    supersedes_revision_id: str | None = None
    license_id: str = "unknown"
    visibility: Visibility = Visibility.PRIVATE
    redistribution_allowed: bool = False
    attribution_required: bool = True
    retention_until: datetime | None = None

    @field_validator("source_id")
    @classmethod
    def _source_slug(cls, value):
        return _slug(value, "source_id")

    @field_validator(
        "published_at", "available_at", "fetched_at", "ingested_at",
        "retention_until", mode="before"
    )
    @classmethod
    def _timestamps(cls, value, info):
        return _aware_utc(value, info.field_name)

    @field_validator("content_sha256")
    @classmethod
    def _digest(cls, value):
        if not _SHA256.fullmatch(value):
            raise ValueError("content_sha256 must be a lowercase SHA-256 digest")
        return value

    @model_validator(mode="after")
    def _consistent(self):
        if self.available_at < self.published_at:
            raise ValueError("available_at cannot precede published_at")
        if self.fetched_at < self.available_at:
            raise ValueError("fetched_at cannot precede first available time")
        if self.ingested_at is not None and self.ingested_at < self.fetched_at:
            raise ValueError("ingested_at cannot precede fetched_at")
        if self.retention_until is not None and self.retention_until < self.available_at:
            raise ValueError("retention_until cannot precede available_at")
        if self.redistribution_allowed:
            if self.visibility is Visibility.PRIVATE:
                raise ValueError("private content cannot be redistributable")
            if self.license_id.strip().lower() in _UNKNOWN_LICENSES:
                raise ValueError("redistribution requires a known license_id")
        if self.content_id in {
            self.parent_content_id, self.quoted_content_id,
            self.reposted_from_content_id,
        }:
            raise ValueError("content relationships cannot point to the same content")
        if self.supersedes_revision_id == self.revision_id:
            raise ValueError("a revision cannot supersede itself")
        return self

    @property
    def first_usable_at(self) -> datetime:
        clocks = [self.available_at, self.fetched_at]
        if self.ingested_at is not None:
            clocks.append(self.ingested_at)
        return max(clocks)

    @property
    def point_in_time_eligible(self) -> bool:
        return self.license_id.strip().lower() not in _UNKNOWN_LICENSES

    @property
    def public_export_eligible(self) -> bool:
        return (
            self.visibility is Visibility.PUBLIC
            and self.redistribution_allowed
            and self.license_id.strip().lower() not in _UNKNOWN_LICENSES
        )


class Claim(BaseModel):
    """A typed proposition extracted from one immutable content revision."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    claim_id: str = Field(min_length=1, max_length=256)
    content_id: str = Field(min_length=1, max_length=256)
    content_revision_id: str = Field(min_length=1, max_length=256)
    source_id: str
    origin_id: str = Field(min_length=1, max_length=256)
    subject: str = Field(min_length=1, max_length=512)
    predicate: str = Field(min_length=1, max_length=512)
    object: str = Field(min_length=1, max_length=2048)
    polarity: ClaimPolarity
    observed_at: datetime
    extractor_version: str = Field(min_length=1, max_length=128)
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("source_id")
    @classmethod
    def _source_slug(cls, value):
        return _slug(value, "source_id")

    @field_validator("observed_at", mode="before")
    @classmethod
    def _timestamp(cls, value):
        return _aware_utc(value, "observed_at")


class StanceObservation(BaseModel):
    """A versioned source stance on a claim; not an audience-demographic proxy."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    stance_id: str = Field(min_length=1, max_length=256)
    claim_id: str = Field(min_length=1, max_length=256)
    content_id: str = Field(min_length=1, max_length=256)
    content_revision_id: str = Field(min_length=1, max_length=256)
    source_id: str
    origin_id: str = Field(min_length=1, max_length=256)
    stance: Stance
    observed_at: datetime
    method_version: str = Field(min_length=1, max_length=128)
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("source_id")
    @classmethod
    def _source_slug(cls, value):
        return _slug(value, "source_id")

    @field_validator("observed_at", mode="before")
    @classmethod
    def _timestamp(cls, value):
        return _aware_utc(value, "observed_at")


# -- market, holdings and source-prior records ----------------------------------
#
# Shapes the belief-game, causal-graph and allocation research consumes. The
# repository defines them; providers own and deliver the data.

_INSTRUMENT = re.compile(r"^[A-Z0-9][A-Z0-9.=^_-]{0,31}$")
_CURRENCY = re.compile(r"^[A-Z]{3}$")


def _instrument(value: str, field: str) -> str:
    if not isinstance(value, str) or not _INSTRUMENT.fullmatch(value):
        raise ValueError(
            f"{field} must be an upper-case instrument symbol "
            "(A-Z, 0-9, '.', '=', '^', '_', '-'), at most 32 characters"
        )
    return value


def _currency(value: str) -> str:
    if not isinstance(value, str) or not _CURRENCY.fullmatch(value):
        raise ValueError("currency must be a three-letter upper-case ISO 4217 code")
    return value


def _finite(value: float | None, field: str) -> float | None:
    if value is not None and not math.isfinite(value):
        raise ValueError(f"{field} must be finite")
    return value


class PriceAdjustment(str, Enum):
    RAW = "raw"
    SPLIT_ADJUSTED = "split_adjusted"
    TOTAL_RETURN = "total_return"


class PriceBar(BaseModel):
    """One trading session's prices for one instrument, with knowledge clocks.

    ``session_close_at`` is when the session ended, ``published_at`` when the
    vendor made the bar available, ``fetched_at`` when the provider saw it. A
    decision may use the bar only from :attr:`first_usable_at`.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    instrument_id: str
    source_id: str
    session_date: date
    session_close_at: datetime
    published_at: datetime
    fetched_at: datetime
    close: float = Field(gt=0)
    open: float | None = Field(default=None, gt=0)
    high: float | None = Field(default=None, gt=0)
    low: float | None = Field(default=None, gt=0)
    volume: float | None = Field(default=None, ge=0)
    currency: str = "USD"
    adjustment: PriceAdjustment = PriceAdjustment.RAW
    revision_ref: str = Field(min_length=1, max_length=256)

    @field_validator("instrument_id")
    @classmethod
    def _symbol(cls, value):
        return _instrument(value, "instrument_id")

    @field_validator("source_id")
    @classmethod
    def _source_slug(cls, value):
        return _slug(value, "source_id")

    @field_validator("currency")
    @classmethod
    def _ccy(cls, value):
        return _currency(value)

    @field_validator("session_close_at", "published_at", "fetched_at", mode="before")
    @classmethod
    def _timestamps(cls, value, info):
        return _aware_utc(value, info.field_name)

    @field_validator("close", "open", "high", "low", "volume")
    @classmethod
    def _finite_numbers(cls, value, info):
        return _finite(value, info.field_name)

    @model_validator(mode="after")
    def _consistent(self):
        if self.session_close_at.date() < self.session_date:
            raise ValueError("session_close_at is before the session date")
        if self.published_at < self.session_close_at:
            raise ValueError("a bar cannot be published before its session closes")
        if self.fetched_at < self.published_at:
            raise ValueError("fetched_at cannot precede published_at")
        if self.high is not None and self.low is not None:
            if self.high < self.low:
                raise ValueError("high is below low")
            for name in ("open", "close"):
                px = getattr(self, name)
                if px is not None and not self.low <= px <= self.high:
                    raise ValueError(f"{name} lies outside the low-high range")
        return self

    @property
    def first_usable_at(self) -> datetime:
        return max(self.published_at, self.fetched_at)


class ImpliedMapping(str, Enum):
    EXACT = "exact"  # the market resolves on the hypothesis's own rule and window
    PROXY = "proxy"  # a related market; the gap test treats it as weaker


class ImpliedMethod(str, Enum):
    MID = "mid"
    LAST = "last"
    SETTLEMENT = "settlement"
    MODEL = "model"  # e.g. derived from futures or options; needs a note


class ImpliedProbability(BaseModel):
    """A market-implied probability (Pi) for one registered hypothesis."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    hypothesis_id: str
    source_id: str
    market_id: str = Field(min_length=1, max_length=256)
    outcome: str = Field(min_length=1, max_length=128)
    mapping: ImpliedMapping
    method: ImpliedMethod
    probability: float = Field(ge=0, le=1)
    bid: float | None = Field(default=None, ge=0, le=1)
    ask: float | None = Field(default=None, ge=0, le=1)
    volume: float | None = Field(default=None, ge=0)
    open_interest: float | None = Field(default=None, ge=0)
    quoted_at: datetime
    fetched_at: datetime
    method_note: str = Field(default="", max_length=1000)
    revision_ref: str = Field(min_length=1, max_length=256)

    @field_validator("hypothesis_id", "source_id")
    @classmethod
    def _ids(cls, value, info):
        return _slug(value, info.field_name)

    @field_validator("quoted_at", "fetched_at", mode="before")
    @classmethod
    def _timestamps(cls, value, info):
        return _aware_utc(value, info.field_name)

    @field_validator("probability", "bid", "ask", "volume", "open_interest")
    @classmethod
    def _finite_numbers(cls, value, info):
        return _finite(value, info.field_name)

    @model_validator(mode="after")
    def _consistent(self):
        if self.fetched_at < self.quoted_at:
            raise ValueError("fetched_at cannot precede quoted_at")
        if self.bid is not None and self.ask is not None:
            if self.bid > self.ask:
                raise ValueError("bid is above ask")
            if self.method is ImpliedMethod.MID and not (
                self.bid <= self.probability <= self.ask
            ):
                raise ValueError("a mid probability must lie between bid and ask")
        if self.method is ImpliedMethod.MID and (self.bid is None or self.ask is None):
            raise ValueError("a mid probability needs both bid and ask")
        needs_note = self.mapping is ImpliedMapping.PROXY or self.method is ImpliedMethod.MODEL
        if needs_note and not self.method_note.strip():
            raise ValueError("a proxy mapping or model method needs a method_note")
        return self

    @property
    def first_usable_at(self) -> datetime:
        return self.fetched_at


class HoldingPosition(BaseModel):
    """One position in one account at a valuation time.

    Holdings are always private: a dataset of this kind can never be public or
    redistributable (enforced by :class:`DatasetDescriptor`).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    account_id: str
    instrument_id: str
    quantity: float
    market_value: float | None = None
    currency: str = "USD"
    valued_at: datetime
    fetched_at: datetime
    synthetic: StrictBool = False
    revision_ref: str = Field(min_length=1, max_length=256)

    @field_validator("account_id")
    @classmethod
    def _account(cls, value):
        return _slug(value, "account_id")

    @field_validator("instrument_id")
    @classmethod
    def _symbol(cls, value):
        return _instrument(value, "instrument_id")

    @field_validator("currency")
    @classmethod
    def _ccy(cls, value):
        return _currency(value)

    @field_validator("valued_at", "fetched_at", mode="before")
    @classmethod
    def _timestamps(cls, value, info):
        return _aware_utc(value, info.field_name)

    @field_validator("quantity", "market_value")
    @classmethod
    def _finite_numbers(cls, value, info):
        return _finite(value, info.field_name)

    @model_validator(mode="after")
    def _consistent(self):
        if self.fetched_at < self.valued_at:
            raise ValueError("fetched_at cannot precede valued_at")
        if self.market_value is not None and self.quantity == 0 and self.market_value != 0:
            raise ValueError("a zero quantity cannot carry a market value")
        return self


class SourceClass(str, Enum):
    OFFICIAL = "official"
    WIRE = "wire"
    MAJOR_OUTLET = "major_outlet"
    ANALYST = "analyst"
    INDIVIDUAL = "individual"
    ANONYMOUS = "anonymous"


class SourceProfile(BaseModel):
    """A source's class and the starting weight a person set for it.

    This is the prior only. Learned weights are research output, refit inside
    training folds, and never written back into a profile.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: str
    source_class: SourceClass
    prior_weight: float = Field(gt=0, le=1)
    topic: str | None = None
    valid_from: datetime
    set_by: str = Field(min_length=1, max_length=128)
    note: str = Field(default="", max_length=1000)

    @field_validator("source_id")
    @classmethod
    def _source_slug(cls, value):
        return _slug(value, "source_id")

    @field_validator("topic")
    @classmethod
    def _topic_slug(cls, value):
        return None if value is None else _slug(value, "topic")

    @field_validator("valid_from", mode="before")
    @classmethod
    def _timestamp(cls, value):
        return _aware_utc(value, "valid_from")

    @field_validator("prior_weight")
    @classmethod
    def _finite_weight(cls, value):
        return _finite(value, "prior_weight")


class AssetFamily(str, Enum):
    EQUITY = "equity"
    FIXED_INCOME = "fixed_income"
    CASH = "cash"
    FX = "fx"
    COMMODITY = "commodity"
    REAL_ASSET = "real_asset"
    ALTERNATIVE = "alternative"
    DIGITAL_ASSET = "digital_asset"
    DERIVATIVE = "derivative"


class Eligibility(str, Enum):
    """How far an instrument may go. Each level includes the ones before it.

    ``research``: analysis only; its prices or exposures are not good enough to size a
    position. ``portfolio``: valuation and risk are good enough for allocation. ``implementation``:
    tradability, costs and custody are known well enough for a trade proposal.
    """

    RESEARCH = "research"
    PORTFOLIO = "portfolio"
    IMPLEMENTATION = "implementation"


class ValuationCalendar(str, Enum):
    EXCHANGE_DAYS = "exchange_days"  # valued on its venue's trading days
    EVERY_DAY = "every_day"  # trades and is valued every calendar day (crypto)
    PERIODIC = "periodic"  # valued at intervals (private funds, property)


class Liquidity(str, Enum):
    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"
    QUARTERLY_OR_LONGER = "quarterly_or_longer"
    LOCKED = "locked"


class InstrumentProfile(BaseModel):
    """What an instrument is and how far it may go: research, allocation or a trade proposal.

    One common shape for every asset family (typed extensions can come later). A level below
    ``implementation`` must say why, so a missing price or an unknown cost stays visible
    instead of quietly becoming a precise input.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    instrument_id: str
    asset_family: AssetFamily
    instrument_type: str = Field(min_length=1, max_length=64)
    currency: str = "USD"
    valuation_calendar: ValuationCalendar
    liquidity: Liquidity
    eligibility: Eligibility
    eligibility_reason: str = Field(default="", max_length=1000)
    valid_from: datetime
    set_by: str = Field(min_length=1, max_length=128)

    @field_validator("instrument_id")
    @classmethod
    def _symbol(cls, value):
        return _instrument(value, "instrument_id")

    @field_validator("instrument_type")
    @classmethod
    def _type_slug(cls, value):
        return _slug(value, "instrument_type")

    @field_validator("currency")
    @classmethod
    def _ccy(cls, value):
        return _currency(value)

    @field_validator("valid_from", mode="before")
    @classmethod
    def _timestamp(cls, value):
        return _aware_utc(value, "valid_from")

    @model_validator(mode="after")
    def _consistent(self):
        if self.eligibility is not Eligibility.IMPLEMENTATION and not self.eligibility_reason.strip():
            raise ValueError("an instrument below implementation level must say why")
        if self.eligibility is Eligibility.IMPLEMENTATION and self.liquidity is not Liquidity.DAILY:
            raise ValueError("only a daily-liquid instrument can receive trade proposals")
        if self.asset_family is AssetFamily.DERIVATIVE and self.eligibility is not Eligibility.RESEARCH:
            raise ValueError("derivatives are research-only until their exposures are modelled")
        if self.liquidity is Liquidity.LOCKED and self.eligibility is not Eligibility.RESEARCH:
            raise ValueError("a locked instrument can't be valued or sold, so it is research-only")
        return self


RECORD_MODELS: dict[RecordKind, type[BaseModel]] = {
    RecordKind.NEWS_EVENT: NewsEvent,
    RecordKind.OBSERVATION: VintageValue,
    RecordKind.CONTENT_ITEM: ContentItem,
    RecordKind.CLAIM: Claim,
    RecordKind.STANCE_OBSERVATION: StanceObservation,
    RecordKind.PRICE_BAR: PriceBar,
    RecordKind.IMPLIED_PROBABILITY: ImpliedProbability,
    RecordKind.HOLDING_POSITION: HoldingPosition,
    RecordKind.SOURCE_PROFILE: SourceProfile,
    RecordKind.INSTRUMENT_PROFILE: InstrumentProfile,
}


def validate_research_graph(content_items, claims, stances) -> None:
    """Validate cross-dataset references and revision lineage for a PIT cohort."""
    revisions = {}
    latest_content_ids = set()
    source_origin_by_content = {}
    for item in content_items:
        if item.revision_id in revisions:
            raise ValueError(f"duplicate content revision {item.revision_id!r}")
        prior_identity = source_origin_by_content.get(item.content_id)
        identity = (item.source_id, item.origin_id)
        if prior_identity is not None and prior_identity != identity:
            raise ValueError("content revisions must preserve source and origin identity")
        source_origin_by_content[item.content_id] = identity
        revisions[item.revision_id] = item
        latest_content_ids.add(item.content_id)

    for item in content_items:
        for relation in (
            item.parent_content_id, item.quoted_content_id,
            item.reposted_from_content_id,
        ):
            if relation is not None and relation not in latest_content_ids:
                raise ValueError(f"unknown related content {relation!r}")
        if item.reposted_from_content_id is not None:
            origin = next(
                candidate.origin_id for candidate in content_items
                if candidate.content_id == item.reposted_from_content_id
            )
            if origin != item.origin_id:
                raise ValueError("repost must retain the original information origin")
        if item.supersedes_revision_id is not None:
            prior = revisions.get(item.supersedes_revision_id)
            if (
                prior is None
                or prior.content_id != item.content_id
                or prior.available_at >= item.available_at
            ):
                raise ValueError(
                    "superseded revision must be earlier and belong to the same content"
                )

    claim_by_id = {}
    for claim in claims:
        if claim.claim_id in claim_by_id:
            raise ValueError(f"duplicate claim {claim.claim_id!r}")
        claim_by_id[claim.claim_id] = claim
        item = revisions.get(claim.content_revision_id)
        if item is None or item.content_id != claim.content_id:
            raise ValueError("claim references an unknown content revision")
        if claim.source_id != item.source_id or claim.origin_id != item.origin_id:
            raise ValueError("claim source/origin must match its content revision")
        if claim.observed_at < item.first_usable_at:
            raise ValueError("claim cannot be observed before its content was usable")

    stance_ids = set()
    for stance in stances:
        if stance.stance_id in stance_ids:
            raise ValueError(f"duplicate stance {stance.stance_id!r}")
        stance_ids.add(stance.stance_id)
        claim = claim_by_id.get(stance.claim_id)
        if claim is None:
            raise ValueError("stance references an unknown claim")
        if (
            stance.content_id != claim.content_id
            or stance.content_revision_id != claim.content_revision_id
            or stance.source_id != claim.source_id
            or stance.origin_id != claim.origin_id
        ):
            raise ValueError("stance provenance must match its claim and content")
        if stance.observed_at < claim.observed_at:
            raise ValueError("stance cannot be observed before its claim")


def select_content_asof(snapshots, asof: datetime | str) -> list[ContentItem]:
    """Select the latest immutable content revision actually usable at a cutoff.

    Snapshot generation and RFA ingestion are both knowledge clocks. A
    correction fetched or ingested after the cutoff cannot replace the earlier
    revision in a historical replay. Inputs are complete content-item
    snapshots selected from the same provider cohort.
    """
    cutoff = _aware_utc(asof, "asof")
    selected: dict[str, tuple[datetime, ContentItem]] = {}
    seen_revisions: dict[str, ContentItem] = {}
    for snapshot in snapshots:
        if snapshot.descriptor.record_kind is not RecordKind.CONTENT_ITEM:
            raise ValueError("content as-of selection requires content-item snapshots")
        manifest_time = snapshot.manifest.generated_at
        if manifest_time > cutoff:
            continue
        for item in snapshot.records:
            if not isinstance(item, ContentItem):
                raise TypeError("content snapshot contains a non-content record")
            previous = seen_revisions.get(item.revision_id)
            if previous is not None and previous != item:
                raise ValueError("same content revision has conflicting payloads")
            seen_revisions[item.revision_id] = item
            if not item.point_in_time_eligible:
                continue
            if item.retention_until is not None and cutoff > item.retention_until:
                continue
            usable_at = max(manifest_time, item.first_usable_at)
            if usable_at > cutoff:
                continue
            current = selected.get(item.content_id)
            if current is None or usable_at > current[0]:
                selected[item.content_id] = (usable_at, item)
            elif usable_at == current[0] and item.revision_id != current[1].revision_id:
                raise ValueError("ambiguous content revisions share the same first-usable time")
    return [entry[1] for _, entry in sorted(selected.items())]


class DatasetDescriptor(BaseModel):
    """Static description of one dataset a provider serves."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    contract_version: str = CONTRACT_VERSION
    provider_id: str
    dataset_id: str
    record_kind: RecordKind
    record_schema_version: int = Field(ge=1)
    title: str = Field(min_length=1)
    description: str = ""
    visibility: Visibility = Visibility.PRIVATE
    license_id: str = "unknown"
    redistribution_allowed: bool = False
    cadence: str = ""  # free text, e.g. "daily ~08:30 UTC"

    @field_validator("provider_id", "dataset_id")
    @classmethod
    def _ids_are_slugs(cls, value, info):
        return _slug(value, info.field_name)

    @model_validator(mode="after")
    def _consistent(self):
        if self.contract_version != CONTRACT_VERSION:
            raise ValueError(
                f"unsupported contract version {self.contract_version!r}; "
                f"expected {CONTRACT_VERSION!r}"
            )
        expected = RECORD_SCHEMA_VERSIONS[self.record_kind]
        if self.record_schema_version != expected:
            raise ValueError(
                f"{self.record_kind.value} record schema version "
                f"{self.record_schema_version} is not supported (expected {expected})"
            )
        if self.redistribution_allowed:
            if self.visibility is Visibility.PRIVATE:
                raise ValueError("a private dataset cannot be redistributable")
            if self.license_id.strip().lower() in _UNKNOWN_LICENSES:
                raise ValueError("redistribution requires a known license_id")
        if self.record_kind is RecordKind.HOLDING_POSITION and (
            self.visibility is not Visibility.PRIVATE
        ):
            raise ValueError("holdings datasets must be private")
        return self

    @property
    def record_model(self) -> type[BaseModel]:
        return RECORD_MODELS[self.record_kind]


class ScoringMethod(str, Enum):
    """Who or what gave a snapshot's news stories their scores."""

    RULE = "rule"  # a fixed formula or word list; it can't know what happened next
    MODEL = "model"  # an LLM or another pretrained model
    PERSON = "person"


class NewsScorer(BaseModel):
    """What scored the stories of one snapshot (sentiment, severity, ...).

    A model that scores an old story may already know what the market did after
    it. ``training_cutoff`` is the last day of anything the scorer could have
    learned from. Leave it out when it is not known, and also when the model
    could read later pages while it scored.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    method: ScoringMethod
    name: str = Field(min_length=1, max_length=120)
    version: str = Field(default="unknown", min_length=1, max_length=120)
    training_cutoff: date | None = None

    @model_validator(mode="after")
    def _consistent(self):
        if self.training_cutoff is not None:
            if self.method is not ScoringMethod.MODEL:
                raise ValueError("only a model has a training cutoff")
            if self.version.strip().lower() in {"unknown", "latest"}:
                raise ValueError("a training cutoff belongs to one exact version; name it")
        return self


class SnapshotManifest(BaseModel):
    """Identity, knowledge time and provenance of one immutable snapshot."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider_id: str
    dataset_id: str
    snapshot_id: str = Field(min_length=1, max_length=256)
    generated_at: datetime
    window_start: datetime | None = None
    window_end: datetime | None = None
    status: SnapshotStatus
    native_status: str = ""
    record_count: int = Field(ge=0)
    content_sha256: str
    source_revision: str | None = None  # e.g. the provider repo's commit
    supersedes: tuple[str, ...] = ()
    source_status: dict[str, Any] = Field(default_factory=dict)
    limitations: tuple[str, ...] = ()
    # True when the snapshot was collected after the fact for a past window.
    # Its generated_at stays the real collection time; consumers decide what
    # knowledge time to give its records and must label what they derive.
    backfill: StrictBool = False
    # Which of the provider's sources collected this. Two snapshots of one
    # window replace each other only when it is the same (or neither says).
    producer: str | None = Field(default=None, min_length=1, max_length=128)
    # What scored the stories, for news. None = nobody said.
    scorer: NewsScorer | None = None

    @field_validator("provider_id", "dataset_id")
    @classmethod
    def _ids_are_slugs(cls, value, info):
        return _slug(value, info.field_name)

    @field_validator("generated_at", "window_start", "window_end", mode="before")
    @classmethod
    def _timestamps(cls, value, info):
        return _aware_utc(value, info.field_name)

    @field_validator("content_sha256")
    @classmethod
    def _digest(cls, value):
        if not _SHA256.fullmatch(value):
            raise ValueError("content_sha256 must be a lowercase SHA-256 digest")
        return value

    @model_validator(mode="after")
    def _consistent(self):
        if (self.window_start is None) != (self.window_end is None):
            raise ValueError("window_start and window_end must be given together")
        if self.window_start is not None:
            if self.window_start > self.window_end:
                raise ValueError("window_start is after window_end")
            if self.window_end > self.generated_at:
                raise ValueError(
                    "a snapshot cannot cover a window that closes after it was generated"
                )
        if (self.status is SnapshotStatus.EMPTY) != (self.record_count == 0):
            raise ValueError("status 'empty' must match a record_count of zero")
        if self.snapshot_id in self.supersedes:
            raise ValueError("a snapshot cannot supersede itself")
        return self

    @property
    def window(self) -> tuple[datetime, datetime] | None:
        if self.window_start is None:
            return None
        return (self.window_start, self.window_end)

    def scored_after_the_fact(self, *, published_at: datetime, counts_from: datetime) -> bool:
        """A model scored the story later than the moment it is made to count from.

        A story used only from its delivery on is fine whoever scored it: the
        scorer can't have known what came after. A rule or a person is not
        marked, and neither is a model trained before the story came out.
        """
        s = self.scorer
        if s is None or s.method is not ScoringMethod.MODEL or self.generated_at <= counts_from:
            return False
        return s.training_cutoff is None or published_at.date() <= s.training_cutoff


class Snapshot(BaseModel):
    """A manifest plus its typed records, validated together."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    descriptor: DatasetDescriptor
    manifest: SnapshotManifest
    records: tuple[BaseModel, ...]

    @model_validator(mode="after")
    def _consistent(self):
        d, m = self.descriptor, self.manifest
        if (d.provider_id, d.dataset_id) != (m.provider_id, m.dataset_id):
            raise ValueError("snapshot manifest belongs to a different dataset")
        if len(self.records) != m.record_count:
            raise ValueError(
                f"manifest declares {m.record_count} records, snapshot has "
                f"{len(self.records)}"
            )
        model = d.record_model
        for i, record in enumerate(self.records):
            if type(record) is not model:
                raise ValueError(
                    f"record {i} is {type(record).__name__}, expected {model.__name__}"
                )
            available_at = getattr(record, "available_at", None)
            if available_at is not None and available_at > m.generated_at:
                raise ValueError(
                    f"record {i} was first available after its snapshot was generated"
                )
            known_at = getattr(record, "fetched_at", None)
            if known_at is not None and known_at > m.generated_at:
                raise ValueError(
                    f"record {i} was fetched after its snapshot was generated"
                )
            observed_at = getattr(record, "observed_at", None)
            if observed_at is not None and observed_at > m.generated_at:
                raise ValueError(
                    f"record {i} was observed after its snapshot was generated"
                )
            published = getattr(record, "published_at", None)
            if (
                published is not None
                and m.window is not None
                and d.record_kind is RecordKind.NEWS_EVENT
                and not (m.window_start <= published <= m.window_end)
            ):
                raise ValueError(
                    f"record {i} was published outside the snapshot window"
                )
        return self


def export_json_schemas() -> dict[str, dict[str, Any]]:
    """JSON Schemas for non-Python providers, keyed by file name."""
    schemas: dict[str, dict[str, Any]] = {
        "dataset-descriptor.schema.json": DatasetDescriptor.model_json_schema(),
        "snapshot-manifest.schema.json": SnapshotManifest.model_json_schema(),
    }
    for kind, model in RECORD_MODELS.items():
        version = RECORD_SCHEMA_VERSIONS[kind]
        name = f"record-{kind.value.replace('_', '-')}.v{version}.schema.json"
        schemas[name] = model.model_json_schema(mode="validation")
    for name, schema in schemas.items():
        schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
        schema["$id"] = f"rfa/data-contract/1/{name}"
    return schemas
