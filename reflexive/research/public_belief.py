"""Phase 1 of the public-belief track (#101, #107): a point-in-time news belief series.

For one hypothesis H this module turns the news archive into a series of
public-belief readings B(H, t), each computed only from content that was
usable at decision time t:

1. ``news_to_content`` maps an archived :class:`NewsEvent` onto the research
   graph's :class:`ContentItem`, keeping publication and availability clocks
   apart. An unattested vendor availability time is not trusted; the item is
   usable from when it was fetched.
2. ``RuleStanceMethod`` is a deterministic, versioned stance method. It reads
   the event's market-impact framing and reliability and emits a
   :class:`Claim` and a :class:`StanceObservation` for each hypothesis the
   item is relevant to. "unclear" is kept as its own label: it never becomes
   "neutral" and never moves belief, but it is counted as missingness.
3. ``belief_series`` groups usable items by information origin, so reposts
   and syndicated copies of one story count once, and caps each origin's
   contribution with a concave function, so a burst from one origin cannot
   dominate. It reports the log-odds level and its change together with the
   effective number of independent origins, attention, disagreement, novelty
   and missingness.
4. ``cohen_kappa``, ``calibration`` and ``agreement_report`` measure the stance
   method against reference labels. Until blinded human labels exist the
   reference is *synthetic* (``synthetic_labels``) and every report built on
   it says so and is not eligible for any validation claim.

Phase 1 makes no prediction claim (decision record
RFA-PUBLIC-BELIEF-DECISIONS-1). The series is an observable to be tested in a
later, pre-registered phase against a frozen, independently reviewed cohort.
"""

from __future__ import annotations

import math
import random
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from data_loader.news import NewsEvent
from data_loader.provenance_lineage import canonical_sha256
from data_loader.providers.schema import (
    Claim,
    ClaimPolarity,
    ContentItem,
    Stance,
    StanceObservation,
    Visibility,
)

MAPPING_VERSION = "rfa-news-content-map/1"
STANCE_METHOD_VERSION = "rfa-rule-stance/1"
SERIES_VERSION = "rfa-belief-series/1"

STANCE_LABELS: tuple[str, ...] = tuple(s.value for s in Stance)
_UNKNOWN_LICENSES = {"", "unknown", "unverified"}
_SLUG_BAD = re.compile(r"[^a-z0-9_.-]+")
_WORD = re.compile(r"[a-z0-9]+(?:[.=-][a-z0-9]+)*")


def _aware(value: datetime, field: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ValueError(f"{field} must be timezone-aware")
    return value.astimezone(UTC)


def _source_slug(source: str) -> str:
    slug = _SLUG_BAD.sub("-", source.strip().lower()).strip("-.")
    if not slug or not slug[0].isalnum():
        slug = f"src-{slug}" if slug else "src-unknown"
    return slug[:128]


# -- 1. news archive -> research graph ----------------------------------------


def news_event_digest(event: NewsEvent) -> str:
    """Digest of the event's content, without the store-assigned id."""
    return canonical_sha256(event.model_dump(mode="json", exclude={"id"}))


def news_to_content(
    event: NewsEvent,
    *,
    origin_id: str | None = None,
    ingested_at: datetime | None = None,
    supersedes_revision_id: str | None = None,
    reposted_from_content_id: str | None = None,
) -> ContentItem:
    """Map one archived news event onto a content revision.

    ``origin_id`` names the information origin. Copies of one wire story, or
    reposts of it, share an origin and are clustered together; without one,
    each story is its own origin. The revision id is the source's revision
    identity when it has one, otherwise the content digest, so an edited story
    under the same ``dedup_key`` becomes a new revision of the same content.
    """
    digest = news_event_digest(event)
    content_id = f"news:{event.dedup_key}"[:256]
    rev = event.source_revision_id.strip()
    rev = digest[:16] if rev.lower() == "unversioned" else rev
    revision_id = f"{content_id}@{rev}"[:256]

    if event.vendor_first_available_attested and event.vendor_first_available_at:
        available_at = event.vendor_first_available_at
    else:
        # An unattested vendor clock is a claim, not evidence: usable on fetch.
        available_at = event.fetched_at
    available_at = max(available_at, event.published_at)
    fetched_at = max(event.fetched_at, available_at)
    if ingested_at is not None:
        ingested_at = max(_aware(ingested_at, "ingested_at"), fetched_at)

    licensed = event.license_id.strip().lower() not in _UNKNOWN_LICENSES
    shareable = bool(event.redistribution_allowed and licensed)
    text = event.headline if not event.summary else f"{event.headline}\n\n{event.summary}"
    return ContentItem(
        content_id=content_id,
        revision_id=revision_id,
        source_id=_source_slug(event.source),
        origin_id=(origin_id or content_id)[:256],
        published_at=event.published_at,
        available_at=available_at,
        fetched_at=fetched_at,
        ingested_at=ingested_at,
        content_sha256=digest,
        text=text[:100_000],
        canonical_url=event.url or None,
        reposted_from_content_id=reposted_from_content_id,
        supersedes_revision_id=supersedes_revision_id,
        license_id=event.license_id,
        visibility=Visibility.PUBLIC if shareable else Visibility.PRIVATE,
        redistribution_allowed=shareable,
        attribution_required=event.attribution_required,
    )


def news_revisions_to_content(
    events: Iterable[NewsEvent],
    *,
    origin_of=None,
    ingested_at: datetime | None = None,
) -> list[tuple[ContentItem, NewsEvent]]:
    """Map an archive of events, chaining edits of one story as revisions.

    Events sharing a ``dedup_key`` are revisions of one story; each later
    revision supersedes the one usable before it. ``origin_of(event)`` may
    name the information origin; an edit keeps its story's origin.
    """
    by_key: dict[str, list[NewsEvent]] = defaultdict(list)
    for ev in events:
        by_key[ev.dedup_key].append(ev)
    out: list[tuple[ContentItem, NewsEvent]] = []
    for key in sorted(by_key):
        chain = by_key[key]
        provisional = sorted(
            ((news_to_content(ev), ev) for ev in chain),
            key=lambda pair: (pair[0].available_at, pair[0].revision_id),
        )
        origin = origin_of(provisional[0][1]) if origin_of else None
        prior: str | None = None
        seen: set[str] = set()
        for item, ev in provisional:
            if item.revision_id in seen:
                continue  # an identical re-delivery is not a new revision
            seen.add(item.revision_id)
            mapped = news_to_content(
                ev, origin_id=origin, ingested_at=ingested_at,
                supersedes_revision_id=prior,
            )
            out.append((mapped, ev))
            prior = mapped.revision_id
    return out


# -- 2. deterministic, versioned stance ---------------------------------------


class TopicRule(BaseModel):
    """What makes a news item relevant to one hypothesis, and which way it points.

    ``direction`` is +1 when risk-on/bullish framing supports the hypothesis and
    -1 when risk-off/bearish framing does.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    hypothesis_id: str = Field(min_length=1, max_length=96)
    entities: frozenset[str] = frozenset()
    terms: tuple[str, ...] = ()
    direction: Literal[1, -1] = 1

    @field_validator("terms")
    @classmethod
    def _terms(cls, value):
        return tuple(sorted({t.strip().lower() for t in value if t.strip()}))

    @field_validator("entities")
    @classmethod
    def _entities(cls, value):
        return frozenset(e.strip().upper() for e in value if e.strip())

    def relevant(self, event: NewsEvent) -> bool:
        if self.entities & {e.strip().upper() for e in event.entities}:
            return True
        if not self.terms:
            return False
        words = set(_WORD.findall(f"{event.headline} {event.summary}".lower()))
        text = f" {event.headline} {event.summary} ".lower()
        return any(
            (t in words) if " " not in t else (f" {t} " in text) for t in self.terms
        )


@dataclass(frozen=True)
class RuleStanceMethod:
    """Stance from the event's market framing, gated by reliability.

    * relevance comes from the hypothesis' :class:`TopicRule`;
    * reliability below ``min_reliability`` is "unclear";
    * |framing| below ``neutral_band`` is "neutral";
    * |framing| between the neutral band and ``decisive`` is "unclear";
    * otherwise the sign of framing x direction gives endorses or rejects.
    """

    version: str = STANCE_METHOD_VERSION
    neutral_band: float = 0.10
    decisive: float = 0.30
    min_reliability: float = 0.40

    def __post_init__(self):
        if not 0.0 <= self.neutral_band <= self.decisive <= 1.0:
            raise ValueError("require 0 <= neutral_band <= decisive <= 1")
        if not 0.0 <= self.min_reliability <= 1.0:
            raise ValueError("min_reliability must be in [0, 1]")

    @property
    def params(self) -> dict:
        return {"version": self.version, "neutral_band": self.neutral_band,
                "decisive": self.decisive, "min_reliability": self.min_reliability}

    def label(self, event: NewsEvent, rule: TopicRule) -> Stance:
        if event.reliability < self.min_reliability:
            return Stance.UNCLEAR
        framing = event.sentiment * rule.direction
        if abs(framing) < self.neutral_band:
            return Stance.NEUTRAL
        if abs(framing) < self.decisive:
            return Stance.UNCLEAR
        return Stance.ENDORSES if framing > 0 else Stance.REJECTS

    def observe(
        self, item: ContentItem, event: NewsEvent, rule: TopicRule
    ) -> tuple[Claim, StanceObservation] | None:
        """The claim and stance this item carries on the hypothesis, if relevant."""
        if not rule.relevant(event):
            return None
        stance = self.label(event, rule)
        key = canonical_sha256(
            [item.revision_id, rule.hypothesis_id, rule.direction, self.params]
        )[:24]
        observed_at = item.first_usable_at
        claim = Claim(
            claim_id=f"claim:{key}",
            content_id=item.content_id,
            content_revision_id=item.revision_id,
            source_id=item.source_id,
            origin_id=item.origin_id,
            subject=rule.hypothesis_id,
            predicate="bears_on",
            object=event.headline[:2048],
            polarity=(
                ClaimPolarity.UNCERTAIN if stance is Stance.UNCLEAR
                else ClaimPolarity.ASSERTED
            ),
            observed_at=observed_at,
            extractor_version=self.version,
            confidence=round(float(event.reliability), 6),
        )
        confidence = 0.0 if stance is Stance.UNCLEAR else (
            min(1.0, abs(event.sentiment)) * float(event.reliability)
        )
        obs = StanceObservation(
            stance_id=f"stance:{key}",
            claim_id=claim.claim_id,
            content_id=item.content_id,
            content_revision_id=item.revision_id,
            source_id=item.source_id,
            origin_id=item.origin_id,
            stance=stance,
            observed_at=observed_at,
            method_version=self.version,
            confidence=round(confidence, 6),
        )
        return claim, obs


@dataclass(frozen=True)
class BeliefInput:
    """One stance on the hypothesis with the content revision it came from."""

    item: ContentItem
    stance: StanceObservation

    @property
    def usable_at(self) -> datetime:
        return max(self.item.first_usable_at, self.stance.observed_at)


def observe_archive(
    events: Iterable[NewsEvent],
    rule: TopicRule,
    *,
    method: RuleStanceMethod | None = None,
    origin_of=None,
    ingested_at: datetime | None = None,
) -> tuple[list[ContentItem], list[Claim], list[BeliefInput]]:
    """Map an archive and observe stances on one hypothesis."""
    method = method or RuleStanceMethod()
    items: list[ContentItem] = []
    claims: list[Claim] = []
    inputs: list[BeliefInput] = []
    for item, ev in news_revisions_to_content(
        events, origin_of=origin_of, ingested_at=ingested_at
    ):
        items.append(item)
        seen = method.observe(item, ev, rule)
        if seen is None:
            continue
        claims.append(seen[0])
        inputs.append(BeliefInput(item, seen[1]))
    return items, claims, inputs


# -- 3. the belief series ------------------------------------------------------


@dataclass(frozen=True)
class BeliefPoint:
    hypothesis_id: str
    asof: datetime
    log_odds: float
    change: float | None
    probability: float
    effective_origins: float
    origins: int
    attention: int
    disagreement: float
    novelty: float
    missingness: float
    unclear: int
    covered: bool
    inputs_sha256: str
    series_version: str = SERIES_VERSION

    def as_dict(self) -> dict:
        out = dict(self.__dict__)
        out["asof"] = self.asof.isoformat()
        return out


@dataclass(frozen=True)
class BeliefParams:
    """Aggregation settings; part of every point's digest."""

    half_life_hours: float = 72.0
    window_hours: float = 24.0
    origin_cap: float = 1.0
    prior_log_odds: float = 0.0

    def __post_init__(self):
        for name in ("half_life_hours", "window_hours", "origin_cap"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be positive and finite")
        if not math.isfinite(self.prior_log_odds):
            raise ValueError("prior_log_odds must be finite")


_SIGN = {Stance.ENDORSES: 1.0, Stance.REJECTS: -1.0, Stance.NEUTRAL: 0.0}


def _asof_view(inputs: Sequence[BeliefInput], asof: datetime) -> list[BeliefInput]:
    """Latest usable revision of each content item, as known at ``asof``."""
    latest: dict[str, BeliefInput] = {}
    for inp in inputs:
        if inp.usable_at > asof:
            continue
        cur = latest.get(inp.item.content_id)
        key = (inp.usable_at, inp.item.revision_id)
        if cur is None or key > (cur.usable_at, cur.item.revision_id):
            latest[inp.item.content_id] = inp
    return sorted(latest.values(), key=lambda i: (i.usable_at, i.item.content_id))


def belief_at(
    inputs: Sequence[BeliefInput],
    asof: datetime,
    *,
    params: BeliefParams | None = None,
    hypothesis_id: str | None = None,
    previous: float | None = None,
) -> BeliefPoint:
    """B(H, asof) from the inputs usable at ``asof``."""
    params = params or BeliefParams()
    asof = _aware(asof, "asof")
    view = _asof_view(inputs, asof)
    window_start = asof - timedelta(hours=params.window_hours)
    decay_rate = math.log(2.0) / (params.half_life_hours * 3600.0)

    raw: dict[str, float] = defaultdict(float)
    weight: dict[str, float] = defaultdict(float)
    first_seen: dict[str, datetime] = {}
    window_items = 0
    window_unclear = 0
    window_origins: set[str] = set()
    for inp in view:
        origin = inp.item.origin_id
        first_seen[origin] = min(first_seen.get(origin, inp.usable_at), inp.usable_at)
        in_window = inp.usable_at > window_start
        if in_window:
            window_items += 1
            window_origins.add(origin)
        if inp.stance.stance is Stance.UNCLEAR:
            window_unclear += in_window
            continue
        age = (asof - inp.usable_at).total_seconds()
        decay = math.exp(-decay_rate * age)
        weight[origin] += decay * max(inp.stance.confidence, 1e-12)
        raw[origin] += _SIGN[inp.stance.stance] * inp.stance.confidence * decay

    cap = params.origin_cap
    contrib = {o: cap * math.tanh(v / cap) for o, v in raw.items()}
    log_odds = params.prior_log_odds + math.fsum(contrib[o] for o in sorted(contrib))
    # Effective independent origins (Kish) over capped origin weights, so it
    # measures how many origins actually drive B rather than raw volume.
    capped = [cap * math.tanh(weight[o] / cap) for o in sorted(weight)]
    total_w = math.fsum(capped)
    sq_w = math.fsum(w * w for w in capped)
    effective = (total_w * total_w / sq_w) if sq_w > 0 else 0.0
    abs_sum = math.fsum(abs(c) for c in contrib.values())
    disagreement = (1.0 - abs(math.fsum(contrib.values())) / abs_sum) if abs_sum > 0 else 0.0
    novel = sum(1 for o in window_origins if first_seen[o] > window_start)
    novelty = novel / len(window_origins) if window_origins else 0.0
    missingness = window_unclear / window_items if window_items else 1.0

    digest = canonical_sha256({
        "series_version": SERIES_VERSION,
        "hypothesis_id": hypothesis_id,
        "asof": asof.isoformat(),
        "params": params.__dict__,
        "inputs": [[i.item.revision_id, i.item.content_sha256, i.stance.stance_id,
                    i.stance.stance.value, i.stance.confidence,
                    i.stance.method_version, i.usable_at.isoformat()] for i in view],
    })
    rounded = round(log_odds, 12)
    return BeliefPoint(
        hypothesis_id=hypothesis_id or "",
        asof=asof,
        log_odds=rounded,
        change=None if previous is None else round(rounded - previous, 12),
        probability=round(1.0 / (1.0 + math.exp(-rounded)), 12),
        effective_origins=round(effective, 12),
        origins=len(weight),
        attention=window_items,
        disagreement=round(disagreement, 12),
        novelty=round(novelty, 12),
        missingness=round(missingness, 12),
        unclear=window_unclear,
        covered=window_items > 0,
        inputs_sha256=digest,
    )


def belief_series(
    inputs: Sequence[BeliefInput],
    asofs: Iterable[datetime],
    *,
    hypothesis_id: str,
    params: BeliefParams | None = None,
) -> list[BeliefPoint]:
    """B(H, t) at each decision time, with its change since the previous one."""
    times = sorted({_aware(t, "asof") for t in asofs})
    out: list[BeliefPoint] = []
    previous: float | None = None
    for t in times:
        point = belief_at(inputs, t, params=params, hypothesis_id=hypothesis_id,
                          previous=previous)
        out.append(point)
        previous = point.log_odds
    return out


def series_digest(points: Sequence[BeliefPoint]) -> str:
    return canonical_sha256([p.as_dict() for p in points])


# -- 4. agreement and calibration harness -------------------------------------


class LabelSet(BaseModel):
    """Reference stance labels for the method's items.

    ``kind`` says where they came from. Only ``human`` labels, from blinded
    annotators, can ever support a validation claim; ``synthetic`` labels only
    exercise the harness.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["synthetic", "human"]
    labeler_id: str = Field(min_length=1, max_length=128)
    labels: dict[str, str]
    seed: int | None = None
    note: str = ""

    @field_validator("labels")
    @classmethod
    def _labels(cls, value):
        bad = sorted({v for v in value.values() if v not in STANCE_LABELS})
        if bad:
            raise ValueError(f"unknown stance labels: {', '.join(bad)}")
        return value


def synthetic_labels(
    truth: dict[str, str], *, seed: int, flip_rate: float,
    labeler_id: str = "synthetic-annotator",
) -> LabelSet:
    """A seeded, noisy copy of ``truth``, marked synthetic.

    Each label is replaced with a different one with probability
    ``flip_rate``. These stand in for blinded human labels so the kappa and
    calibration harness can be exercised; they validate nothing.
    """
    if not 0.0 <= flip_rate <= 1.0:
        raise ValueError("flip_rate must be in [0, 1]")
    rng = random.Random(seed)
    out: dict[str, str] = {}
    for key in sorted(truth):
        label = truth[key]
        if label not in STANCE_LABELS:
            raise ValueError(f"unknown stance label {label!r}")
        if rng.random() < flip_rate:
            label = rng.choice([s for s in STANCE_LABELS if s != label])
        out[key] = label
    return LabelSet(kind="synthetic", labeler_id=labeler_id, labels=out, seed=seed,
                    note="SYNTHETIC: generated labels, not human annotation")


def cohen_kappa(a: Sequence[str], b: Sequence[str],
                categories: Sequence[str] = STANCE_LABELS) -> float:
    """Cohen's kappa for two raters over the same items."""
    if len(a) != len(b):
        raise ValueError("raters must label the same items")
    if not a:
        raise ValueError("kappa needs at least one item")
    cats = list(categories)
    unknown = (set(a) | set(b)) - set(cats)
    if unknown:
        raise ValueError(f"labels outside the categories: {sorted(unknown)}")
    n = len(a)
    observed = sum(1 for x, y in zip(a, b, strict=True) if x == y) / n
    expected = math.fsum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    if expected >= 1.0:
        return 1.0 if observed >= 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)


def calibration(confidences: Sequence[float], correct: Sequence[bool],
                *, bins: int = 10) -> dict:
    """Brier score and expected calibration error of stated confidence."""
    if len(confidences) != len(correct):
        raise ValueError("confidences and outcomes must align")
    if not confidences:
        raise ValueError("calibration needs at least one item")
    if bins < 1:
        raise ValueError("bins must be positive")
    for c in confidences:
        if not (math.isfinite(c) and 0.0 <= c <= 1.0):
            raise ValueError("confidence must be in [0, 1]")
    n = len(confidences)
    brier = math.fsum((c - float(y)) ** 2 for c, y in zip(confidences, correct, strict=True)) / n
    table = []
    ece = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, c in enumerate(confidences)
               if lo <= c < hi or (b == bins - 1 and c == 1.0)]
        if not idx:
            continue
        conf = math.fsum(confidences[i] for i in idx) / len(idx)
        acc = sum(1 for i in idx if correct[i]) / len(idx)
        ece += len(idx) / n * abs(conf - acc)
        table.append({"lo": lo, "hi": hi, "n": len(idx),
                      "confidence": round(conf, 12), "accuracy": round(acc, 12)})
    return {"brier": round(brier, 12), "ece": round(ece, 12), "bins": table}


def agreement_report(
    method: Sequence[StanceObservation], reference: LabelSet, *, min_items: int = 200,
) -> dict:
    """How the stance method agrees with reference labels on shared items.

    Items are keyed by ``stance_id``. The report is eligible to support a
    validation claim only when the reference is human and covers at least
    ``min_items`` items; synthetic references never are.
    """
    by_id = {s.stance_id: s for s in method}
    shared = sorted(set(by_id) & set(reference.labels))
    if not shared:
        raise ValueError("no items shared between the method and the reference")
    ours = [by_id[k].stance.value for k in shared]
    theirs = [reference.labels[k] for k in shared]
    decided = [k for k in shared if by_id[k].stance is not Stance.UNCLEAR]
    cal = calibration(
        [by_id[k].confidence for k in decided],
        [by_id[k].stance.value == reference.labels[k] for k in decided],
    ) if decided else None
    eligible = reference.kind == "human" and len(shared) >= min_items
    versions = sorted({by_id[k].method_version for k in shared})
    report = {
        "reference_kind": reference.kind,
        "reference_labeler": reference.labeler_id,
        "method_versions": versions,
        "items": len(shared),
        "kappa": round(cohen_kappa(ours, theirs), 12),
        "unclear_by_method": sum(1 for v in ours if v == Stance.UNCLEAR.value),
        "unclear_by_reference": sum(1 for v in theirs if v == Stance.UNCLEAR.value),
        "calibration": cal,
        "claim_eligible": eligible,
    }
    if reference.kind == "synthetic":
        report["warning"] = (
            "SYNTHETIC reference labels: this exercises the harness only and "
            "supports no claim about the stance method"
        )
    elif not eligible:
        report["warning"] = f"fewer than {min_items} human-labelled items"
    report["report_sha256"] = canonical_sha256(report)
    return report
