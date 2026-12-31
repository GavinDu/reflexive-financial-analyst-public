"""Event decomposition and historical analogs. Analysis only; nothing is live.

Break an event into single facts, find the past events that share them, see
how those played out over time, and read off how far history speaks to this
event, what it could do to the book, and which instruments stand out.

``measure_impact`` asks a different question of a whole kind of event: on which day its
effect grows fastest, when it peaks, and how much of it is left.

Design: docs/research/event-analogs.md and docs/research/impact-curve.md
"""

from .contracts import (
    DecomposedEvent,
    EventFact,
    EventStudy,
    FactDimension,
    FactSchema,
    NumberLimit,
    StudyBoundary,
    StudyPolicy,
)
from .curve import measure_impact, where_now
from .curve_contracts import CurvePolicy, ImpactCurveReport, ImpactKind, KindResult
from .panel import PricePanel
from .study import study_event

__all__ = [
    "CurvePolicy",
    "DecomposedEvent",
    "EventFact",
    "EventStudy",
    "FactDimension",
    "FactSchema",
    "ImpactCurveReport",
    "ImpactKind",
    "KindResult",
    "NumberLimit",
    "PricePanel",
    "StudyBoundary",
    "StudyPolicy",
    "measure_impact",
    "study_event",
    "where_now",
]
