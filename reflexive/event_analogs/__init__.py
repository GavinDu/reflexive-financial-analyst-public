"""Event decomposition and historical analogs. Analysis only; nothing is live.

Break an event into single facts, find the past events that share them, see
how those played out over time, and read off how far history speaks to this
event, what it could do to the book, and which instruments stand out.

Design: docs/research/event-analogs.md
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
from .panel import PricePanel
from .study import study_event

__all__ = [
    "DecomposedEvent",
    "EventFact",
    "EventStudy",
    "FactDimension",
    "FactSchema",
    "NumberLimit",
    "PricePanel",
    "StudyBoundary",
    "StudyPolicy",
    "study_event",
]
