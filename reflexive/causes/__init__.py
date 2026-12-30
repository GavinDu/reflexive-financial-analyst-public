"""Which causes make big market moves likelier? Analysis only; nothing is live.

Start from the big moves, trace back to causes that were known before them, check each
against ordinary days, and write a forecast for the ones that hold.

Design: docs/research/cause-finder.md
"""

from .cases import case_file, order_mark
from .check import check_news_topics, check_scheduled
from .contracts import (
    BigMove,
    BigMoveRule,
    CaseFile,
    Cause,
    CauseCheckPolicy,
    CauseList,
    CauseOccurrence,
    CauseReport,
    ForwardCount,
    MarketExpectation,
    ReasonKind,
    ReasonPolicy,
    ToldReason,
    TopicCounts,
)
from .forward import causal_edge, forward_count
from .moves import MarketSeries, day_multiple, find_big_moves
from .reasons import weigh_reasons

__all__ = [
    "BigMove",
    "BigMoveRule",
    "CaseFile",
    "Cause",
    "CauseCheckPolicy",
    "CauseList",
    "CauseOccurrence",
    "CauseReport",
    "ForwardCount",
    "MarketExpectation",
    "MarketSeries",
    "ReasonKind",
    "ReasonPolicy",
    "ToldReason",
    "TopicCounts",
    "case_file",
    "causal_edge",
    "check_news_topics",
    "check_scheduled",
    "day_multiple",
    "find_big_moves",
    "forward_count",
    "order_mark",
    "weigh_reasons",
]
