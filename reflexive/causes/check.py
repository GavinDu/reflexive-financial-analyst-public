"""The check for false causes: the days of a cause against ordinary days.

Two kinds of cause, two ways of measuring chance:

* ``scheduled``: any other days of the same weekday and quarter could have been
  chosen, so the chance is exact.
* ``news_topic``: loud days come in runs, so the whole history of a topic is
  slid in time instead, which keeps the runs.

Both compare within one weekday of one quarter, count the whole list (Holm), and
ask the last years to point the same way. The rules are those of the locked runs
in docs/research/cause-finder.md.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Literal

import numpy as np

from rfa_core import native as _native

from ..research.selection_bias import holm_adjust
from .contracts import (
    BigMoveRule,
    CauseCheckPolicy,
    CauseList,
    CauseOccurrence,
    CauseReport,
    CauseResult,
    DayCounts,
    MarketCounts,
    TopicCounts,
)
from .moves import MoveBoard

Days = np.ndarray  # one True or False for each session


def _counts(labels, cause: Days, plain: Days, big: Days) -> tuple[DayCounts, float]:
    days, moves, usual, extra, chance = _native.cause_test(labels, cause, plain, big)
    return DayCounts(cause_days=days, big_moves=moves, usual=usual, extra=extra), chance


def _report(board: MoveBoard, causes: CauseList, rule: BigMoveRule, policy: CauseCheckPolicy,
            data_kind, big: np.ndarray, days: Mapping[str, tuple[Days, Days]],
            chances: Mapping[str, float], shared: Mapping[str, int]) -> CauseReport:
    """Put the tested chances together with what is only shown."""
    ids = [c.cause_id for c in causes.causes]
    labels, any_big = board.strata, big.any(axis=0)
    late = np.array([d >= policy.late_from for d in board.sessions])
    thin = {k for k in ids if _counts(labels, *days[k], any_big)[0].cause_days
            < policy.min_cause_days}
    # A cause too thin to judge still takes up its place on the list.
    p_values = [1.0 if k in thin else chances[k] for k in ids]
    results = []
    for k, p, adjusted in zip(ids, p_values, holm_adjust(p_values), strict=True):
        cause, plain = days[k]
        recent = _counts(labels, cause & late, plain & late, any_big)[0]
        passed = adjusted <= policy.alpha and recent.extra > 0
        results.append(CauseResult(
            cause_id=k, p_value=p, p_adjusted=adjusted,
            answer="not_enough_evidence" if k in thin else
                   "confirmed" if passed else "not_shown",
            all_days=_counts(labels, cause, plain, any_big)[0], late_days=recent,
            days_shared=shared.get(k, 0),
            by_market=tuple(MarketCounts(
                instrument=name, counts=_counts(labels, cause, plain, big[row])[0],
                up=int((big[row] & board.ups[row] & cause).sum()))
                for row, name in enumerate(board.instruments))))
    return CauseReport(
        cause_list=causes, cause_list_sha256=causes.digest, rule=rule, policy=policy,
        data_kind=data_kind, instruments=board.instruments, calendar_of=board.calendar_of,
        first_session=board.sessions[0], last_session=board.sessions[-1],
        sessions=len(board.sessions), big_move_sessions=int(any_big.sum()),
        results=tuple(results))


def _named(causes: CauseList, kind: str, given: Iterable[str]) -> list[str]:
    ids = [c.cause_id for c in causes.causes]
    if causes.causes[0].kind != kind:
        raise ValueError(f"this check takes a list of {kind} causes")
    if set(given) != set(ids):
        raise ValueError("the records must cover exactly the causes on the list")
    return ids


def check_scheduled(board: MoveBoard, causes: CauseList,
                    occurrences: Sequence[CauseOccurrence], *, rule: BigMoveRule,
                    data_kind: Literal["real", "synthetic"],
                    policy: CauseCheckPolicy | None = None) -> CauseReport:
    """Do big moves start more often on the dates of causes that were set in advance?

    A day of two listed causes is set aside for both, and plain days are those of none.
    """
    policy = policy or CauseCheckPolicy()
    ids = _named(causes, "scheduled", (o.cause_id for o in occurrences))
    if not all(o.set_in_advance for o in occurrences):
        raise ValueError("a scheduled cause needs dates that were set in advance")
    on = {k: board.on(o.day for o in occurrences if o.cause_id == k) for k in ids}
    listed = np.sum(list(on.values()), axis=0)
    days = {k: (on[k] & (listed == 1), listed == 0) for k in ids}
    any_big = board.starts.any(axis=0)
    chances = {k: _counts(board.strata, *days[k], any_big)[1] for k in ids}
    shared = {k: int((on[k] & (listed > 1)).sum()) for k in ids}
    return _report(board, causes, rule, policy, data_kind, board.starts, days, chances, shared)


def topic_days(board: MoveBoard, topic: TopicCounts,
               policy: CauseCheckPolicy) -> tuple[Days, Days]:
    """Sessions that follow a loud paper, and sessions on which that can be judged.

    A session looks at the papers dated from the session before it up to the day
    before it, so Monday looks at Friday, Saturday and Sunday. The paper of the
    same day is never used: it may be reporting the move.
    """
    counts = np.array([np.nan if c is None else c for c in topic.counts], dtype=float)
    loud = _native.loud_days(counts, policy.loud_weeks, policy.loud_allow)
    follows, known = (np.zeros(len(board.sessions), dtype=bool) for _ in range(2))
    for i in range(1, len(board.sessions)):
        start = (board.sessions[i - 1] - topic.first_day).days
        stop = (board.sessions[i] - topic.first_day).days
        papers = loud[start:stop] if start >= 0 and stop <= len(loud) else [None]
        known[i] = None not in papers
        follows[i] = known[i] and any(papers)
    return follows, known


def calm_sessions(board: MoveBoard, gap: int) -> Days:
    """Sessions with no big move in any market in the ``gap`` sessions before."""
    big = board.hits.any(axis=0)
    return np.array([not big[max(0, i - gap):i].any() for i in range(len(big))])


def check_news_topics(board: MoveBoard, causes: CauseList, topics: Sequence[TopicCounts], *,
                      rule: BigMoveRule, data_kind: Literal["real", "synthetic"],
                      policy: CauseCheckPolicy | None = None) -> CauseReport:
    """Do big moves come more often right after the news was loud on a subject?

    Only sessions after a calm stretch count. Otherwise the news may be about the
    last move instead of the next one.
    """
    policy = policy or CauseCheckPolicy()
    ids = _named(causes, "news_topic", (t.cause_id for t in topics))
    if len(topics) != len(ids):
        raise ValueError("a topic has one series of counts")
    labels, calm = board.strata, calm_sessions(board, rule.gap)
    any_big = board.hits.any(axis=0)
    days, chances = {}, {}
    for topic in topics:
        follows, known = topic_days(board, topic, policy)
        use = known & calm
        shifts = range(policy.slide_edge, int(known.sum()) - policy.slide_edge,
                       policy.slide_step)
        if len(shifts) < 1 / policy.alpha:
            raise ValueError(f"{topic.cause_id}: too short a history to slide")
        observed, slid = _native.slide_scores(
            labels, known, use, follows, any_big, list(shifts))
        days[topic.cause_id] = (follows & use, ~follows & use)
        chances[topic.cause_id] = (1 + int((slid >= observed).sum())) / (len(slid) + 1)
    return _report(board, causes, rule, policy, data_kind, board.hits, days, chances, {})


__all__ = ["calm_sessions", "check_news_topics", "check_scheduled", "topic_days"]
