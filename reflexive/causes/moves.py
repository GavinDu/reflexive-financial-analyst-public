"""Price records to big moves, on each instrument's own sessions."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, datetime

import numpy as np

from data_loader.providers.schema import PriceAdjustment, PriceBar
from rfa_core import native as _native

from .contracts import BigMove, BigMoveRule


@dataclass(frozen=True)
class MarketSeries:
    """One instrument's closes, and its opens where known (NaN where not)."""

    instrument: str
    sessions: tuple[date, ...]
    closes: np.ndarray
    opens: np.ndarray | None = None

    def __post_init__(self):
        closes = np.array(self.closes, dtype=float)
        opens = np.full(closes.shape, np.nan) if self.opens is None \
            else np.array(self.opens, dtype=float)
        if closes.shape != (len(self.sessions),) or opens.shape != closes.shape:
            raise ValueError("a market series needs one price a session")
        if any(b <= a for a, b in zip(self.sessions, self.sessions[1:], strict=False)):
            raise ValueError("sessions must be strictly increasing")
        if not (np.isfinite(closes).all() and (closes > 0).all()):
            raise ValueError("every session needs a positive close")
        if (opens <= 0).any() or np.isinf(opens).any():
            raise ValueError("an open must be a positive price or missing")
        for name, values in (("closes", closes), ("opens", opens)):
            values.setflags(write=False)
            object.__setattr__(self, name, values)

    @classmethod
    def from_bars(cls, bars: Iterable[PriceBar], *, asof: datetime) -> MarketSeries:
        """The latest revision of each session usable at ``asof``, for one instrument.

        Raw prices are refused: a split or a payout would pass for a big move.
        """
        cells: dict[date, PriceBar] = {}
        for b in bars:
            if b.first_usable_at <= asof and (
                    b.session_date not in cells
                    or b.first_usable_at > cells[b.session_date].first_usable_at):
                cells[b.session_date] = b
        if not cells:
            raise ValueError("no price bar is usable at this time")
        if len({b.instrument_id for b in cells.values()}) != 1:
            raise ValueError("a market series holds one instrument")
        if len({b.adjustment for b in cells.values()}) != 1:
            raise ValueError("price bars mix adjustment bases")
        used = [cells[d] for d in sorted(cells)]
        if used[0].adjustment is PriceAdjustment.RAW:
            raise ValueError("big moves need prices adjusted for splits and payouts")
        return cls(used[0].instrument_id, tuple(b.session_date for b in used),
                   np.array([b.close for b in used]),
                   np.array([np.nan if b.open is None else b.open for b in used]))


def day_multiple(series: MarketSeries, session: date, rule: BigMoveRule) -> float | None:
    """The move of one session in the instrument's own normal daily moves, with its sign.

    None when it had no such session, or too little history before it.
    """
    if session not in series.sessions:
        return None
    return _native.day_multiple(series.closes, series.sessions.index(session),
                                **rule.model_dump())


def carried_share(series: MarketSeries, second: MarketSeries, session: date, *, window: int,
                  min_history: int, least_match: float) -> float | None:
    """How much of a day's move a second price of nearly the same thing went along with.

    Taken on the sessions both have. None when it can't tell: no price that day, too short a
    history in common, or a second price that isn't nearly the same thing.
    """
    shared = sorted(set(series.sessions) & set(second.sessions))
    if session not in shared[1:]:
        return None
    ours, theirs = (m.closes[np.isin(np.array(m.sessions, dtype="datetime64[D]"),
                                     np.array(shared, dtype="datetime64[D]"))]
                    for m in (series, second))
    return _native.carried_share(ours, theirs, shared.index(session), window, min_history,
                                 least_match)


def find_big_moves(series: MarketSeries, rule: BigMoveRule) -> tuple[BigMove, ...]:
    """Every session on which the instrument moved beyond the rule, oldest first."""
    out = []
    for i, change, multiple, starts in _native.big_moves(series.closes, **rule.model_dump()):
        opened = series.opens[i]
        closed_part = None if np.isnan(opened) else float(np.log(opened / series.closes[i - 1]))
        out.append(BigMove(
            instrument=series.instrument, session=series.sessions[i],
            previous_session=series.sessions[i - 1], change=change, multiple=multiple,
            closed_part=closed_part,
            open_part=None if closed_part is None else change - closed_part,
            starts_move=starts))
    return tuple(out)


@dataclass(frozen=True)
class MoveBoard:
    """Big moves of several markets on one market's calendar.

    A market open on more days than the calendar (a coin at the weekend) keeps
    its own sessions for the size of a normal move; its moves on other days are
    left out, since no calendar day can be compared with them.
    """

    calendar_of: str
    sessions: tuple[date, ...]
    instruments: tuple[str, ...]
    hits: np.ndarray  # instruments x sessions
    starts: np.ndarray
    ups: np.ndarray

    @classmethod
    def build(cls, markets: Sequence[MarketSeries], *, calendar_of: str, rule: BigMoveRule,
              first: date, last: date) -> MoveBoard:
        names = tuple(m.instrument for m in markets)
        if len(set(names)) != len(names) or calendar_of not in names:
            raise ValueError("each market once, and the calendar's market among them")
        own = markets[names.index(calendar_of)].sessions
        sessions = tuple(d for d in own if first <= d <= last)
        if len(sessions) < 2:
            raise ValueError("the period holds no sessions to compare")
        at = {d: i for i, d in enumerate(sessions)}
        hits, starts, ups = (np.zeros((len(names), len(sessions)), dtype=bool) for _ in range(3))
        for row, market in enumerate(markets):
            for move in find_big_moves(market, rule):
                if (col := at.get(move.session)) is not None:
                    hits[row, col] = True
                    starts[row, col] = move.starts_move
                    ups[row, col] = move.change > 0
        return cls(calendar_of, sessions, names, hits, starts, ups)

    @property
    def strata(self) -> np.ndarray:
        """One label for each weekday in each quarter of a year."""
        return np.array([(d.year * 4 + (d.month - 1) // 3) * 7 + d.weekday()
                         for d in self.sessions], dtype=np.int64)

    def on(self, days: Iterable[date]) -> np.ndarray:
        """Sessions of these days. A day the market was shut counts for the next session."""
        own = np.array(self.sessions, dtype="datetime64[D]")
        # A day before the period isn't the first session's news.
        wanted = np.array(sorted(d for d in set(days) if d >= self.sessions[0]),
                          dtype="datetime64[D]")
        index = np.searchsorted(own, wanted)
        out = np.zeros(len(own), dtype=bool)
        out[index[index < len(own)]] = True
        return out
