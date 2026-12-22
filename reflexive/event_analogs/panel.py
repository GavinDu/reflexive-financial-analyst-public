"""Prices on one session calendar, cut at a decision time."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from data_loader.providers.schema import PriceBar


@dataclass(frozen=True)
class PricePanel:
    """Closes by session and instrument. Every cell is a real positive price."""

    sessions: tuple[str, ...]
    close_at: tuple[datetime, ...]
    instruments: tuple[str, ...]
    closes: np.ndarray  # sessions x instruments

    def __post_init__(self):
        closes = np.array(self.closes, dtype=float)
        shape = (len(self.sessions), len(self.instruments))
        if len(self.close_at) != shape[0] or closes.shape != shape or not all(shape):
            raise ValueError("price panel is misaligned or empty")
        if len(set(self.instruments)) != shape[1]:
            raise ValueError("duplicate instrument")
        if any(t.tzinfo is None for t in self.close_at):
            raise ValueError("session closes need a timezone")
        if any(b <= a for a, b in zip(self.close_at, self.close_at[1:], strict=False)):
            raise ValueError("session closes must be strictly increasing")
        if not np.isfinite(closes).all() or (closes <= 0).any():
            raise ValueError("every instrument needs a positive price in every session")
        closes.setflags(write=False)
        object.__setattr__(self, "closes", closes)

    @classmethod
    def from_bars(cls, bars: Iterable[PriceBar], *, asof: datetime) -> PricePanel:
        """Build from provider bars usable at ``asof``, on their shared sessions.

        One adjustment basis per panel, because mixing raw and adjusted closes
        would invent returns. The latest revision usable at ``asof`` wins.
        """
        cells: dict[tuple, PriceBar] = {}
        for b in bars:
            if b.first_usable_at > asof:
                continue
            key = (b.session_date, b.instrument_id)
            if key not in cells or b.first_usable_at > cells[key].first_usable_at:
                cells[key] = b
        if not cells:
            raise ValueError("no price bar is usable at this time")
        if len({b.adjustment for b in cells.values()}) != 1:
            raise ValueError("price bars mix adjustment bases")
        names = tuple(sorted({k[1] for k in cells}))
        days = [d for d in sorted({k[0] for k in cells})
                if all((d, n) in cells for n in names)]
        if not days:
            raise ValueError("the instruments share no session")
        return cls(
            sessions=tuple(d.isoformat() for d in days),
            close_at=tuple(max(cells[d, n].session_close_at for n in names) for d in days),
            instruments=names,
            closes=np.array([[cells[d, n].close for n in names] for d in days]))

    def until(self, asof: datetime) -> PricePanel:
        """Only sessions that had closed by ``asof``."""
        n = sum(t <= asof for t in self.close_at)
        if n == 0:
            raise ValueError("no session had closed by this time")
        return PricePanel(self.sessions[:n], self.close_at[:n], self.instruments,
                          self.closes[:n])

    def column(self, instrument: str) -> np.ndarray:
        try:
            return self.closes[:, self.instruments.index(instrument)]
        except ValueError:
            raise ValueError(f"no prices for {instrument}") from None

    def last_before(self, t: datetime) -> int | None:
        """Index of the last session that closed strictly before ``t``."""
        i = int(np.searchsorted([c.timestamp() for c in self.close_at], t.timestamp(),
                                side="left")) - 1
        return i if i >= 0 else None

    def first_after(self, t: datetime) -> int | None:
        """Index of the first session that closed strictly after ``t``."""
        i = int(np.searchsorted([c.timestamp() for c in self.close_at], t.timestamp(),
                                side="right"))
        return i if i < len(self.close_at) else None
