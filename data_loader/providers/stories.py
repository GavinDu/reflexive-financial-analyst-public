"""Which news events are the same story told again.

Several sources of one provider may carry the same story, and one source may
carry it twice when its collection windows overlap. ``earlier_copies`` finds
the repeats, so that a story moves a signal once. Two events are the same story
when they

* share a ``dedup_key`` (the contract's own identity), or
* share a URL or a headline and were published within ``REPEAT_WINDOW``.

A headline is compared without case, punctuation or a trailing publisher name
("... - Reuters"), and only when it has at least four words. The window is
shorter than a day on purpose: a daily column keeps its title, and tomorrow's
is another story. It is long because some sources stamp a story at midnight.
The same story under another headline is not recognised.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import datetime, timedelta

from data_loader.news import NewsEvent

REPEAT_WINDOW = timedelta(hours=18)
_MIN_HEADLINE_WORDS = 4


def headline_key(event: NewsEvent) -> str:
    """The headline in a form that two sources share; "" when too short to tell."""
    text, publisher = event.headline.strip(), event.source.strip()
    if publisher:
        text = re.sub(rf"\s+[-|–—]\s+{re.escape(publisher)}$", "", text, flags=re.IGNORECASE)
    words = re.findall(r"\w+", text.casefold())
    return " ".join(words) if len(words) >= _MIN_HEADLINE_WORDS else ""


def earlier_copies(events: Sequence[NewsEvent]) -> list[int | None]:
    """For each event, the index of the earlier event it repeats, or None.

    The order given decides which copy is the first, so put the one to keep
    first. An event is only ever compared with the ones before it: more news
    at the end changes no earlier answer.
    """
    by_key: dict[str, int] = {}
    seen: dict[tuple[str, str], list[tuple[datetime, int]]] = {}
    out: list[int | None] = []
    for i, ev in enumerate(events):
        marks = [(kind, value) for kind, value in
                 (("url", ev.url.strip()), ("headline", headline_key(ev))) if value]
        first = by_key.get(ev.dedup_key)
        if first is None:
            first = next((j for mark in marks for at, j in seen.get(mark, ())
                          if abs(ev.published_at - at) <= REPEAT_WINDOW), None)
        out.append(first)
        story = i if first is None else first
        by_key.setdefault(ev.dedup_key, story)
        for mark in marks:
            seen.setdefault(mark, []).append((ev.published_at, story))
    return out


__all__ = ["REPEAT_WINDOW", "earlier_copies", "headline_key"]
