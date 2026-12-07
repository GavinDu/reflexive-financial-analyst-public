"""Source-aware news event clustering independent of price anomaly detection.

Groups near-duplicate headline accounts, without counting rebroadcasts as
independent Bayesian evidence. Lexical clusters are research candidates; they
cannot establish that different publishers independently verified a claim.
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime

from .detectors import _observed_news_clock, _utc

_STOPWORDS = {
    "a",
    "an",
    "the",
    "to",
    "for",
    "as",
    "in",
    "on",
    "of",
    "by",
    "and",
    "with",
    "from",
    "after",
    "at",
    "is",
    "are",
    "says",
    "say",
}


def _words(title: str) -> set[str]:
    return {
        w
        for w in re.findall(r"[a-z0-9]+", title.lower())
        if w not in _STOPWORDS and len(w) > 2
    }


def detect_news_events(
    news: list[dict],
    *,
    asof: str | datetime,
    similarity: float = 0.60,
    max_age_hours: int = 36,
) -> list[dict]:
    cutoff = _utc(asof)
    eligible = []
    for story in news:
        try:
            available = _observed_news_clock(story)
            if (
                available is None
                or available > cutoff
                or (cutoff - available).total_seconds() > max_age_hours * 3600
            ):
                continue
            headline = str(story.get("headline") or "").strip()
            words = _words(headline)
            if not words:
                continue
            eligible.append(
                (
                    available,
                    str(story.get("source") or "unknown"),
                    headline,
                    words,
                    story,
                )
            )
        except (KeyError, ValueError, TypeError):
            continue
    eligible.sort(key=lambda x: (x[0], x[1], x[2]))
    clusters: list[list] = []
    for item in eligible:
        placed = False
        for cluster in clusters:
            anchor = cluster[0]
            score = len(item[3] & anchor[3]) / len(item[3] | anchor[3])
            if (
                score >= similarity
                and abs((item[0] - anchor[0]).total_seconds()) <= 24 * 3600
            ):
                cluster.append(item)
                placed = True
                break
        if not placed:
            clusters.append([item])
    result = []
    for cluster in clusters:
        first = cluster[0]
        refs = sorted(
            {str(s[4].get("dedup_key") or s[4].get("url") or s[2]) for s in cluster}
        )
        identity = hashlib.sha256(
            f"news|{first[0].isoformat()}|{first[2].lower()}".encode()
        ).hexdigest()[:20]
        result.append(
            {
                "event_id": identity,
                "status": "unexplained",
                "channel": "news_novelty",
                "first_observed_at": first[0].isoformat(),
                "detected_at": cutoff.isoformat(),
                "asset": None,
                "headline": first[2],
                "entities": sorted(
                    {e for s in cluster for e in (s[4].get("entities") or [])}
                ),
                "distinct_sources": sorted({s[1] for s in cluster}),
                "source_count": len({s[1] for s in cluster}),
                "report_count": len(cluster),
                "news_refs": refs,
                "severity": max(float(s[4].get("severity") or 0) for s in cluster),
                "interpretation": "news_cluster_not_independent_confirmation_or_causal_proof",
            }
        )
    return result
