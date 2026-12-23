"""The fixed terms a recipe is written in.

Two people (or two AIs) describing the same strategy in different words must
end up with the same recipe, so a recipe may only use the terms below. A term
that is not here is refused rather than guessed. To add one, first check that
no existing term already means it, then add it in the same change as the idea
that needs it.
"""

from __future__ import annotations

# signal -> family. Two signals of one family are near neighbours, not repeats.
SIGNALS: dict[str, str] = {
    "own-past-return": "trend",
    "relative-past-return": "trend",
    "absolute-and-relative-past-return": "trend",
    "price-vs-moving-average": "trend",
    "cross-asset-lead-lag": "lead-lag",
    "short-term-reversal": "reversal",
    "distance-from-fitted-trend": "reversal",
    "turn-of-month": "calendar",
    "half-year-season": "calendar",
    "option-expiry-week": "calendar",
    "scheduled-announcement-drift": "announcement",
    "auction-supply-cycle": "forced-flow",
    "fund-rebalancing-pressure": "forced-flow",
    "index-roll-pressure": "forced-flow",
    "index-membership-change": "forced-flow",
    "speculator-net-position": "positioning",
    "hedger-net-position": "positioning",
    "open-interest-growth": "positioning",
    "yield-curve-slope": "macro",
    "bond-carry": "carry",
    "commodity-carry": "carry",
    "real-time-macro-growth": "macro",
    "target-volatility": "risk-sizing",
    "target-tail-risk": "risk-sizing",
    "risk-parity": "risk-sizing",
    "stress-regime-probability": "risk-sizing",
    "growth-optimal-size": "risk-sizing",
    "news-sentiment": "news",
    "filing-text-change": "news",
    "insider-trade": "insider",
}

ALIASES: dict[str, str] = {
    "time-series-momentum": "own-past-return",
    "tsmom": "own-past-return",
    "trend-following": "own-past-return",
    "absolute-momentum": "own-past-return",
    "cross-sectional-momentum": "relative-past-return",
    "relative-strength": "relative-past-return",
    "industry-momentum": "relative-past-return",
    "sector-rotation": "relative-past-return",
    "dual-momentum": "absolute-and-relative-past-return",
    "moving-average-timing": "price-vs-moving-average",
    "month-end-effect": "turn-of-month",
    "sell-in-may": "half-year-season",
    "halloween-effect": "half-year-season",
    "pre-fomc-drift": "scheduled-announcement-drift",
    "treasury-auction-cycle": "auction-supply-cycle",
    "goldman-roll": "index-roll-pressure",
    "hedging-pressure": "hedger-net-position",
    "large-speculator-sentiment": "speculator-net-position",
    "term-spread": "yield-curve-slope",
    "vol-targeting": "target-volatility",
    "volatility-managed": "target-volatility",
    "var-targeting": "target-tail-risk",
    "expected-shortfall-targeting": "target-tail-risk",
    "kelly": "growth-optimal-size",
}

# dataset -> the provider record family that would carry it
# (``data_loader.providers.schema.RecordKind``, named by string).
DATASETS: dict[str, str] = {
    "daily-prices": "price_bar",
    "futures-daily-prices": "price_bar",
    "futures-contract-curve": "price_bar",
    "vix": "price_bar",
    "treasury-yields": "observation",
    "macro-first-release": "observation",
    "futures-positions": "observation",
    "futures-open-interest": "observation",
    "fomc-calendar": "observation",
    "treasury-auction-calendar": "observation",
    "index-change-announcements": "news_event",
    "company-headlines": "news_event",
    "company-filings": "content_item",
}

ASSETS: tuple[str, ...] = (
    "us-equity-index", "us-equity-sectors", "us-large-stocks", "us-small-stocks",
    "global-equity-index", "us-treasuries", "global-government-bonds", "us-credit",
    "commodities", "gold", "currencies", "bitcoin", "cash",
)

# Holding periods closer than this are the same idea at another setting.
HOLDING_BUCKETS: tuple[tuple[int, str], ...] = (
    (1, "one-day"), (5, "days"), (15, "weeks"), (45, "month"), (130, "quarter"),
    (10_000, "longer"),
)


def canonical_signal(term: str) -> str:
    """The fixed term for a signal, following aliases. Unknown terms are refused."""
    slug = "-".join(term.strip().lower().replace("_", " ").replace("-", " ").split())
    slug = ALIASES.get(slug, slug)
    if slug not in SIGNALS:
        raise ValueError(
            f"unknown signal {term!r}: use a term from reflexive.ideas.vocabulary, "
            "or add one there after checking that none already means it")
    return slug


def holding_bucket(days: int) -> str:
    return next(name for limit, name in HOLDING_BUCKETS if days <= limit)
