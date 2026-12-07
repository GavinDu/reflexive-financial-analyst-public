"""Shared data-ingestion boundary.

External adapters live in :mod:`data_loader.market`; the validated news-event
contract and SQLite persistence live in :mod:`data_loader.news`. Domain logic
and analysis remain under :mod:`reflexive`.
"""

from .market import (
    align_macro_to_daily,
    fetch_fred,
    fetch_offhours,
    fetch_prices,
    fetch_prices_sequential,
    make_synthetic_paxg,
    weekend_drift,
    weekend_fear_gauge,
)
from .news import (
    EventType,
    NewsDB,
    NewsEvent,
    ValidationReport,
    daily_sentiment,
    default_db_path,
    top_news_events,
    validate_news_events,
)


def __getattr__(name):
    """Load the optional Drive adapter lazily, including for ``python -m``."""
    if name in {"DriveNewsConfig", "DriveNewsSource", "DriveNewsSyncReport"}:
        from .drive_news import DriveNewsConfig, DriveNewsSource, DriveNewsSyncReport

        return {
            "DriveNewsConfig": DriveNewsConfig,
            "DriveNewsSource": DriveNewsSource,
            "DriveNewsSyncReport": DriveNewsSyncReport,
        }[name]
    if name == "CryptoNetworkSignal":
        from .crypto_network import CryptoNetworkSignal

        return CryptoNetworkSignal
    raise AttributeError(name)


__all__ = [
    "CryptoNetworkSignal",
    "DriveNewsConfig",
    "DriveNewsSource",
    "DriveNewsSyncReport",
    "EventType",
    "NewsDB",
    "NewsEvent",
    "ValidationReport",
    "align_macro_to_daily",
    "daily_sentiment",
    "default_db_path",
    "fetch_fred",
    "fetch_offhours",
    "fetch_prices",
    "fetch_prices_sequential",
    "make_synthetic_paxg",
    "top_news_events",
    "validate_news_events",
    "weekend_drift",
    "weekend_fear_gauge",
]
