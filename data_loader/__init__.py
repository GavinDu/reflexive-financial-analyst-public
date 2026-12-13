"""Shared data-ingestion boundary.

External adapters live in :mod:`data_loader.market`; the validated news-event
contract and SQLite persistence live in :mod:`data_loader.news`. Domain logic
and analysis remain under :mod:`reflexive`.
"""

from .consumed_panels import (
    read_consumed_eod_csv,
    require_consumed_panel_redistributable,
)
from .macro_vintages import (
    align_macro_vintages_to_daily,
    make_synthetic_macro_vintage_records,
    require_macro_redistributable,
)
from .market import (
    align_macro_to_daily,
    fetch_fred,
    fetch_offhours,
    fetch_prices,
    fetch_prices_sequential,
    make_synthetic_paxg,
    require_provider_panel_redistributable,
    verify_local_provider_receipt,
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
    require_news_redistributable,
    top_news_events,
    validate_news_events,
)
from .source_vintage import (
    SourceUseReceipt,
    SourceVintage,
    make_source_vintage,
    make_synthetic_price_vintage_records,
    require_redistributable,
    select_asof_vintage,
    validate_price_vintage_panel,
    verify_source_use_receipt,
    verify_source_vintage,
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
    "SourceUseReceipt",
    "SourceVintage",
    "ValidationReport",
    "align_macro_to_daily",
    "align_macro_vintages_to_daily",
    "daily_sentiment",
    "default_db_path",
    "fetch_fred",
    "fetch_offhours",
    "fetch_prices",
    "fetch_prices_sequential",
    "make_source_vintage",
    "make_synthetic_macro_vintage_records",
    "make_synthetic_paxg",
    "make_synthetic_price_vintage_records",
    "read_consumed_eod_csv",
    "require_consumed_panel_redistributable",
    "require_macro_redistributable",
    "require_news_redistributable",
    "require_provider_panel_redistributable",
    "require_redistributable",
    "select_asof_vintage",
    "top_news_events",
    "validate_news_events",
    "validate_price_vintage_panel",
    "verify_local_provider_receipt",
    "verify_source_use_receipt",
    "verify_source_vintage",
    "weekend_drift",
    "weekend_fear_gauge",
]
