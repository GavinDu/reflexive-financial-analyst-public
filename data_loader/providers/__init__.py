"""Data provider contract: schemas in the repo, data with the providers.

See docs/DATA_PROVIDERS.md for the full contract.
"""

from .contract import (
    ConformanceReport,
    DataProvider,
    ProviderError,
    check_provider_conformance,
    descriptor_for,
    select_snapshots_asof,
)
from .news_snapshots import NewsSnapshotDirectoryProvider
from .registry import ENV_VAR, ProviderRegistry
from .schema import (
    CONTRACT_VERSION,
    RECORD_MODELS,
    RECORD_SCHEMA_VERSIONS,
    DatasetDescriptor,
    RecordKind,
    Snapshot,
    SnapshotManifest,
    SnapshotStatus,
    Visibility,
    export_json_schemas,
)
from .sync import NewsSyncReport, sync_news_to_db

__all__ = [
    "CONTRACT_VERSION",
    "ENV_VAR",
    "RECORD_MODELS",
    "RECORD_SCHEMA_VERSIONS",
    "ConformanceReport",
    "DataProvider",
    "DatasetDescriptor",
    "NewsSnapshotDirectoryProvider",
    "NewsSyncReport",
    "ProviderError",
    "ProviderRegistry",
    "RecordKind",
    "Snapshot",
    "SnapshotManifest",
    "SnapshotStatus",
    "Visibility",
    "check_provider_conformance",
    "descriptor_for",
    "export_json_schemas",
    "select_snapshots_asof",
    "sync_news_to_db",
]
