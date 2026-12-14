"""``python -m data_loader.providers``: inspect, check and sync configured data providers."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from .contract import ProviderError, check_provider_conformance
from .registry import ENV_VAR, ProviderRegistry
from .schema import export_json_schemas


def _registry(args) -> ProviderRegistry:
    if args.config:
        return ProviderRegistry.from_config(args.config)
    registry = ProviderRegistry.from_env()
    if not len(registry):
        raise ProviderError(f"no providers configured; pass --config or set {ENV_VAR}")
    return registry


def write_schemas(directory: Path) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    written = []
    for name, schema in sorted(export_json_schemas().items()):
        path = directory / name
        path.write_text(
            json.dumps(schema, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        written.append(path)
    return written


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m data_loader.providers", description=__doc__
    )
    parser.add_argument("--config", help=f"provider config file (default: ${ENV_VAR})")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="list providers, datasets and snapshot counts")
    check = sub.add_parser("check", help="run the provider conformance check")
    check.add_argument("--all-snapshots", action="store_true")
    sync = sub.add_parser("sync-news", help="load a news dataset into NewsDB")
    sync.add_argument("provider_id")
    sync.add_argument("dataset_id")
    sync.add_argument("--db", help="NewsDB path (default: $NEWS_DB_PATH)")
    sync.add_argument("--asof", help="only snapshots generated at or before this time")
    obs = sub.add_parser(
        "sync-observations",
        help="load an observation dataset into a VintageStore (live, or a replay with --asof)",
    )
    obs.add_argument("provider_id")
    obs.add_argument("dataset_id")
    obs.add_argument("--db", required=True, help="VintageStore path")
    obs.add_argument(
        "--asof", help="build a fresh replay store of what was known at this time"
    )
    obs.add_argument(
        "--require-complete", action="store_true", help="refuse partial snapshots"
    )
    schema = sub.add_parser("schema", help="write the contract's JSON Schemas")
    schema.add_argument("directory", type=Path)
    args = parser.parse_args(argv)

    try:
        if args.command == "schema":
            for path in write_schemas(args.directory):
                print(path)
            return 0
        registry = _registry(args)
        if args.command == "list":
            for provider in registry:
                for d in provider.datasets():
                    n = len(provider.list_snapshots(d.dataset_id))
                    print(
                        f"{d.provider_id}/{d.dataset_id}\t{d.record_kind.value}\t"
                        f"{d.visibility.value}\t{n} snapshots"
                    )
            return 0
        if args.command == "check":
            ok = True
            limit = None if args.all_snapshots else 5
            for provider in registry:
                report = check_provider_conformance(
                    provider, max_snapshots_per_dataset=limit
                )
                print(report.summary())
                ok = ok and report.ok
            return 0 if ok else 1
        if args.command == "sync-news":
            from data_loader.news import NewsDB

            from .sync import sync_news_to_db

            with NewsDB(args.db) as db:
                report = sync_news_to_db(
                    registry.get(args.provider_id), args.dataset_id, db, asof=args.asof
                )
            print(json.dumps(report.as_dict(), indent=2))
            return 0
        if args.command == "sync-observations":
            from data_loader.vintages import VintageStore

            from .observation_sync import (
                build_observation_replay_store,
                sync_observations_to_store,
            )

            provider = registry.get(args.provider_id)
            if args.asof:
                store, report = build_observation_replay_store(
                    provider,
                    args.dataset_id,
                    args.db,
                    args.asof,
                    require_complete=args.require_complete,
                )
            else:
                store = VintageStore(args.db)
                try:
                    report = sync_observations_to_store(
                        provider,
                        args.dataset_id,
                        store,
                        require_complete=args.require_complete,
                    )
                except BaseException:
                    store.close()
                    raise
            store.close()
            print(json.dumps(report.as_dict(), indent=2))
            return 0
    except ProviderError as exc:
        print(f"data providers: {exc}", file=sys.stderr)
        return 2
    return 2  # pragma: no cover - argparse enforces a command


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
