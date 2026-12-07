"""Google Drive news-event source plugin.

This adapter is deliberately read-only with respect to Google Drive. It lists
news files from a configured Drive folder, downloads/export them through the
configured ``gws`` CLI, normalizes their producer-specific fields into the
canonical :class:`data_loader.news.NewsEvent` contract, validates the batch,
and upserts valid events into ``NewsDB``.

The analyst core never calls this module directly. Run the sync on a schedule
or before a briefing, then let the core read the local SQLite contract.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .news import NewsDB, validate_news_events

DEFAULT_FILE_PREFIX = "market_news_contract"
DEFAULT_DB = Path("news/news.sqlite3")
DEFAULT_GWS_BIN = "gws"
SUPPORTED_MIME_TYPES = {
    "application/json",
    "application/vnd.google-apps.document",
}
_CANONICAL_KEYS = {
    "published_at",
    "source",
    "url",
    "headline",
    "summary",
    "entities",
    "event_type",
    "sentiment",
    "severity",
    "reliability",
    "fetched_at",
    "dedup_key",
    "id",
}


@dataclass(frozen=True)
class DriveNewsConfig:
    """Configuration for one Drive news folder."""

    folder_id: str
    db_path: Path = DEFAULT_DB
    gws_bin: str = DEFAULT_GWS_BIN
    file_prefix: str = DEFAULT_FILE_PREFIX
    page_size: int = 100

    @classmethod
    def from_env(
        cls, folder_id: str | None = None, **overrides: Any
    ) -> DriveNewsConfig:
        selected = folder_id or os.environ.get("GOOGLE_DRIVE_NEWS_FOLDER_ID")
        if not selected:
            raise ValueError(
                "Drive news folder is required; pass folder_id or set "
                "GOOGLE_DRIVE_NEWS_FOLDER_ID"
            )
        db = overrides.pop("db_path", os.environ.get("NEWS_DB_PATH", str(DEFAULT_DB)))
        return cls(
            folder_id=selected,
            db_path=Path(db),
            gws_bin=overrides.pop(
                "gws_bin", os.environ.get("GWS_BIN", DEFAULT_GWS_BIN)
            ),
            file_prefix=overrides.pop(
                "file_prefix",
                os.environ.get("GOOGLE_DRIVE_NEWS_FILE_PREFIX", DEFAULT_FILE_PREFIX),
            ),
            page_size=int(overrides.pop("page_size", 100)),
            **overrides,
        )


@dataclass
class DriveNewsSyncReport:
    """Structured result for monitoring and tests."""

    folder_id: str
    dry_run: bool
    files_scanned: int = 0
    files_with_events: int = 0
    files_skipped: int = 0
    events_seen: int = 0
    events_valid: int = 0
    events_invalid: int = 0
    rows_upserted: int = 0
    skipped_files: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def as_dict(self) -> dict[str, Any]:
        return asdict(self) | {"ok": self.ok}


class DriveNewsSource:
    """Read-only Google Drive adapter for daily news-event documents."""

    def __init__(self, config: DriveNewsConfig):
        self.config = config

    def _run(self, args: Sequence[str], *, output: Path | None = None) -> str:
        cmd = [self.config.gws_bin, *args]
        if output is not None:
            cmd.extend(["--output", str(output)])
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode:
            detail = (result.stderr or result.stdout).strip()
            raise RuntimeError(
                f"command failed ({result.returncode}): {shlex.join(cmd)}: {detail[:500]}"
            )
        return result.stdout

    def list_files(self) -> list[dict[str, Any]]:
        """List candidate files, using gws pagination and Drive-side filtering."""
        # The Drive API query must contain the raw folder ID, not its URL encoding.
        query = f"'{self.config.folder_id}' in parents and trashed = false"
        params = json.dumps(
            {
                "q": query,
                "pageSize": self.config.page_size,
                "fields": "files(id,name,mimeType,modifiedTime),nextPageToken",
            }
        )
        output = self._run(
            [
                "drive",
                "files",
                "list",
                "--params",
                params,
                "--format",
                "json",
                "--page-all",
                "--page-limit",
                "20",
            ]
        )
        pages = _json_documents(output)
        files: list[dict[str, Any]] = []
        for page in pages:
            for item in page.get("files", []):
                if (
                    isinstance(item, dict)
                    and str(item.get("name", "")).startswith(self.config.file_prefix)
                    and item.get("mimeType") in SUPPORTED_MIME_TYPES
                ):
                    files.append(item)
        # The same file can appear in replayed/paginated output; preserve order.
        unique: dict[str, dict[str, Any]] = {}
        for item in files:
            if item.get("id"):
                unique[str(item["id"])] = item
        return list(unique.values())

    def _download(self, item: dict[str, Any], temp_dir: Path) -> str:
        file_id = str(item["id"])
        if item.get("mimeType") == "application/json":
            params = json.dumps({"fileId": file_id, "alt": "media"})
            return self._run(
                [
                    "drive",
                    "files",
                    "get",
                    "--params",
                    params,
                    "--format",
                    "json",
                ]
            )
        target = temp_dir / f"{file_id}.txt"
        params = json.dumps({"fileId": file_id, "mimeType": "text/plain"})
        self._run(
            [
                "drive",
                "files",
                "export",
                "--params",
                params,
                "--format",
                "json",
            ],
            output=target,
        )
        return target.read_text(encoding="utf-8-sig") if target.exists() else ""

    def sync(self, *, dry_run: bool = False) -> DriveNewsSyncReport:
        report = DriveNewsSyncReport(folder_id=self.config.folder_id, dry_run=dry_run)
        try:
            files = self.list_files()
        except (
            OSError,
            ValueError,
            TypeError,
            subprocess.CalledProcessError,
            subprocess.TimeoutExpired,
        ) as exc:  # Drive is optional and must not break the core.
            report.errors.append(f"list: {type(exc).__name__}: {exc}")
            return report
        report.files_scanned = len(files)
        all_raw: list[dict[str, Any]] = []
        # gws validates --output against its current working directory, so
        # keep the transient export directory inside the project checkout.
        with tempfile.TemporaryDirectory(
            prefix=".rfa-drive-news-", dir=Path.cwd()
        ) as temp:
            temp_dir = Path(temp)
            for item in files:
                name = str(item.get("name", item.get("id", "<unnamed>")))
                try:
                    payload = _parse_json_payload(self._download(item, temp_dir))
                    raw_events = _extract_events(payload)
                    if not raw_events:
                        report.files_skipped += 1
                        report.skipped_files.append(name)
                        continue
                    report.files_with_events += 1
                    report.events_seen += len(raw_events)
                    all_raw.extend(_normalize_event(raw) for raw in raw_events)
                except (
                    OSError,
                    ValueError,
                    TypeError,
                    KeyError,
                    subprocess.CalledProcessError,
                    subprocess.TimeoutExpired,
                ) as exc:  # One malformed file must not block others.
                    report.files_skipped += 1
                    report.skipped_files.append(name)
                    report.errors.append(f"{name}: {type(exc).__name__}: {exc}")

        validation = validate_news_events(all_raw)
        report.events_valid = len(validation.valid)
        report.events_invalid = len(validation.invalid)
        if not dry_run and validation.valid:
            db = NewsDB(self.config.db_path)
            try:
                report.rows_upserted = len(db.upsert_many(validation.valid))
            finally:
                db.close()
        return report


def _json_documents(text: str) -> list[dict[str, Any]]:
    """Parse normal JSON or gws page-all NDJSON output."""
    text = text.strip()
    if not text:
        return []
    try:
        value = json.loads(text)
        return value if isinstance(value, list) else [value]
    except json.JSONDecodeError:
        pages = []
        for line in text.splitlines():
            line = line.strip()
            if line:
                value = json.loads(line)
                if isinstance(value, dict):
                    pages.append(value)
        return pages


def _parse_json_payload(text: str) -> Any:
    text = text.lstrip("\ufeff \r\n\t")
    if not text:
        return None
    return json.loads(text)


def _extract_events(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]
    if isinstance(payload, dict):
        events = payload.get("events")
        if isinstance(events, list):
            return [x for x in events if isinstance(x, dict)]
        # Permit a single canonical event document.
        if "headline" in payload:
            return [payload]
    return []


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")[:120]


def _normalize_event(raw: dict[str, Any]) -> dict[str, Any]:
    """Map known producer aliases and drop producer-only envelope fields."""
    published = raw.get("published_at", raw.get("publication_time"))
    if published is None:
        published = raw.get("published")
    if published is None:
        raise ValueError("missing publication timestamp")
    source = str(raw.get("source", "drive-news"))
    headline = str(raw.get("headline", "")).strip()
    if not headline:
        raise ValueError("missing headline")
    entities = raw.get("entities", raw.get("tickers", [])) or []
    if isinstance(entities, str):
        entities = [entities]
    event_type = raw.get("event_type", "macro")
    dedup = raw.get("dedup_key")
    if not dedup:
        day = str(published)[:10]
        dedup = f"{source.lower()}|{day}|{_slug(headline)}"
    # Do not carry producer-local numeric IDs: daily files often restart at 1.
    # NewsDB will derive a globally stable ID from dedup_key.
    normalized = {
        "id": "",
        "published_at": published,
        "source": source,
        "url": str(raw.get("url", "") or ""),
        "headline": headline,
        "summary": str(raw.get("summary", "") or ""),
        "entities": [str(x) for x in entities],
        "event_type": event_type,
        "sentiment": raw.get("sentiment", 0.0),
        "severity": raw.get("severity", 0.0),
        "reliability": raw.get("reliability", 0.0),
        "fetched_at": raw.get("fetched_at", datetime.now(UTC).isoformat()),
        "dedup_key": str(dedup),
    }
    return {key: value for key, value in normalized.items() if key in _CANONICAL_KEYS}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sync news events from a Google Drive folder into NewsDB."
    )
    parser.add_argument(
        "--folder-id",
        default=None,
        help="Drive folder ID; defaults to GOOGLE_DRIVE_NEWS_FOLDER_ID",
    )
    parser.add_argument(
        "--db",
        default=None,
        help="NewsDB path; defaults to NEWS_DB_PATH or news/news.sqlite3",
    )
    parser.add_argument("--gws-bin", default=None, help="gws executable path")
    parser.add_argument("--prefix", default=None, help="Candidate filename prefix")
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate without writing NewsDB"
    )
    args = parser.parse_args(argv)
    overrides = {
        key: value
        for key, value in {
            "db_path": args.db,
            "gws_bin": args.gws_bin,
            "file_prefix": args.prefix,
        }.items()
        if value is not None
    }
    try:
        config = DriveNewsConfig.from_env(args.folder_id, **overrides)
        report = DriveNewsSource(config).sync(dry_run=args.dry_run)
    except (
        OSError,
        ValueError,
        TypeError,
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
    ) as exc:
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}))
        return 2
    print(json.dumps(report.as_dict(), indent=2))
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
