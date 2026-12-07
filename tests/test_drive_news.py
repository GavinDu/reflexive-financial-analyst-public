import json
import stat
from pathlib import Path

from data_loader import NewsDB
from data_loader.drive_news import DriveNewsConfig, DriveNewsSource


def _fake_gws(tmp_path: Path) -> Path:
    payloads = {
        "json-1": {
            "events": [
                {
                    "id": 1,
                    "publication_time": "2026-10-23T06:00:00Z",
                    "source": "Reuters",
                    "headline": "Oil supply shock",
                    "summary": "Supply risk rises.",
                    "tickers": ["SPY"],
                    "event_type": "energy",
                    "sentiment": -0.4,
                    "severity": 0.8,
                    "reliability": 0.9,
                    "dedup_key": "reuters|2026-10-23|oil-supply-shock",
                }
            ]
        },
        "doc-1": {
            "events": [
                {
                    "id": 1,  # producer IDs restart; plugin must not collide on this
                    "published_at": "2026-10-24T06:00:00+00:00",
                    "source": "Bloomberg",
                    "headline": "Rates stabilize",
                    "entities": ["TLT"],
                    "event_type": "macro",
                    "sentiment": 0.2,
                    "severity": 0.5,
                    "reliability": 0.8,
                    "dedup_key": "bloomberg|2026-10-24|rates-stabilize",
                }
            ]
        },
        "empty-doc": {},
    }
    payload_path = tmp_path / "payloads.json"
    payload_path.write_text(json.dumps(payloads))
    script = tmp_path / "gws"
    script.write_text(
        """#!/usr/bin/env python3
import json, sys
from pathlib import Path
payloads = json.loads(Path(sys.argv[1]).read_text())
args = sys.argv[2:]
if 'list' in args:
    print(json.dumps({'files': [
      {'id':'json-1','name':'market_news_contract_20261023.json','mimeType':'application/json'},
      {'id':'doc-1','name':'market_news_contract_20261024.json','mimeType':'application/vnd.google-apps.document'},
      {'id':'empty-doc','name':'market_news_contract_20261025.json','mimeType':'application/vnd.google-apps.document'},
      {'id':'ignored','name':'notes.txt','mimeType':'text/plain'}
    ]}))
elif 'get' in args:
    fid = json.loads(args[args.index('--params') + 1])['fileId']
    print(json.dumps(payloads[fid]))
elif 'export' in args:
    fid = json.loads(args[args.index('--params') + 1])['fileId']
    out = Path(args[args.index('--output') + 1])
    out.write_text(json.dumps(payloads[fid]))
    print(json.dumps({'status':'success'}))
else:
    raise SystemExit(2)
"""
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script, payload_path


def test_drive_source_syncs_and_deduplicates(tmp_path):
    gws, _ = _fake_gws(tmp_path)
    db_path = tmp_path / "news.sqlite3"
    source = DriveNewsSource(
        DriveNewsConfig(
            folder_id="folder-123",
            db_path=db_path,
            gws_bin=f"{gws} {tmp_path / 'payloads.json'}",
        )
    )
    # gws_bin is normally one executable; use a small wrapper for the fixture argument.
    wrapper = tmp_path / "gws-wrapper"
    wrapper.write_text(
        f"#!/bin/sh\nexec '{gws}' '{tmp_path / 'payloads.json'}' \"$@\"\n"
    )
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR)
    source = DriveNewsSource(
        DriveNewsConfig(folder_id="folder-123", db_path=db_path, gws_bin=str(wrapper))
    )

    report = source.sync()

    assert report.ok
    assert report.files_scanned == 3
    assert report.files_with_events == 2
    assert report.files_skipped == 1
    assert report.events_seen == 2
    assert report.events_valid == 2
    assert report.rows_upserted == 2
    db = NewsDB(db_path)
    try:
        assert db.count() == 2
        assert {e.headline for e in db.query(limit=10)} == {
            "Oil supply shock",
            "Rates stabilize",
        }
    finally:
        db.close()


def test_drive_source_dry_run_does_not_write(tmp_path):
    gws, _ = _fake_gws(tmp_path)
    wrapper = tmp_path / "gws-wrapper"
    wrapper.write_text(
        f"#!/bin/sh\nexec '{gws}' '{tmp_path / 'payloads.json'}' \"$@\"\n"
    )
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR)
    db_path = tmp_path / "news.sqlite3"
    source = DriveNewsSource(
        DriveNewsConfig(folder_id="folder-123", db_path=db_path, gws_bin=str(wrapper))
    )

    report = source.sync(dry_run=True)

    assert report.ok
    assert report.events_valid == 2
    assert report.rows_upserted == 0
    assert not db_path.exists()
