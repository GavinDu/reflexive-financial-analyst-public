"""Content-addressed research manifests and hash-chained append-only audit log.

Integrity detects accidental mutation and ordinary row edits. It is NOT a
signature against a privileged attacker who can replace the full database.
Production custody requires external immutable storage and attestation.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
from datetime import UTC, datetime
from pathlib import Path


def _encoded(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def sha256_file(path: str | Path) -> str:
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def git_revision(root: str | Path) -> dict:
    """Record repository commit and dirty status; cannot infer cleaned code."""
    try:
        p = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        dirty = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "clean": False, "status": "unknown_revision"}
    return {
        "commit": p.stdout.strip(),
        "clean": not bool(dirty.stdout.strip()),
        "status": "recorded",
    }


def build_manifest(
    *,
    decision_asof: str,
    files: dict[str, str | Path],
    config: dict,
    source_version: dict,
) -> dict:
    dt = datetime.fromisoformat(decision_asof)
    if dt.tzinfo is None:
        raise ValueError("decision_asof needs an explicit timezone")
    if not files:
        raise ValueError("manifest requires source files")
    paths = {}
    for name, path in sorted(files.items()):
        key = str(name)
        if not key or key in paths:
            raise ValueError("manifest source names must be unique")
        paths[key] = {"path": str(Path(path).resolve()), "sha256": sha256_file(path)}
    data = {
        "schema": "rfa/run-manifest/1",
        "decision_asof": dt.astimezone(UTC).isoformat(),
        "inputs": paths,
        "config": config,
        "source_version": source_version,
    }
    data["manifest_sha256"] = hashlib.sha256(_encoded(data)).hexdigest()
    return data


def verify_manifest(manifest: dict) -> None:
    value = dict(manifest)
    recorded = value.pop("manifest_sha256", "")
    if hashlib.sha256(_encoded(value)).hexdigest() != recorded:
        raise ValueError("manifest content hash mismatch")
    for item in manifest["inputs"].values():
        if sha256_file(item["path"]) != item["sha256"]:
            raise ValueError("source file changed since manifest was written")


def write_manifest(manifest: dict, directory: str | Path) -> Path:
    verify_manifest(manifest)
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    digest = manifest["manifest_sha256"]
    if not isinstance(digest, str) or len(digest) != 64:
        raise ValueError("invalid manifest digest")
    path = root / (digest + ".json")
    if path.exists():
        old = json.loads(path.read_text())
        if old != manifest:
            raise ValueError("existing content-addressed manifest differs")
    else:
        try:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(json.dumps(manifest, indent=2, sort_keys=True))
                stream.write("\n")
        except FileExistsError:
            if json.loads(path.read_text()) != manifest:
                raise ValueError("concurrent manifest replacement")
    return path


class AuditLog:
    """Hash-linked SQLite decisions, serialized with BEGIN IMMEDIATE."""

    def __init__(self, path: str | Path):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(p)
        self.conn.execute("""CREATE TABLE IF NOT EXISTS audit_events(
            sequence INTEGER PRIMARY KEY AUTOINCREMENT,
            recorded_at TEXT NOT NULL,
            event_type TEXT NOT NULL,
            payload TEXT NOT NULL,
            previous_sha256 TEXT NOT NULL,
            event_sha256 TEXT NOT NULL UNIQUE)""")
        self.conn.executescript("""
        CREATE TRIGGER IF NOT EXISTS audit_no_update
        BEFORE UPDATE ON audit_events
        BEGIN SELECT RAISE(ABORT, 'audit log append only'); END;
        CREATE TRIGGER IF NOT EXISTS audit_no_delete
        BEFORE DELETE ON audit_events
        BEGIN SELECT RAISE(ABORT, 'audit log append only'); END;
        """)
        self.conn.commit()

    def append(
        self, event_type: str, payload: dict, recorded_at: str | None = None
    ) -> str:
        if (
            not isinstance(event_type, str)
            or not event_type.strip()
            or not isinstance(payload, dict)
        ):
            raise ValueError("invalid audit event")
        when = datetime.now(UTC).isoformat() if recorded_at is None else recorded_at
        if not isinstance(when, str) or not when:
            raise ValueError("audit event needs UTC timestamp")
        dt = datetime.fromisoformat(when)
        if dt.tzinfo is None:
            raise ValueError("audit event needs UTC timestamp")
        when = dt.astimezone(UTC).isoformat()
        encoded_payload = _encoded(payload).decode()
        try:
            self.conn.execute("BEGIN IMMEDIATE")
            # Ordinary privileged row edits can leave the final tip present
            # while making the prior chain inconsistent. Never extend an
            # unverified audit history merely because the last row exists.
            self.verify()
            prior = self.conn.execute(
                "SELECT sequence,event_sha256,recorded_at FROM audit_events "
                "ORDER BY sequence DESC LIMIT 1"
            ).fetchone()
            # A caller-provided historic timestamp must not reorder the local
            # chain, even though external trusted clock custody is absent.
            if prior and dt < datetime.fromisoformat(prior[2]):
                raise ValueError("audit clock moved backward")
            next_sequence = int(prior[0]) + 1 if prior else 1
            previous = str(prior[1]) if prior else "0" * 64
            digest = hashlib.sha256(
                _encoded([next_sequence, when, event_type, encoded_payload, previous])
            ).hexdigest()
            self.conn.execute(
                "INSERT INTO audit_events(sequence,recorded_at,event_type,"
                "payload,previous_sha256,event_sha256) VALUES(?,?,?,?,?,?)",
                (next_sequence, when, event_type, encoded_payload, previous, digest),
            )
            self.conn.commit()
            return digest
        except BaseException:
            self.conn.rollback()
            raise

    def verify(self, expected_tip_sha256: str | None = None) -> dict:
        """Verify the local chain, optionally against an EXTERNALLY PINNED tip.

        Without a separately trusted expected tip, wholesale truncation or
        replacement of the SQLite file cannot be detected. This is a local
        integrity check, never a WORM attestation.
        """
        if expected_tip_sha256 is not None and (
            len(expected_tip_sha256) != 64
            or any(ch not in "0123456789abcdef" for ch in expected_tip_sha256)
        ):
            raise ValueError("expected audit tip must be SHA-256")
        rows = self.conn.execute(
            "SELECT sequence,recorded_at,event_type,payload,"
            "previous_sha256,event_sha256 "
            "FROM audit_events ORDER BY sequence"
        ).fetchall()
        prior = "0" * 64
        last_instant: datetime | None = None
        for expected, row in enumerate(rows, start=1):
            sequence, when, event_type, payload, previous, stored = row
            # A self-consistent digest over a forged event does not validate
            # its chronological or document contracts. Reapply the same
            # invariants on replay that the append boundary enforces.
            try:
                instant = datetime.fromisoformat(when)
                decoded = json.loads(payload)
                if (
                    instant.tzinfo is None
                    or instant.astimezone(UTC).isoformat() != when
                    or not isinstance(event_type, str)
                    or not event_type.strip()
                    or not isinstance(decoded, dict)
                    or _encoded(decoded).decode() != payload
                ):
                    raise ValueError("invalid audit event contract")
            except (ValueError, TypeError, AttributeError) as exc:
                raise ValueError("invalid audit event chronology or payload") from exc
            if last_instant is not None and instant < last_instant:
                raise ValueError("audit event timeline moved backward")
            correct = hashlib.sha256(
                _encoded([sequence, when, event_type, payload, previous])
            ).hexdigest()
            if sequence != expected or previous != prior or stored != correct:
                raise ValueError("audit event chain tampered or missing")
            prior = stored
            last_instant = instant
        if expected_tip_sha256 is not None and prior != expected_tip_sha256:
            raise ValueError("audit chain disagrees with externally pinned tip")
        return {
            "n_events": len(rows),
            "tip_sha256": prior,
            "verified": bool(rows),
            "external_tip_checked": expected_tip_sha256 is not None,
        }

    def close(self) -> None:
        self.conn.close()
