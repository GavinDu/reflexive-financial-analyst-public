"""Chronological research splits and one-shot final-holdout access ledger."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

_HASH = set("0123456789abcdef")


def _clock(value: str, field: str) -> datetime:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a timezone-aware ISO timestamp")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"invalid {field}") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"{field} must be timezone-aware")
    return parsed


def _hash(value: object, field: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in _HASH for character in value)
    ):
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")


def _digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
        .encode()
    ).hexdigest()


class ResearchDataSplit(BaseModel):
    """Disjoint exploratory, validation and final-holdout ranges on one panel."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    schema_version: Literal["rfa/research-data-split/1"] = "rfa/research-data-split/1"
    split_id: str = Field(min_length=1, max_length=160)
    holdout_id: str = Field(min_length=1, max_length=160)
    source_panel_sha256: str
    horizon_sessions: Literal[21] = 21
    embargo_sessions: Literal[21] = 21
    exploratory_start_idx: int = Field(ge=0)
    exploratory_end_idx: int = Field(ge=0)
    validation_start_idx: int = Field(ge=0)
    validation_end_idx: int = Field(ge=0)
    holdout_start_idx: int = Field(ge=0)
    holdout_end_idx: int = Field(ge=0)
    registered_at: str
    split_sha256: str

    @model_validator(mode="after")
    def validate_boundaries(self):
        if not self.split_id.strip() or not self.holdout_id.strip():
            raise ValueError("research split identifiers cannot be blank")
        _hash(self.source_panel_sha256, "research split source panel")
        _clock(self.registered_at, "research split registration time")
        if not (
            self.exploratory_start_idx <= self.exploratory_end_idx
            < self.validation_start_idx
            <= self.validation_end_idx
            < self.holdout_start_idx
            <= self.holdout_end_idx
        ):
            raise ValueError("exploratory, validation and holdout ranges overlap or are invalid")
        if (
            self.exploratory_end_idx + self.embargo_sessions
            >= self.validation_start_idx
        ):
            raise ValueError("exploratory-to-validation label horizon is not purged")
        if (
            self.validation_end_idx + self.embargo_sessions
            >= self.holdout_start_idx
        ):
            raise ValueError("validation-to-holdout label horizon is not purged")
        _hash(self.split_sha256, "research split manifest")
        return self


def make_research_data_split(
    *,
    split_id: str,
    holdout_id: str,
    source_panel_sha256: str,
    exploratory_start_idx: int,
    exploratory_end_idx: int,
    validation_start_idx: int,
    validation_end_idx: int,
    holdout_start_idx: int,
    holdout_end_idx: int,
    registered_at: str,
) -> ResearchDataSplit:
    payload = {
        "schema_version": "rfa/research-data-split/1",
        "split_id": split_id,
        "holdout_id": holdout_id,
        "source_panel_sha256": source_panel_sha256,
        "horizon_sessions": 21,
        "embargo_sessions": 21,
        "exploratory_start_idx": exploratory_start_idx,
        "exploratory_end_idx": exploratory_end_idx,
        "validation_start_idx": validation_start_idx,
        "validation_end_idx": validation_end_idx,
        "holdout_start_idx": holdout_start_idx,
        "holdout_end_idx": holdout_end_idx,
        "registered_at": registered_at,
    }
    return ResearchDataSplit(**payload, split_sha256=_digest(payload))


def verify_research_data_split(split: ResearchDataSplit) -> None:
    if not isinstance(split, ResearchDataSplit):
        raise TypeError("validated research data split required")
    split = ResearchDataSplit.model_validate(split.model_dump())
    payload = split.model_dump(mode="json", exclude={"split_sha256"})
    if _digest(payload) != split.split_sha256:
        raise ValueError("research split manifest checksum mismatch")


class HoldoutAccessReceipt(BaseModel):
    """Immutable record that a specific final holdout was opened exactly once."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    sequence: int = Field(ge=1)
    holdout_id: str = Field(min_length=1, max_length=160)
    split_manifest_sha256: str
    source_panel_sha256: str
    holdout_start_idx: int = Field(ge=0)
    holdout_end_idx: int = Field(ge=0)
    protocol_sha256: str
    accessed_at: str
    purpose: str = Field(min_length=1, max_length=240)
    previous_receipt_sha256: str | None = None
    receipt_sha256: str

    @model_validator(mode="after")
    def validate_receipt(self):
        if not self.holdout_id.strip() or not self.purpose.strip():
            raise ValueError("holdout access identity and purpose cannot be blank")
        _hash(self.split_manifest_sha256, "holdout split manifest")
        _hash(self.source_panel_sha256, "holdout source panel")
        if self.holdout_start_idx > self.holdout_end_idx:
            raise ValueError("invalid holdout index range")
        _hash(self.protocol_sha256, "holdout protocol")
        _clock(self.accessed_at, "holdout access time")
        if self.sequence == 1 and self.previous_receipt_sha256 is not None:
            raise ValueError("holdout access genesis cannot have a predecessor")
        if self.sequence > 1:
            _hash(self.previous_receipt_sha256, "previous holdout receipt")
        _hash(self.receipt_sha256, "holdout access receipt")
        return self


def verify_holdout_access_receipt(receipt: HoldoutAccessReceipt) -> None:
    if not isinstance(receipt, HoldoutAccessReceipt):
        raise TypeError("validated holdout access receipt required")
    receipt = HoldoutAccessReceipt.model_validate(receipt.model_dump())
    payload = receipt.model_dump(mode="json", exclude={"receipt_sha256"})
    if _digest(payload) != receipt.receipt_sha256:
        raise ValueError("holdout access receipt checksum mismatch")


def verify_holdout_access_history(receipts: list[HoldoutAccessReceipt]) -> None:
    if not isinstance(receipts, list):
        raise TypeError("holdout access history must be a list")
    if len(receipts) > 10000:
        raise ValueError("holdout access history exceeds audit limit")
    seen_holdouts = set()
    seen_split_ranges = set()
    previous = None
    previous_time = None
    for receipt in receipts:
        verify_holdout_access_receipt(receipt)
        if receipt.holdout_id in seen_holdouts:
            raise ValueError("final holdout was accessed more than once")
        seen_holdouts.add(receipt.holdout_id)
        split_range = (
            receipt.source_panel_sha256,
            receipt.holdout_start_idx,
            receipt.holdout_end_idx,
        )
        if split_range in seen_split_ranges:
            raise ValueError("final holdout source-panel range was accessed more than once")
        seen_split_ranges.add(split_range)
        current_time = _clock(receipt.accessed_at, "holdout access time")
        if previous is None:
            if receipt.sequence != 1 or receipt.previous_receipt_sha256 is not None:
                raise ValueError("invalid holdout access ledger genesis")
        else:
            if (
                receipt.sequence != previous.sequence + 1
                or receipt.previous_receipt_sha256 != previous.receipt_sha256
                or current_time < previous_time
            ):
                raise ValueError("broken holdout access ledger chain")
        previous = receipt
        previous_time = current_time


class HoldoutAccessLedger:
    """SQLite-backed, append-only one-shot ledger with transactional uniqueness."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if str(path) == ":memory:":
            raise ValueError("holdout access ledger requires durable filesystem storage")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS holdout_access (
                    sequence INTEGER PRIMARY KEY,
                    holdout_id TEXT NOT NULL UNIQUE,
                    split_manifest_sha256 TEXT NOT NULL UNIQUE,
                    source_panel_sha256 TEXT NOT NULL,
                    holdout_start_idx INTEGER NOT NULL,
                    holdout_end_idx INTEGER NOT NULL,
                    protocol_sha256 TEXT NOT NULL,
                    accessed_at TEXT NOT NULL,
                    purpose TEXT NOT NULL,
                    previous_receipt_sha256 TEXT,
                    receipt_sha256 TEXT NOT NULL UNIQUE,
                    UNIQUE(source_panel_sha256, holdout_start_idx, holdout_end_idx)
                )
                """
            )

    def _connect(self):
        connection = sqlite3.connect(
            self.path, timeout=15.0, isolation_level=None
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=FULL")
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    def history(self) -> list[HoldoutAccessReceipt]:
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT * FROM holdout_access ORDER BY sequence"
            ).fetchall()
        receipts = [
            HoldoutAccessReceipt.model_validate(dict(row)) for row in rows
        ]
        if receipts:
            verify_holdout_access_history(receipts)
        return receipts

    def record_access(
        self,
        *,
        split: ResearchDataSplit,
        protocol_sha256: str,
        accessed_at: str,
        purpose: str,
    ) -> HoldoutAccessReceipt:
        verify_research_data_split(split)
        _hash(protocol_sha256, "holdout protocol")
        access_time = _clock(accessed_at, "holdout access time")
        if access_time < _clock(split.registered_at, "research split registration time"):
            raise PermissionError("final holdout cannot be accessed before split registration")
        if not isinstance(purpose, str) or not purpose.strip():
            raise ValueError("holdout access purpose is required")
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            rows = connection.execute(
                "SELECT * FROM holdout_access ORDER BY sequence"
            ).fetchall()
            history = [
                HoldoutAccessReceipt.model_validate(dict(row)) for row in rows
            ]
            if history:
                verify_holdout_access_history(history)
            if any(
                item.holdout_id == split.holdout_id
                or item.split_manifest_sha256 == split.split_sha256
                or (
                    item.source_panel_sha256 == split.source_panel_sha256
                    and item.holdout_start_idx == split.holdout_start_idx
                    and item.holdout_end_idx == split.holdout_end_idx
                )
                for item in history
            ):
                raise PermissionError("final holdout has already been accessed")
            previous = history[-1] if history else None
            payload = {
                "sequence": len(history) + 1,
                "holdout_id": split.holdout_id,
                "split_manifest_sha256": split.split_sha256,
                "source_panel_sha256": split.source_panel_sha256,
                "holdout_start_idx": split.holdout_start_idx,
                "holdout_end_idx": split.holdout_end_idx,
                "protocol_sha256": protocol_sha256,
                "accessed_at": accessed_at,
                "purpose": purpose,
                "previous_receipt_sha256": (
                    previous.receipt_sha256 if previous is not None else None
                ),
            }
            receipt = HoldoutAccessReceipt(
                **payload,
                receipt_sha256=_digest(payload),
            )
            connection.execute(
                """
                INSERT INTO holdout_access (
                    sequence, holdout_id, split_manifest_sha256,
                    source_panel_sha256, holdout_start_idx, holdout_end_idx,
                    protocol_sha256, accessed_at, purpose,
                    previous_receipt_sha256, receipt_sha256
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    receipt.sequence,
                    receipt.holdout_id,
                    receipt.split_manifest_sha256,
                    receipt.source_panel_sha256,
                    receipt.holdout_start_idx,
                    receipt.holdout_end_idx,
                    receipt.protocol_sha256,
                    receipt.accessed_at,
                    receipt.purpose,
                    receipt.previous_receipt_sha256,
                    receipt.receipt_sha256,
                ),
            )
            connection.execute("COMMIT")
            return receipt
        except Exception:
            try:
                connection.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            connection.close()
