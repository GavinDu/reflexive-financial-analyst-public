"""Conservative local CSV tax-lot parsing, not broker custody or tax advice.

Missing lot fields stay unknown. Malformed values are errors, never zeros or
'complete' inventory. This is a research-only source-format boundary.
"""

from __future__ import annotations

import csv
import re
from datetime import date
from decimal import Decimal
from io import StringIO
from pathlib import Path

from rfa.source_files import read_regular_source

MAX_LOT_CSV_BYTES = 1_048_576
MAX_LOT_ROWS = 10_000
_LOT_HEADER = (
    "ticker",
    "quantity",
    "cost_basis_per_unit",
    "acquired_at",
    "account",
    "tax_character",
)
_NUMBER = re.compile(r"(?:0|[1-9][0-9]{0,11})(?:\.[0-9]{1,12})?\Z")
_TICKER = re.compile(r"[A-Z0-9][A-Z0-9.\-]{0,31}\Z")
_UNKNOWN = {"", "tbd", "null"}


def _text(value: object, *, field: str, max_length: int = 128) -> str | None:
    if value is None or (type(value) is str and value.casefold() in _UNKNOWN):
        return None
    if (
        type(value) is not str
        or len(value) > max_length
        or value != value.strip()
        or not value.isprintable()
    ):
        raise ValueError(f"invalid tax lot {field} string")
    return value


def _amount(value: object, *, field: str, strictly_positive: bool) -> float | None:
    """Bounded base-ten price/quantity, never float(NaN/inf) or text coercion."""
    if value is None or (type(value) is str and value.casefold() in _UNKNOWN):
        return None
    if type(value) is not str or _NUMBER.fullmatch(value) is None:
        raise ValueError(f"invalid tax lot {field} number")
    decimal = Decimal(value)
    if strictly_positive and decimal <= 0:
        raise ValueError(f"invalid tax lot {field} must be positive")
    return float(decimal)


def _acquired(value: object) -> str | None:
    if value is None or (type(value) is str and value.casefold() in _UNKNOWN):
        return None
    if type(value) is not str or len(value) != 10:
        raise ValueError("invalid tax lot acquired_at date")
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError("invalid tax lot acquired_at date") from exc
    if parsed.isoformat() != value:
        raise ValueError("invalid tax lot acquired_at date")
    return value


def parse_lot_csv(raw: bytes) -> list[dict]:
    """Parse one bounded, complete local snapshot. Not independent receipts."""
    if type(raw) is not bytes or len(raw) > MAX_LOT_CSV_BYTES:
        raise ValueError("tax lot CSV must be bounded bytes")
    try:
        decoded = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("invalid tax lot CSV UTF-8") from exc
    if "\x00" in decoded:
        raise ValueError("invalid tax lot CSV NUL")
    reader = csv.DictReader(StringIO(decoded, newline=""), strict=True)
    if reader.fieldnames != list(_LOT_HEADER):
        raise ValueError("invalid tax lot CSV header")
    result: list[dict] = []
    try:
        for number, row in enumerate(reader, 1):
            if number > MAX_LOT_ROWS:
                raise ValueError("tax lot CSV exceeds reviewed row limit")
            if None in row or set(row) != set(_LOT_HEADER):
                raise ValueError("malformed tax lot CSV row")
            ticker_raw = _text(row["ticker"], field="ticker", max_length=32)
            ticker = ticker_raw.upper() if ticker_raw is not None else ""
            if _TICKER.fullmatch(ticker) is None:
                raise ValueError("invalid tax lot ticker")
            result.append(
                {
                    "ticker": ticker,
                    "quantity": _amount(
                        row["quantity"], field="quantity", strictly_positive=True
                    ),
                    "cost_basis_per_unit": _amount(
                        row["cost_basis_per_unit"],
                        field="cost basis",
                        strictly_positive=False,
                    ),
                    "acquired_at": _acquired(row["acquired_at"]),
                    "account": _text(row["account"], field="account"),
                    "tax_character": _text(row["tax_character"], field="tax_character"),
                }
            )
    except csv.Error as exc:
        raise ValueError("malformed tax lot CSV") from exc
    return result


def load_lots(path: str | Path) -> list[dict]:
    """Use the shared no-follow, unchanged local file descriptor reader."""
    source = Path(path)
    if not source.exists():
        if source.is_symlink():
            raise ValueError("linked or unsafe tax lot CSV")
        return []
    raw = read_regular_source(
        source, context="tax lot CSV", max_bytes=MAX_LOT_CSV_BYTES
    )
    return parse_lot_csv(raw)


def lot_format_ready(lot: dict) -> bool:
    """Complete *local fields*, not independently witnessed broker inventory."""
    if not isinstance(lot, dict):
        return False
    quantity = lot.get("quantity")
    basis = lot.get("cost_basis_per_unit")
    acquired = lot.get("acquired_at")
    try:
        date_ok = (
            type(acquired) is str
            and len(acquired) == 10
            and acquired == _acquired(acquired)
        )
    except ValueError:
        return False
    return (
        type(quantity) is float
        and 0 < quantity < 1e12
        and type(basis) is float
        and 0 <= basis < 1e12
        and date_ok
        and type(lot.get("account")) is str
        and bool(lot["account"].strip())
        and type(lot.get("tax_character")) is str
        and bool(lot["tax_character"].strip())
    )
