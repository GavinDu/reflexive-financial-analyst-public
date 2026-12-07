"""Canonicalize user portfolio inputs into the document's ``book`` key."""

from __future__ import annotations

import csv
import io
import math
from pathlib import Path
from typing import Any

from rfa.source_files import read_regular_source
from rfa.source_yaml import MAX_SOURCE_YAML_BYTES, load_source_yaml

# Historical public constant/entry point kept for the strict book test contract.
MAX_BOOK_YAML_BYTES = MAX_SOURCE_YAML_BYTES


def _load_unique_yaml(path: str | Path) -> Any:
    return load_source_yaml(path, context="book")


def _number(value: Any) -> float | None:
    """Missing financial fields are distinct from corrupt source measurements."""
    if value is None:
        return None
    if type(value) is str:
        source = value.strip()
        if not source or source.lower() in {"tbd", "null", "none"}:
            return None
    elif type(value) in (int, float):
        source = value
    else:
        raise ValueError("book financial field must be a numeric value or explicit TBD")
    try:
        number = float(source)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("invalid book financial numeric source") from exc
    if not math.isfinite(number):
        raise ValueError("nonfinite book financial numeric source")
    return number


def _ticker(value: Any) -> str:
    """An unidentified holding is not an ignorable zero-weight position."""
    if type(value) is not str:
        raise ValueError("invalid book ticker identity: string required")
    normalized = value.strip().upper()
    if not normalized or len(normalized) > 64 or not normalized.isprintable():
        raise ValueError(
            "invalid book ticker identity: nonempty printable symbol required"
        )
    return normalized


def _portfolio_items(portfolio: dict, field: str) -> list[dict]:
    if field not in portfolio:
        return []
    raw = portfolio[field]
    if (
        not isinstance(raw, list)
        or len(raw) > 10000
        or any(not isinstance(item, dict) for item in raw)
    ):
        raise ValueError(f"invalid portfolio {field} rows")
    return raw


MAX_HOLDINGS_CSV_BYTES = 8 * 1024 * 1024
MAX_HOLDINGS_CSV_ROWS = 10_000


def _read_holdings(path: str | Path) -> list[dict[str, Any]]:
    raw = read_regular_source(
        path, context="holdings CSV", max_bytes=MAX_HOLDINGS_CSV_BYTES
    )
    try:
        source = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("holdings CSV must be valid UTF-8") from exc
    out: list[dict[str, Any]] = []
    try:
        with io.StringIO(source, newline="") as fh:
            reader = csv.DictReader(fh, strict=True)
            fields = reader.fieldnames
            if (
                not fields
                or "ticker" not in fields
                or len(set(fields)) != len(fields)
                or any(
                    not isinstance(field, str) or not field.strip() for field in fields
                )
            ):
                raise ValueError("holdings CSV needs unique named ticker header")
            for count, row in enumerate(reader):
                if count >= MAX_HOLDINGS_CSV_ROWS:
                    raise ValueError("holdings CSV exceeds bounded row inventory")
                if None in row:
                    raise ValueError("holdings CSV has unlabeled extra columns")
                ticker = _ticker(row.get("ticker"))
                out.append(
                    {
                        "ticker": ticker,
                        "quantity": _number(row.get("quantity")),
                        "cost_basis": _number(row.get("cost_basis")),
                        "market_value": _number(row.get("market_value")),
                        "account": row.get("account") or None,
                        "notes": row.get("notes") or None,
                    }
                )
    except csv.Error as exc:
        raise ValueError("invalid holdings CSV syntax") from exc
    return out


def _read_portfolio(path: str | Path) -> dict[str, Any]:
    value = _load_unique_yaml(path) or {}
    if not isinstance(value, dict):
        raise ValueError("portfolio YAML must contain a mapping")
    return value


def apply(
    doc: dict[str, Any],
    holdings_file: str | None = None,
    portfolio_file: str | None = None,
    prices_file: str | None = None,
) -> dict[str, Any]:
    """Add a stable, serializable book without changing any other key."""
    portfolio = _read_portfolio(portfolio_file) if portfolio_file else {}
    holdings = _read_holdings(holdings_file) if holdings_file else []
    if not holdings and portfolio:
        for row in _portfolio_items(portfolio, "securities"):
            holdings.append(
                {
                    "ticker": _ticker(row.get("ticker")),
                    "quantity": _number(row.get("quantity")),
                    "cost_basis": _number(row.get("cost_basis")),
                    "market_value": _number(row.get("market_value")),
                    "account": row.get("broker"),
                    "notes": row.get("label"),
                }
            )
        for row in _portfolio_items(portfolio, "cash"):
            holdings.append(
                {
                    "ticker": "CASH",
                    "quantity": _number(row.get("balance")),
                    "cost_basis": 1.0,
                    "market_value": _number(row.get("balance")),
                    "account": row.get("account"),
                    "notes": "cash",
                }
            )
    prices = {}
    if prices_file:
        prices = _load_unique_yaml(prices_file) or {}
        if not isinstance(prices, dict):
            raise ValueError("prices file must be a mapping of ticker to price")
    total = 0.0
    positions = []
    for row in holdings:
        ticker = row["ticker"]
        px = _number(prices.get(ticker)) if prices else None
        qty = row.get("quantity")
        mv = row.get("market_value")
        if any(v is not None and v < 0 for v in (qty, px, mv)):
            raise ValueError("negative long-only book position or price")
        if mv is None and qty is not None and px is not None:
            mv = qty * px
        if qty is None and mv is not None and px not in (None, 0):
            qty = mv / px
        if any(v is not None and not math.isfinite(v) for v in (qty, px, mv)):
            raise ValueError("book derived position value overflow")
        position = dict(row)
        position.update({"quantity": qty, "market_value": mv, "price": px})
        positions.append(position)
        total += mv or 0.0
        if not math.isfinite(total):
            raise ValueError("book total market value overflow")
    for position in positions:
        position["weight"] = (
            position["market_value"] / total
            if total and position["market_value"] is not None
            else None
        )
    liabilities = portfolio.get("liabilities", []) or []
    value = {
        "asof": doc.get("asof") or portfolio.get("asof"),
        "positions": positions,
        "liabilities": liabilities,
        "total_market_value": total,
        "source": {
            "holdings": holdings_file,
            "portfolio": portfolio_file,
            "prices": prices_file,
        },
    }
    out = dict(doc)
    out["book"] = value
    return out
