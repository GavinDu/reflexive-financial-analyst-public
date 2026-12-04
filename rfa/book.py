"""Canonicalize user portfolio inputs into the document's ``book`` key."""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import yaml


MAX_BOOK_YAML_BYTES = 8 * 1024 * 1024


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """Safe YAML subset with duplicate keys and bounded nesting depth."""

    def __init__(self, stream):
        super().__init__(stream)
        self._source_depth = 0

    def compose_node(self, parent, index):
        self._source_depth += 1
        try:
            if self._source_depth > 64:
                raise ValueError("book YAML nesting depth exceeds safety limit")
            return super().compose_node(parent, index)
        finally:
            self._source_depth -= 1


def _unique_mapping(loader: _UniqueKeySafeLoader, node, deep=False):
    loader.flatten_mapping(node)
    seen = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            if key in seen:
                raise ValueError(f"duplicate portfolio YAML key: {key!r}")
            seen.add(key)
        except TypeError as exc:
            raise ValueError("unhashable portfolio YAML mapping key") from exc
    return yaml.SafeLoader.construct_mapping(loader, node, deep=deep)


_UniqueKeySafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping)


def _load_unique_yaml(path: str | Path) -> Any:
    # Bound bytes before decoding/parsing. SafeLoader never constructs Python
    # code objects, and the subclass also refuses deep recursive sources.
    with Path(path).open("rb") as source:
        raw = source.read(MAX_BOOK_YAML_BYTES + 1)
    if len(raw) > MAX_BOOK_YAML_BYTES:
        raise ValueError("book YAML source exceeds bounded byte limit")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("book YAML source must be valid UTF-8") from exc
    return yaml.load(text, Loader=_UniqueKeySafeLoader)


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


def _read_holdings(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for row in rows:
        ticker = str(row.get("ticker", "")).strip().upper()
        if not ticker:
            continue
        out.append({
            "ticker": ticker,
            "quantity": _number(row.get("quantity")),
            "cost_basis": _number(row.get("cost_basis")),
            "market_value": _number(row.get("market_value")),
            "account": row.get("account") or None,
            "notes": row.get("notes") or None,
        })
    return out


def _read_portfolio(path: str | Path) -> dict[str, Any]:
    value = _load_unique_yaml(path) or {}
    if not isinstance(value, dict):
        raise ValueError("portfolio YAML must contain a mapping")
    return value


def apply(doc: dict[str, Any], holdings_file: str | None = None,
          portfolio_file: str | None = None,
          prices_file: str | None = None) -> dict[str, Any]:
    """Add a stable, serializable book without changing any other key."""
    portfolio = _read_portfolio(portfolio_file) if portfolio_file else {}
    holdings = _read_holdings(holdings_file) if holdings_file else []
    if not holdings and portfolio:
        for row in portfolio.get("securities", []) or []:
            holdings.append({
                "ticker": str(row.get("ticker", "")).upper(),
                "quantity": _number(row.get("quantity")),
                "cost_basis": _number(row.get("cost_basis")),
                "market_value": _number(row.get("market_value")),
                "account": row.get("broker"),
                "notes": row.get("label"),
            })
        for row in portfolio.get("cash", []) or []:
            holdings.append({
                "ticker": "CASH",
                "quantity": _number(row.get("balance")),
                "cost_basis": 1.0,
                "market_value": _number(row.get("balance")),
                "account": row.get("account"),
                "notes": "cash",
            })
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
        position["weight"] = (position["market_value"] / total
                               if total and position["market_value"] is not None else None)
    liabilities = portfolio.get("liabilities", []) or []
    value = {"asof": doc.get("asof") or portfolio.get("asof"),
            "positions": positions,
            "liabilities": liabilities,
            "total_market_value": total,
            "source": {"holdings": holdings_file, "portfolio": portfolio_file,
                       "prices": prices_file}}
    out = dict(doc)
    out["book"] = value
    return out
