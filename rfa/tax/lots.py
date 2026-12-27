"""Tax lots, holding periods, lot selection and wash-sale screening.

Lots are valued in dollars so positions with unknown share counts still work.
Unknown inputs fail closed: a missing cost basis is treated as zero basis (the
whole sale is gain) and a missing acquisition date as short-term. Both are
flagged so the report can say exactly what to fill in.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from rfa_core import native as _native


@dataclass
class Lot:
    ticker: str
    value: float  # current market value of the lot, USD
    basis: float | None = None  # total cost basis, USD; None = unknown
    acquired: date | None = None  # None = unknown
    account: str | None = None


def _day(d: date | None) -> tuple[int, int, int] | None:
    return None if d is None else (d.year, d.month, d.day)


def holding_term(acquired: date | None, sold: date) -> str:
    """'long' only if held more than one year; unknown dates are 'short'."""
    return "long" if _native.is_long_term(_day(acquired), _day(sold)) else "short"


def read_lots_csv(path: str | Path) -> list[dict[str, Any]]:
    """Rows of ticker, quantity, cost_per_unit, acquired (ISO), account."""
    p = Path(path)
    if not p.exists():
        return []
    rows = []
    with p.open(newline="") as fh:
        for r in csv.DictReader(fh):
            t = (r.get("ticker") or "").strip().upper()
            if not t or t.startswith("#"):
                continue

            def num(k, row=r):
                v = (row.get(k) or "").strip()
                try:
                    return float(v) if v else None
                except ValueError:
                    return None

            acq = (r.get("acquired") or "").strip()
            rows.append(
                {
                    "ticker": t,
                    "quantity": num("quantity"),
                    "cost_per_unit": num("cost_per_unit"),
                    "acquired": date.fromisoformat(acq) if acq else None,
                    "account": (r.get("account") or "").strip() or None,
                }
            )
    return rows


def build_lots(
    positions: list[dict[str, Any]], csv_rows: list[dict[str, Any]]
) -> dict[str, list[Lot]]:
    """One list of lots per ticker, from the lots CSV when present else the book."""
    by_ticker: dict[str, list[dict[str, Any]]] = {}
    for r in csv_rows:
        by_ticker.setdefault(r["ticker"], []).append(r)
    out: dict[str, list[Lot]] = {}
    for pos in positions:
        t = pos.get("ticker")
        if not t or t == "CASH":
            continue
        mv = pos.get("market_value")
        qty = pos.get("quantity")
        price = pos.get("price") or (mv / qty if mv and qty else None)
        rows = by_ticker.get(t)
        if rows and price:
            out[t] = [
                Lot(
                    t,
                    (r["quantity"] or 0.0) * price,
                    (
                        r["quantity"] * r["cost_per_unit"]
                        if r["quantity"] is not None and r["cost_per_unit"] is not None
                        else None
                    ),
                    r["acquired"],
                    r["account"],
                )
                for r in rows
            ]
        elif mv:
            basis = (
                qty * pos["cost_basis"]
                if qty is not None and pos.get("cost_basis") is not None
                else None
            )
            out[t] = [Lot(t, float(mv), basis, None, pos.get("account"))]
    return out


def plan_sale(
    lots: list[Lot],
    dollars: float,
    sold_on: date,
    rates: dict[str, float],
    method: str = "min_tax",
) -> dict[str, Any]:
    """Select lots to sell ``dollars`` of a position and report realized gains.

    ``rates`` maps 'short' and 'long' to the marginal tax rate on a gain of that
    term (used only to rank lots for method ``min_tax``).
    """
    if method not in ("min_tax", "fifo", "hifo"):
        raise ValueError(f"unknown lot method {method!r}")
    picked, shortfall = _native.plan_sale(
        [(lot.value, lot.basis, _day(lot.acquired)) for lot in lots],
        dollars, _day(sold_on), method, rates["short"], rates["long"],
    )
    out = {
        "short_gain": 0.0,
        "long_gain": 0.0,
        "sold": 0.0,
        "lots": [],
        "basis_unknown": False,
        "date_unknown": False,
        "shortfall": shortfall,
    }
    for index, amount, gain, long_term in picked:
        lot, term = lots[index], "long" if long_term else "short"
        row = {
            "ticker": lot.ticker,
            "sold": amount,
            "term": term,
            "gain": gain,
            "basis_unknown": lot.basis is None,
            "date_unknown": lot.acquired is None,
        }
        out[f"{term}_gain"] += gain
        out["sold"] += amount
        out["basis_unknown"] |= row["basis_unknown"]
        out["date_unknown"] |= row["date_unknown"]
        out["lots"].append(row)
    return out


def wash_sale_flag(
    ticker: str,
    loss: float,
    asof: date,
    recent_purchases: list[dict[str, Any]],
    applies: bool,
) -> bool:
    """True if a loss sale falls inside the 30-day window of a purchase."""
    if not applies:
        return False
    days = [
        date.fromisoformat(d) if isinstance(d, str) else d
        for d in (p.get("date") for p in recent_purchases or []
                  if str(p.get("ticker", "")).upper() == ticker)
    ]
    return _native.is_wash_sale(loss, [(asof - d).days for d in days if d])
