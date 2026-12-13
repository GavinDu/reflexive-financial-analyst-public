"""Tax lots, holding periods, lot selection and wash-sale screening.

Lots are valued in dollars so positions with unknown share counts still work.
Unknown inputs fail closed: a missing cost basis is treated as zero basis (the
whole sale is gain) and a missing acquisition date as short-term. Both are
flagged so the report can say exactly what to fill in.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

WASH_SALE_DAYS = 30


@dataclass
class Lot:
    ticker: str
    value: float  # current market value of the lot, USD
    basis: float | None = None  # total cost basis, USD; None = unknown
    acquired: date | None = None  # None = unknown
    account: str | None = None


def _add_year(d: date) -> date:
    try:
        return d.replace(year=d.year + 1)
    except ValueError:  # Feb 29
        return d.replace(year=d.year + 1, day=28)


def holding_term(acquired: date | None, sold: date) -> str:
    """'long' only if held more than one year; unknown dates are 'short'."""
    if acquired is None:
        return "short"
    return "long" if sold > _add_year(acquired) else "short"


def days_to_long_term(acquired: date | None, today: date) -> int | None:
    if acquired is None:
        return None
    boundary = _add_year(acquired) + timedelta(days=1)
    return max(0, (boundary - today).days)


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
    items = []
    for lot in lots:
        term = holding_term(lot.acquired, sold_on)
        basis = lot.basis if lot.basis is not None else 0.0  # unknown basis: worst case
        frac_gain = (lot.value - basis) / lot.value if lot.value else 0.0
        items.append(
            {
                "lot": lot,
                "term": term,
                "frac_gain": frac_gain,
                "basis_unknown": lot.basis is None,
                "date_unknown": lot.acquired is None,
            }
        )
    if method == "min_tax":
        items.sort(key=lambda i: rates[i["term"]] * i["frac_gain"])
    elif method == "hifo":
        items.sort(key=lambda i: i["frac_gain"])
    else:
        items.sort(
            key=lambda i: (i["lot"].acquired is None, i["lot"].acquired or date.max)
        )
    remaining = max(0.0, dollars)
    out = {
        "short_gain": 0.0,
        "long_gain": 0.0,
        "sold": 0.0,
        "lots": [],
        "basis_unknown": False,
        "date_unknown": False,
        "shortfall": 0.0,
    }
    for i in items:
        if remaining <= 1e-9:
            break
        take = min(remaining, i["lot"].value)
        gain = take * i["frac_gain"]
        out["short_gain" if i["term"] == "short" else "long_gain"] += gain
        out["sold"] += take
        out["basis_unknown"] |= i["basis_unknown"]
        out["date_unknown"] |= i["date_unknown"]
        out["lots"].append(
            {
                "ticker": i["lot"].ticker,
                "sold": take,
                "term": i["term"],
                "gain": gain,
                "basis_unknown": i["basis_unknown"],
                "date_unknown": i["date_unknown"],
            }
        )
        remaining -= take
    out["shortfall"] = remaining
    return out


def wash_sale_flag(
    ticker: str,
    loss: float,
    asof: date,
    recent_purchases: list[dict[str, Any]],
    applies: bool,
) -> bool:
    """True if a loss sale falls inside the 30-day window of a purchase."""
    if not applies or loss >= 0:
        return False
    for p in recent_purchases or []:
        if str(p.get("ticker", "")).upper() != ticker:
            continue
        d = p.get("date")
        d = date.fromisoformat(d) if isinstance(d, str) else d
        if d and abs((asof - d).days) <= WASH_SALE_DAYS:
            return True
    return False
