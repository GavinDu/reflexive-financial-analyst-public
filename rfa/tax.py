"""Tax and transaction-cost preparation/evaluation for the paper allocator.

This module is planning-only. It does not provide tax advice and never submits
orders. Tax-law inputs are versioned data files; the code only normalizes and
applies the selected rates to a hypothetical proposal.
"""

from __future__ import annotations

import csv
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

DEFAULT_LAW_DIR = Path("portfolio/tax_law")
DEFAULT_PROFILE = Path("portfolio/tax_profile.yaml")
DEFAULT_LOTS = Path("portfolio/lots.csv")


def _read_yaml(path: str | Path) -> dict[str, Any]:
    value = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a mapping")
    return value


def _num(value: Any) -> float | None:
    if value in (None, "", "TBD", "tbd", "null"):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def load_law(
    year: int | str | None = None, law_dir: str | Path = DEFAULT_LAW_DIR
) -> dict[str, Any]:
    directory = Path(law_dir)
    requested = str(year or "2026")
    path = directory / f"{requested}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"tax law file not found: {path}")
    law = _read_yaml(path)
    law["source_file"] = str(path)
    return law


def load_lots(path: str | Path = DEFAULT_LOTS) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    with p.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for row in rows:
        ticker = str(row.get("ticker", "")).strip().upper()
        if not ticker:
            continue
        out.append(
            {
                "ticker": ticker,
                "quantity": _num(row.get("quantity")),
                "cost_basis_per_unit": _num(row.get("cost_basis_per_unit")),
                "acquired_at": row.get("acquired_at") or None,
                "account": row.get("account") or None,
                "tax_character": row.get("tax_character") or None,
            }
        )
    return out


def _lot_ready(lot: dict[str, Any]) -> bool:
    return (
        lot.get("quantity") is not None
        and lot.get("cost_basis_per_unit") is not None
        and lot.get("acquired_at")
    )


def _asset_rates(law: dict[str, Any]) -> dict[str, float]:
    rates = law.get("asset_rates") or {}
    ordinary = float(rates.get("ordinary", 0.0))
    long_term = float(rates.get("long_term", ordinary))
    out = {
        "default": ordinary,
        "CASH": ordinary,
        "BTC": long_term,
        "BTC-USD": long_term,
        "GLD": float(rates.get("gold_long_term", long_term)),
        "IAU": float(rates.get("gold_long_term", long_term)),
    }
    for ticker, rate in rates.get("by_ticker", {}).items():
        out[str(ticker).upper()] = float(rate)
    return out


def prepare(
    doc: dict[str, Any],
    *,
    profile_path: str | Path = DEFAULT_PROFILE,
    lots_path: str | Path = DEFAULT_LOTS,
    law_dir: str | Path = DEFAULT_LAW_DIR,
    year: int | str | None = None,
) -> dict[str, Any]:
    out = deepcopy(doc)
    profile = (
        _read_yaml(profile_path)
        if Path(profile_path).exists()
        else {"status": "missing"}
    )
    law = load_law(year or profile.get("tax_year", "2026"), law_dir)
    lots = load_lots(lots_path)
    rates = _asset_rates(law)

    book_tickers = {
        str(p.get("ticker", "")).upper()
        for p in (doc.get("book") or {}).get("positions", [])
    }
    ready_by_ticker: dict[str, bool] = {}
    for ticker in book_tickers:
        relevant = [x for x in lots if x["ticker"] == ticker]
        ready_by_ticker[ticker] = bool(relevant) and all(
            _lot_ready(x) for x in relevant
        )
    blocked = sorted(
        t
        for t in book_tickers
        if t not in {"CASH", "SPY", "QQQ"} and not ready_by_ticker.get(t, False)
    )
    confirmations = list(law.get("inputs_to_confirm", []))
    confirmations.extend(profile.get("inputs_to_confirm", []) or [])
    if blocked:
        confirmations.append(
            "Fill portfolio/lots.csv cost basis and acquisition dates before selling: "
            + ", ".join(blocked)
        )
    out["tax_costs"] = {
        "schema": "rfa/tax-costs/1",
        "stage": "prepared",
        "status": "ready" if not confirmations else "needs_confirmation",
        "profile": profile,
        "law": {k: v for k, v in law.items() if k != "source_file"},
        "law_source": law.get("source_file"),
        "lots_source": str(lots_path),
        "lot_count": len(lots),
        "lot_ready_by_ticker": ready_by_ticker,
        "asset_rates": rates,
        "sell_blocked_tickers": blocked,
        "inputs_to_confirm": sorted(set(str(x) for x in confirmations)),
    }
    return out


def _position_value_map(doc: dict[str, Any]) -> dict[str, float]:
    return {
        str(p.get("ticker", "")).upper(): float(p.get("market_value") or 0.0)
        for p in (doc.get("book") or {}).get("positions", [])
    }


def evaluate(doc: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(doc)
    tax = deepcopy(doc.get("tax_costs") or {})
    proposal = doc.get("proposal") or {}
    book = doc.get("book") or {}
    if proposal.get("status") != "candidate" or not proposal.get("assets"):
        tax.update({"stage": "evaluated", "evaluation_status": "not_applicable"})
        out["tax_costs"] = tax
        return out

    assets = list(proposal["assets"])
    new_weights = [float(x) for x in proposal.get("weights", [])]
    previous = {
        str(p.get("ticker", "")).upper(): float(p.get("weight") or 0.0)
        for p in book.get("positions", [])
    }
    total = float(book.get("total_market_value") or 0.0)
    rates = tax.get("asset_rates") or {}
    blocked = set(tax.get("sell_blocked_tickers") or [])
    rows = []
    total_tax = 0.0
    total_trading = float(proposal.get("trading_cost") or 0.0) * total
    for ticker, weight in zip(assets, new_weights):
        ticker = str(ticker).upper()
        sell_weight = max(previous.get(ticker, 0.0) - weight, 0.0)
        sell_value = sell_weight * total
        rate = float(rates.get(ticker, rates.get("default", 0.0)))
        estimated_tax = sell_value * rate
        if ticker in blocked and sell_value > 1e-9:
            estimated_tax = None
        else:
            total_tax += estimated_tax
        rows.append(
            {
                "ticker": ticker,
                "sell_weight": sell_weight,
                "sell_value": sell_value,
                "rate": rate,
                "estimated_tax": estimated_tax,
                "blocked": ticker in blocked and sell_value > 1e-9,
            }
        )
    blocked_sales = [r["ticker"] for r in rows if r["blocked"]]
    tax["stage"] = "evaluated"
    tax["evaluation_status"] = "blocked" if blocked_sales else "complete"
    tax["evaluation"] = {
        "rows": rows,
        "estimated_tax": None if blocked_sales else total_tax,
        "estimated_trading_cost": total_trading,
        "estimated_all_in_cost": None if blocked_sales else total_tax + total_trading,
        "blocked_sales": blocked_sales,
        "risk_budget_exempt": bool(proposal.get("risk_budget_repair", False)),
    }
    out["tax_costs"] = tax
    return out
