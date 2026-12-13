"""Tax and transaction-cost preparation/evaluation for the paper allocator.

This module is planning-only. It does not provide tax advice and never submits
orders. Tax-law inputs are versioned data files; the code only normalizes and
applies the selected rates to a hypothetical proposal.
"""

from __future__ import annotations

import math
from copy import deepcopy
from pathlib import Path
from typing import Any

from rfa.tax_law_sources import load_local_law, validated_asset_rates
from rfa.tax_lot_sources import load_lots as _safe_load_lots
from rfa.tax_lot_sources import lot_format_ready
from rfa.tax_profile_sources import load_local_profile

DEFAULT_LAW_DIR = Path("portfolio/tax_law")
DEFAULT_PROFILE = Path("portfolio/tax_profile.yaml")
DEFAULT_LOTS = Path("portfolio/lots.csv")


def load_law(
    year: int | str | None = None, law_dir: str | Path = DEFAULT_LAW_DIR
) -> dict[str, Any]:
    """Read bounded planning assumptions, never independently verified tax law."""
    return load_local_law(2026 if year is None else year, law_dir)


def load_lots(path: str | Path = DEFAULT_LOTS) -> list[dict[str, Any]]:
    """Format-validate a bounded local lot CSV, not original broker custody."""
    return _safe_load_lots(path)


def _lot_ready(lot: dict[str, Any]) -> bool:
    return lot_format_ready(lot)


def _asset_rates(law: dict[str, Any]) -> dict[str, float]:
    return validated_asset_rates(law)


def prepare(
    doc: dict[str, Any],
    *,
    profile_path: str | Path = DEFAULT_PROFILE,
    lots_path: str | Path = DEFAULT_LOTS,
    law_dir: str | Path = DEFAULT_LAW_DIR,
    year: int | str | None = None,
) -> dict[str, Any]:
    out = deepcopy(doc)
    profile = load_local_profile(profile_path)
    law = load_law(profile.get("tax_year", 2026) if year is None else year, law_dir)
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
    # Equities and ETFs are NOT tax-lot exempt merely for being liquid.
    # Only the explicit zero-return CASH bucket avoids a modeled lot sale.
    blocked = sorted(
        t for t in book_tickers if t != "CASH" and not ready_by_ticker.get(t, False)
    )
    confirmations = list(law.get("inputs_to_confirm", []))
    confirmations.extend(profile.get("inputs_to_confirm", []) or [])
    if profile.get("status") == "missing":
        confirmations.append(
            "Tax profile source missing: confirm personal planning assumptions"
        )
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
        "profile_source_sha256": profile.get("source_sha256"),
        "original_profile_custody_attested": False,
        "law": {k: v for k, v in law.items() if k != "source_file"},
        "law_source": law.get("source_file"),
        "law_source_sha256": law.get("source_sha256"),
        "original_tax_authority_attested": False,
        "lots_source": str(lots_path),
        "lot_count": len(lots),
        "lot_ready_by_ticker": ready_by_ticker,
        # Local CSV formatting proves neither independent custody nor
        # lot-quantity reconciliation with actual broker holdings.
        "original_broker_lot_receipts_attested": False,
        "lot_quantity_reconciled_to_book": False,
        "tax_basis_independently_verified": False,
        "asset_rates": rates,
        "sell_blocked_tickers": blocked,
        "inputs_to_confirm": sorted({str(x) for x in confirmations}),
    }
    return out


def _position_value_map(doc: dict[str, Any]) -> dict[str, float]:
    return {
        str(p.get("ticker", "")).upper(): float(p.get("market_value") or 0.0)
        for p in (doc.get("book") or {}).get("positions", [])
    }


def _cost_number(value: object, *, field: str) -> float:
    """Require a lossless-enough finite numeric estimate; never coerce text/bool.

    This is a model-input check, NOT independent tax/fee source attestation.
    """
    if type(value) not in (int, float):
        raise ValueError(f"{field} must be a typed numeric research estimate")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} cannot be represented") from exc
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{field} must be finite and nonnegative")
    return number


def _tax_symbol(value: object) -> str:
    if (
        type(value) is not str
        or not value.strip()
        or value != value.strip()
        or len(value) > 64
    ):
        raise ValueError("candidate/book symbols must be typed and nonblank")
    return value.upper()


def evaluate(doc: dict[str, Any]) -> dict[str, Any]:
    """Estimate hypothetical tax/cost, refusing incomplete candidate economics.

    Zero is allowed only when explicitly represented by a typed numeric cost.
    Prior holdings missing from the candidate cannot disappear from sell-tax
    accounting. No original lot, real venue fee, source clock or trade approval
    follows from these model estimates.
    """
    if not isinstance(doc, dict):
        raise TypeError("tax evaluation requires an RFA document mapping")
    out = deepcopy(doc)
    # Explicit malformed/falsy mappings are not equivalent to an absent
    # stage. In particular, a candidate with [] assets is INVALID, not
    # "not_applicable" and must not silently avoid estimating its sells.
    tax = doc.get("tax_costs", {})
    proposal = doc.get("proposal", {})
    book = doc.get("book", {})
    if not isinstance(tax, dict) or not isinstance(proposal, dict):
        raise ValueError("tax and proposal inputs must be mappings")  # noqa: TRY004
    if proposal.get("status") != "candidate":
        copied_tax = deepcopy(tax)
        copied_tax.update({"stage": "evaluated", "evaluation_status": "not_applicable"})
        out["tax_costs"] = copied_tax
        return out
    # Refuse truthiness-coerced policy exemptions. For example,
    # bool("false") is True and must never become a research risk override.
    repair = proposal.get("risk_budget_repair", False)
    if type(repair) is not bool:
        raise ValueError("candidate risk_budget_repair must be a typed boolean")
    if not isinstance(book, dict):
        raise ValueError("candidate needs a typed book")  # noqa: TRY004
    assets_raw = proposal.get("assets")
    weights_raw = proposal.get("weights")
    if (
        not isinstance(assets_raw, list)
        or not isinstance(weights_raw, list)
        or not 1 <= len(assets_raw) <= 1000
        or len(weights_raw) != len(assets_raw)
    ):
        raise ValueError("tax candidate asset/weight lengths differ")
    assets = [_tax_symbol(asset) for asset in assets_raw]
    if len(set(assets)) != len(assets):
        raise ValueError("duplicate candidate tax asset")
    weights = [_cost_number(weight, field="target weight") for weight in weights_raw]
    if any(weight > 1 for weight in weights) or abs(math.fsum(weights) - 1.0) > 1e-8:
        raise ValueError("candidate target weights must be funded")
    prior_rows = book.get("positions")
    if not isinstance(prior_rows, list) or not 1 <= len(prior_rows) <= 1000:
        raise ValueError("missing existing tax book positions")
    total = _cost_number(book.get("total_market_value"), field="book NAV")
    if total <= 0:
        raise ValueError("tax candidate requires positive book NAV")
    previous: dict[str, float] = {}
    booked_value: dict[str, float] = {}
    for row in prior_rows:
        if not isinstance(row, dict):
            raise ValueError("invalid prior tax book position")  # noqa: TRY004
        ticker = _tax_symbol(row.get("ticker"))
        if ticker in previous:
            raise ValueError("duplicate existing tax book symbol")
        weight = _cost_number(row.get("weight"), field="prior weight")
        value = _cost_number(row.get("market_value"), field="prior market value")
        if weight > 1:
            raise ValueError("invalid existing tax book weight")
        previous[ticker] = weight
        booked_value[ticker] = value
    if abs(math.fsum(previous.values()) - 1.0) > 1e-8:
        raise ValueError("existing tax book must be fully allocated")
    # Validate prior exposure against the SAME typed values used for NAV.
    # A forged 0.2 weight with $6000 market value cannot suppress sell taxes.
    if abs(math.fsum(booked_value.values()) - total) > max(0.01, total * 1e-8):
        raise ValueError("prior book market values do not reconcile to NAV")
    if any(
        abs(booked_value[asset] / total - prior_weight) > 1e-7
        for asset, prior_weight in previous.items()
    ):
        raise ValueError("prior book weights mismatch market value")
    if set(previous) - set(assets):
        raise ValueError("tax candidate omitted an existing book symbol")
    if "trading_cost" not in proposal:
        raise ValueError("candidate trading cost is missing")
    trading_fraction = _cost_number(
        proposal["trading_cost"], field="candidate trading cost"
    )
    if trading_fraction > 1:
        raise ValueError("candidate trading cost fraction exceeds NAV")
    total_trading = trading_fraction * total
    if not math.isfinite(total_trading):
        raise ValueError("candidate trading cost overflow")
    raw_rates = tax.get("asset_rates", {})
    raw_blocked = tax.get("sell_blocked_tickers", [])
    if not isinstance(raw_rates, dict) or not isinstance(raw_blocked, list):
        raise ValueError("tax rates and blocked sales require mappings/lists")  # noqa: TRY004
    blocked_list = [_tax_symbol(item) for item in raw_blocked]
    if len(set(blocked_list)) != len(blocked_list):
        raise ValueError("duplicate blocked tax symbol")
    blocked = set(blocked_list)
    # This schema reserves CASH for the portfolio's base-currency funding
    # balance, not a tradable security or taxable disposal. A blocked CASH
    # lot or nonzero modeled CASH tax rate is inconsistent input evidence.
    if "CASH" in blocked:
        raise ValueError("CASH funding must not require sale tax lots")
    if "CASH" in raw_rates:
        cash_rate = _cost_number(raw_rates["CASH"], field="CASH tax rate")
        if cash_rate != 0.0:
            raise ValueError("CASH funding tax rate must be zero")
    rows = []
    total_tax = 0.0
    for ticker, weight in zip(assets, weights, strict=True):
        # Spending/receiving base-currency CASH is a funding transfer,
        # NOT a taxable sale of a separate asset. Portfolio turnover and
        # modeled trading fees are accounted for elsewhere.
        sell_weight = (
            0.0 if ticker == "CASH" else max(previous.get(ticker, 0.0) - weight, 0.0)
        )
        sell_value = sell_weight * total
        if not math.isfinite(sell_value):
            raise ValueError("modeled taxable sell notional overflow")
        if sell_weight > 0 and ticker not in raw_rates and "default" not in raw_rates:
            raise ValueError("taxable sale lacks an explicit modeled rate")
        rate = (
            0.0
            if ticker == "CASH"
            else _cost_number(
                raw_rates.get(ticker, raw_rates.get("default", 0.0)),
                field="modeled asset tax rate",
            )
        )
        if rate > 1:
            raise ValueError("modeled asset tax rate exceeds 100 percent")
        estimated_tax = sell_value * rate
        if not math.isfinite(estimated_tax):
            raise ValueError("modeled tax amount overflow")
        blocked_sale = ticker in blocked and sell_value > 1e-9
        if blocked_sale:
            estimated_tax = None
        else:
            total_tax = math.fsum((total_tax, estimated_tax))
        rows.append(
            {
                "ticker": ticker,
                "sell_weight": sell_weight,
                "sell_value": sell_value,
                "rate": rate,
                "estimated_tax": estimated_tax,
                "blocked": blocked_sale,
            }
        )
    blocked_sales = [row["ticker"] for row in rows if row["blocked"]]
    all_in = math.fsum((total_tax, total_trading))
    if not math.isfinite(all_in):
        raise ValueError("modeled tax/trading cost overflow")
    tax_out = deepcopy(tax)
    tax_out["stage"] = "evaluated"
    tax_out["evaluation_status"] = "blocked" if blocked_sales else "complete"
    tax_out["evaluation"] = {
        "rows": rows,
        "estimated_tax": None if blocked_sales else total_tax,
        "estimated_trading_cost": total_trading,
        "estimated_all_in_cost": None if blocked_sales else all_in,
        "blocked_sales": blocked_sales,
        "risk_budget_exempt": repair,
    }
    out["tax_costs"] = tax_out
    return out
