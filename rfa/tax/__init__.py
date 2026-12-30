"""Tax and transaction-cost preparation/evaluation for the paper allocator.

``prepare`` turns your tax lots into the tax on each dollar sold, which the allocator uses.
``evaluate`` prices the proposed sales lot by lot. Tax falls on the gain, not on the whole
sale. Lots held for more than a year get the long-term rate.

This module is planning-only. It does not provide tax advice and never submits
orders. Tax-law inputs are versioned data files; the code only normalizes and
applies the selected rates to a hypothetical proposal.
"""

from __future__ import annotations

import math
from copy import deepcopy
from datetime import date
from pathlib import Path
from typing import Any

from rfa.book import combine_accounts
from rfa.portfolio_files import portfolio_file
from rfa.tax.costs import asset_info
from rfa.tax.lots import Lot, held_lots, sale_tax
from rfa.tax.rates import engine_law
from rfa.tax_law_sources import load_local_law, validated_asset_rates
from rfa.tax_lot_sources import load_lots as _safe_load_lots
from rfa.tax_lot_sources import lot_format_ready
from rfa.tax_profile_sources import load_local_profile

RATE_SOURCES = ("file", "engine")


def load_law(
    year: int | str | None = None, law_dir: str | Path | None = None
) -> dict[str, Any]:
    """Read bounded planning assumptions, never independently verified tax law."""
    return load_local_law(
        2026 if year is None else year,
        portfolio_file("tax_law") if law_dir is None else law_dir,
    )


def load_lots(path: str | Path | None = None) -> list[dict[str, Any]]:
    """Format-validate a bounded local lot CSV, not original broker custody."""
    return _safe_load_lots(portfolio_file("lots.csv") if path is None else path)


def _lot_ready(lot: dict[str, Any]) -> bool:
    return lot_format_ready(lot)


def _asset_rates(law: dict[str, Any]) -> dict[str, float]:
    return validated_asset_rates(law)


def _gain_rates(law: dict[str, Any], ticker: str) -> dict[str, float]:
    """Rates on a short-term and a long-term gain. A by_ticker rate covers both."""
    rates = law["asset_rates"]
    for name, rate in (rates.get("by_ticker") or {}).items():
        if name.upper() == ticker:
            return {"short": float(rate), "long": float(rate)}
    gold = asset_info(ticker)["character"] == "collectible"
    return {
        "short": float(rates["ordinary"]),
        "long": float(rates["gold_long_term" if gold else "long_term"]),
    }


def _decision_date(doc: dict[str, Any]) -> date | None:
    raw = doc.get("asof") or (doc.get("book") or {}).get("asof")
    return date.fromisoformat(str(raw)[:10]) if raw else None


def _known(value: object) -> float | None:
    return _cost_number(value, field="book quantity or value") if value is not None else None


def prepare(
    doc: dict[str, Any],
    *,
    profile_path: str | Path | None = None,
    lots_path: str | Path | None = None,
    law_dir: str | Path | None = None,
    year: int | str | None = None,
    rates: str = "file",
) -> dict[str, Any]:
    """Add ``tax_costs``: what selling each holding would cost in tax, and what to confirm.

    ``asset_rates`` is the tax on one dollar of sale. With complete lots, a share count and
    a decision date it comes from the actual gains; otherwise it is the full rate on the
    whole sale, as if the shares had cost nothing. ``rates`` picks where the rates on gains
    come from: ``file`` (your tax law file) or ``engine`` (worked out from your profile).
    """
    if rates not in RATE_SOURCES:
        raise ValueError(f"rates must be one of {', '.join(RATE_SOURCES)}")
    out = deepcopy(doc)
    lots_path = portfolio_file("lots.csv") if lots_path is None else lots_path
    profile = load_local_profile(
        portfolio_file("tax_profile.yaml") if profile_path is None else profile_path
    )
    law_year = profile.get("tax_year", 2026) if year is None else year
    law = engine_law(profile, law_year) if rates == "engine" else load_law(law_year, law_dir)
    lots = load_lots(lots_path)
    per_dollar = _asset_rates(law)
    sold_on = _decision_date(doc)

    held = combine_accounts(
        [
            {**row, "ticker": str(row.get("ticker", "")).upper()}
            for row in (doc.get("book") or {}).get("positions", [])
        ]
    )
    ready_by_ticker: dict[str, bool] = {}
    sale_lots: dict[str, dict[str, Any]] = {}
    blocked: list[str] = []
    unreconciled: list[str] = []
    whole_sale: list[str] = []
    for row in held:
        ticker = row["ticker"]
        relevant = [x for x in lots if x["ticker"] == ticker]
        ready = bool(relevant) and all(_lot_ready(x) for x in relevant)
        ready_by_ticker[ticker] = ready
        # Equities and ETFs are NOT tax-lot exempt merely for being liquid. Only the
        # explicit zero-return CASH bucket avoids a modeled lot sale. A target that isn't
        # held yet has nothing to sell.
        if ticker == "CASH" or row.get("weight") == 0:
            continue
        if not ready:
            blocked.append(ticker)
            continue
        gain_rates = _gain_rates(law, ticker)
        value = _known(row.get("market_value"))
        try:
            valued = held_lots(ticker, value, _known(row.get("quantity")), relevant)
        except ValueError as exc:
            blocked.append(ticker)
            unreconciled.append(str(exc))
            continue
        if valued is None or sold_on is None:
            whole_sale.append(ticker)
            continue
        # Selling the least-taxed lots first makes the tax per dollar rise with the size of
        # the sale, so the rate on selling everything is never too low for a smaller sale.
        per_dollar[ticker] = sale_tax(valued, value, sold_on, gain_rates)["tax"] / value
        sale_lots[ticker] = {
            "sold_on": sold_on.isoformat(),
            "short_rate": gain_rates["short"],
            "long_rate": gain_rates["long"],
            "lots": [
                {
                    "value": x.value,
                    "basis": x.basis,
                    "acquired_at": x.acquired.isoformat(),
                    "account": x.account,
                    "sheltered": x.sheltered,
                }
                for x in valued
            ],
        }
    blocked.sort()
    confirmations = list(law.get("inputs_to_confirm", []))
    confirmations.extend(profile.get("inputs_to_confirm", []) or [])
    if profile.get("status") == "missing":
        confirmations.append(
            "Tax profile source missing: confirm personal planning assumptions"
        )
    no_lots = [t for t in blocked if not ready_by_ticker[t]]
    if no_lots:
        confirmations.append(
            "Fill in cost basis and acquisition dates in your lots file before selling: "
            + ", ".join(no_lots)
        )
    confirmations.extend(f"Sale blocked, {text}" for text in unreconciled)
    if whole_sale:
        confirmations.append(
            "Tax is charged on the whole sale until the share count, value and decision "
            "date are known: " + ", ".join(sorted(whole_sale))
        )
    risky = [t for t in ready_by_ticker if t != "CASH"]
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
        "rates_source": rates,
        "lots_source": str(lots_path),
        "lot_count": len(lots),
        "lot_ready_by_ticker": ready_by_ticker,
        # Local CSV formatting proves no independent custody. Reconciled means only that
        # each holding's lots add up to the share count in the book.
        "original_broker_lot_receipts_attested": False,
        "lot_quantity_reconciled_to_book": bool(risky) and set(risky) == set(sale_lots),
        "tax_basis_independently_verified": False,
        "asset_rates": per_dollar,
        "sale_lots": sale_lots,
        "sell_blocked_tickers": blocked,
        "inputs_to_confirm": sorted({str(x) for x in confirmations}),
    }
    return out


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


def _read_sale_lots(
    source: object, booked_value: dict[str, float]
) -> dict[str, tuple[list[Lot], date, dict[str, float]]]:
    """Check the lots that ``prepare`` stored; a document may have been edited since."""
    if not isinstance(source, dict):
        raise ValueError("sale lots must be a mapping")  # noqa: TRY004
    out = {}
    for ticker, item in source.items():
        if not isinstance(item, dict) or not isinstance(item.get("lots"), list):
            raise ValueError("invalid sale lots")  # noqa: TRY004
        rates = {
            term: _cost_number(item.get(f"{term}_rate"), field="rate on gains")
            for term in ("short", "long")
        }
        if max(rates.values()) > 1:
            raise ValueError("modeled rate on gains exceeds 100 percent")
        try:
            sold_on = date.fromisoformat(item["sold_on"])
            lots = [
                Lot(
                    ticker,
                    _cost_number(row["value"], field="lot value"),
                    _cost_number(row["basis"], field="lot basis"),
                    date.fromisoformat(row["acquired_at"]),
                )
                for row in item["lots"]
            ]
        except (KeyError, TypeError) as exc:
            raise ValueError("invalid sale lots") from exc
        value = booked_value.get(ticker)
        if value is None or abs(math.fsum(x.value for x in lots) - value) > max(
            0.01, value * 1e-6
        ):
            raise ValueError("sale lots do not reconcile to the book")
        out[ticker] = (lots, sold_on, rates)
    return out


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
    sale_lots = _read_sale_lots(tax.get("sale_lots", {}), booked_value)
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
        priced = None
        if ticker in sale_lots and sell_value > 0:
            lots, sold_on, gain_rates = sale_lots[ticker]
            priced = sale_tax(lots, sell_value, sold_on, gain_rates)
            rate = priced["tax"] / sell_value
        estimated_tax = sell_value * rate if priced is None else priced["tax"]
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
                **(
                    {}
                    if priced is None
                    else {
                        "taxable_gain": priced["gain"],
                        "loss_not_counted": priced["loss_not_counted"],
                    }
                ),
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
        # What the proposal says of itself. The gate works out its own exemption.
        "risk_budget_exempt": repair,
    }
    out["tax_costs"] = tax_out
    return out
