"""Per-asset tax character and non-tax costs.

Defaults are conservative, explicitly labelled assumptions; override any field
per ticker under ``assets:`` in the tax profile. A field left ``None`` is
reported as a missing input, never silently treated as zero in a way that hides
it.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

# character decides which TaxInputs bucket a long-term gain lands in
CLASS_DEFAULTS: dict[str, dict[str, Any]] = {
    "gold_trust": {
        "character": "collectible",
        "txn_bps": 3.0,
        "expense_ratio_bps": None,
        "distribution_yield": 0.0,
        "distribution_kind": None,
        "wash_sale": True,
    },
    "crypto": {
        "character": "crypto",
        "txn_bps": 25.0,
        "expense_ratio_bps": 0.0,
        "distribution_yield": 0.0,
        "distribution_kind": None,
        "wash_sale": False,
    },
    "equity_etf": {
        "character": "equity",
        "txn_bps": 2.0,
        "expense_ratio_bps": None,
        "distribution_yield": None,
        "distribution_kind": "qualified_dividend",
        "wash_sale": True,
    },
    "bond_etf": {
        "character": "equity",
        "txn_bps": 3.0,
        "expense_ratio_bps": None,
        "distribution_yield": None,
        "distribution_kind": "ordinary_interest",
        "wash_sale": True,
    },
    "treasury_etf": {
        "character": "equity",
        "txn_bps": 3.0,
        "expense_ratio_bps": None,
        "distribution_yield": None,
        "distribution_kind": "treasury_interest",
        "wash_sale": True,
    },
    "cash": {
        "character": "cash",
        "txn_bps": 0.0,
        "expense_ratio_bps": 0.0,
        "distribution_yield": None,
        "distribution_kind": "ordinary_interest",
        "wash_sale": False,
    },
}
TICKER_CLASS = {
    "IAU": "gold_trust",
    "GLD": "gold_trust",
    "GLDM": "gold_trust",
    "SGOL": "gold_trust",
    "BTC-USD": "crypto",
    "BTC": "crypto",
    "ETH-USD": "crypto",
    "SPY": "equity_etf",
    "VOO": "equity_etf",
    "IVV": "equity_etf",
    "VTI": "equity_etf",
    "QQQ": "equity_etf",
    "TLT": "bond_etf",
    "AGG": "bond_etf",
    "BND": "bond_etf",
    "SHY": "treasury_etf",
    "BIL": "treasury_etf",
    "SGOV": "treasury_etf",
    "CASH": "cash",
}
# income-kind each character's long-term gain is taxed as
LT_KIND = {
    "equity": "long_term_gain",
    "crypto": "long_term_gain",
    "collectible": "collectible_gain",
    "cash": "long_term_gain",
}


def asset_info(ticker: str, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    cls = (overrides or {}).get(ticker, {}).get("class") or TICKER_CLASS.get(
        ticker, "equity_etf"
    )
    info = deepcopy(CLASS_DEFAULTS[cls])
    info["class"] = cls
    info["known_ticker"] = ticker in TICKER_CLASS or ticker in (overrides or {})
    for k, v in ((overrides or {}).get(ticker) or {}).items():
        if k != "class":
            info[k] = v
    return info


def txn_cost_fraction(info: dict[str, Any]) -> float:
    return float(info.get("txn_bps") or 0.0) / 1e4


def hold_drag_annual(
    info: dict[str, Any], rates: dict[str, float]
) -> dict[str, float | None]:
    """Annual fractional cost of holding: expense ratio plus tax on distributions."""
    er = info.get("expense_ratio_bps")
    yld = info.get("distribution_yield")
    kind = info.get("distribution_kind")
    tax = None
    if yld is not None and kind in rates:
        tax = float(yld) * rates[kind]
    return {
        "expense_ratio": None if er is None else float(er) / 1e4,
        "distribution_tax": tax,
    }
