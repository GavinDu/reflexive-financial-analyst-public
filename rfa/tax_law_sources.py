"""Locally witnessed, bounded tax-law assumptions; not actual legal authority.

Reject coercive rates, YAML aliases/duplicate keys, and unsafe source files.
A locally intact snapshot is NOT an independently verified tax law vintage.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from rfa.source_files import read_regular_source
from rfa.strict_yaml_source import decode_strict_yaml

MAX_LAW_BYTES = 131_072
_YEAR = re.compile(r"20[0-9]{2}\Z")
_TICKER = re.compile(r"[A-Z0-9][A-Z0-9.\-]{0,31}\Z")


def _rate(value: object, *, name: str) -> float:
    """Preserve numeric zero, disallow strings, bool, NaN, infinity and >100%."""
    if type(value) not in (int, float):
        raise ValueError(f"{name} requires a typed numeric tax rate")
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} is not a bounded tax rate") from exc
    if not 0 <= number <= 1:
        raise ValueError(
            f"{name} tax rate must be a finite fraction between zero and one"
        )
    return number


def validated_asset_rates(law: dict[str, Any]) -> dict[str, float]:
    """Conservative input-rate checks; NOT realized gain or tax liability."""
    if type(law) is not dict or type(law.get("asset_rates")) is not dict:
        raise ValueError("tax law requires typed asset_rates mapping")
    inputs = law["asset_rates"]
    for required in ("ordinary", "long_term", "gold_long_term"):
        if required not in inputs:
            raise ValueError(f"tax law missing explicit {required} rate")
    explicit: dict[str, float] = {}
    for name, value in inputs.items():
        if type(name) is not str:
            raise ValueError("tax law rate names must be text")
        if name == "by_ticker":
            continue
        if name not in {"ordinary", "long_term", "gold_long_term", "llc_profit"}:
            raise ValueError(f"unsupported tax rate name: {name}")
        explicit[name] = _rate(value, name=name)
    out = {
        "default": explicit["ordinary"],
        # Base-currency funding is not a security realization.
        "CASH": 0.0,
        "BTC": explicit["long_term"],
        "BTC-USD": explicit["long_term"],
        "GLD": explicit["gold_long_term"],
        "IAU": explicit["gold_long_term"],
    }
    per_symbol = inputs.get("by_ticker", {})
    if type(per_symbol) is not dict or len(per_symbol) > 1024:
        raise ValueError("tax law by_ticker must be bounded mapping")
    normalized: set[str] = set()
    for ticker, rate in per_symbol.items():
        if type(ticker) is not str or _TICKER.fullmatch(ticker.upper()) is None:
            raise ValueError("invalid tax law by_ticker symbol")
        canonical = ticker.upper()
        if canonical in normalized:
            raise ValueError("tax law by_ticker contains a duplicate symbol")
        normalized.add(canonical)
        checked_rate = _rate(rate, name=f"{canonical} tax rate")
        if canonical == "CASH" and checked_rate != 0.0:
            raise ValueError("CASH base currency cannot carry modeled tax")
        out[canonical] = checked_rate
    return out


def _valid_year(year: object) -> str:
    if type(year) is int:
        requested = str(year)
    elif type(year) is str:
        requested = year
    else:
        raise ValueError("tax law year must be a typed four-digit year")
    if _YEAR.fullmatch(requested) is None:
        raise ValueError("tax law year must be between 2000 and 2099")
    return requested


def load_local_law(year: object, directory: str | Path) -> dict[str, Any]:
    """Read an unchanged local planning input; no original legal-source proof."""
    requested = _valid_year(year)
    path = Path(directory) / f"{requested}.yaml"
    if not path.exists():
        if path.is_symlink():
            raise ValueError("tax law linked source denied")
        raise FileNotFoundError(f"tax law file not found: {path}")
    raw = read_regular_source(path, context="tax law YAML", max_bytes=MAX_LAW_BYTES)
    law = decode_strict_yaml(raw, context="tax law")
    if type(law) is not dict:
        raise ValueError("tax law YAML must contain a mapping")
    if type(law.get("year")) is not int or law["year"] != int(requested):
        raise ValueError("tax law source year differs from requested vintage")
    # A file asserting `verified: true` is not independently verified. Never
    # allow a self-signed planning assumption to masquerade as legal advice.
    if "verified" in law and law["verified"] is not False:
        raise ValueError("tax law file cannot self-attest verified authority")
    if any(
        key in law
        for key in ("source_file", "source_sha256", "original_tax_authority_attested")
    ):
        raise ValueError("tax law input cannot inject output provenance flags")
    validated_asset_rates(law)
    return {
        **law,
        "source_file": str(path),
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "original_tax_authority_attested": False,
    }
