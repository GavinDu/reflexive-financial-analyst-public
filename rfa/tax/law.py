"""Year-versioned tax law data.

Law lives in ``data/tax/law/<year>.yaml`` and is never hard-coded. Adding a tax
year or changing a threshold is a data change, not a code change. Every value
block carries provenance (see the ``provenance`` list in each file).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

try:
    import rfa_core_native as _native
except ImportError:  # pragma: no cover
    _native = None

LAW_DIR = Path(__file__).resolve().parents[2] / "data" / "tax" / "law"
SUPPORTED_STATUSES = ("single", "mfj")


class LawError(ValueError):
    """Raised when the law data cannot support the requested computation."""


def bracket_tax(brackets: list[list[float]], income: float) -> float:
    """Tax from a progressive schedule of ``[over, rate]`` rows."""
    if income <= 0:
        return 0.0
    total = 0.0
    for i, (floor, rate) in enumerate(brackets):
        ceiling = brackets[i + 1][0] if i + 1 < len(brackets) else float("inf")
        if income > floor:
            total += (min(income, ceiling) - floor) * rate
    return total


def marginal_bracket_rate(brackets: list[list[float]], income: float) -> float:
    rate = brackets[0][1]
    for floor, r in brackets:
        if income > floor:
            rate = r
    return rate


def bracket_tax_native(brackets: list[list[float]], income: float) -> float:
    if _native is None:
        return bracket_tax(brackets, income)
    native_brackets = [(float(f), float(r)) for f, r in brackets]
    return float(_native.bracket_tax(native_brackets, float(income)))


def marginal_bracket_rate_native(brackets: list[list[float]], income: float) -> float:
    if _native is None:
        return marginal_bracket_rate(brackets, income)
    native_brackets = [(float(f), float(r)) for f, r in brackets]
    return float(_native.marginal_bracket_rate(native_brackets, float(income)))


class Law:
    """Parsed law for one tax year plus the year that was actually requested."""

    def __init__(self, data: dict[str, Any], requested_year: int):
        self.d = data
        self.year = int(data["year"])
        self.requested_year = int(requested_year)

    @property
    def fallback(self) -> bool:
        return self.year != self.requested_year

    @property
    def fed(self) -> dict[str, Any]:
        return self.d["federal"]

    @property
    def nj(self) -> dict[str, Any]:
        return self.d["nj"]

    def check_status(self, status: str) -> str:
        if status not in SUPPORTED_STATUSES:
            raise LawError(
                f"filing status {status!r} is not modelled (supported: "
                f"{', '.join(SUPPORTED_STATUSES)}); refusing to guess brackets"
            )
        return status

    def unverified_items(self) -> list[dict[str, str]]:
        return [
            p
            for p in self.d.get("provenance", [])
            if p.get("status") in ("statutory_not_fetched", "assumed")
        ]


def load_law(year: int, law_dir: str | Path | None = None) -> Law:
    """Load the law file for ``year``; fall back to the latest earlier year.

    A fallback is never silent: ``Law.fallback`` is true and the stage reports
    it as an assumption in every output.
    """
    root = Path(law_dir) if law_dir else LAW_DIR
    years = sorted(int(p.stem) for p in root.glob("*.yaml") if p.stem.isdigit())
    if not years:
        raise LawError(f"no tax law files in {root}")
    usable = [y for y in years if y <= year]
    if not usable:
        raise LawError(f"no tax law for {year} or earlier in {root}")
    chosen = usable[-1]
    data = yaml.safe_load((root / f"{chosen}.yaml").read_text())
    return Law(data, requested_year=year)
