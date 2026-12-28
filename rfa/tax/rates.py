"""Tax rates for the pipeline worked out from the tax profile, not typed in by hand.

``rfa-tax --rates engine`` uses this. It runs the full tax engine on your profile and
returns the rate on the next dollar of each kind of gain, in the shape of a tax law file
(``rfa.tax_law_sources``), so everything after it is the same. The engine covers federal
and New Jersey tax. Planning only, not tax advice.
"""

from __future__ import annotations

import hashlib
from typing import Any

from .engine import TaxInputs, marginal_rates
from .law import LAW_DIR, load_law

_FILING_STATUS = {
    "single": "single",
    "mfj": "mfj",
    "married_filing_jointly": "mfj",
}


def engine_law(profile: dict[str, Any], year: int | str) -> dict[str, Any]:
    """Marginal rates for a validated tax profile, or ValueError when it can't say."""
    state = profile.get("state")
    if state != "NJ":
        raise ValueError(f"the tax engine covers New Jersey only, not {state!r}")
    status = _FILING_STATUS.get(str(profile.get("filing_status")))
    if status is None:
        raise ValueError("the tax engine needs filing_status: single or married_filing_jointly")
    wages = profile.get("w2_wages")
    if wages is None:
        raise ValueError("the tax engine needs w2_wages")
    other = profile.get("other_inputs") or {}
    confirm = [
        f"Tax profile {name} is not given: assumed 0"
        for name in ("retirement_contributions", "mortgage_interest", "property_tax",
                     "realized_gains_this_year")
        if other.get(name) is None
    ]
    mortgage, property_tax = other.get("mortgage_interest"), other.get("property_tax")
    law = load_law(int(year))
    if law.fallback:
        confirm.append(f"No tax law data for {year}: {law.year} is used")
    confirm.extend(f"Not verified in the tax law data: {row['item']}"
                   for row in law.unverified_items())
    rates = marginal_rates(
        TaxInputs(
            filing_status=status,
            wages=float(wages),
            pretax_401k=float(other.get("retirement_contributions") or 0.0),
            # Counted as short-term, the higher rate.
            st_gain=float(other.get("realized_gains_this_year") or 0.0),
            itemized_mortgage_interest=float(mortgage or 0.0),
            itemized_property_tax=float(property_tax or 0.0),
            itemizing_inputs_given=mortgage is not None or property_tax is not None,
        ),
        law,
    )
    source = LAW_DIR / f"{law.year}.yaml"
    return {
        "year": law.year,
        "jurisdiction": "federal and New Jersey",
        "source": "worked out by the tax engine from the tax profile",
        "verified": False,
        "asset_rates": {
            name: max(0.0, rates[kind]["total"])
            for name, kind in (
                ("ordinary", "short_term_gain"),
                ("long_term", "long_term_gain"),
                ("gold_long_term", "collectible_gain"),
            )
        },
        "inputs_to_confirm": confirm,
        "source_file": f"data/tax/law/{source.name}",
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "original_tax_authority_attested": False,
    }
