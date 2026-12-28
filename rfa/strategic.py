"""Generate a conservative strategic prior; this is not a return forecast.

The prior is your long-term target mix (``policy.allocation.target_weights``) when you have
set one. Without one it is only today's holdings, so nothing pulls the portfolio anywhere;
``prior_source`` says which it is. Expected returns (``mu``) are measured over cash interest.
"""

from __future__ import annotations

import math
from copy import deepcopy

from reflexive.research.target_mix import target_bounds


def apply(doc: dict) -> dict:
    out = deepcopy(doc)
    book = doc.get("book") or {}
    policy = doc.get("policy") or {}
    regime = doc.get("regime") or {}
    allocation = policy.get("allocation", policy)
    positions = book.get("positions", [])
    assets = list(
        (doc.get("scenarios") or {}).get("assets")
        or [p.get("ticker") for p in positions if p.get("ticker")]
    )
    liabilities = book.get("liabilities", [])
    liability_balance = sum(
        float(x.get("balance") or 0.0) for x in liabilities if isinstance(x, dict)
    )
    liquid = float(book.get("total_market_value") or 0.0)
    liability_ratio = liability_balance / liquid if liquid else 0.0
    # An explicit zero from missing/unsafe regime readings MUST stay zero.
    # Never reinterpret falsey 0.0 as the permissive default 1.0.
    raw_governor = regime.get("scalar", 1.0)
    if type(raw_governor) not in (float, int):
        raise ValueError("regime scalar must be a numeric governor in [0, 1]")
    try:
        governor = float(raw_governor)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("invalid regime governor") from exc
    if not math.isfinite(governor) or not 0 <= governor <= 1:
        raise ValueError("invalid regime governor")
    governor *= max(0.5, min(1.0, 1.0 - 0.35 * liability_ratio))
    configured_mu = allocation.get("mu")
    mu = (
        [float(x) for x in configured_mu]
        if configured_mu is not None
        else [0.0] * len(assets)
    )
    if len(mu) != len(assets):
        raise ValueError("policy allocation mu must match strategic asset count")
    current = {a: 0.0 for a in assets}
    for p in positions:
        if p.get("ticker") in current:
            # Adds up, should a hand-written book list a fund once for each account.
            current[p["ticker"]] += float(p.get("weight") or 0.0)
    prior, source = current, "current_holdings"
    if allocation.get("target_weights") is not None:
        target_bounds(assets, allocation["target_weights"], allocation.get("target_band"))
        target = {k.strip().upper(): v for k, v in allocation["target_weights"].items()}
        prior, source = {a: float(target[a]) for a in assets}, "target_mix"
    tilt = float(allocation.get("liability_tilt", 0.0) or 0.0)
    reason_codes = []
    if liability_ratio:
        reason_codes.append("liability_exposure_accounted_for")
    if regime.get("label") in ("constraint", "inversion"):
        reason_codes.append("regime_governor_reduced")
    out["strategic"] = {
        "assets": assets,
        "prior_weights": prior,
        "prior_source": source,
        "current_weights": current,
        "mu": [x * governor for x in mu],
        "governor": governor,
        "liability_ratio": liability_ratio,
        "liability_tilt": tilt,
        "reason_codes": reason_codes,
    }
    return out
