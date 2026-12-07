"""Generate a conservative strategic prior; this is not a return forecast."""

from __future__ import annotations

import math
from copy import deepcopy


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
    prior = {a: 0.0 for a in assets}
    for p in positions:
        if p.get("ticker") in prior:
            prior[p["ticker"]] = float(p.get("weight") or 0.0)
    tilt = float(allocation.get("liability_tilt", 0.0) or 0.0)
    reason_codes = []
    if liability_ratio:
        reason_codes.append("liability_exposure_accounted_for")
    if regime.get("label") in ("constraint", "inversion"):
        reason_codes.append("regime_governor_reduced")
    out["strategic"] = {
        "assets": assets,
        "prior_weights": prior,
        "mu": [x * governor for x in mu],
        "governor": governor,
        "liability_ratio": liability_ratio,
        "liability_tilt": tilt,
        "reason_codes": reason_codes,
    }
    return out
