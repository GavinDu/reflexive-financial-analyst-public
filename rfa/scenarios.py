"""Build a serializable scenario matrix from supplied returns and stress rows."""
from __future__ import annotations

import math
from copy import deepcopy
from typing import Any

MAX_SCENARIO_ASSETS = 256
MAX_HISTORICAL_SCENARIOS = 10000
MAX_STRESS_SCENARIOS = 1000


def _return(value: object) -> float:
    """No bool/string/nonfinite coercion into supposedly observed risk data."""
    if type(value) not in (int, float):
        raise ValueError("scenario returns require strictly numeric measurements")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("invalid scenario return measurement") from exc
    if not math.isfinite(result) or result < -1.0:
        raise ValueError("nonfinite or below-total-loss scenario return")
    return result


def _matrix(source: object, assets: list[str], *, limit: int) -> list[list[float]]:
    if not isinstance(source, list) or len(source) > limit:
        raise ValueError("scenario returns require a bounded list of rows")
    result = []
    for row in source:
        if not isinstance(row, (tuple, list)) or len(row) != len(assets):
            raise ValueError("scenario return rows must match the asset count")
        result.append([_return(item) for item in row])
    return result


def _validate_assets(assets: object) -> list[str]:
    if not isinstance(assets, list) or len(assets) > MAX_SCENARIO_ASSETS:
        raise ValueError("scenario assets require a bounded symbol list")
    if any(type(x) is not str or not x.strip() or not x.isprintable()
           or len(x) > 64 for x in assets) or len(set(assets)) != len(assets):
        raise ValueError("scenario assets require unique typed symbol identities")
    # Caller-owned symbols are untrusted; never leave a mutable alias in the
    # produced risk document after validating their exact identities.
    return list(assets)


def _assets(doc: dict) -> list[str]:
    try:
        book = _require_mapping(doc.get("book", {}), "scenario book must be a mapping")
    except TypeError as exc:
        raise ValueError(str(exc)) from None
    positions = book.get("positions", [])
    if (not isinstance(positions, list)
            or any(not isinstance(row, dict) for row in positions)):
        raise ValueError("scenario book positions must be a list of mappings")
    # A missing ticker is a malformed holding, not permission to omit risk.
    return [row.get("ticker") for row in positions]


def _stress_rows(assets: list[str], policy: dict[str, Any]) -> list[list[float]]:
    if "stress_scenarios" in policy:
        configured = policy["stress_scenarios"]
    elif "stress" in policy:
        configured = policy["stress"]
    else:
        configured = []
    if not isinstance(configured, list) or len(configured) > MAX_STRESS_SCENARIOS:
        raise ValueError("configured stress scenarios must be a bounded list")
    if configured:
        mapped = []
        for row in configured:
            if isinstance(row, dict):
                if set(row) != set(assets):
                    raise ValueError("configured stress must specify every asset")
                mapped.append([_return(row[name]) for name in assets])
            else:
                mapped.extend(_matrix([row], assets, limit=1))
        return mapped
    default = {a: 0.0 for a in assets}
    rows = []
    for name, shock in (("risk_off", -0.10), ("inflation", -0.05)):
        row = dict(default)
        for asset in assets:
            upper = asset.upper()
            # Named research proxies only: a substring is not an asset class.
            # E.g. BILI is an equity, not the Treasury-bill ETF BIL.
            if upper in {"CASH", "BIL", "SHY"}:
                row[asset] = 0.0
            elif name == "risk_off" and upper in {"TLT", "GLD", "IAU"}:
                row[asset] = 0.05
            else:
                row[asset] = shock
        rows.append([row[a] for a in assets])
    return rows


def _require_mapping(value: object, message: str) -> dict:
    """Internal shape guard; public document validation translates its error."""
    if not isinstance(value, dict):
        raise TypeError(message)
    return value


def apply(doc: dict, returns: list[list[float]] | None = None,
          assets: list[str] | None = None) -> dict:
    if not isinstance(doc, dict):
        raise TypeError("scenario research requires a document mapping")
    out = deepcopy(doc)
    # Only an absent section defaults to an empty mapping. Explicit nulls
    # and falsey non-mappings are malformed evidence, not missing data.
    policy = doc.get("policy", {})
    current = doc.get("scenarios", {})
    market = doc.get("market", {})
    try:
        for value in (policy, current, market):
            _require_mapping(value, "scenario source and policy must be mappings")
    except TypeError as exc:
        raise ValueError(str(exc)) from None
    allocation = policy.get("allocation", policy)
    try:
        _require_mapping(allocation, "scenario stress policy must be a mapping")
    except TypeError as exc:
        raise ValueError(str(exc)) from None
    if assets is not None:
        source_assets = assets
    elif "assets" in current:
        source_assets = current["assets"]
    else:
        source_assets = _assets(doc)
    symbols = _validate_assets(source_assets)
    if not symbols:
        raise ValueError("scenario risk requires explicit nonempty asset identities")
    if returns is not None:
        historical = _matrix(returns, symbols, limit=MAX_HISTORICAL_SCENARIOS)
    elif "returns" in market:
        historical = _matrix(market["returns"], symbols, limit=MAX_HISTORICAL_SCENARIOS)
    else:
        historical = []
    stress = _stress_rows(symbols, allocation)
    assets = symbols
    matrix = historical + stress
    out["scenarios"] = {
        "assets": assets,
        "returns": matrix,
        "historical_count": len(historical),
        "stress_count": len(stress),
        "source": "supplied_returns_plus_policy_stress" if historical else "policy_stress_only",
        "reason_codes": (["missing_historical_returns"] if not historical else []),
        "historical_source_first_known_attested": False,
        "stress_rows_are_modeled_hypotheses": True,
        "broker_execution_allowed": False,
    }
    return out
