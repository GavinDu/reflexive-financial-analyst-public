"""Build a serializable scenario matrix from supplied returns and stress rows."""
from __future__ import annotations

from copy import deepcopy
from typing import Any


def _assets(doc: dict) -> list[str]:
    book = doc.get("book") or {}
    return [p.get("ticker") for p in book.get("positions", []) if p.get("ticker")]


def _stress_rows(assets: list[str], policy: dict[str, Any]) -> list[list[float]]:
    configured = policy.get("stress_scenarios") or policy.get("stress") or []
    if configured:
        return [[float(row.get(a, 0.0)) if isinstance(row, dict)
                 else float(row[i]) for i, a in enumerate(assets)]
                for row in configured]
    default = {a: 0.0 for a in assets}
    rows = []
    for name, shock in (("risk_off", -0.10), ("inflation", -0.05)):
        row = dict(default)
        for asset in assets:
            upper = asset.upper()
            if asset == "CASH" or "BIL" in upper or "SHY" in upper:
                row[asset] = 0.0
            elif name == "risk_off" and any(x in upper for x in ("TLT", "GLD", "IAU")):
                row[asset] = 0.05
            else:
                row[asset] = shock
        rows.append([row[a] for a in assets])
    return rows


def apply(doc: dict, returns: list[list[float]] | None = None,
          assets: list[str] | None = None) -> dict:
    out = deepcopy(doc)
    policy = doc.get("policy") or {}
    allocation = policy.get("allocation", policy)
    assets = list(assets or (doc.get("scenarios") or {}).get("assets") or _assets(doc))
    raw = returns if returns is not None else (doc.get("market", {}).get("returns")
                                                if doc.get("market") else None)
    historical = [[float(x) for x in row] for row in (raw or [])]
    if not assets and historical:
        assets = [f"asset_{i}" for i in range(len(historical[0]))]
    if historical and any(len(row) != len(assets) for row in historical):
        raise ValueError("scenario return rows must match the asset count")
    stress = _stress_rows(assets, allocation)
    matrix = historical + stress
    out["scenarios"] = {
        "assets": assets,
        "returns": matrix,
        "historical_count": len(historical),
        "stress_count": len(stress),
        "source": "supplied_returns_plus_policy_stress" if historical else "policy_stress_only",
        "reason_codes": (["missing_historical_returns"] if not historical else []),
    }
    return out
