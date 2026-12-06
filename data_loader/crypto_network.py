"""Opt-in crypto-network shock research plugin.

This plugin does not fetch a chain provider and does not trade. It normalizes
point-in-time network signals, scores pre-reaction anomalies, and appends
research-only evidence for the existing LLM hypothesis and Bayesian tools.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

SCHEMA = "rfa/crypto-network/1"
SIGNAL_TYPES = {
    "exchange_net_flow",
    "withdrawal_halt",
    "stablecoin_freeze",
    "exploit_drain",
    "liquidation",
    "proof_of_reserves",
    "large_wallet_transfer",
    "bridge_or_protocol_stress",
}


def _parse_time(value: Any) -> datetime:
    if not value:
        raise ValueError("timestamp is required")
    text = str(value).replace("Z", "+00:00")
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _clip(value: float, lo: float, hi: float) -> float:
    return min(max(float(value), lo), hi)


@dataclass(frozen=True)
class CryptoNetworkSignal:
    id: str
    observed_at: str
    available_at: str
    network: str
    product: str
    signal_type: str
    value: float
    unit: str
    risk_score: float
    source: str
    reliability: float = 0.5
    hypothesis_results: dict[str, str] | None = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any], index: int = 0) -> CryptoNetworkSignal:
        if not isinstance(raw, dict):
            raise TypeError("each crypto network signal must be an object")
        signal_type = str(raw.get("signal_type", ""))
        if signal_type not in SIGNAL_TYPES:
            raise ValueError(f"unsupported signal_type {signal_type!r}")
        observed = _parse_time(raw.get("observed_at"))
        available = _parse_time(raw.get("available_at", raw.get("observed_at")))
        if available < observed:
            raise ValueError("available_at cannot be before observed_at")
        signal_id = str(raw.get("id") or f"crypto-signal-{index + 1}")
        results = raw.get("hypothesis_results")
        if results is not None and not isinstance(results, dict):
            raise ValueError("hypothesis_results must be an object")
        if results:
            bad = set(results.values()) - {"support", "contradict", "unknown"}
            if bad:
                raise ValueError(f"invalid hypothesis results: {sorted(bad)}")
        return cls(
            id=signal_id,
            observed_at=observed.isoformat(),
            available_at=available.isoformat(),
            network=str(raw.get("network", "unknown")),
            product=str(raw.get("product", raw.get("ticker", "BTC"))),
            signal_type=signal_type,
            value=float(raw.get("value", 0.0)),
            unit=str(raw.get("unit", "unknown")),
            risk_score=_clip(float(raw.get("risk_score", 0.0)), -1.0, 1.0),
            source=str(raw.get("source", "unknown")),
            reliability=_clip(float(raw.get("reliability", 0.5)), 0.0, 1.0),
            hypothesis_results={str(k): str(v) for k, v in results.items()}
            if results
            else None,
        )


def load_signals(path: str | Path) -> list[CryptoNetworkSignal]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    raw = payload.get("signals", []) if isinstance(payload, dict) else payload
    if not isinstance(raw, list):
        raise TypeError("crypto network input must be a list or {signals: []}")
    signals = [CryptoNetworkSignal.from_dict(item, i) for i, item in enumerate(raw)]
    ids = [s.id for s in signals]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate crypto network signal id")
    return sorted(signals, key=lambda s: s.observed_at)


def _zscore(value: float, history: list[float]) -> float | None:
    if len(history) < 3:
        return None
    sd = pstdev(history)
    if sd == 0:
        return 0.0
    return (value - mean(history)) / sd


def analyze(
    signals: list[CryptoNetworkSignal],
    *,
    asof: str,
    reaction_start: str | None = None,
    lookback: int = 20,
    existing_evidence: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    asof_dt = _parse_time(asof)
    reaction_dt = _parse_time(reaction_start) if reaction_start else asof_dt
    eligible = [s for s in signals if _parse_time(s.available_at) <= reaction_dt]
    excluded = [s for s in signals if _parse_time(s.available_at) > reaction_dt]
    scored: list[dict[str, Any]] = []
    for signal in eligible:
        prior = [
            x.value
            for x in eligible
            if x.id != signal.id
            and x.network == signal.network
            and x.signal_type == signal.signal_type
            and _parse_time(x.observed_at) < _parse_time(signal.observed_at)
        ]
        prior = prior[-lookback:]
        z = _zscore(signal.value, prior)
        anomaly = abs(z) if z is not None else None
        alert = "insufficient_history"
        if anomaly is not None:
            if anomaly >= 3.0 and abs(signal.risk_score) >= 0.5:
                alert = "critical"
            elif anomaly >= 2.0 and abs(signal.risk_score) >= 0.35:
                alert = "elevated"
            else:
                alert = "normal"
        elif abs(signal.risk_score) >= 0.8:
            # A verified exploit, withdrawal halt, or stablecoin freeze may be
            # a one-off event with no usable rolling baseline; preserve it as
            # an elevated research alert instead of silently calling it normal.
            alert = (
                "critical"
                if signal.signal_type in {"exploit_drain", "withdrawal_halt"}
                else "elevated"
            )
        scored.append(
            {
                **asdict(signal),
                "z_score": round(z, 4) if z is not None else None,
                "anomaly": round(anomaly, 4) if anomaly is not None else None,
                "alert": alert,
                "pre_reaction": True,
            }
        )
    risk_values = [
        abs(x["risk_score"]) * (x["anomaly"] if x["anomaly"] is not None else 1.0)
        for x in scored
    ]
    risk_score = _clip(sum(risk_values) / max(len(risk_values), 1), 0.0, 10.0)
    critical = sum(x["alert"] == "critical" for x in scored)
    elevated = sum(x["alert"] == "elevated" for x in scored)
    observations = list(existing_evidence or [])
    for item in scored:
        anomaly = item["anomaly"]
        if anomaly is None:
            lr = 1.0
        else:
            lr = math.exp(_clip(anomaly * abs(item["risk_score"]) * 0.35, 0.0, 2.0))
        observations.append(
            {
                "id": f"crypto:{item['id']}",
                "family": "crypto_network",
                "observed": True,
                "signal_type": item["signal_type"],
                "network": item["network"],
                "product": item["product"],
                "z_score": item["z_score"],
                "risk_score": item["risk_score"],
                "likelihood_ratio": round(lr, 6),
                "reliability": item["reliability"],
                "hypothesis_results": item.get("hypothesis_results") or {},
                "source_ref": f"crypto-network://{item['id']}",
            }
        )
    return {
        "schema": SCHEMA,
        "research_only": True,
        "asof": asof_dt.isoformat(),
        "reaction_start": reaction_dt.isoformat(),
        "signals": scored,
        "excluded_after_reaction_start": [s.id for s in excluded],
        "summary": {
            "eligible_count": len(scored),
            "critical_count": critical,
            "elevated_count": elevated,
            "network_risk_score": round(risk_score, 4),
            "alert": "critical" if critical else "elevated" if elevated else "normal",
            "status": "research_signal_only",
        },
        "evidence": {"observations": observations},
    }


def apply_to_rfa(
    doc: dict[str, Any],
    signals: list[CryptoNetworkSignal],
    *,
    asof: str,
    reaction_start: str | None = None,
    lookback: int = 20,
) -> dict[str, Any]:
    """Append the plugin output to an rfa/1 document without changing defaults."""
    out = json.loads(json.dumps(doc))
    result = analyze(
        signals,
        asof=asof,
        reaction_start=reaction_start,
        lookback=lookback,
        existing_evidence=(out.get("evidence") or {}).get("observations", []),
    )
    out["crypto_network"] = result
    out["evidence"] = {"observations": result["evidence"]["observations"]}
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Opt-in crypto-network shock research plugin"
    )
    parser.add_argument("--input", required=True, help="JSON signal file")
    parser.add_argument(
        "--in", dest="rfa_input", help="existing rfa/1 JSON document to augment"
    )
    parser.add_argument(
        "--asof", required=True, help="point-in-time evaluation timestamp"
    )
    parser.add_argument("--reaction-start", help="market reaction start timestamp")
    parser.add_argument("--lookback", type=int, default=20)
    args = parser.parse_args(argv)
    try:
        signals = load_signals(args.input)
        raw_doc = None
        if args.rfa_input:
            raw_doc = Path(args.rfa_input).read_text(encoding="utf-8")
        elif not sys.stdin.isatty():
            raw_doc = sys.stdin.read()
        if raw_doc and raw_doc.strip():
            doc = json.loads(raw_doc)
            if doc.get("schema") != "rfa/1":
                raise ValueError("--in must contain an rfa/1 document")
            result = apply_to_rfa(
                doc,
                signals,
                asof=args.asof,
                reaction_start=args.reaction_start,
                lookback=args.lookback,
            )
        else:
            result = analyze(
                signals,
                asof=args.asof,
                reaction_start=args.reaction_start,
                lookback=args.lookback,
            )
        print(json.dumps(result, sort_keys=True))
        return 0
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
