"""Question-driven RFA intake and evidence planning.

This module converts a user's concern into a bounded research case. It does not
pretend that local news sentiment is a price forecast: missing price, macro,
options, and holdings evidence becomes an explicit evidence request.
"""

from __future__ import annotations

import re
from copy import deepcopy
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

from data_loader.news import NewsDB
from data_loader.receipts import receipt_sha256

SCHEMA = "rfa/question/1"

_ALIAS = {
    "gold": ["IAU", "GLD"],
    "gld": ["GLD", "IAU"],
    "spx": ["SPX", "SPY"],
    "s&p": ["SPX", "SPY"],
    "s&p 500": ["SPX", "SPY"],
    "bitcoin": ["BTC-USD", "BTC"],
    "btc": ["BTC-USD", "BTC"],
    "ai": ["AI", "NVDA", "MSFT", "GOOGL", "QQQ", "SMH"],
    "anthropic": ["ANT", "ANTHROPIC", "AI"],
    "openai": ["OPENAI", "AI"],
    "ipo": ["IPO", "ANT", "OPENAI"],
    "crypto": ["BTC-USD", "ETH-USD", "BNB-USD"],
}


def _terms(text: str) -> set[str]:
    return {x.lower() for x in re.findall(r"[a-z0-9&-]+", text.lower())}


def _case_id(question: str, index: int = 0) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", question.lower()).strip("-")[:64]
    return f"USER-Q{index + 1}-{slug}" if slug else f"USER-Q{index + 1}"


def _kind(question: str) -> str:
    t = _terms(question)
    if {"ipo", "offering", "offerings", "listing"} & t and {
        "gold",
        "gld",
        "btc",
        "bitcoin",
        "anthropic",
        "openai",
    } & t:
        return "ipo_market_impact"
    if {"crash", "crashes", "crisis", "drawdown", "collapse"} & t:
        return "market_crash_scenario"
    if {"ai", "artificial"} & t and {
        "concern",
        "concerns",
        "risk",
        "bubble",
        "still",
    } & t:
        return "theme_risk"
    if {"gold", "spx", "s&p", "future", "futures", "up"} & t:
        return "asset_driver_outlook"
    return "general_market_question"


def extract_entities(question: str) -> list[dict[str, Any]]:
    lowered = question.lower()
    found: list[dict[str, Any]] = []
    for phrase, aliases in sorted(_ALIAS.items(), key=lambda x: -len(x[0])):
        if phrase in lowered:
            found.append(
                {"mention": phrase, "canonical": aliases[0], "aliases": aliases}
            )
    unique: dict[str, dict[str, Any]] = {}
    for item in found:
        unique[item["canonical"]] = item
    return list(unique.values())


def _hypotheses(kind: str, entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    target = ",".join(x["canonical"] for x in entities) or "market"
    if kind == "ipo_market_impact":
        return [
            {
                "id": "H1",
                "label": "AI IPOs increase risk appetite and liquidity, supporting BTC and potentially GLD through growth/inflation expectations",
                "claim_type": "risk_on_liquidity",
                "direction": "bullish",
                "target_product": "GLD,BTC-USD",
                "prior": 0.33,
                "mechanism": [
                    "capital formation",
                    "risk appetite",
                    "liquidity",
                    "inflation expectations",
                ],
                "falsifiers": [
                    "IPO demand crowds out crypto",
                    "real yields and dollar rise",
                    "offering is a weak debut",
                ],
                "rationale": "A successful high-profile offering can validate AI enthusiasm and broaden risk-taking, but the direction for gold is conditional.",
                "source_refs": [],
                "predictions": [],
            },
            {
                "id": "H2",
                "label": "AI IPOs divert capital and trigger a valuation/risk-off shock, pressuring BTC while GLD is relatively defensive",
                "claim_type": "risk_off_capital_rotation",
                "direction": "mixed",
                "target_product": "GLD,BTC-USD",
                "prior": 0.34,
                "mechanism": [
                    "capital rotation",
                    "valuation repricing",
                    "deleveraging",
                    "safe-haven demand",
                ],
                "falsifiers": [
                    "strong IPO demand broadens risk appetite",
                    "BTC and equities rally with falling yields",
                ],
                "rationale": "A large or weak offering can expose AI spending, dilution, and profitability concerns; BTC is more liquidity-sensitive than gold.",
                "source_refs": [],
                "predictions": [],
            },
            {
                "id": "H3",
                "label": "The direct IPO effect is small; rates, dollar, liquidity, and crypto positioning dominate GLD and BTC",
                "claim_type": "macro_dominant",
                "direction": "mixed",
                "target_product": "GLD,BTC-USD",
                "prior": 0.33,
                "mechanism": [
                    "real yields",
                    "dollar",
                    "global liquidity",
                    "ETF flows",
                    "leverage",
                ],
                "falsifiers": [
                    "IPO pricing causes a broad multi-asset repricing",
                    "offering proceeds materially change liquidity conditions",
                ],
                "rationale": "An IPO is a one-time primary-market event; the persistent price drivers for gold and BTC are broader macro and positioning variables.",
                "source_refs": [],
                "predictions": [],
            },
        ]
    if kind == "asset_driver_outlook":
        return [
            {
                "id": "H1",
                "label": "Gold and equity upside is supported by macro/liquidity drivers",
                "claim_type": "mechanism",
                "direction": "bullish",
                "target_product": target,
                "prior": 0.34,
                "mechanism": ["rates", "inflation", "liquidity", "earnings"],
                "falsifiers": [
                    "real yields rise sharply",
                    "earnings breadth deteriorates",
                    "liquidity tightens",
                ],
                "rationale": "The question asks which mechanisms could sustain future upside.",
                "source_refs": [],
                "predictions": [],
            },
            {
                "id": "H2",
                "label": "The apparent future-market strength is temporary or priced in",
                "claim_type": "null_or_transient",
                "direction": "neutral",
                "target_product": target,
                "prior": 0.33,
                "mechanism": ["positioning", "short covering", "headline repricing"],
                "falsifiers": [
                    "breadth and earnings improve",
                    "real yields fall while risk appetite persists",
                ],
                "rationale": "A short-term rise may not establish a durable trend.",
                "source_refs": [],
                "predictions": [],
            },
            {
                "id": "H3",
                "label": "Gold and SPX are rising for different or conflicting reasons",
                "claim_type": "alternative",
                "direction": "mixed",
                "target_product": target,
                "prior": 0.33,
                "mechanism": [
                    "safe-haven demand",
                    "nominal growth",
                    "sector concentration",
                ],
                "falsifiers": ["cross-asset drivers converge consistently"],
                "rationale": "Gold and equities can rise together but need not share one mechanism.",
                "source_refs": [],
                "predictions": [],
            },
        ]
    if kind == "theme_risk":
        return [
            {
                "id": "H1",
                "label": "AI concern remains a material valuation or concentration risk",
                "claim_type": "mechanism",
                "direction": "bearish",
                "target_product": "AI/QQQ/SMH",
                "prior": 0.34,
                "mechanism": ["valuation", "competition", "capex", "concentration"],
                "falsifiers": [
                    "earnings breadth improves",
                    "valuations normalize without drawdown",
                ],
                "rationale": "Concern may persist through valuation, competition, or spending expectations.",
                "source_refs": [],
                "predictions": [],
            },
            {
                "id": "H2",
                "label": "AI concern is transient and fundamentals continue to validate the theme",
                "claim_type": "null_or_transient",
                "direction": "neutral",
                "target_product": "AI/QQQ/SMH",
                "prior": 0.33,
                "mechanism": ["earnings delivery", "productivity", "demand"],
                "falsifiers": ["guidance cuts", "margin compression", "capex reversal"],
                "rationale": "The concern may fade if operating evidence remains strong.",
                "source_refs": [],
                "predictions": [],
            },
            {
                "id": "H3",
                "label": "AI risk is selective rather than a broad market threat",
                "claim_type": "alternative",
                "direction": "mixed",
                "target_product": "AI/QQQ/SMH",
                "prior": 0.33,
                "mechanism": ["dispersion", "stock selection", "sector rotation"],
                "falsifiers": ["broad index de-rating"],
                "rationale": "AI concerns may affect crowded names without breaking the whole market.",
                "source_refs": [],
                "predictions": [],
            },
        ]
    if kind == "market_crash_scenario":
        return [
            {
                "id": "H1",
                "label": "A market crash transmits strongly to BTC and SPX while gold is relatively defensive",
                "claim_type": "mechanism",
                "direction": "bearish",
                "target_product": "BTC-USD,IAU/SPY",
                "prior": 0.4,
                "mechanism": [
                    "deleveraging",
                    "liquidity shock",
                    "correlation spike",
                    "safe-haven demand",
                ],
                "falsifiers": [
                    "gold sells off with liquidity and fails to stabilize",
                    "BTC decouples and rallies",
                ],
                "rationale": "Stress often increases correlation and forces liquidations, while gold may provide partial defense.",
                "source_refs": [],
                "predictions": [],
            },
            {
                "id": "H2",
                "label": "The crash is short-lived and holdings recover after the initial liquidation",
                "claim_type": "null_or_transient",
                "direction": "mixed",
                "target_product": "BTC-USD,IAU/SPY",
                "prior": 0.3,
                "mechanism": ["forced selling", "policy response", "mean reversion"],
                "falsifiers": [
                    "credit stress persists",
                    "drawdown broadens across sessions",
                ],
                "rationale": "A shock can be severe without becoming a persistent regime change.",
                "source_refs": [],
                "predictions": [],
            },
            {
                "id": "H3",
                "label": "Gold, BTC, and SPX behave differently because the crash mechanism is asset-specific",
                "claim_type": "alternative",
                "direction": "mixed",
                "target_product": "BTC-USD,IAU/SPY",
                "prior": 0.3,
                "mechanism": [
                    "crypto leverage",
                    "equity earnings",
                    "gold real-yield sensitivity",
                ],
                "falsifiers": ["all assets move together for multiple sessions"],
                "rationale": "Scenario outcomes depend on whether the shock is liquidity, inflation, credit, or crypto-specific.",
                "source_refs": [],
                "predictions": [],
            },
        ]
    return [
        {
            "id": "H1",
            "label": "The concern reflects a material market mechanism",
            "claim_type": "mechanism",
            "direction": "mixed",
            "target_product": target,
            "prior": 0.34,
            "mechanism": ["market repricing"],
            "falsifiers": ["new evidence contradicts the mechanism"],
            "rationale": "Initial structured interpretation.",
            "source_refs": [],
            "predictions": [],
        },
        {
            "id": "H2",
            "label": "The concern is transient or already priced in",
            "claim_type": "null_or_transient",
            "direction": "neutral",
            "target_product": target,
            "prior": 0.33,
            "mechanism": ["positioning"],
            "falsifiers": ["new evidence persists"],
            "rationale": "Null explanation retained by design.",
            "source_refs": [],
            "predictions": [],
        },
        {
            "id": "H3",
            "label": "An alternative mechanism explains the concern",
            "claim_type": "alternative",
            "direction": "mixed",
            "target_product": target,
            "prior": 0.33,
            "mechanism": ["cross-asset effects"],
            "falsifiers": ["alternative evidence fails"],
            "rationale": "Alternative retained to avoid premature closure.",
            "source_refs": [],
            "predictions": [],
        },
    ]


def _requests(kind: str, entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    common = [
        {
            "id": "market_price",
            "family": "price",
            "status": "required",
            "query": "point-in-time returns, volatility, drawdown, and benchmark-adjusted reaction",
        },
        {
            "id": "macro_rates",
            "family": "macro",
            "status": "required",
            "query": "real yields, inflation expectations, dollar, liquidity, and credit spreads",
        },
        {
            "id": "news_context",
            "family": "news",
            "status": "available_if_local_db_matches",
            "query": "dated, source-reliable news events for extracted entities",
        },
    ]
    if kind == "ipo_market_impact":
        common += [
            {
                "id": "ipo_terms",
                "family": "offering",
                "status": "required",
                "query": "confirmed filing status, offering size, primary versus secondary shares, pricing, lockups, use of proceeds, and dilution",
            },
            {
                "id": "ai_financing",
                "family": "financing",
                "status": "required",
                "query": "AI capex, infrastructure obligations, losses, funding needs, and comparable-company repricing",
            },
            {
                "id": "crypto_gold_channels",
                "family": "cross_asset",
                "status": "required",
                "query": "real yields, dollar, liquidity, ETF flows, crypto leverage, and gold safe-haven flows",
            },
        ]
    elif kind == "theme_risk":
        common += [
            {
                "id": "ai_fundamentals",
                "family": "fundamentals",
                "status": "required",
                "query": "AI revenue growth, margins, capex, competition, guidance, and valuation",
            },
            {
                "id": "ai_breadth",
                "family": "market_structure",
                "status": "required",
                "query": "AI sector breadth, concentration, flows, and options positioning",
            },
        ]
    elif kind == "market_crash_scenario":
        common += [
            {
                "id": "stress_scenario",
                "family": "scenario",
                "status": "required",
                "query": "shock assumptions for BTC, gold proxy, and SPX proxy",
            },
            {
                "id": "holdings",
                "family": "book",
                "status": "required",
                "query": "current positions, weights, liquidity, and proxy mapping",
            },
        ]
    else:
        common += [
            {
                "id": "earnings_breadth",
                "family": "fundamentals",
                "status": "required",
                "query": "earnings breadth, valuation, and market leadership",
            }
        ]
    return common


def _decision_clock(doc: dict[str, Any]) -> datetime:
    """Select a single immutable UTC decision cut-off, never today's fallback."""
    if not isinstance(doc, dict):
        raise TypeError("RFA decision-clock input must be a mapping")
    context = doc.get("context") or {}
    if not isinstance(context, dict):
        raise TypeError("RFA context must be an object")
    clocks = [x for x in (doc.get("asof"), context.get("asof")) if x is not None]
    if not clocks:
        raise ValueError("historical news lookup requires an explicit decision asof")
    result: list[datetime] = []
    for value in clocks:
        if not isinstance(value, str):
            raise TypeError("decision asof must be an offset-aware string")
        try:
            if "Z" in value[:-1]:
                raise ValueError("decision clock contains embedded Z")
            dt = datetime.fromisoformat(value)
        except (ValueError, OverflowError) as exc:
            raise ValueError("invalid decision asof") from exc
        if dt.tzinfo is None:
            raise ValueError("decision asof must include an explicit UTC offset")
        result.append(dt.astimezone(UTC))
    if len(set(result)) != 1:
        raise ValueError("conflicting decision asof clocks")
    return result[0]


def retrieve_news(
    question_doc: dict[str, Any], db_path: str | Path | None = None, limit: int = 20
) -> dict[str, Any]:
    """Read historical revision snapshots, keeping text as untrusted DATA.

    A historical case may NEVER query the mutable/latest news view without
    an availability cutoff. Local revision checksums are not vendor custody.
    """
    cutoff = _decision_clock(question_doc)
    if type(limit) is not int or not 0 < limit <= 500:
        raise ValueError("news lookup limit must be a positive bounded integer")
    entities = sorted(
        {
            alias
            for item in question_doc.get("question", {}).get("entities", [])
            for alias in item.get("aliases", [])
        }
    )
    path = Path(db_path or "news/news.sqlite3")
    base = {
        "schema": "rfa/untrusted-news-context/1",
        "db": str(path),
        "decision_asof": cutoff.isoformat(),
        "data_only": True,
        "not_independent_confirmation": True,
        "source_family_policy": "single_unverified_news_family",
        "model_evidence_eligible": False,
        "tool_execution_allowed": False,
        "new_risk_authorized": False,
        "broker_execution_allowed": False,
    }
    if not path.exists():
        return {**base, "status": "missing", "events": []}
    db = NewsDB(path)
    try:
        snapshots = db.query_with_receipts(
            available_asof=cutoff, entities=entities or None, limit=limit
        )
        rows = []
        for event, recorded_at in snapshots:
            # Recompute this locally time/identity-bound digest from exact
            # revision payload serialization; source truth is unverified.
            payload = event.model_dump_json().encode("utf-8")
            checksum = sha256(payload).hexdigest()
            receipt = receipt_sha256(
                kind="news_revision",
                identity=[event.dedup_key, event.id],
                recorded_at=recorded_at.isoformat(),
                payload_sha256=checksum,
            )
            rows.append(
                {
                    "id": f"news:{event.id}",
                    "source": event.source,
                    "headline": event.headline,
                    "entities": list(event.entities),
                    "published_at": event.published_at.isoformat(),
                    "fetched_at": event.fetched_at.isoformat(),
                    "revision_recorded_at": recorded_at.isoformat(),
                    "local_revision_receipt_sha256": receipt,
                    "local_payload_sha256": checksum,
                    "dedup_key": event.dedup_key,
                    "sentiment": event.sentiment,
                    "severity": event.severity,
                    "reliability": event.reliability,
                    "data_only": True,
                    "model_evidence_eligible": False,
                    "source_family": "news_unverified_single_family",
                    "independently_corroborated": False,
                }
            )
        return {**base, "status": "matched" if rows else "no_matches", "events": rows}
    finally:
        db.close()


def apply(
    doc: dict[str, Any],
    question: str,
    *,
    index: int = 0,
    db_path: str | Path | None = None,
    retrieve: bool = True,
) -> dict[str, Any]:
    if not str(question).strip():
        raise ValueError("question must not be empty")
    entities = extract_entities(question)
    kind = _kind(question)
    case_id = _case_id(question, index)
    out = deepcopy(doc)
    context = out.get("context") or {}
    if not isinstance(context, dict):
        raise TypeError("RFA context must be an object")
    candidate = out.get("asof") or context.get("asof") or datetime.now(UTC).isoformat()
    selected = _decision_clock({"asof": candidate, "context": context})
    out["context"] = {**context, "case_id": case_id, "asof": selected.isoformat()}
    out["question"] = {
        "schema": SCHEMA,
        "case_id": case_id,
        "text": question.strip(),
        "kind": kind,
        "entities": entities,
        "horizon": "future/unspecified",
        "assumptions": [
            "No live order is implied",
            "SPX is represented by SPY where a tradable proxy is needed",
        ],
        "evidence_requests": _requests(kind, entities),
    }
    hyps = _hypotheses(kind, entities)
    for h in hyps:
        h["predictions"] = [
            {"observation_id": r["id"], "expected": r["query"], "direction": "neutral"}
            for r in out["question"]["evidence_requests"]
        ]
    out["hypotheses"] = {
        "schema": "rfa/hypothesis-proposal/1",
        "case_id": case_id,
        "proposer": {"name": "rfa-question-deterministic", "model": "rules-v1"},
        "hypotheses": hyps,
        "uncertainties": [
            "Question intent is parsed deterministically; richer semantic interpretation can be supplied as an LLM proposal."
        ],
    }
    out["evidence"] = {"observations": []}
    if retrieve:
        out["question"]["retrieved_news"] = retrieve_news(out, db_path)
    return out
