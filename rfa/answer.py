"""Answer and verification stage for user-driven RFA questions."""
from __future__ import annotations

from copy import deepcopy
from typing import Any

from rfa import bayes


def _news_observations(doc: dict[str, Any]) -> list[dict[str, Any]]:
    q = doc.get("question") or {}
    kind = q.get("kind")
    # News vendor timestamps and editorial reliability are UNATTESTED.
    # They are context/VOI requests, not numerical observed likelihoods.
    rows = (q.get("retrieved_news") or {}).get("events", [])
    out = []
    for row in rows[:50]:
        sentiment = float(row.get("sentiment", 0.0))
        severity = float(row.get("severity", 0.0))
        reliability = float(row.get("reliability", 0.5))
        if kind == "theme_risk":
            # Negative AI/sector news supports persistent concern; positive
            # operating/sector news supports transient or selective risk.
            if sentiment < -0.1:
                result = {"H1": "support", "H2": "contradict", "H3": "support"}
            elif sentiment > 0.1:
                result = {"H1": "contradict", "H2": "support", "H3": "support"}
            else:
                result = {"H1": "unknown", "H2": "unknown", "H3": "unknown"}
        elif kind == "asset_driver_outlook":
            result = {"H1": "support" if sentiment > 0.1 else "contradict" if sentiment < -0.1 else "unknown", "H2": "unknown", "H3": "unknown"}
        else:
            result = {"H1": "unknown", "H2": "unknown", "H3": "unknown"}
        out.append({"id": row["id"], "family": "news_unverified_single_family", "observed": False, "likelihood_ratio": round(1.0 + abs(sentiment) * 2.0, 4), "reliability": reliability * max(severity, 0.25), "hypothesis_results": result, "source_id": row.get("source", "news"), "source_family": "news_unverified_single_family"})
    return out


def _scenario_observations(doc: dict[str, Any]) -> list[dict[str, Any]]:
    q = doc.get("question") or {}
    if q.get("kind") != "market_crash_scenario":
        return []
    return [
        {"id": "scenario:liquidity-shock", "family": "scenario", "observed": False, "likelihood_ratio": 2.5, "reliability": 0.6, "hypothesis_results": {"H1": "support", "H2": "support", "H3": "support"}, "source_id": "scenario-assumption:liquidity-shock"},
        {"id": "scenario:crypto-leverage", "family": "scenario", "observed": False, "likelihood_ratio": 3.0, "reliability": 0.65, "hypothesis_results": {"H1": "support", "H2": "support", "H3": "support"}, "source_id": "scenario-assumption:crypto-leverage"},
        {"id": "scenario:gold-defense", "family": "scenario", "observed": False, "likelihood_ratio": 1.8, "reliability": 0.5, "hypothesis_results": {"H1": "support", "H2": "unknown", "H3": "support"}, "source_id": "scenario-assumption:gold-defense"},
    ]


def _book_findings(doc: dict[str, Any]) -> dict[str, Any]:
    book = doc.get("book") or {}
    positions = book.get("positions", []) if isinstance(book, dict) else []
    findings = []
    for p in positions:
        ticker = str(p.get("ticker", "")).upper()
        if ticker in {"BTC", "BTC-USD", "IAU", "GLD", "SPY", "SPX"}:
            findings.append({"ticker": ticker, "market_value": p.get("market_value"), "weight": p.get("weight"), "proxy_note": "IAU is used as the gold proxy; SPY is used as the tradable SPX proxy." if ticker in {"IAU", "GLD", "SPY", "SPX"} else "BTC-USD is the spot BTC proxy."})
    return {"positions": findings, "status": "matched" if findings else "missing"}


def _conclusion(doc: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    q = doc.get("question") or {}
    b = result["bayes"]
    winner = b["winner"]
    winner_data = b["hypotheses"][winner]
    status = winner_data["status"]
    if q.get("kind") == "asset_driver_outlook":
        headline = "Gold and SPX upside is a hypothesis, not a forecast; confirm rates, liquidity, earnings, and breadth before acting."
    elif q.get("kind") == "ipo_market_impact":
        headline = "An AI IPO can move BTC more directly through risk appetite and liquidity; GLD is more likely to respond to the accompanying rates, dollar, inflation, and safe-haven regime than to the IPO itself."
    elif q.get("kind") == "theme_risk":
        headline = "AI concern remains a live research risk, but the local news sample alone cannot establish whether it is persistent or selective."
    elif q.get("kind") == "market_crash_scenario":
        headline = "In a generic liquidity crash, BTC is the most vulnerable of the listed assets, SPX is exposed to de-risking, and gold may be relatively defensive but can sell off initially for liquidity."
    else:
        headline = "The question has been decomposed into competing hypotheses and requires more evidence before a strong conclusion."
    return {"headline": headline, "bayesian_read": f"{winner}: {status}; posterior={winner_data['posterior']:.4f}; margin={b['winner_margin']:.4f}.", "confidence": "low" if b["winner_margin"] < 0.10 or status == "inconclusive" else "research_only", "caveats": ["This is not causal proof.", "Local news evidence is not a substitute for point-in-time prices and macro data.", "No live reallocation is authorized."], "next_evidence": [x for x in b.get("value_of_information", [])[:5]]}


def apply(doc: dict[str, Any], *, book: dict[str, Any] | None = None) -> dict[str, Any]:
    out = deepcopy(doc)
    if book is not None:
        out["book"] = deepcopy(book)
    q = out.get("question") or {}
    observations = list((out.get("evidence") or {}).get("observations", []))
    existing = {x.get("id") for x in observations}
    for item in _news_observations(out) + _scenario_observations(out):
        if item["id"] not in existing:
            observations.append(item)
    out["evidence"] = {"observations": observations}
    evaluated = bayes.apply(out)
    evaluated["answer"] = {"schema": "rfa/answer/1", "case_id": (q.get("case_id") or ""), "sources": {"news": q.get("retrieved_news", {}), "book": _book_findings(evaluated)}, "conclusion": _conclusion(evaluated, evaluated)}
    return evaluated
