"""Answer and verification stage for user-driven RFA questions."""

from __future__ import annotations

import math
from copy import deepcopy
from typing import Any

from rfa import bayes

_MAX_NEWS_EVENTS = 50
_NEWS_ENVELOPE_FIELDS = frozenset(
    {
        "schema",
        "db",
        "decision_asof",
        "status",
        "events",
        "data_only",
        "not_independent_confirmation",
        "source_family_policy",
        "model_evidence_eligible",
        "tool_execution_allowed",
        "new_risk_authorized",
        "broker_execution_allowed",
    }
)
_NEWS_EVENT_FIELDS = frozenset(
    {
        "id",
        "source",
        "headline",
        "entities",
        "published_at",
        "fetched_at",
        "revision_recorded_at",
        "local_revision_receipt_sha256",
        "local_payload_sha256",
        "dedup_key",
        "sentiment",
        "severity",
        "reliability",
        "data_only",
        "model_evidence_eligible",
        "source_family",
        "independently_corroborated",
    }
)


def _news_number(value: object, field: str, lower: float, upper: float) -> float:
    """No bool/string/NaN coercion in unverified likelihood requests."""
    if type(value) not in (int, float):
        raise ValueError(f"invalid untrusted news {field}: numeric type required")
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid untrusted news {field}") from exc
    if not math.isfinite(parsed) or not lower <= parsed <= upper:
        raise ValueError(f"invalid untrusted news {field}: outside model bounds")
    return parsed


def _question_mapping(doc: dict[str, Any]) -> dict:
    question = doc.get("question", {})
    if not isinstance(question, dict):
        raise ValueError("invalid untrusted news question shape")  # noqa: TRY004 - preserve the RFA input contract
    return question


def _news_text(value: object, field: str, limit: int = 8192) -> str:
    if type(value) is not str or not value.strip() or len(value) > limit:
        raise ValueError(f"invalid untrusted news {field}: bounded text required")
    return value


def _validated_news_rows(q: dict) -> list[dict]:
    """Preserve publisher text as data; reject forged authority and bad metrics."""
    if "retrieved_news" not in q:
        return []
    news = q["retrieved_news"]
    if not isinstance(news, dict) or set(news) - _NEWS_ENVELOPE_FIELDS:
        raise ValueError("invalid untrusted news envelope fields")
    for key, expected in (
        ("data_only", True),
        ("not_independent_confirmation", True),
        ("model_evidence_eligible", False),
        ("tool_execution_allowed", False),
        ("new_risk_authorized", False),
        ("broker_execution_allowed", False),
        ("schema", "rfa/untrusted-news-context/1"),
        ("source_family_policy", "single_unverified_news_family"),
    ):
        if key in news and (
            type(news[key]) is not type(expected) or news[key] != expected
        ):
            raise ValueError(f"invalid untrusted news {key} or forged authority")
    if "status" in news and news["status"] not in ("matched", "no_matches", "missing"):
        raise ValueError("invalid untrusted news status")
    for key in ("db", "decision_asof"):
        if key in news:
            _news_text(news[key], key, limit=2048)
    rows = news.get("events", [])
    if not isinstance(rows, list) or len(rows) > _MAX_NEWS_EVENTS:
        raise ValueError("invalid untrusted news event inventory")
    seen: set[str] = set()
    # Distinct row IDs cannot turn the SAME local news dedup identity or
    # revision receipt into multiple independent observations. No
    # cross-publisher independence is inferred even for different keys.
    seen_dedup: set[str] = set()
    seen_receipts: set[str] = set()
    seen_payloads: set[str] = set()
    for row in rows:
        if not isinstance(row, dict) or set(row) - _NEWS_EVENT_FIELDS:
            raise ValueError("invalid untrusted news event fields")
        if not {"source", "headline", "sentiment", "severity", "reliability"}.issubset(
            row
        ):
            raise ValueError("invalid untrusted news missing measured context")
        ident = _news_text(row.get("id"), "event id", limit=160)
        if ident in seen:
            raise ValueError("duplicate untrusted news event id")
        seen.add(ident)
        for field in (
            "source",
            "headline",
            "published_at",
            "fetched_at",
            "revision_recorded_at",
            "local_revision_receipt_sha256",
            "local_payload_sha256",
            "dedup_key",
        ):
            if field in row:
                _news_text(row[field], field)
        if "entities" in row:
            entities = row["entities"]
            if not isinstance(entities, list) or len(entities) > 100:
                raise ValueError("invalid untrusted news entities")
            for item in entities:
                _news_text(item, "entity", limit=160)
        # These are local SHA-256 strings, never vendor signatures. A
        # malformed digest must not become a plausible provenance label.
        for digest_field in ("local_revision_receipt_sha256", "local_payload_sha256"):
            if digest_field in row:
                value = row[digest_field]
                if (
                    type(value) is not str
                    or len(value) != 64
                    or any(c not in "0123456789abcdef" for c in value)
                ):
                    raise ValueError(f"invalid untrusted news {digest_field} digest")
        for key, seen_values in (
            ("dedup_key", seen_dedup),
            ("local_revision_receipt_sha256", seen_receipts),
            # Multiple IDs and revisions must not launder identical source
            # payload bytes into independent Bayesian observations.
            ("local_payload_sha256", seen_payloads),
        ):
            if key in row:
                value = _news_text(row[key], key, limit=2048)
                if value in seen_values:
                    raise ValueError(
                        f"duplicate untrusted news {key}: one source receipt "
                        "cannot count as independent evidence"
                    )
                seen_values.add(value)
        for key, expected in (
            ("data_only", True),
            ("model_evidence_eligible", False),
            ("source_family", "news_unverified_single_family"),
            ("independently_corroborated", False),
        ):
            if key in row and (
                type(row[key]) is not type(expected) or row[key] != expected
            ):
                raise ValueError(f"invalid untrusted news {key} or forged authority")
        _news_number(row.get("sentiment", 0.0), "sentiment", -1.0, 1.0)
        _news_number(row.get("severity", 0.0), "severity", 0.0, 1.0)
        _news_number(row.get("reliability", 0.5), "reliability", 0.0, 1.0)
    return rows


def _news_observations(doc: dict[str, Any]) -> list[dict[str, Any]]:
    q = _question_mapping(doc)
    kind = q.get("kind")
    # News vendor timestamps and editorial reliability are UNATTESTED.
    # These rows remain *unobserved* VOI, never calibrated posterior updates.
    rows = _validated_news_rows(q)
    out = []
    for row in rows:
        sentiment = _news_number(row.get("sentiment", 0.0), "sentiment", -1, 1)
        severity = _news_number(row.get("severity", 0.0), "severity", 0, 1)
        reliability = _news_number(row.get("reliability", 0.5), "reliability", 0, 1)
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
            result = {
                "H1": "support"
                if sentiment > 0.1
                else "contradict"
                if sentiment < -0.1
                else "unknown",
                "H2": "unknown",
                "H3": "unknown",
            }
        else:
            result = {"H1": "unknown", "H2": "unknown", "H3": "unknown"}
        hypotheses = doc.get("hypotheses", {})
        hypothesis_rows = (
            hypotheses.get("hypotheses", []) if isinstance(hypotheses, dict) else []
        )
        hypothesis_ids = [
            hypothesis.get("id")
            for hypothesis in hypothesis_rows
            if isinstance(hypothesis, dict) and isinstance(hypothesis.get("id"), str)
        ]
        if hypothesis_ids != ["H1", "H2", "H3"]:
            result = {ident: "unknown" for ident in hypothesis_ids}
        for hypothesis in hypothesis_rows:
            if not isinstance(hypothesis, dict) or hypothesis.get("id") not in result:
                continue
            predictions = hypothesis.get("predictions", [])
            if not isinstance(predictions, list):
                continue
            for prediction in predictions:
                if (
                    not isinstance(prediction, dict)
                    or prediction.get("observation_id") != row["id"]
                ):
                    continue
                direction = prediction.get("direction")
                if direction == "positive_for_hypothesis":
                    result[hypothesis["id"]] = "support"
                elif direction == "negative_for_hypothesis":
                    result[hypothesis["id"]] = "contradict"
        out.append(
            {
                "id": row["id"],
                "family": "news_unverified_single_family",
                "observed": False,
                "likelihood_ratio": round(1.0 + abs(sentiment) * 2.0, 4),
                "reliability": reliability * max(severity, 0.25),
                "hypothesis_results": result,
                "source_id": row.get("source", "news"),
                "source_family": "news_unverified_single_family",
            }
        )
    return out


def _scenario_observations(doc: dict[str, Any]) -> list[dict[str, Any]]:
    q = _question_mapping(doc)
    if q.get("kind") != "market_crash_scenario":
        return []
    hypotheses = doc.get("hypotheses", {})
    hypothesis_rows = (
        hypotheses.get("hypotheses", []) if isinstance(hypotheses, dict) else []
    )
    hypothesis_ids = [
        hypothesis.get("id")
        for hypothesis in hypothesis_rows
        if isinstance(hypothesis, dict) and isinstance(hypothesis.get("id"), str)
    ]
    defaults = [
        {"H1": "support", "H2": "support", "H3": "support"},
        {"H1": "support", "H2": "support", "H3": "support"},
        {"H1": "support", "H2": "unknown", "H3": "support"},
    ]
    if hypothesis_ids != ["H1", "H2", "H3"]:
        defaults = [{ident: "unknown" for ident in hypothesis_ids} for _ in defaults]
    specs = [
        ("scenario:liquidity-shock", 2.5, 0.6, "scenario-assumption:liquidity-shock"),
        ("scenario:crypto-leverage", 3.0, 0.65, "scenario-assumption:crypto-leverage"),
        ("scenario:gold-defense", 1.8, 0.5, "scenario-assumption:gold-defense"),
    ]
    return [
        {
            "id": ident,
            "family": "scenario",
            "observed": False,
            "likelihood_ratio": likelihood,
            "reliability": reliability,
            "hypothesis_results": result,
            "source_id": source_id,
        }
        for (ident, likelihood, reliability, source_id), result in zip(specs, defaults)
    ]


def _book_findings(doc: dict[str, Any]) -> dict[str, Any]:
    book = doc.get("book") or {}
    positions = book.get("positions", []) if isinstance(book, dict) else []
    findings = []
    for p in positions:
        ticker = str(p.get("ticker", "")).upper()
        if ticker in {"BTC", "BTC-USD", "IAU", "GLD", "SPY", "SPX"}:
            findings.append(
                {
                    "ticker": ticker,
                    "market_value": p.get("market_value"),
                    "weight": p.get("weight"),
                    "proxy_note": "IAU is used as the gold proxy; SPY is used as the tradable SPX proxy."
                    if ticker in {"IAU", "GLD", "SPY", "SPX"}
                    else "BTC-USD is the spot BTC proxy.",
                }
            )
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
    return {
        "headline": headline,
        "bayesian_read": f"{winner}: {status}; posterior={winner_data['posterior']:.4f}; margin={b['winner_margin']:.4f}.",
        "confidence": "low"
        if b["winner_margin"] < 0.10 or status == "inconclusive"
        else "research_only",
        "caveats": [
            "This is not causal proof.",
            "Local news evidence is not a substitute for point-in-time prices and macro data.",
            "No live reallocation is authorized.",
        ],
        "next_evidence": [x for x in b.get("value_of_information", [])[:5]],
    }


def apply(doc: dict[str, Any], *, book: dict[str, Any] | None = None) -> dict[str, Any]:
    out = deepcopy(doc)
    if book is not None:
        out["book"] = deepcopy(book)
    q = _question_mapping(out)
    observations = list(bayes.observation_inventory(out))
    existing: dict[str, dict[str, Any]] = {}
    for item in observations:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            raise ValueError("evidence observation requires a data object with an id")  # noqa: TRY004 - preserve the RFA input contract
        if item["id"] in existing:
            raise ValueError(f"duplicate evidence observation {item['id']}")
        existing[item["id"]] = item
    for item in _news_observations(out) + _scenario_observations(out):
        ident = item["id"]
        if ident in existing:
            if existing[ident].get("observed") is not False or existing[ident] != item:
                raise ValueError(f"conflicting generated evidence observation {ident}")
        else:
            observations.append(item)
            existing[ident] = item
    out["evidence"] = {"observations": observations}
    evaluated = bayes.apply(out)
    # This stage consumes untrusted publisher/LLM data. Even if the caller
    # supplies a pre-existing signed-looking approval, the returned answer
    # MUST NOT reissue or launder it as a current authorization. Actual
    # portfolio risk and human release are separate, freshly validated gates.
    evaluated["new_risk_authorized"] = False
    evaluated["broker_execution_allowed"] = False
    evaluated["tool_execution_allowed"] = False
    evaluated["order_submission_authorized"] = False
    for alias in ("act", "human_approval_attested", "release_approved"):
        if alias in evaluated:
            evaluated[alias] = False
    if "gate" in evaluated:
        evaluated["gate"] = {
            "act": False,
            "new_risk_authorized": False,
            "broker_execution_allowed": False,
            "reason_codes": ["untrusted_answer_is_not_risk_approval"],
        }
    if "execution_gate" in evaluated:
        evaluated["execution_gate"] = {
            "paper_plan_valid": False,
            "new_risk_authorized": False,
            "broker_execution_allowed": False,
            "reason_codes": ["untrusted_answer_is_not_execution_approval"],
        }
    if "order_plan" in evaluated:
        evaluated["order_plan"] = {
            "status": "not_ready",
            "orders": [],
            "new_risk_authorized": False,
            "broker_execution_allowed": False,
            "order_submission_authorized": False,
            "reason_code": "untrusted_answer_cannot_reissue_orders",
        }
    evaluated.pop("brief", None)
    evaluated["answer"] = {
        "schema": "rfa/answer/1",
        "case_id": (q.get("case_id") or ""),
        "sources": {
            "news": q.get("retrieved_news", {}),
            "book": _book_findings(evaluated),
        },
        "conclusion": _conclusion(evaluated, evaluated),
    }
    return evaluated
