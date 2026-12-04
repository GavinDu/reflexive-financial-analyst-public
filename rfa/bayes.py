"""Deterministic Bayesian evaluation for validated RFA hypothesis proposals.

This tool evaluates structured evidence; it never asks an LLM to judge its own
claims and never creates an executable trade.
"""
from __future__ import annotations

import math
from copy import deepcopy
from typing import Any


def _clip(value: float, lo: float, hi: float) -> float:
    return min(max(float(value), lo), hi)


def _effective_lr(raw: float, reliability: float) -> float:
    if raw <= 0:
        raise ValueError("likelihood_ratio must be positive")
    # Reliability shrinks an asserted LR toward no information (1.0).
    return math.exp(_clip(reliability, 0.0, 1.0) * math.log(raw))


def _hypotheses(doc: dict[str, Any]) -> list[dict[str, Any]]:
    block = doc.get("hypotheses") or {}
    values = block.get("hypotheses") if isinstance(block, dict) else None
    if not isinstance(values, list) or len(values) < 2:
        raise ValueError("bayes evaluation requires validated hypotheses")
    try:
        priors = [float(item["prior"]) for item in values]
        ids = [str(item["id"]) for item in values]
        if (len(set(ids)) != len(ids) or any(not ident for ident in ids)
                or not all(math.isfinite(p) and 0 < p < 1 for p in priors)
                or abs(sum(priors) - 1.0) > 1e-6):
            raise ValueError("priors must be finite positive and normalized")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("invalid research hypothesis priors or IDs") from exc
    return values


def _evidence(doc: dict[str, Any]) -> list[dict[str, Any]]:
    block = doc.get("evidence") or {}
    values = block.get("observations", []) if isinstance(block, dict) else []
    if not isinstance(values, list):
        raise ValueError("evidence.observations must be a list")
    return values


def _validate_evidence(items: list[dict[str, Any]], hyp_ids: set[str]) -> None:
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, dict) or not item.get("id"):
            raise ValueError("each evidence observation needs an id")
        if item["id"] in seen:
            raise ValueError(f"duplicate evidence observation {item['id']}")
        seen.add(item["id"])
        result_map = item.get("hypothesis_results", {})
        if not isinstance(result_map, dict):
            raise ValueError(f"{item['id']}.hypothesis_results must be an object")
        unknown = set(result_map) - hyp_ids
        if unknown:
            raise ValueError(f"{item['id']} references unknown hypotheses: {sorted(unknown)}")
        for value in result_map.values():
            if value not in {"support", "contradict", "unknown"}:
                raise ValueError(f"{item['id']} has invalid hypothesis result {value!r}")
        try:
            lr = float(item.get("likelihood_ratio", 1.0))
            reliability = float(item.get("reliability", 0.5))
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{item['id']} has nonnumeric likelihood") from exc
        if not math.isfinite(lr) or lr <= 0:
            raise ValueError(f"{item['id']}.likelihood_ratio must be finite positive")
        if not math.isfinite(reliability) or not 0 <= reliability <= 1:
            raise ValueError(f"{item['id']}.reliability must be within [0,1]")


def _score(hypotheses: list[dict[str, Any]], evidence: list[dict[str, Any]],
           excluded_family: str | None = None) -> tuple[dict[str, float], dict[str, list[dict[str, Any]]]]:
    # One strongest observation per evidence family prevents price, close,
    # persistence, and benchmark-adjusted return from counting as independent
    # proof of the same market move.
    by_hyp: dict[str, dict[str, tuple[float, dict[str, Any]]]] = {h["id"]: {} for h in hypotheses}
    details: dict[str, list[dict[str, Any]]] = {h["id"]: [] for h in hypotheses}
    for item in evidence:
        # A proposed observation or scenario is NOT data. Only explicit
        # available evidence may update posterior mass. Absent `observed`
        # is also unverified; do not silently treat it as observed.
        if item.get("observed") is not True:
            continue
        family = str(item.get("family", "uncategorized"))
        # Source-stored news text, even when genuinely retrieved, does not
        # carry an EMPIRICALLY CALIBRATED likelihood ratio. Do not permit a
        # caller-provided observed=True or forged source tag to turn a
        # heuristic sentiment into posterior evidence. A future independent
        # calibrated-forecast contract must use a different verified family.
        if family in {"news", "llm", "hypothesis"}:
            continue
        if family == excluded_family:
            continue
        raw_lr = float(item.get("likelihood_ratio", 2.0))
        reliability = float(item.get("reliability", 0.5))
        result_map = item.get("hypothesis_results", {})
        for hid, result in result_map.items():
            if result == "unknown":
                continue
            lr = _effective_lr(raw_lr if result == "support" else 1.0 / raw_lr, reliability)
            candidate = (abs(math.log(lr)), {"id": item["id"], "family": family, "result": result, "likelihood_ratio": round(lr, 6), "reliability": reliability})
            prior = by_hyp[hid].get(family)
            if prior is None or candidate[0] > prior[0]:
                by_hyp[hid][family] = candidate
    unnormalized: dict[str, float] = {}
    for h in hypotheses:
        hid = h["id"]
        value = float(h["prior"])
        for _strength, detail in by_hyp[hid].values():
            value *= detail["likelihood_ratio"]
            details[hid].append(detail)
        unnormalized[hid] = value
    total = sum(unnormalized.values())
    if total <= 0:
        raise ValueError("evidence produced no valid posterior mass")
    return {hid: value / total for hid, value in unnormalized.items()}, details


def _status(posterior: float, margin: float, support: int, contradict: int) -> str:
    if support and contradict:
        return "contested"
    if posterior >= 0.70 and margin >= 0.15:
        return "supported_for_research"
    if posterior >= 0.55 and margin >= 0.10:
        return "weakly_supported"
    if contradict and posterior < 0.35:
        return "contradicted"
    return "inconclusive"


def _counterfactuals(hypotheses: list[dict[str, Any]], evidence: list[dict[str, Any]], base: dict[str, float]) -> list[dict[str, Any]]:
    families = sorted({str(e.get("family", "uncategorized"))
                       for e in evidence if e.get("family")
                       and e.get("observed") is True})
    out = []
    for family in families:
        post, _ = _score(hypotheses, evidence, excluded_family=family)
        winner = max(post, key=post.get)
        out.append({
            "remove_family": family,
            "winner_without_family": winner,
            "winner_posterior_without_family": round(post[winner], 4),
            "base_winner_posterior": round(base.get(winner, 0.0), 4),
        })
    return out


def _voi(hypotheses: list[dict[str, Any]], evidence: list[dict[str, Any]], base: dict[str, float]) -> list[dict[str, Any]]:
    out = []
    for item in evidence:
        if item.get("observed") is True:
            continue
        result_map = item.get("hypothesis_results", {})
        best_shift = 0.0
        for hid, result in result_map.items():
            if result == "unknown":
                continue
            hypothetical = deepcopy(evidence)
            for candidate in hypothetical:
                if candidate.get("id") == item["id"]:
                    candidate["observed"] = True
                    candidate["hypothesis_results"] = {hid: "support"}
            post, _ = _score(hypotheses, hypothetical)
            best_shift = max(best_shift, abs(post.get(hid, 0.0) - base.get(hid, 0.0)))
        out.append({"observation_id": item["id"], "family": item.get("family", "uncategorized"), "max_belief_shift": round(best_shift, 4)})
    return sorted(out, key=lambda x: -x["max_belief_shift"])


def apply(doc: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(doc)
    hypotheses = _hypotheses(out)
    evidence = _evidence(out)
    hyp_ids = {h["id"] for h in hypotheses}
    _validate_evidence(evidence, hyp_ids)
    posterior, details = _score(hypotheses, evidence)
    ordered = sorted(posterior, key=posterior.get, reverse=True)
    winner = ordered[0]
    second = posterior[ordered[1]]
    margin = posterior[winner] - second
    result: dict[str, Any] = {}
    for h in hypotheses:
        hid = h["id"]
        support = sum(1 for x in details[hid] if x["result"] == "support")
        contradict = sum(1 for x in details[hid] if x["result"] == "contradict")
        result[hid] = {
            "prior": float(h["prior"]),
            "posterior": round(posterior[hid], 4),
            "shift": round(posterior[hid] - float(h["prior"]), 4),
            "status": _status(posterior[hid], posterior[hid] - max((v for k, v in posterior.items() if k != hid), default=0.0), support, contradict),
            "supporting_observations": [x["id"] for x in details[hid] if x["result"] == "support"],
            "contradicting_observations": [x["id"] for x in details[hid] if x["result"] == "contradict"],
            "evidence_families_used": sorted({x["family"] for x in details[hid]}),
        }
    out["bayes"] = {
        "schema": "rfa/bayes-evaluation/1",
        "case_id": (out.get("context") or {}).get("case_id", out.get("case_id", "")),
        "method": "family_capped_likelihood_v1",
        "calibration_status": "heuristic_bayesian",
        "hypotheses": result,
        "winner": winner,
        "winner_margin": round(margin, 4),
        "counterfactuals": _counterfactuals(hypotheses, evidence, posterior),
        "value_of_information": _voi(hypotheses, evidence, posterior),
        "warnings": [
            "LLM proposals and news heuristics are not observed calibrated proof",
            "correlated evidence capped by family", "human review required",
            "no paper risk-on or broker execution permission",
        ],
        "tradeability": {
            "status": "research_only",
            "reason_codes": [
                "heuristic_bayesian_uncalibrated",
                "unverified_news_not_posterior_evidence",
                "human_review_required",
            ],
            "max_tilt": 0.0,
            "paper_risk_on_allowed": False,
            "broker_execution_allowed": False,
        },
    }
    return out
