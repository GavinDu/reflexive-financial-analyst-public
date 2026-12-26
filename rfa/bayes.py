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
    ids: set[str] = set()
    priors: list[float] = []
    for hypothesis in values:
        if (
            not isinstance(hypothesis, dict)
            or not isinstance(hypothesis.get("id"), str)
            or not hypothesis["id"].strip()
            or hypothesis["id"] in ids
        ):
            raise ValueError("invalid or duplicate hypothesis identifier")
        ids.add(hypothesis["id"])
        priors.append(_numeric(hypothesis.get("prior"), "hypothesis_prior", 1e-15, 1.0))
    if abs(math.fsum(priors) - 1.0) > 1e-8:
        raise ValueError("hypothesis priors must sum to 1.0")
    return values


def _source_family(item: dict[str, Any]) -> str:
    """Unverified syndicated news is *one* evidence family, not N sources."""
    family = item.get("family", "uncategorized")
    if not isinstance(family, str) or not family.strip() or len(family) > 80:
        raise ValueError("invalid evidence family")
    if (
        family.lower() == "news"
        or family.lower().startswith(("news:", "news/"))
        or item.get("source_family") == "news_unverified_single_family"
    ):
        return "news_unverified_single_family"
    return family


def _numeric(value: object, name: str, minimum: float, maximum: float) -> float:
    if type(value) not in (float, int):
        raise ValueError(f"{name} requires a finite JSON number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} outside conservative finite bounds") from exc
    if not math.isfinite(result) or not minimum <= result <= maximum:
        raise ValueError(f"{name} outside conservative finite bounds")
    return result


def _evidence(doc: dict[str, Any]) -> list[dict[str, Any]]:
    block = doc.get("evidence", {})
    if not isinstance(block, dict):
        raise ValueError("evidence must be an object")  # noqa: TRY004 - preserve the RFA input contract
    values = block.get("observations", [])
    if not isinstance(values, list):
        raise ValueError("evidence.observations must be a list")  # noqa: TRY004 - preserve the RFA input contract
    return values


def observation_inventory(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Read the caller-provided evidence inventory without coercion."""
    return _evidence(doc)


def _validate_evidence(items: list[dict[str, Any]], hyp_ids: set[str]) -> None:
    """Treat caller observations as UNTRUSTED measurements, not instructions.

    These numeric checks cannot attest that a market observation is genuinely
    witnessed. Consequently all resulting probabilities remain heuristic.
    """
    seen: set[str] = set()
    safe = {
        "id",
        "family",
        "observed",
        "likelihood_ratio",
        "reliability",
        "hypothesis_results",
        "source_id",
        "source_family",
        "source_sha256",
        "source_first_available_at",
    }
    for item in items:
        if not isinstance(item, dict):
            raise TypeError("evidence observation must be a data object")
        if set(item) - safe:
            raise ValueError("executable or unknown observation fields forbidden")
        obs_id = item.get("id")
        if not isinstance(obs_id, str):
            raise TypeError("evidence observation id must be a string")
        if not obs_id or len(obs_id) > 120:
            raise ValueError("each evidence observation needs a bounded id")
        if obs_id in seen:
            raise ValueError(f"duplicate evidence observation {obs_id}")
        seen.add(obs_id)
        if type(item.get("observed")) is not bool:
            raise ValueError(f"{obs_id}.observed must be an explicit boolean")
        _source_family(item)
        result_map = item.get("hypothesis_results", {})
        if not isinstance(result_map, dict):
            raise TypeError(f"{obs_id}.hypothesis_results must be an object")
        unknown = set(result_map) - hyp_ids
        if unknown:
            raise ValueError(
                f"{obs_id} references unknown hypotheses: {sorted(unknown)}"
            )
        for value in result_map.values():
            if (
                type(value) is not str
                or value not in {"support", "contradict", "unknown"}
            ):
                raise ValueError(f"{obs_id} has invalid hypothesis result {value!r}")
        if item["observed"] and (
            "likelihood_ratio" not in item or "reliability" not in item
        ):
            raise ValueError(
                f"{obs_id} observed evidence requires numeric LR and reliability"
            )
        _numeric(item.get("likelihood_ratio", 2.0), "likelihood_ratio", 1e-4, 1e4)
        _numeric(item.get("reliability", 0.5), "reliability", 0.0, 1.0)
        for key in (
            "source_id",
            "source_family",
            "source_sha256",
            "source_first_available_at",
        ):
            if key in item and (
                not isinstance(item[key], str)
                or not item[key].strip()
                or len(item[key]) > 256
            ):
                raise ValueError(f"{obs_id} malformed source metadata")


def _single_use_log_factors(
    log_lr: float, supported: float, contradicted: float
) -> tuple[float, float]:
    """Log weights of one observation for the sides it supports and contradicts.

    The spec defines LR = P(O | H) / P(O | not H), and "not H" contains the
    other side. Multiplying one side by LR and dividing the other by it
    therefore uses the same observation twice: 3 to 1 becomes 9 to 1 between
    two rivals. These weights are the only ones, relative to hypotheses the
    observation says nothing about, that move the odds of the supported side
    against everything else by exactly LR and the odds of the contradicted
    side by exactly 1/LR. ``supported`` and ``contradicted`` are the prior
    shares of the two sides. With only one side present the weight is LR (or
    1/LR) itself.
    """
    if not supported or not contradicted:
        return log_lr, -log_lr
    ratio = math.exp(log_lr)
    return (
        math.log(ratio * (1.0 - contradicted) + contradicted),
        math.log((1.0 - supported) / ratio + supported),
    )


def _score(
    hypotheses: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
    excluded_family: str | None = None,
) -> tuple[
    dict[str, float],
    dict[str, list[dict[str, Any]]],
    dict[str, list[dict[str, Any]]],
]:
    # One strongest observation per evidence family prevents price, close,
    # persistence, and benchmark-adjusted return from counting as independent
    # proof of the same market move.
    by_hyp: dict[str, dict[str, list[dict[str, Any]]]] = {
        h["id"]: {} for h in hypotheses
    }
    details: dict[str, list[dict[str, Any]]] = {h["id"]: [] for h in hypotheses}
    contested: dict[str, list[dict[str, Any]]] = {h["id"]: [] for h in hypotheses}
    for item in evidence:
        # False is a research request, not a historical observation.
        if item["observed"] is not True:
            continue
        family = _source_family(item)
        if family == excluded_family:
            continue
        raw_lr = float(item.get("likelihood_ratio", 2.0))
        reliability = float(item.get("reliability", 0.5))
        result_map = item.get("hypothesis_results", {})
        for hid, result in result_map.items():
            if result == "unknown":
                continue
            lr = _effective_lr(
                raw_lr if result == "support" else 1.0 / raw_lr, reliability
            )
            log_lr = math.log(lr)
            by_hyp[hid].setdefault(family, []).append(
                {
                    "id": item["id"],
                    "family": family,
                    "result": result,
                    "likelihood_ratio": round(lr, 6),
                    "log_likelihood_ratio": log_lr,
                    "reliability": reliability,
                    "source_priority": 0 if (
                        item.get("source_family") == "news_unverified_single_family"
                        or any(
                            token in str(item.get("source_family", item.get("family", ""))).casefold()
                            for token in ("copy", "syndication", "aggregator", "repost")
                        )
                    ) else 1,
                }
            )
    # Numeric log-sum-exp avoids overflow from many otherwise valid
    # hypothesis evidence families, without clipping an optimistic result.
    priors = {
        h["id"]: _numeric(h["prior"], "hypothesis_prior", 1e-15, 1.0)
        for h in hypotheses
    }
    log_mass = {hid: math.log(prior) for hid, prior in priors.items()}
    # Observation id -> the hypotheses that use it, so that one observation
    # is weighed once across all of them.
    used: dict[str, dict[str, dict[str, Any]]] = {}
    for h in hypotheses:
        hid = h["id"]
        for family in sorted(by_hyp[hid]):
            candidates = by_hyp[hid][family]
            strength = max(abs(item["log_likelihood_ratio"]) for item in candidates)
            strongest = [
                item for item in candidates
                if math.isclose(
                    abs(item["log_likelihood_ratio"]),
                    strength,
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                )
            ]
            directions = {
                1 if item["log_likelihood_ratio"] > 0 else -1
                if item["log_likelihood_ratio"] < 0 else 0
                for item in strongest
            }
            if 1 in directions and -1 in directions:
                contested[hid].append(
                    {
                        "family": family,
                        "observation_ids": sorted(item["id"] for item in strongest),
                    }
                )
                continue
            detail = min(
                strongest,
                key=lambda item: (-item["reliability"], -item["source_priority"], item["id"]),
            )
            used.setdefault(detail["id"], {})[hid] = detail
            details[hid].append(detail)
    prior_total = math.fsum(priors.values())
    for obs_id in sorted(used):
        users = used[obs_id]
        share = {
            side: math.fsum(
                priors[hid] for hid, x in users.items() if x["result"] == side
            )
            / prior_total
            for side in ("support", "contradict")
        }
        # Both sides carry the same asserted ratio, with opposite signs.
        first = next(iter(users.values()))
        log_lr = first["log_likelihood_ratio"]
        if first["result"] == "contradict":
            log_lr = -log_lr
        support, contradict = _single_use_log_factors(
            log_lr, share["support"], share["contradict"]
        )
        for hid, x in users.items():
            log_mass[hid] += support if x["result"] == "support" else contradict
    highest = max(log_mass.values())
    scaled = {hid: math.exp(x - highest) for hid, x in log_mass.items()}
    total = math.fsum(scaled.values())
    if not math.isfinite(total) or total <= 0:
        raise ValueError("evidence produced no valid posterior mass")
    for rows in contested.values():
        rows.sort(key=lambda item: item["family"])
    return {hid: value / total for hid, value in scaled.items()}, details, contested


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


def _counterfactuals(
    hypotheses: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
    base: dict[str, float],
) -> list[dict[str, Any]]:
    families = sorted({_source_family(e) for e in evidence if e["observed"]})
    out = []
    for family in families:
        post, _, _ = _score(hypotheses, evidence, excluded_family=family)
        winner = max(post, key=post.get)
        out.append(
            {
                "remove_family": family,
                "winner_without_family": winner,
                "winner_posterior_without_family": round(post[winner], 4),
                "base_winner_posterior": round(base.get(winner, 0.0), 4),
            }
        )
    return out


def _voi(
    hypotheses: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
    base: dict[str, float],
) -> list[dict[str, Any]]:
    out = []
    for item in evidence:
        if item.get("observed", True) is not False:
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
                    candidate["hypothesis_results"] = {hid: result}
            post, _, _ = _score(hypotheses, hypothetical)
            best_shift = max(best_shift, abs(post.get(hid, 0.0) - base.get(hid, 0.0)))
        out.append(
            {
                "observation_id": item["id"],
                "family": item.get("family", "uncategorized"),
                "max_belief_shift": round(best_shift, 4),
            }
        )
    return sorted(out, key=lambda x: -x["max_belief_shift"])


def apply(doc: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(doc)
    hypotheses = _hypotheses(out)
    evidence = _evidence(out)
    hyp_ids = {h["id"] for h in hypotheses}
    _validate_evidence(evidence, hyp_ids)
    posterior, details, contested = _score(hypotheses, evidence)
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
            "status": (
                "contested"
                if contested[hid]
                else _status(
                    posterior[hid],
                    posterior[hid]
                    - max((v for k, v in posterior.items() if k != hid), default=0.0),
                    support,
                    contradict,
                )
            ),
            "supporting_observations": sorted(
                x["id"] for x in details[hid] if x["result"] == "support"
            ),
            "contradicting_observations": sorted(
                x["id"] for x in details[hid] if x["result"] == "contradict"
            ),
            "evidence_families_used": sorted({x["family"] for x in details[hid]}),
            "contested_evidence_families": contested[hid],
        }
    out["bayes"] = {
        "schema": "rfa/bayes-evaluation/1",
        "case_id": (out.get("context") or {}).get("case_id", out.get("case_id", "")),
        "method": "family_capped_likelihood_v2",
        "calibration_status": "heuristic_bayesian",
        "hypotheses": result,
        "winner": winner,
        "winner_margin": round(margin, 4),
        "counterfactuals": _counterfactuals(hypotheses, evidence, posterior),
        "value_of_information": _voi(hypotheses, evidence, posterior),
        "warnings": [
            "LLM proposals are not proof",
            "correlated evidence capped by family",
            "human review required",
        ],
        "tradeability": {
            "status": "paper_only",
            "reason_codes": ["heuristic_bayesian", "human_review_required"],
            "max_tilt": 0.05,
        },
    }
    return out
