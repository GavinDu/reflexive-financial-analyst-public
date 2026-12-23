"""Bounded proposals for new strategy candidates, grown from a verdict.

Four ways a spec can evolve; each produces a child ``StrategySpec`` that
goes back through the same exploration run, never straight to production:

* ``gate``: run only in the buckets that supported it, or everywhere except
  the buckets where it lost money. The buckets were found on the parent's
  evidence, so the child is evaluated only on returns after
  ``discovered_through``; ``explore`` rejects any child evidence from the
  discovery window.
* ``overlay``: a fixed small sleeve next to a production strategy it
  complements. The weight is a policy constant, not fitted.
* ``recombine``: join this spec's concepts with a concept from another
  grounded digest that needs the same data but rests on a different
  mechanism. This needs new signal code, written and sandbox-checked like
  any candidate (``requires_new_code=True``).
* ``robustness``: the paper's own parameter range, at fixed factors around
  the current value. These are a plateau check: the parent is only
  credible if its neighbours also hold up, and the best neighbour is never
  picked on its own.

Every child counts against the trial budget, and the policy caps children
per parent and the depth of the lineage, so the loop cannot mine its way to
a lucky winner.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict

from ..research.papers.sandbox import SANDBOX_PACKAGE
from .contracts import (
    ConditionGate,
    Lineage,
    PaperDigest,
    StrategySpec,
)
from .policy import EvolutionPolicy
from .verdict import ExplorationVerdict

Mutation = Literal["gate", "overlay", "recombine", "robustness"]


class EvolutionProposal(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    schema_version: Literal["rfa/evolution-proposal/1"] = "rfa/evolution-proposal/1"
    proposal_id: str
    parent_spec_id: str
    parent_verdict_sha256: str
    mutation: Mutation
    child: StrategySpec
    rationale: str
    retest_after: str
    requires_new_code: bool
    counts_against_trial_budget: Literal[True] = True
    status: Literal["proposed"] = "proposed"
    live_effect: Literal[False] = False
    policy_version: str


def _child_id(parent: str, mutation: str, payload: dict) -> str:
    h = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()
    return f"{parent[:80]}.{mutation}-{h[:10]}"


def _child(parent: StrategySpec, mutation: Mutation, through: str, **changes) -> StrategySpec:
    base = parent.model_dump()
    base.update(changes)
    base["lineage"] = Lineage(
        generation=parent.lineage.generation + 1,
        mutation=mutation,
        parents=(parent.spec_id,),
        discovered_through=through,
    )
    payload = {k: v for k, v in base.items() if k not in ("spec_id", "lineage")}
    if payload["models"] is None:  # child ids as they were before this field
        del payload["models"]
    base["spec_id"] = _child_id(parent.spec_id, mutation, payload)
    return StrategySpec.model_validate(base, strict=False)


def _gate_children(spec: StrategySpec, v: ExplorationVerdict, through: str) -> list[tuple]:
    out = []
    observed: dict[str, list[str]] = {}
    for b in v.conditions:
        if b.value != "unknown":
            observed.setdefault(b.variable, []).append(b.value)
    existing = {g.variable for g in spec.gates}
    supports: dict[str, list[str]] = {}
    harms: dict[str, list[str]] = {}
    for b in v.conditions:
        if b.status == "supports":
            supports.setdefault(b.variable, []).append(b.value)
        elif b.status == "harms":
            harms.setdefault(b.variable, []).append(b.value)
    for var, values in sorted(supports.items()):
        if var in existing:
            continue
        gate = ConditionGate(variable=var, values=tuple(sorted(values)))
        out.append((
            _child(spec, "gate", through, gates=(*spec.gates, gate)),
            f"Run only when {var} is {', '.join(sorted(values))}, where it beat the baseline.",
            False,
        ))
    for var, bad in sorted(harms.items()):
        if var in existing or var in supports:
            continue
        keep = tuple(sorted(set(observed.get(var, [])) - set(bad)))
        if not keep:
            continue
        gate = ConditionGate(variable=var, values=keep)
        out.append((
            _child(spec, "gate", through, gates=(*spec.gates, gate)),
            f"Switch off when {var} is {', '.join(sorted(bad))}, where it lost money.",
            False,
        ))
    return out


def _overlay_children(spec: StrategySpec, v: ExplorationVerdict, through: str,
                      policy: EvolutionPolicy) -> list[tuple]:
    if spec.overlay_with is not None:
        return []
    return [
        (_child(spec, "overlay", through, overlay_with=c.strategy_id,
                overlay_weight=policy.overlay_weight),
         (f"A {policy.overlay_weight:.0%} sleeve next to {c.strategy_id}, which it "
          f"complements (correlation {c.corr:.2f})."),
         False)
        for c in v.production if c.relation == "complement"
    ]


def _robustness_children(spec: StrategySpec, through: str, policy: EvolutionPolicy) -> list[tuple]:
    out = []
    for name, rng in sorted(spec.param_ranges.items()):
        value = float(spec.params[name])
        for f in policy.robustness_factors:
            x = min(max(value * f, rng.low), rng.high)
            new = round(x) if rng.kind == "int" else round(x, 10)
            if float(new) == value:
                continue
            params = {**spec.params, name: new}
            out.append((
                _child(spec, "robustness", through, params=params),
                f"Plateau check: {name}={new} (paper range {rng.low:g}-{rng.high:g}).",
                False,
            ))
    return out


def _recombine_children(spec: StrategySpec, own: Sequence[PaperDigest],
                        library: Sequence[PaperDigest], through: str) -> list[tuple]:
    own_concepts = [c for d in own for c in d.concepts if c.concept_id in spec.concept_ids]
    if not own_concepts:
        return []
    own_mech = {c.mechanism.strip().lower() for c in own_concepts}
    have = {r.record_kind for r in spec.required_data}
    out = []
    for d in library:
        if d.paper.key in spec.paper_keys or d.rationale_tier == "C":
            continue
        for c in d.concepts:
            needs = {r.record_kind for r in c.required_data}
            if (c.kind not in ("signal", "mechanism", "risk_premium", "behavioral_bias")
                    or not needs or not needs <= have
                    or c.mechanism.strip().lower() in own_mech
                    or c.claimed_direction == 0):
                continue
            payload = {"concepts": [*spec.concept_ids, c.concept_id], "paper": d.paper.key}
            h = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:10]
            target = f"{SANDBOX_PACKAGE}.recombined_{h}"
            child = _child(
                spec, "recombine", through,
                paper_keys=tuple(dict.fromkeys((*spec.paper_keys, d.paper.key)))[:4],
                concept_ids=tuple(dict.fromkeys((*spec.concept_ids, c.concept_id)))[:8],
                signal_target=target,
            )
            out.append((
                child,
                f"Combine with '{c.name}' from {d.paper.key}: same data, different mechanism.",
                True,
            ))
    return out


def propose(
    spec: StrategySpec,
    verdict: ExplorationVerdict,
    *,
    digests: Mapping[str, PaperDigest],
    library: Sequence[PaperDigest] = (),
    policy: EvolutionPolicy | None = None,
) -> list[EvolutionProposal]:
    """Children for one verdict, within the policy's budget. May be empty."""
    policy = policy or EvolutionPolicy()
    if verdict.spec_id != spec.spec_id or verdict.spec_sha256 != spec.sha256():
        raise ValueError("verdict does not belong to this spec")
    if spec.lineage.generation + 1 > policy.max_generation:
        return []
    through = verdict.evidence_last_date
    if through is None or verdict.decision in ("reject", "insufficient_evidence"):
        return []
    own = [digests[k] for k in spec.paper_keys if k in digests]
    staged: list[tuple[str, tuple]] = []
    if verdict.decision in ("evolve_and_retest", "candidate_for_approval"):
        staged += [("gate", c) for c in _gate_children(spec, verdict, through)]
        staged += [("overlay", c) for c in _overlay_children(spec, verdict, through, policy)]
    if verdict.decision == "candidate_for_approval":
        staged += [("robustness", c) for c in _robustness_children(spec, through, policy)]
    staged += [("recombine", c) for c in _recombine_children(spec, own, library, through)]

    seen: set[str] = set()
    out: list[EvolutionProposal] = []
    vsha = verdict.sha256()
    for mutation, (child, why, new_code) in staged:
        if child.spec_id in seen or len(out) >= policy.max_children_per_parent:
            continue
        seen.add(child.spec_id)
        out.append(EvolutionProposal(
            proposal_id=f"EVO-{hashlib.sha256((vsha + child.spec_id).encode()).hexdigest()[:16]}",
            parent_spec_id=spec.spec_id,
            parent_verdict_sha256=vsha,
            mutation=mutation,
            child=child,
            rationale=why,
            retest_after=through,
            requires_new_code=new_code,
            policy_version=policy.version,
        ))
    return out
