"""Bayesian causal graph evaluation with pgmpy.

Turns the investigation MultiDiGraph into a discrete Bayesian network and
answers three questions over the *same* evidence the investigator stores:

  1. belief_state      -- P(hypothesis | observations): shifting belief states
  2. counterfactual    -- P(hypothesis | do(evidence = x)): interventional
                          "what-if" via do-calculus (the user's counterfacts)
  3. value_of_information -- which unobserved evidence would move beliefs
                          most: what to investigate next in the multi-step loop

Graph -> Bayesian network mapping (documented heuristics, v1):
  * observation / hypothesis nodes -> binary variables (0 absent, 1 present).
    The ISSUE node is excluded: it is the alert being explained, not a
    random variable in the causal model.
  * parallel edges are collapsed per (source, target, rel_type) with a
    noisy-OR combination; edge weight = confidence x mean(reliability of the
    evidence cited on that edge). Provenance flows into the math.
  * the BN must be a DAG: cycles are broken by dropping the lowest-weight
    edge in each cycle. Dropped edges are returned in `info`, never silently.
  * CPDs: noisy-OR over supporting parents with multiplicative inhibition
    from contradicting parents and a small leak:

        P(X=1 | pa) = [1 - (1-leak) * Prod_i (1 - w_i * s_i)]
                      * Prod_j (1 - v_j * c_j)

    where s_i / c_j are 0/1 parent states and w_i / v_j the calibrated
    weights. Roots get a neutral 0.5 prior.
  * LEADS_TO edges are treated as weak support (weight x 0.3): they carry
    investigative structure, not causal force.
"""
from __future__ import annotations

import itertools

import networkx as nx

from .models import NodeType, RelType
from .store import Store

try:
    from pgmpy.factors.discrete import TabularCPD
    from pgmpy.inference import CausalInference, VariableElimination
    from pgmpy.models import DiscreteBayesianNetwork
    _PGMPY = True
except ImportError:  # pragma: no cover
    _PGMPY = False

LEAK = 0.05
MAX_PARENTS = 10


def _require_pgmpy():
    if not _PGMPY:
        raise ImportError("pgmpy is required: pip install pgmpy")


def _edge_weights(store: Store, case_id: str):
    """Collapse multi-edges -> {(src, dst): {'support': w, 'contradict': w}}."""
    rel_by_ev = {e.id: e.reliability for e in store.list_evidence(case_id)}
    acc: dict[tuple[str, str], dict[str, list[float]]] = {}
    for r in store.list_relationships(case_id):
        if r.source_id == r.target_id:
            continue  # self-loops carry no causal information
        if r.rel_type not in (RelType.SUPPORTS, RelType.CONTRADICTS,
                              RelType.LEADS_TO, RelType.CAUSES):
            continue
        rels = [rel_by_ev.get(eid, 0.5) for eid in r.evidence_ids] or [0.5]
        w = r.confidence * (sum(rels) / len(rels))
        if r.rel_type == RelType.LEADS_TO:
            w *= 0.3  # structural, not causal
        key = (r.source_id, r.target_id)
        slot = acc.setdefault(key, {"support": [], "contradict": []})
        slot["contradict" if r.rel_type == RelType.CONTRADICTS
             else "support"].append(w)

    def noisy_or(ws):
        p = 1.0
        for w in ws:
            p *= 1.0 - min(max(w, 0.0), 0.99)
        return 1.0 - p

    return {k: {"support": noisy_or(v["support"]),
                "contradict": noisy_or(v["contradict"])}
            for k, v in acc.items()}


def _to_dag(weights: dict):
    """Break cycles by dropping the lowest-weight edge per cycle."""
    g = nx.DiGraph()
    for (u, v), w in weights.items():
        g.add_edge(u, v, support=w["support"], contradict=w["contradict"],
                   weight=max(w["support"], w["contradict"]))
    dropped = []
    while True:
        try:
            cyc = nx.find_cycle(g, orientation="original")
        except nx.NetworkXNoCycle:
            break
        # cyc: list of (u, v, dir); drop the weakest link
        u, v, _ = min(cyc, key=lambda e: g.edges[e[0], e[1]]["weight"])
        dropped.append({"source": u, "target": v,
                        "weight": g.edges[u, v]["weight"]})
        g.remove_edge(u, v)
    return g, dropped


def to_bayesian_network(store: Store, case_id: str, leak: float = LEAK,
                        max_parents: int = MAX_PARENTS):
    """Build a pgmpy DiscreteBayesianNetwork from the case graph.

    Returns (model, info); info holds dropped_cycle_edges, variables and any
    parent-pruning warnings. Raises if the case has no hypothesis nodes.
    """
    _require_pgmpy()
    nodes = [n for n in store.list_nodes(case_id)
             if n.type != NodeType.ISSUE]
    if not nodes:
        raise ValueError(f"case {case_id} has no modelable nodes")
    hyps = [n.id for n in nodes if n.type == NodeType.HYPOTHESIS]
    if not hyps:
        raise ValueError(f"case {case_id} has no hypothesis nodes")

    weights = _edge_weights(store, case_id)
    var_index = {n.id: n for n in nodes}
    weights = {(u, v): w for (u, v), w in weights.items()
               if u in var_index and v in var_index}
    dag, dropped = _to_dag(weights)
    dag.add_nodes_from(n.id for n in nodes)  # keep isolated nodes as roots

    model = DiscreteBayesianNetwork()
    info = {"variables": sorted(var_index), "hypotheses": sorted(hyps),
            "dropped_cycle_edges": dropped, "warnings": []}

    for var in sorted(var_index):
        model.add_node(var)
    for u, v in dag.edges():
        if u in var_index and v in var_index:
            model.add_edge(u, v)
    for var in sorted(var_index):
        parents = sorted(dag.predecessors(var))
        if len(parents) > max_parents:
            scored = sorted(parents,
                            key=lambda p: dag.edges[p, var]["weight"],
                            reverse=True)
            pruned = scored[max_parents:]
            parents = sorted(scored[:max_parents])
            info["warnings"].append(
                f"{var}: pruned {len(pruned)} weakest parents "
                f"({', '.join(pruned)}) to bound CPT size")
        if not parents:
            cpd = TabularCPD(var, 2, [[0.5], [0.5]])
        else:
            col1 = []
            for bits in itertools.product([0, 1], repeat=len(parents)):
                p_ok = 1.0 - leak
                for b, p in zip(bits, parents):
                    e = dag.edges[p, var]
                    p_ok *= 1.0 - e["support"] * b
                p = 1.0 - p_ok
                for b, p_ in zip(bits, parents):
                    e = dag.edges[p_, var]
                    p *= 1.0 - e["contradict"] * b
                col1.append(min(max(p, 0.0), 1.0))
            col0 = [1.0 - v for v in col1]
            cpd = TabularCPD(var, 2, [col0, col1],
                             evidence=parents,
                             evidence_card=[2] * len(parents))
        model.add_cpds(cpd)
    if not model.check_model():
        raise RuntimeError("pgmpy model failed validation")
    return model, info


def _as_evidence(model, observations: dict) -> dict:
    ev = {}
    for k, v in observations.items():
        if k not in model.nodes():
            raise KeyError(f"{k} is not a variable in the case model")
        ev[k] = int(bool(v))
    return ev


def belief_state(store: Store, case_id: str, observations: dict,
                 actor: str = "bayes") -> dict:
    """P(hypothesis) prior vs P(hypothesis | observations).

    Records a belief snapshot per hypothesis in the store's audit-adjacent
    belief_snapshots table: the belief-state history of the investigation.
    """
    _require_pgmpy()
    model, info = to_bayesian_network(store, case_id)
    hyps = info["hypotheses"]
    ev = _as_evidence(model, observations)
    ve = VariableElimination(model)
    out = {}
    for h in hyps:
        prior = float(ve.query([h]).values[1])
        post = float(ve.query([h], evidence=ev).values[1]) if ev else prior
        out[h] = {"prior": round(prior, 4), "posterior": round(post, 4),
                  "shift": round(post - prior, 4)}
        store.record_belief_snapshot(case_id, h, prior, post, observations,
                                     {}, actor)
    return {"hypotheses": out, "observed": ev,
            "dropped_cycle_edges": info["dropped_cycle_edges"],
            "warnings": info["warnings"]}


def counterfactual(store: Store, case_id: str, observations: dict,
                    do: dict) -> dict:
    """P(hypothesis | do(X = x)): interventional counterfactual.

    Answers "what would we believe if this evidence were (in)validated?",
    distinct from conditioning on it as observed. do-calculus assumes the
    DAG edges are causal -- documented, not proven.
    """
    _require_pgmpy()
    model, info = to_bayesian_network(store, case_id)
    hyps = info["hypotheses"]
    ev = _as_evidence(model, observations)
    do_ev = _as_evidence(model, do)
    ci = CausalInference(model)
    out = {}
    for h in hyps:
        q = ci.query([h], do=do_ev, evidence=ev or None, show_progress=False)
        out[h] = round(float(q.values[1]), 4)
    return {"hypotheses": out, "do": do_ev, "observed": ev}


def value_of_information(store: Store, case_id: str, observations: dict,
                         top_k: int = 5) -> list[dict]:
    """Rank unobserved variables by max belief shift they'd induce.

    Drives the multi-step loop: investigate the highest-VOI evidence next.
    """
    _require_pgmpy()
    model, info = to_bayesian_network(store, case_id)
    hyps = info["hypotheses"]
    ev = _as_evidence(model, observations)
    ve = VariableElimination(model)
    base = {h: float(ve.query([h], evidence=ev).values[1]) if ev
            else float(ve.query([h]).values[1]) for h in hyps}
    cands = [v for v in info["variables"]
             if v not in ev and v not in hyps]
    scored = []
    for x in cands:
        best = 0.0
        for h in hyps:
            for val in (0, 1):
                q = ve.query([h], evidence={**ev, x: val})
                best = max(best, abs(float(q.values[1]) - base[h]))
        scored.append({"variable": x, "max_shift": round(best, 4)})
    return sorted(scored, key=lambda d: -d["max_shift"])[:top_k]
