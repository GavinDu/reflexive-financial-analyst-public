"""NetworkX graph reconstruction and backward evidence tracing.

Uses a MultiDiGraph: several pieces of evidence can support (or contradict)
the same relationship, and each keeps its own provenance as edge metadata.
"""

from __future__ import annotations

import itertools

import networkx as nx

from .models import NodeType, RelType
from .store import Store


def build_graph(store: Store, case_id: str) -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    for n in store.list_nodes(case_id):
        g.add_node(
            n.id,
            type=n.type.value,
            label=n.label,
            description=n.description,
            approved=n.approved,
        )
    for r in store.list_relationships(case_id):
        g.add_edge(
            r.source_id,
            r.target_id,
            key=r.id,
            rel_type=r.rel_type.value,
            confidence=r.confidence,
            rationale=r.rationale,
            evidence_ids=r.evidence_ids,
            validated=r.validated,
            created_by=r.created_by,
        )
    return g


def trace_backward(
    store: Store, case_id: str, node_id: str, max_depth: int = 6
) -> dict:
    """All evidence chains leading into node_id.

    Returns every directed path from an evidence/observation node to the
    target, plus a per-path support/contradict summary. Cycles are guarded
    by a visited set per path.
    """
    g = build_graph(store, case_id)
    if node_id not in g:
        raise KeyError(f"node {node_id} not in case {case_id}")

    paths: list[list[str]] = []

    def dfs(current: str, path: list[str], depth: int):
        preds = list(g.predecessors(current))
        if not preds or depth >= max_depth:
            paths.append(list(path))
            return
        extended = False
        for p in preds:
            if p in path:  # cycle guard
                continue
            extended = True
            dfs(p, [p] + path, depth + 1)
        if not extended:
            paths.append(list(path))

    dfs(node_id, [node_id], 0)

    node_types = {n.id: n.type for n in store.list_nodes(case_id)}
    enriched = []
    for p in paths:
        edge_info = []
        for a, b in itertools.pairwise(p):
            ed = g.get_edge_data(a, b)
            for key, attr in (ed or {}).items():
                edge_info.append(
                    {
                        "rel_id": key,
                        "rel_type": attr["rel_type"],
                        "confidence": attr["confidence"],
                        "evidence_ids": attr["evidence_ids"],
                    }
                )
        enriched.append(
            {
                "path": p,
                "starts_at": p[0],
                "start_type": node_types.get(p[0], NodeType.OBSERVATION).value,
                "edges": edge_info,
                "supports": sum(
                    1 for e in edge_info if e["rel_type"] == RelType.SUPPORTS.value
                ),
                "contradicts": sum(
                    1 for e in edge_info if e["rel_type"] == RelType.CONTRADICTS.value
                ),
            }
        )
    return {"target": node_id, "n_paths": len(enriched), "paths": enriched}


def hypothesis_scorecard(store: Store, case_id: str, hypothesis_id: str) -> dict:
    """Support vs contradict tally for one hypothesis (competing-hypothesis view)."""
    g = build_graph(store, case_id)
    support, contra = [], []
    for pred in g.predecessors(hypothesis_id):
        for attr in (g.get_edge_data(pred, hypothesis_id) or {}).values():
            entry = {
                "from": pred,
                "confidence": attr["confidence"],
                "evidence_ids": attr["evidence_ids"],
                "rationale": attr["rationale"],
            }
            if attr["rel_type"] == RelType.SUPPORTS.value:
                support.append(entry)
            elif attr["rel_type"] == RelType.CONTRADICTS.value:
                contra.append(entry)
    node = store.get_node(hypothesis_id)
    return {
        "hypothesis_id": hypothesis_id,
        "label": node.label if node else "",
        "approved": node.approved if node else False,
        "n_support": len(support),
        "n_contradict": len(contra),
        "support": support,
        "contradict": contra,
        "contested": bool(support and contra),
    }


def compare_hypotheses(store: Store, case_id: str) -> list[dict]:
    """Scorecards for every hypothesis in the case, most-supported first."""
    cards = [
        hypothesis_scorecard(store, case_id, n.id)
        for n in store.list_nodes(case_id, type=NodeType.HYPOTHESIS.value)
    ]
    return sorted(
        cards, key=lambda c: (c["n_support"], -c["n_contradict"]), reverse=True
    )
