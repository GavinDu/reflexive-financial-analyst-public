"""Replaceable LLM-proposer interface.

The proposer suggests causal links; the engine treats every proposal as
untrusted input: it must parse through the ProposedLink contract and pass
the deterministic rule layer before anything is stored.

To wire a real model, implement Proposer.propose() against your
OpenAI-compatible endpoint, require structured output matching ProposedLink,
and keep this module's validation call in the loop.
"""

from __future__ import annotations

from typing import Protocol

from pydantic import ValidationError

from .models import NodeType, ProposedLink, RelType
from .store import Store


class Proposer(Protocol):
    name: str

    def propose(self, case_id: str, store: Store) -> list[ProposedLink]: ...


def parse_proposal(raw: dict) -> ProposedLink:
    """Validate untrusted proposer output. Raises on any contract breach."""
    try:
        return ProposedLink(**raw)
    except ValidationError as e:
        raise ValueError(f"proposer output failed contract validation: {e}")


class DeterministicProposer:
    """Demo proposer with no model behind it: links each unlinked observation
    to the hypothesis sharing the most label keywords. Fully deterministic,
    so investigations are reproducible in tests."""

    name = "deterministic-demo"

    @staticmethod
    def _keywords(text: str) -> set[str]:
        stop = {
            "the",
            "a",
            "an",
            "of",
            "to",
            "in",
            "and",
            "for",
            "on",
            "with",
            "no",
            "is",
            "are",
            "was",
            "were",
            "by",
            "at",
        }
        return {w.strip(".,:;()").lower() for w in text.split() if len(w) > 2} - stop

    def propose(self, case_id: str, store: Store) -> list[ProposedLink]:
        nodes = store.list_nodes(case_id)
        obs = [n for n in nodes if n.type == NodeType.OBSERVATION]
        hyps = [n for n in nodes if n.type == NodeType.HYPOTHESIS]
        rels = store.list_relationships(case_id)
        linked_obs = {r.source_id for r in rels if r.rel_type == RelType.SUPPORTS}
        ev_ids = sorted(store.evidence_ids(case_id))
        out: list[ProposedLink] = []
        for o in obs:
            if o.id in linked_obs or not hyps:
                continue
            okw = self._keywords(o.label + " " + o.description)
            best, best_n = None, -1
            for h in hyps:
                n = len(okw & self._keywords(h.label + " " + h.description))
                if n > best_n:
                    best, best_n = h, n
            if best is not None and best_n > 0:
                out.append(
                    parse_proposal(
                        {
                            "source_id": o.id,
                            "target_id": best.id,
                            "rel_type": RelType.SUPPORTS.value,
                            "confidence": round(0.3 + 0.1 * min(best_n, 4), 2),
                            "rationale": f"keyword overlap ({best_n} terms) "
                            f"between observation and hypothesis",
                            "evidence_ids": ev_ids[:1],
                        }
                    )
                )
        return out
