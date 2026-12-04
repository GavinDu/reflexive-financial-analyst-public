"""Bayesian reasoning core.

The analytical heart of the project:

- mispricing: market-implied prior vs 10-factor posterior (the edge thesis)
- cases: every material edge becomes an investigated case, human-gated
- investigate: causal investigation engine -- pgmpy belief networks,
  counterfactuals (do-calculus), value of information
- calibrate: grid-search evidence sensitivities against labeled cases

Reasoning flow: state (core) -> mispricing (edge?) -> cases (investigate) ->
human approval. Nothing becomes a position without passing through here.
"""
from .mispricing import (Assumption, Posterior, bayesian_update,
                         evidence_for_assumption, extract_implied_prior,
                         mispricing_report, repricing_probability,
                         EVIDENCE_PARAMS)
from .cases import (approved_edges, approve_edge_case, open_cases_for_report,
                    open_mispricing_case)
from . import investigate as investigate
from . import calibrate as calibrate

__all__ = ["Assumption", "Posterior", "bayesian_update",
           "evidence_for_assumption", "extract_implied_prior",
           "mispricing_report", "repricing_probability", "EVIDENCE_PARAMS",
           "approved_edges", "approve_edge_case", "open_cases_for_report",
           "open_mispricing_case", "investigate", "calibrate"]
