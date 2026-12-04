"""Hidden news factors: factorization of news into latent market drivers.

Lives under reflexive.research because it is RESEARCH, not production:
effectiveness must be proven (see effectiveness.run_effectiveness) before
any of this informs the portfolio.

Research question: can historical cross-asset event responses reveal
hidden market factors invisible directly, transferred to new market states
via synthetic events -- measured by KL divergence between conditional
and unconditional return distributions?
"""
from .conflicts import (
                      EVENT_FACTOR_PRESSURE,
                      asset_factor_betas,
                      current_pressures,
                      detect_conflicts,
)
from .distributions import (
                      conditional_distributions,
                      event_response_kl,
                      kl_divergence,
                      scenario_mixture,
)
from .effectiveness import run_effectiveness
from .events import (
                      EventRecord,
                      build_event_matrix,
                      detect_price_shocks,
                      events_from_newsdb,
                      make_events,
)
from .factors import (
                      beta_at,
                      economic_factor_returns,
                      estimate_betas,
                      extract_latent_factors,
                      factor_neutral_returns,
)
from .groups import group_by_signature, group_coherence, response_signatures
from .hidden import propose_candidate_factors, unexplained_events
from .mvp import print_mvp, run_mvp
from .synthetic import (
                      contradictory_events,
                      similar_events,
                      state_distances,
                      synthetic_event,
)
from .universe import ECONOMIC_FACTORS, FOCUS_ASSETS, LATENT_UNIVERSE
from .walkforward import summarize_walk_forward, walk_forward_event_score

__all__ = [
                      "ECONOMIC_FACTORS",
                      "EVENT_FACTOR_PRESSURE",
                      "FOCUS_ASSETS",
                      "LATENT_UNIVERSE",
                      "EventRecord",
                      "asset_factor_betas",
                      "beta_at",
                      "build_event_matrix",
                      "conditional_distributions",
                      "contradictory_events",
                      "current_pressures",
                      "detect_conflicts",
                      "detect_price_shocks",
                      "economic_factor_returns",
                      "estimate_betas",
                      "event_response_kl",
                      "events_from_newsdb",
                      "extract_latent_factors",
                      "factor_neutral_returns",
                      "group_by_signature",
                      "group_coherence",
                      "kl_divergence",
                      "make_events",
                      "print_mvp",
                      "propose_candidate_factors",
                      "response_signatures",
                      "run_effectiveness",
                      "run_mvp",
                      "scenario_mixture",
                      "similar_events",
                      "state_distances",
                      "summarize_walk_forward",
                      "synthetic_event",
                      "unexplained_events",
                      "walk_forward_event_score",
]
