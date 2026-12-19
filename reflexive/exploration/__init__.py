"""Research and strategy exploration. Analysis only; nothing here is live.

A separate module that takes a paper from reading to a verdict:

1. ``contracts``: the domain schemas this module reads and writes. It holds
   no data and collects none. A paper digest, a strategy spec, the return
   series your backtest flow produces, the production book and the
   condition (regime) series all arrive through these contracts.
2. ``grounding``: checks that every concept extracted from a paper (by a
   person or an LLM) quotes text that is really in the paper.
3. ``compare``: the candidate against each production strategy: overlap,
   tail behaviour, whether adding it improves the book.
4. ``conditions``: performance by condition bucket, Holm-adjusted, which
   becomes the preconditions and the never-use cases.
5. ``verdict``: one decision per spec, capped by the grade of the evidence
   (synthetic evidence can never produce a usable verdict).
6. ``evolution``: bounded proposals for new candidates (gated variants,
   overlays on a production strategy, concept recombinations, robustness
   neighbours), each re-tested only on data after it was proposed.
7. ``explore``: the run that ties these together and writes a report.

Unconditional significance reuses ``reflexive.research.papers.fates`` (the
same fate rule, deflated Sharpe and Holm family as the daily paper run), so
both paths give the same answer on the same evidence.

Nothing in this package imports a data loader, a broker or the approval
writers; ``tests/test_exploration_module.py`` checks that statically.
Every verdict carries ``live_effect=False`` and
``broker_execution_allowed=False``.

Design: docs/research/strategy-exploration-module.md
"""

from .contracts import (
    Concept,
    ConditionClaim,
    ConditionSeries,
    DataRequirement,
    PaperDigest,
    ProductionStrategy,
    SourceSpan,
    StrategyReturns,
    StrategySpec,
)

__all__ = [
    "Concept",
    "ConditionClaim",
    "ConditionSeries",
    "DataRequirement",
    "PaperDigest",
    "ProductionStrategy",
    "SourceSpan",
    "StrategyReturns",
    "StrategySpec",
]
