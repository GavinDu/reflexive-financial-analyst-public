"""Finding strategy ideas from any source and ranking them before any test.

Read ``contracts`` first (what an idea is), then ``screen`` (what happens to a
batch). The settings are in ``policy``. Nothing here fetches data, reads returns,
starts a backtest or changes a pass rule.

    python -m reflexive.ideas research/ideas/batch-2026-12-23.json \\
        --tries research/ideas/tries-to-2026-12-22.json
"""

from .contracts import (
    Claim,
    IdeaBatch,
    IdeaRecord,
    Origin,
    Recipe,
    SourceChannel,
    TryArchive,
    TryRecord,
)
from .policy import DiscoveryPolicy
from .repeats import groups_of_tries, merge_same_ideas, similarity
from .screen import BatchScreen, ScreenedIdea, screen_batch
from .sources import SOURCES, source
from .tries import TryCounts, count_tries, tries_from_events

__all__ = [
    "SOURCES", "BatchScreen", "Claim", "DiscoveryPolicy", "IdeaBatch", "IdeaRecord",
    "Origin", "Recipe", "ScreenedIdea", "SourceChannel", "TryArchive", "TryCounts",
    "TryRecord", "count_tries", "groups_of_tries", "merge_same_ideas", "screen_batch",
    "similarity", "source", "tries_from_events",
]
