"""Peer grouping by economic response signatures -- NOT by correlation.

Two assets are peers when they respond the same way to the same events
(similar factor-neutral response vectors), even if their raw correlation
is modest. Hierarchical clustering on cosine distance of signatures.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist


def response_signatures(event_matrix: pd.DataFrame) -> pd.DataFrame:
    """Assets (rows) x events (columns): each asset's response profile.

    Columns (events) are z-scored so large events don't dominate the
    signature; rows with all-NaN are dropped.
    """
    sig = event_matrix.T
    sig = sig.dropna(axis=0, how="all")
    z = (sig - sig.mean()) / sig.std().replace(0, np.nan)
    return z.fillna(0.0)


def group_by_signature(
    event_matrix: pd.DataFrame,
    n_groups: int | None = None,
    distance_threshold: float = 0.7,
) -> dict[str, int]:
    """Cluster assets by response-signature similarity.

    Pass n_groups for a fixed count, or a cosine-distance threshold
    (default 0.7) to let the data decide. Returns {asset: group_id}.
    """
    sig = response_signatures(event_matrix)
    if len(sig) < 2:
        return {a: 0 for a in sig.index}
    d = pdist(sig.values, metric="cosine")
    d = np.nan_to_num(d, nan=1.0)
    z = linkage(d, method="average")
    if n_groups is not None:
        labels = fcluster(z, n_groups, criterion="maxclust")
    else:
        labels = fcluster(z, distance_threshold, criterion="distance")
    return dict(zip(sig.index, (int(x) - 1 for x in labels)))


def _defined_mean(values: np.ndarray) -> float:
    """Undefined correlation is NaN, not a fabricated zero or a warning."""
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if finite.size else float("nan")


def group_coherence(event_matrix: pd.DataFrame, groups: dict[str, int]) -> pd.DataFrame:
    """Mean within-group signature correlation vs cross-group.

    A healthy grouping has high within-group and low cross-group values.
    """
    sig = response_signatures(event_matrix)
    corr = sig.T.corr()
    rows = []
    for g in sorted(set(groups.values())):
        members = [a for a, gg in groups.items() if gg == g]
        others = [a for a in sig.index if a not in members]
        within = corr.loc[members, members].values
        within = within[np.triu_indices(len(members), k=1)]
        cross = (
            corr.loc[members, others].values.ravel() if others else np.array([np.nan])
        )
        rows.append(
            {
                "group": g,
                "members": ",".join(members),
                "within_corr": _defined_mean(within),
                "cross_corr": _defined_mean(cross),
            }
        )
    return pd.DataFrame(rows)
