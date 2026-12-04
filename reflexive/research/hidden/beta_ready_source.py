"""Predeclared beta-ready source window for typed research event analogs.

This is a local, source-observed research eligibility contract, NOT a signed
first-known receipt, future outcome filter, broker permission, or alpha proof.
Unknown trailing betas cannot be silently turned into zero residual returns.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


_ALLOWED = frozenset({'date', 'source', 'confidence', 'label', 'event_type', 'n_assets'})


@dataclass(frozen=True, slots=True, init=False)
class BetaReadySourceCohort:
    """Immutable *pre-outcome* source availability decision and audit counts."""

    beta_ready_start: pd.Timestamp
    decision_asof: pd.Timestamp
    pre_beta_unobserved_rows: int
    pre_beta_excluded_events: int
    retained_event_count: int
    _snapshots: tuple[tuple[tuple[str, object], ...], ...]

    @property
    def raw_events(self) -> list[dict]:
        """Defensive copies, preserving the original trusted detector fields."""
        return [dict(items) for items in self._snapshots]

    @property
    def source_first_known_attested(self) -> bool:
        return False

    @property
    def broker_execution_allowed(self) -> bool:
        return False

    @property
    def promotion_authorized(self) -> bool:
        return False


def select_beta_ready_source_cohort(
    raw_events: list[dict], neutral: pd.DataFrame, assets: list[str], *,
    decision_asof: pd.Timestamp,
) -> BetaReadySourceCohort:
    """Pre-register one ALL-ASSET beta-readiness floor independent of labels.

    Unknown beta prefix may be excluded deterministically ONLY if every
    subsequent residual row up to the decision is complete. Any later gap
    invalidates the cohort instead of opportunistically selecting good
    historical events. All raw event metadata/clocks are validated BEFORE
    any pre-beta exclusion, so malicious/future events cannot be hidden.
    """
    if (type(raw_events) is not list or len(raw_events) > 10000
            or any(type(record) is not dict for record in raw_events)):
        raise ValueError('beta-ready source requires bounded typed raw events')
    if (type(assets) is not list or not 1 <= len(assets) <= 256
            or any(type(asset) is not str or not asset.strip() for asset in assets)
            or len(set(assets)) != len(assets)):
        raise ValueError('beta-ready source requires unique ordered asset universe')
    if (not isinstance(neutral, pd.DataFrame)
            or not isinstance(neutral.index, pd.DatetimeIndex)
            or neutral.index.tz is None or neutral.index.hasnans
            or not neutral.index.is_monotonic_increasing
            or not neutral.index.is_unique or not 1 <= len(neutral) <= 500000
            or len(neutral) * len(assets) > 1000000
            or not neutral.index.tz_convert('UTC').normalize().is_unique
            or not neutral.columns.equals(pd.Index(assets))
            or any(getattr(d, 'kind', '') not in 'iuf' for d in neutral.dtypes)):
        raise ValueError('beta-ready source requires ordered aware residual source and assets')
    if (type(decision_asof) is not pd.Timestamp or pd.isna(decision_asof)
            or decision_asof.tz is None):
        raise ValueError('beta-ready source requires an aware observed decision clock')
    cutoff = int(neutral.index.get_indexer([decision_asof])[0])
    if cutoff < 0:
        raise ValueError('beta-ready decision absent from observed residual rows')
    # Only the source prefix known at decision, never future residual values.
    src = neutral.iloc[:cutoff + 1].to_numpy(dtype=float)
    if np.isinf(src).any():
        raise ValueError('beta-ready residual source includes infinite observed measurement')
    complete = np.isfinite(src).all(axis=1)
    good = np.flatnonzero(complete)
    if good.size == 0:
        raise ValueError('beta-ready source has no identifiable factor-neutral history')
    first = int(good[0])
    if not complete[first:].all():
        raise ValueError('beta-ready source is noncontiguous after first complete beta row')

    # Validate the ENTIRE input before any source-readiness exclusion.
    positions: list[int] = []
    frozen: list[tuple[tuple[str, object], ...]] = []
    seen: set[tuple[pd.Timestamp, str]] = set()
    for item in raw_events:
        if set(item) - _ALLOWED:
            raise ValueError('beta-ready event has unsupported untyped source metadata')
        when = item.get('date')
        if type(when) is not pd.Timestamp or pd.isna(when) or when.tz is None:
            raise ValueError('beta-ready event requires aware observed source timestamp')
        pos = int(neutral.index.get_indexer([when])[0])
        if pos < 0 or pos > cutoff:
            raise ValueError('beta-ready event outside observed source decision history')
        source = item.get('source')
        if type(source) is not str or source != 'price_detector':
            raise ValueError('beta-ready source requires original price-detector event family')
        confidence = item.get('confidence')
        if (type(confidence) not in (int, float) or not np.isfinite(confidence)
                or not 0 <= confidence <= 1):
            raise ValueError('beta-ready event has invalid literal confidence')
        for field in ('label', 'event_type'):
            if field in item and type(item[field]) is not str:
                raise ValueError('beta-ready event includes nonliteral source descriptor')
        if 'n_assets' in item and (type(item['n_assets']) is not int
                                   or not 1 <= item['n_assets'] <= len(assets)):
            raise ValueError('beta-ready event includes invalid observed asset breadth')
        key = (when, source)
        if key in seen:
            raise ValueError('beta-ready event has duplicated source identity')
        seen.add(key)
        positions.append(pos)
        frozen.append(tuple(sorted(item.items())))
    retained = tuple(record for pos, record in zip(positions, frozen) if pos >= first)
    out = object.__new__(BetaReadySourceCohort)
    for key, value in (
        ('beta_ready_start', neutral.index[first]),
        ('decision_asof', decision_asof),
        ('pre_beta_unobserved_rows', first),
        ('pre_beta_excluded_events', sum(pos < first for pos in positions)),
        ('retained_event_count', len(retained)),
        ('_snapshots', retained),
    ):
        object.__setattr__(out, key, value)
    return out
