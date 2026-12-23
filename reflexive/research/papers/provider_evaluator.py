"""Provider-backed paper evaluation (#106): real prices and holdings, point in time.

The simulation bench (``simulation.py``) checks the pipeline's mechanics on
synthetic prices. This module builds the same evaluator inputs from a data
provider instead:

1. Each dataset (closing prices, main-flow holdings weights) must be an
   observation dataset with a known licence. Its snapshots are replayed into
   a fresh ``VintageStore`` up to the decision cutoff
   (``build_observation_replay_store``), so a snapshot the provider generated
   after the cutoff, a later correction or a retraction cannot leak in.
2. The as-of view becomes a close panel and a holdings panel. Gaps, bad
   prices, unpriced or leveraged holdings reject the evaluation.
3. A provenance envelope (``data_loader.provenance_lineage``) binds the
   source snapshots and both pivots; its digest goes into the evidence.

Every failure raises ``EvaluationRejected`` with a stable reason code. There
is no fallback to synthetic data, with one exception that has to be asked for:
``holdings_dataset=None`` with ``stand_ins`` puts a made-up main book beside the
real prices. That book decides nothing (``papers.fates``), the evidence says so
in ``main_is_synthetic``, and a candidate whose signal or plain input reads the
holdings is refused. A holdings dataset that is named but missing or broken is never
replaced. Evidence from this evaluator is labelled
``post_publication_oos``; only that label, with its lineage digest, can pass
``approval.integrate_into_main``, and that still needs a human approval.

Holdings records use ``series`` for the instrument and ``value`` for its
weight from that observation date's close until the next record.
"""

from __future__ import annotations

import inspect
import tempfile
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from pathlib import Path

import numpy as np
import pandas as pd

from data_loader.provenance_lineage import (
    Attestation,
    ProvenanceEnvelope,
    SourceRef,
    ValidationStatus,
    canonical_sha256,
)
from data_loader.providers.contract import DataProvider, ProviderError, descriptor_for
from data_loader.providers.observation_sync import (
    RECEIPT_SCHEMA,
    ObservationSyncError,
    build_observation_replay_store,
    sync_receipts,
)

from ..registry import Candidate
from ..stand_in_contracts import StandIns
from ..stand_ins import synthetic_holdings
from .errors import EvaluationRejected
from .fates import EvidenceBundle
from .intake import IdeaSpec
from .simulation import SimulatedEvaluator, SimulationWorld, _frame_sha

_UNKNOWN_LICENSES = {"", "unknown", "unverified"}
PANEL_RULES = {
    "prices": "positive, finite, a close for every instrument on every session",
    "holdings": "finite weights on priced instruments, gross exposure within max_gross",
}


def _reject(code: str, detail: str = "") -> EvaluationRejected:
    return EvaluationRejected((code,), detail)


@dataclass(frozen=True)
class _Loaded:
    frame: pd.DataFrame
    sources: tuple[SourceRef, ...]
    license_ids: tuple[str, ...]


def _load_dataset(
    provider: DataProvider, dataset_id: str, cutoff: datetime, workdir: Path
) -> _Loaded:
    try:
        descriptor = descriptor_for(provider, dataset_id)
    except ProviderError as exc:
        raise _reject("DATASET_MISSING", str(exc)) from exc
    if descriptor.record_kind.value != "observation":
        raise _reject("WRONG_RECORD_KIND", dataset_id)
    if descriptor.license_id.strip().lower() in _UNKNOWN_LICENSES:
        raise _reject("LICENSE_UNVERIFIED", f"{dataset_id} has no known licence")
    try:
        store, _report = build_observation_replay_store(
            provider, dataset_id, workdir / f"{dataset_id}.sqlite", cutoff,
            require_complete=True,
        )
    except ObservationSyncError as exc:
        raise _reject(f"PROVIDER_{exc.code.upper()}", str(exc)) from exc
    except ProviderError as exc:
        raise _reject("PROVIDER_UNAVAILABLE", str(exc)) from exc
    try:
        view = store.asof(cutoff)
        receipts = sync_receipts(store, provider.provider_id, dataset_id)
    finally:
        store.close()
    rows = view["observations"]
    if not rows:
        raise _reject("NO_DATA_ASOF", f"{dataset_id} has nothing known by {cutoff.isoformat()}")
    frame = (
        pd.DataFrame(
            {
                "day": [pd.Timestamp(r["observation_time"]).normalize().tz_localize(None)
                        for r in rows],
                "at": [r["observation_time"] for r in rows],
                "series": [r["series"] for r in rows],
                "value": [float(r["value"]) for r in rows],
            }
        )
        .sort_values(["day", "series", "at"])
        .groupby(["day", "series"])["value"]
        .last()
        .unstack("series")
        .sort_index()
    )
    frame.columns.name = None
    frame.index.name = None
    sources = tuple(
        SourceRef(
            provider_id=r["provider_id"],
            dataset_id=r["dataset_id"],
            snapshot_id=r["snapshot_id"],
            content_sha256=r["content_sha256"],
            provider_revision=r["source_revision"],
            generated_at=r["generated_at"],
            # In a replay the store records each snapshot at its own
            # generation time; that is the knowledge time RFA can claim.
            ingested_at=r["recorded_at"],
            ingestion_id=canonical_sha256(r),
            attestation=Attestation.LOCAL_FIRST_OBSERVED,
            license_id=r["license_id"],
            redistribution_allowed=r["redistribution_allowed"],
        )
        for r in receipts
    )
    return _Loaded(frame, sources, (descriptor.license_id,))


def _check_prices(close: pd.DataFrame) -> None:
    values = close.to_numpy(dtype=float)
    if np.isnan(values).any():
        raise _reject("INCOMPLETE_PANEL", "every instrument needs a close on every session")
    if (values <= 0).any() or not np.isfinite(values).all():
        raise _reject("BAD_PRICE", "closes must be positive and finite")


def _align_holdings(
    holdings: pd.DataFrame, close: pd.DataFrame, max_gross: float
) -> pd.DataFrame:
    unpriced = sorted(set(holdings.columns) - set(close.columns))
    if unpriced:
        raise _reject("HOLDINGS_UNPRICED", ", ".join(unpriced))
    if not np.isfinite(holdings.to_numpy(dtype=float)[~holdings.isna().to_numpy()]).all():
        raise _reject("BAD_HOLDINGS", "weights must be finite")
    # A holdings record dated between sessions applies from the next session.
    pos = close.index.searchsorted(holdings.index, side="left")
    if (pos >= len(close.index)).any():
        holdings = holdings[pos < len(close.index)]
        pos = pos[pos < len(close.index)]
    holdings = holdings.groupby(close.index[pos]).last()
    aligned = (
        holdings.reindex(index=close.index).ffill()
        .reindex(columns=close.columns).fillna(0.0)
    )
    if (aligned.abs().sum(axis=1) > max_gross + 1e-9).any():
        raise _reject("HOLDINGS_LEVERAGED", f"gross exposure above {max_gross}")
    return aligned


def load_provider_world(
    provider: DataProvider,
    *,
    prices_dataset: str,
    holdings_dataset: str | None,
    asof: date,
    max_gross: float = 1.0,
    stand_ins: StandIns | None = None,
) -> SimulationWorld:
    """Point-in-time close and holdings panels from ``provider`` as of ``asof``.

    ``holdings_dataset=None`` says there is no book to load; it needs
    ``stand_ins``, which makes one up.

    Raises ``EvaluationRejected`` with a stable reason code on any problem.
    """
    if prices_dataset == holdings_dataset:
        raise _reject("WRONG_RECORD_KIND", "prices and holdings must be separate datasets")
    if holdings_dataset is None and stand_ins is None:
        raise _reject("DATASET_MISSING", "no holdings dataset, and stand_ins is off")
    cutoff = datetime.combine(asof, time(23, 59, 59), tzinfo=UTC)
    with tempfile.TemporaryDirectory(prefix="rfa-provider-eval-") as tmp:
        work = Path(tmp)
        prices = _load_dataset(provider, prices_dataset, cutoff, work)
        held = (_load_dataset(provider, holdings_dataset, cutoff, work)
                if holdings_dataset is not None else None)
    close = prices.frame
    _check_prices(close)
    if held is not None:
        holdings = _align_holdings(held.frame, close, max_gross)
        held_sources, held_licenses = held.sources, held.license_ids
        step, params, made_up = ("align-holdings", "1"), {"max_gross": max_gross}, {}
    else:
        holdings = synthetic_holdings(close.index, list(close.columns), seed=stand_ins.seed)
        held_sources, held_licenses = (), ()
        step, params = ("synthetic-holdings", stand_ins.version), {"seed": stand_ins.seed}
        made_up = {"synthetic_holdings": True, "stand_ins": stand_ins.model_dump(mode="json")}

    price_digests = tuple(s.digest for s in prices.sources)
    hold_digests = tuple(s.digest for s in held_sources)
    close_sha, hold_sha = _frame_sha(close), _frame_sha(holdings)
    built_at = cutoff
    envelope = (
        ProvenanceEnvelope.from_sources(
            *prices.sources, *held_sources, decision_asof=cutoff
        )
        .then("pivot-closes", RECEIPT_SCHEMA, close_sha,
              performed_at=built_at, parents=price_digests)
        .then(*step, hold_sha, performed_at=built_at,
              parents=(*hold_digests, close_sha), params=params)
        .then("paper-evidence-panel", "1",
              canonical_sha256({"close": close_sha, "holdings": hold_sha}),
              performed_at=built_at, parents=(close_sha, hold_sha))
        .with_semantics(
            instrument_map={c: c for c in close.columns},
            frequency="1d",
            timezone="UTC",
            calendar=f"{provider.provider_id}/{prices_dataset}",
        )
        .with_validation(ValidationStatus.PASSED, rules=PANEL_RULES,
                         results={"close": close_sha, "holdings": hold_sha})
    )
    provenance = {
        "source": "provider",
        "provider_id": provider.provider_id,
        "datasets": {"prices": prices_dataset, "holdings": holdings_dataset},
        "license_ids": sorted({*prices.license_ids, *held_licenses}),
        "news_dates_synthetic": False,
        "lineage": envelope.model_dump(mode="json"),
        "lineage_sha256": envelope.lineage_sha256,
        **made_up,
    }
    return SimulationWorld(
        close=close,
        holdings=holdings,
        news=pd.DataFrame(index=close.index),
        asof=asof,
        provenance=provenance,
        coverage_start=close.index[0].date(),
    )


@dataclass
class ProviderEvaluator(SimulatedEvaluator):
    """``SimulatedEvaluator``'s causal checks, baseline and costs on provider data.

    The candidate, the B1 baseline matched to the candidate's net exposure
    (cash for a market-neutral candidate) and the main-flow holdings all use the same panel, cutoff and
    ``cost_bps``.
    """

    def __post_init__(self):
        super().__post_init__()
        if (self.world.provenance or {}).get("source") != "provider":
            raise ValueError("ProviderEvaluator needs a world from load_provider_world")
        self._lineage_sha256 = self.world.provenance["lineage_sha256"]

    def __call__(self, cand: Candidate, idea: IdeaSpec) -> EvidenceBundle:
        fn = self.resolver(cand.target)
        if "news" in inspect.signature(fn).parameters:
            raise _reject("NEWS_NOT_PROVIDED", "provider evaluation carries prices and holdings")
        made_up = bool(self.world.provenance.get("synthetic_holdings"))
        if made_up:
            rule = self.simplest(cand) if self.simplest else None
            plain = [self.resolver(rule.target)] if rule is not None and rule.target else []
            if any("holdings" in inspect.signature(f).parameters for f in (fn, *plain)):
                raise _reject("HOLDINGS_NOT_PROVIDED",
                              "the signal or its plain input reads the main book, which is made up")
        ev = super().__call__(cand, idea)
        if not ev.dates:
            raise _reject("NO_POST_PUBLICATION_DATA", idea.paper.key)
        body = ev.model_dump(exclude={"skill_panel"})
        body.update(evidence_kind="post_publication_oos", lineage_sha256=self._lineage_sha256,
                    skill_panel=ev.skill_panel, main_is_synthetic=made_up)
        return EvidenceBundle.model_validate(body)
