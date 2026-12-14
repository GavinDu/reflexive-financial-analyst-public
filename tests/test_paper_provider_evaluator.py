"""Provider-backed paper evaluation (issue #106).

Synthetic, in-memory provider only: prices and holdings are generated here
and nothing touches the network or a real data vendor.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data_loader.provenance_lineage import ProvenanceEnvelope, summarize_lineage
from data_loader.providers import (
    DatasetDescriptor,
    ProviderError,
    RecordKind,
    Snapshot,
    SnapshotManifest,
)
from data_loader.providers.registry import ProviderRegistry
from data_loader.vintages import VintageValue
from reflexive.research.papers.fates import EvidenceBundle, Fate
from reflexive.research.papers.intake import IdeaSpec, PaperRef
from reflexive.research.papers.pipeline import (
    CandidateBuild,
    EvaluationRejected,
    run_daily,
)
from reflexive.research.papers.provider_evaluator import (
    ProviderEvaluator,
    load_provider_world,
)
from reflexive.research.papers.simulation import SimulatedEvaluator, build_world
from reflexive.research.registry import Candidate, Registry

TICKERS = ("AAA", "BBB", "CCC", "DDD")
ASOF = date(2026, 12, 11)
MOM_TARGET = "reflexive.research.sandbox_candidates.ts_momentum.weights"
NEWS_TARGET = "reflexive.research.sandbox_candidates.news_sentiment.weights"


def _rec(day: pd.Timestamp, series: str, value: float, rev: str = "r1") -> VintageValue:
    d = day.strftime("%Y-%m-%d")
    return VintageValue(
        kind="market",
        source="synthetic-vendor",
        series=series,
        observation_time=f"{d}T21:00:00Z",
        published_at=f"{d}T21:30:00Z",
        fetched_at=f"{d}T22:00:00Z",
        value=value,
        revision_ref=rev,
    )


class TwoDatasetProvider:
    """Prices and holdings as observation datasets, one snapshot per month."""

    provider_id = "synthetic-market"

    def __init__(self, *, license_id: str = "synthetic-test-only"):
        self.descriptors = {
            "closes": DatasetDescriptor(
                provider_id=self.provider_id, dataset_id="closes",
                record_kind="observation", record_schema_version=1,
                title="Synthetic closes", license_id=license_id,
            ),
            "holdings": DatasetDescriptor(
                provider_id=self.provider_id, dataset_id="holdings",
                record_kind="observation", record_schema_version=1,
                title="Synthetic main-flow weights", license_id=license_id,
            ),
        }
        self.snaps: dict[tuple[str, str], Snapshot] = {}

    def add(self, dataset_id, sid, generated_at, records, *, status="complete",
            supersedes=()):
        body = json.dumps([r.model_dump(mode="json") for r in records], sort_keys=True)
        manifest = SnapshotManifest(
            provider_id=self.provider_id, dataset_id=dataset_id, snapshot_id=sid,
            generated_at=generated_at, status=status if records else "empty",
            record_count=len(records),
            content_sha256=hashlib.sha256(body.encode()).hexdigest(),
            supersedes=tuple(supersedes),
        )
        self.snaps[(dataset_id, sid)] = Snapshot(
            descriptor=self.descriptors[dataset_id], manifest=manifest,
            records=tuple(records),
        )

    def datasets(self):
        return tuple(self.descriptors.values())

    def list_snapshots(self, dataset_id, *, since=None, until=None):
        out = [s.manifest for (ds, _), s in self.snaps.items() if ds == dataset_id]
        if until is not None:
            cut = datetime.fromisoformat(str(until)).astimezone(UTC)
            out = [m for m in out if m.generated_at <= cut]
        return out

    def read_snapshot(self, dataset_id, snapshot_id):
        try:
            return self.snaps[(dataset_id, snapshot_id)]
        except KeyError:
            raise ProviderError(snapshot_id) from None


def _market(seed: int = 7, start: str = "2024-01-02", end: str = "2026-12-11"):
    days = pd.bdate_range(start, end)
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0004, 0.012, size=(len(days), len(TICKERS)))
    close = pd.DataFrame(100 * np.exp(np.cumsum(rets, axis=0)), index=days,
                         columns=list(TICKERS))
    return close


def _provider(close: pd.DataFrame | None = None, *, holdings_weight: float = 0.24,
              extra_holding: str | None = None, **kwargs) -> TwoDatasetProvider:
    """Each month's closes and first-day weights land in one snapshot the
    evening of that month's last session."""
    close = _market() if close is None else close
    provider = TwoDatasetProvider(**kwargs)
    for month, frame in close.groupby(close.index.to_period("M")):
        stamp = f"{frame.index[-1].strftime('%Y-%m-%d')}T23:00:00Z"
        recs = [_rec(day, t, float(v)) for day, row in frame.iterrows()
                for t, v in row.items() if not np.isnan(v)]
        provider.add("closes", f"closes-{month}", stamp, recs)
        names = [*TICKERS, *([extra_holding] if extra_holding else [])]
        held = [_rec(frame.index[0], t, holdings_weight) for t in names]
        provider.add("holdings", f"holdings-{month}", stamp, held)
    return provider


def _world(provider, asof=ASOF):
    return load_provider_world(provider, prices_dataset="closes",
                               holdings_dataset="holdings", asof=asof)


def _codes(provider, **kwargs) -> tuple[str, ...]:
    with pytest.raises(EvaluationRejected) as exc:
        _world(provider, **kwargs)
    return exc.value.reason_codes


def _idea(pid: str = "m1", universe=TICKERS) -> IdeaSpec:
    ref = PaperRef(
        source="arxiv", paper_id=pid, version="v1", title="time-series momentum",
        published_at="2024-06-28T00:00:00+00:00",
        retrieved_at="2026-12-01T00:00:00+00:00", sample_end="2023-12-29",
        content_sha256=hashlib.sha256(pid.encode()).hexdigest(),
    )
    return IdeaSpec(
        paper=ref, idea_summary=f"momentum {pid}", method_kind="rule",
        required_datasets=("prices",), asset_universe=tuple(universe),
        rebalance_days=21, free_parameters=3,
    )


def _cand(target: str = MOM_TARGET) -> Candidate:
    return Candidate(id="C-1", name="momentum", kind="strategy", target=target,
                     params={"lookback": 63, "vol_window": 21})


# -- loading -------------------------------------------------------------------


def test_world_is_the_provider_data_with_verified_lineage():
    close = _market()
    world = _world(_provider(close))
    pd.testing.assert_frame_equal(world.close, close.loc[:"2026-12-11"],
                                  check_freq=False)
    # Weights apply from each month's first session until the next record.
    assert world.holdings.loc["2026-11-15":"2026-11-30"].eq(0.24).all().all()
    assert world.coverage_start == close.index[0].date()
    assert world.news.empty and world.news.index.equals(world.close.index)
    prov = world.provenance
    assert prov["source"] == "provider" and prov["news_dates_synthetic"] is False
    envelope = ProvenanceEnvelope.model_validate(prov["lineage"])
    assert envelope.lineage_sha256 == prov["lineage_sha256"]
    assert {s.dataset_id for s in envelope.sources} == {"closes", "holdings"}
    assert all(s.ingested_at <= envelope.decision_asof for s in envelope.sources)
    summary = summarize_lineage(prov["lineage"])
    assert summary["verified"] is True
    # The replay is deterministic: the same inputs give the same digest.
    assert _world(_provider(close)).sha256() == world.sha256()


def test_data_generated_after_the_cutoff_is_invisible():
    close = _market()
    provider = _provider(close)
    # A correction of 2026-06-03, published after the evaluation date.
    day = pd.Timestamp("2026-06-03")
    provider.add("closes", "fix-late", "2026-12-12T09:00:00Z",
                 [_rec(day, "AAA", 1.0, rev="r2")])
    world = _world(provider)
    assert world.close.loc[day, "AAA"] == pytest.approx(close.loc[day, "AAA"])
    # Evaluated as of mid-2025, nothing from later months exists.
    early = _world(provider, asof=date(2025, 6, 30))
    assert early.close.index[-1] <= pd.Timestamp("2025-06-30")
    assert early.close.index[-1] == close.loc[:"2025-06-30"].index[-1]


def test_a_correction_known_by_the_cutoff_is_used():
    close = _market()
    provider = _provider(close)
    day = pd.Timestamp("2026-06-03")
    provider.add("closes", "fix-early", "2026-07-01T09:00:00Z",
                 [_rec(day, "AAA", 123.0, rev="r2")])
    assert _world(provider).close.loc[day, "AAA"] == 123.0
    assert _world(provider, asof=date(2026, 6, 30)).close.loc[day, "AAA"] == pytest.approx(
        close.loc[day, "AAA"])


@pytest.mark.parametrize(
    ("kwargs", "code"),
    [
        ({"license_id": "unknown"}, "LICENSE_UNVERIFIED"),
        ({"extra_holding": "ZZZ"}, "HOLDINGS_UNPRICED"),
        ({"holdings_weight": 0.5}, "HOLDINGS_LEVERAGED"),
    ],
)
def test_untrustworthy_inputs_are_rejected(kwargs, code):
    assert _codes(_provider(**kwargs)) == (code,)


def test_non_observation_dataset_is_rejected():
    provider = _provider()
    provider.descriptors["holdings"] = provider.descriptors["holdings"].model_copy(
        update={"record_kind": RecordKind.NEWS_EVENT})
    assert _codes(provider) == ("WRONG_RECORD_KIND",)
    with pytest.raises(EvaluationRejected) as exc:
        load_provider_world(provider, prices_dataset="closes",
                            holdings_dataset="closes", asof=ASOF)
    assert exc.value.reason_codes == ("WRONG_RECORD_KIND",)


def test_missing_dataset_and_empty_history_are_rejected():
    provider = _provider()
    with pytest.raises(EvaluationRejected) as exc:
        load_provider_world(provider, prices_dataset="closes",
                            holdings_dataset="positions", asof=ASOF)
    assert exc.value.reason_codes == ("DATASET_MISSING",)
    assert _codes(provider, asof=date(2023, 12, 31)) == ("NO_DATA_ASOF",)


def test_gaps_and_bad_prices_are_rejected():
    gappy = _market()
    gappy.iloc[100, 2] = np.nan
    assert _codes(_provider(gappy)) == ("INCOMPLETE_PANEL",)
    bad = _market()
    bad.iloc[50, 1] = -1.0
    assert _codes(_provider(bad)) == ("BAD_PRICE",)


def test_partial_snapshot_is_rejected():
    provider = _provider()
    provider.add("closes", "partial", "2026-12-11T23:30:00Z",
                 [_rec(pd.Timestamp("2026-12-11"), "AAA", 1.0, rev="r9")],
                 status="partial")
    assert _codes(provider) == ("PROVIDER_PARTIAL_SNAPSHOT_REFUSED",)


# -- evaluation ----------------------------------------------------------------


@pytest.fixture(scope="module")
def world():
    return _world(_provider())


def test_evaluator_labels_evidence_with_its_lineage(world):
    ev = ProviderEvaluator(world)(_cand(), _idea())
    assert isinstance(ev, EvidenceBundle)
    assert ev.evidence_kind == "post_publication_oos"
    assert ev.lineage_sha256 == world.provenance["lineage_sha256"]
    assert ev.data_panel_sha256 == world.sha256()
    assert ev.dates[0] > "2024-06-28"
    # The baseline and the main flow are on the same days and costs.
    assert len(ev.baseline) == len(ev.main) == len(ev.gross) == len(ev.dates)


def test_news_candidates_and_synthetic_worlds_are_refused(world):
    with pytest.raises(EvaluationRejected) as exc:
        ProviderEvaluator(world)(_cand(NEWS_TARGET), _idea())
    assert exc.value.reason_codes == ("NEWS_NOT_PROVIDED",)
    synthetic = build_world([], asof=ASOF, start=date(2026, 1, 2), tickers=TICKERS)
    with pytest.raises(ValueError, match="load_provider_world"):
        ProviderEvaluator(synthetic)
    # The synthetic bench still labels its evidence synthetic.
    ev = SimulatedEvaluator(world)(_cand(), _idea())
    assert ev.evidence_kind == "synthetic" and ev.lineage_sha256 == ""


def test_peeking_candidate_is_still_caught(world):

    def peeking(close, **params):
        nxt = close.pct_change(fill_method=None).shift(-1)
        return np.sign(nxt).fillna(0.0) / close.shape[1]

    with pytest.raises(EvaluationRejected) as exc:
        ProviderEvaluator(world, resolver=lambda target: peeking)(_cand(), _idea())
    assert exc.value.reason_codes == ("LOOKAHEAD_DETECTED",)


def test_daily_run_records_provider_evidence(world, tmp_path: Path):
    reg = Registry(tmp_path / "reg")
    result = run_daily(
        asof=ASOF, ideas=[_idea()], available_datasets=("prices", "holdings"),
        registry=reg,
        build_candidate=lambda idea: CandidateBuild(
            name="momentum", target=MOM_TARGET,
            params={"lookback": 63, "vol_window": 21}),
        evaluate=ProviderEvaluator(world),
    )
    rec = result.recommendations[0]
    assert rec.policy_version != "evaluation-check/1"
    assert rec.fate in set(Fate)
    report = json.loads(Path(reg.get(rec.candidate_id).report_path).read_text())
    evidence = report["evidence"]
    assert evidence["evidence_kind"] == "post_publication_oos"
    assert evidence["lineage_sha256"] == world.provenance["lineage_sha256"]


# -- opt-in integration ----------------------------------------------------------

_LOCAL = {k: os.environ.get(k, "").strip() for k in (
    "RFA_DATA_PROVIDERS", "RFA_PAPER_EVAL_PROVIDER",
    "RFA_PAPER_EVAL_PRICES", "RFA_PAPER_EVAL_HOLDINGS")}


@pytest.mark.skipif(not all(_LOCAL.values()),
                    reason="set RFA_DATA_PROVIDERS and RFA_PAPER_EVAL_* to run "
                           "against a local provider")
def test_local_provider_integration(tmp_path: Path):
    """Runs only against a provider the operator configured; never promotes."""
    provider = ProviderRegistry.from_env().get(_LOCAL["RFA_PAPER_EVAL_PROVIDER"])
    asof = date.fromisoformat(os.environ.get("RFA_PAPER_EVAL_ASOF", "") or
                              datetime.now(UTC).date().isoformat())
    world = load_provider_world(
        provider, prices_dataset=_LOCAL["RFA_PAPER_EVAL_PRICES"],
        holdings_dataset=_LOCAL["RFA_PAPER_EVAL_HOLDINGS"], asof=asof)
    universe = tuple(world.close.columns)
    reg = Registry(tmp_path / "reg")
    result = run_daily(
        asof=asof, ideas=[_idea("local", universe=universe)],
        available_datasets=("prices", "holdings"), registry=reg,
        build_candidate=lambda idea: CandidateBuild(
            name="momentum", target=MOM_TARGET, params={}),
        evaluate=ProviderEvaluator(world),
    )
    assert summarize_lineage(world.provenance["lineage"])["verified"] is True
    assert result.live_effect is False
    assert reg.promoted_features() == []
