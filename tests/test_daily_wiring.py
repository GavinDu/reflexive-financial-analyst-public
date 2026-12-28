"""Daily-loop wiring: offhours gauge attached; regime honesty when the
macro feed is missing (quant-lead review N2/N4, 2026-10-23)."""

import json
import os
import shutil
from hashlib import sha256
from pathlib import Path

import pandas as pd
import pytest

from reflexive.core.state import build_state_from_frames, make_synthetic_bars
from reflexive.platform import daily

SAMPLE = str(Path(__file__).resolve().parents[1] / "examples/portfolio")


@pytest.fixture()
def syn():
    return make_synthetic_bars(years=3, seed=4)


def test_attach_offhours_adds_weekend_fear(syn, monkeypatch):
    from data_loader.market import make_synthetic_paxg

    st = build_state_from_frames(syn["close"], syn["volume"], syn["ohlc"], syn["macro"])
    assert "offhours" not in st.factors
    paxg = make_synthetic_paxg(syn["close"]["GLD"])
    monkeypatch.setattr(
        daily,
        "fetch_offhours",
        lambda tickers=None, period="3mo": {"close": pd.DataFrame({"PAXG-USD": paxg})},
    )
    out = daily._attach_offhours(st)
    assert "offhours" in out.factors
    assert "weekend_fear" in out.factors["offhours"].columns


def _fake_prices(syn):
    def _fetch(tickers, period="2y"):
        cols = [t for t in tickers if t in syn["close"].columns]
        return {"close": syn["close"][cols], "volume": syn["volume"][cols]}

    return _fetch


def _run(syn, monkeypatch, tmp_path, macro):
    monkeypatch.setenv("RFA_PORTFOLIO_DIR", SAMPLE)
    monkeypatch.setenv("LEDGER_DB_PATH", str(tmp_path / "ledger.sqlite3"))
    monkeypatch.setattr(daily, "fetch_prices", _fake_prices(syn))
    monkeypatch.setattr(daily, "fetch_macro", lambda: macro)
    monkeypatch.setattr(
        daily,
        "fetch_offhours",
        lambda tickers=None, period="3mo": {"close": pd.DataFrame()},
    )
    return daily.run_daily(briefing_dir=tmp_path)


def test_regime_none_and_degraded_when_macro_missing(syn, monkeypatch, tmp_path):
    res = _run(syn, monkeypatch, tmp_path, pd.DataFrame())
    assert res["regime"] is None
    text = Path(res["briefing_path"]).read_text()
    assert "degraded" in text


def test_regime_present_with_macro(syn, monkeypatch, tmp_path):
    res = _run(syn, monkeypatch, tmp_path, syn["macro"])
    assert isinstance(res["regime"], str) and res["regime"]


def test_regime_degraded_when_macro_lacks_source_vintages(syn, monkeypatch, tmp_path):
    unvintaged = pd.DataFrame(syn["macro"], copy=True)
    unvintaged.attrs = {}
    res = _run(syn, monkeypatch, tmp_path, unvintaged)
    assert res["regime"] is None
    assert "degraded" in Path(res["briefing_path"]).read_text()



def test_daily_briefing_exposes_point_in_time_source_receipt_digests(
    syn, monkeypatch, tmp_path
):
    result = _run(syn, monkeypatch, tmp_path, syn["macro"])
    provenance = result["data_provenance"]
    assert provenance["price"]["use_receipt_count"] > 0
    assert provenance["price"]["use_receipts_sha256"]
    assert provenance["price"]["sources"]
    assert provenance["macro"]["use_receipt_count"] > 0
    assert provenance["macro"]["use_receipts_sha256"]
    assert provenance["macro"]["sources"]
    briefing = Path(result["briefing_path"]).read_text()
    assert "## Data provenance" in briefing
    assert "use-receipt SHA-256" in briefing
    assert "source receipt SHA-256" in briefing


def test_allocation_proposal_respects_caps_and_budget(syn):
    """100% BTC book: the proposal must cut BTC to its 15% cap and hold
    the monthly ES95 inside the 4% budget."""
    close = syn["close"].copy()
    close["BTC-USD"] = syn["close"]["SPY"] * 2.0
    pos = pd.DataFrame([{"ticker": "BTC-USD", "weight": 1.0}])
    snap = {"positions": pos}
    out = daily._allocation_proposal(close, snap, {"mortgage": {}})
    assert out["feasible"]
    i = out["assets"].index("BTC-USD")
    assert out["w_proposed"][i] <= 0.15 + 1e-9
    assert out["es_proposed"] >= -0.04 - 1e-6
    assert out["arm_rate_missing"] is True

def test_daily_provider_snapshot_without_historical_vintages_is_explicitly_unattested(
    syn, monkeypatch, tmp_path
):
    """Current provider snapshots remain usable but never masquerade as PIT data."""
    monkeypatch.setenv("RFA_PORTFOLIO_DIR", SAMPLE)
    monkeypatch.setenv("LEDGER_DB_PATH", str(tmp_path / "ledger-provider.sqlite3"))

    def provider_prices(tickers, period="2y"):
        frames = _fake_prices(syn)(tickers, period=period)
        for name in ("close", "volume"):
            frames[name] = frames[name].copy()
            frames[name].attrs.clear()
        return frames

    monkeypatch.setattr(daily, "fetch_prices", provider_prices)
    monkeypatch.setattr(daily, "fetch_macro", lambda: pd.DataFrame())
    monkeypatch.setattr(
        daily,
        "fetch_offhours",
        lambda tickers=None, period="3mo": {"close": pd.DataFrame()},
    )

    result = daily.run_daily(briefing_dir=tmp_path)

    assert result["data_provenance"]["price"]["point_in_time_status"] == (
        "unattested_provider_snapshot"
    )
    assert not any(error.startswith("market_state:") for error in result["errors"])


def test_daily_persists_complete_verifiable_provenance_artifact(
    syn, monkeypatch, tmp_path
):
    result = _run(syn, monkeypatch, tmp_path, syn["macro"])
    artifact_path = Path(result["provenance_artifact_path"])
    evidence_dir = os.environ.get("RFA_TEST_EVIDENCE_DIR")
    if evidence_dir:
        destination = Path(evidence_dir)
        destination.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(
            artifact_path,
            destination / f"daily-provenance-{result['date']}.json",
        )
    artifact = json.loads(artifact_path.read_text())
    assert artifact["schema"] == "rfa/daily-source-provenance/1"
    assert artifact["report_date"] == result["date"]
    assert artifact["commit_sha"] is None or isinstance(artifact["commit_sha"], str)
    assert artifact["price_source_use_receipts"]
    assert artifact["macro_source_use_receipts"]
    # Issue #33: the state's lineage envelope re-derives from these receipts.
    assert artifact["lineage"]["verified"] is True
    assert artifact["lineage"]["lineage_sha256"] == (
        result["data_provenance"]["lineage"]["lineage_sha256"]
    )

    payload = {key: value for key, value in artifact.items() if key != "artifact_sha256"}
    expected = sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
            "utf-8"
        )
    ).hexdigest()
    assert artifact["artifact_sha256"] == expected
    assert result["provenance_artifact_sha256"] == expected

    from data_loader.source_vintage import source_use_receipt_from_record

    price_receipts = [
        source_use_receipt_from_record(record)
        for record in artifact["price_source_use_receipts"]
    ]
    macro_receipts = [
        source_use_receipt_from_record(record)
        for record in artifact["macro_source_use_receipts"]
    ]
    assert len(price_receipts) == result["data_provenance"]["price"]["use_receipt_count"]
    assert len(macro_receipts) == result["data_provenance"]["macro"]["use_receipt_count"]

    price_summary_rows = [
        {
            "source_id": record["vintage"]["source_id"],
            "source_version": record["vintage"]["source_version"],
            "observation_id": record["vintage"]["observation_id"],
            "revision_id": record["vintage"]["revision_id"],
            "availability_basis": record["availability_basis"],
            "source_receipt_sha256": record["vintage"]["source_receipt_sha256"],
            "use_receipt_sha256": record["use_receipt_sha256"],
        }
        for record in artifact["price_source_use_receipts"]
    ]
    macro_summary_rows = [
        {
            "series_id": record["series_id"],
            "decision_asof": record["decision_asof"],
            "source_id": record["vintage"]["source_id"],
            "source_version": record["vintage"]["source_version"],
            "observation_id": record["vintage"]["observation_id"],
            "revision_id": record["vintage"]["revision_id"],
            "license_id": record["vintage"]["license_id"],
            "license_terms_sha256": record["vintage"]["license_terms_sha256"],
            "redistribution_allowed": record["vintage"]["redistribution_allowed"],
            "attribution_required": record["vintage"]["attribution_required"],
            "content_sha256": record["vintage"]["content_sha256"],
            "availability_basis": record["availability_basis"],
            "source_receipt_sha256": record["vintage"]["source_receipt_sha256"],
            "use_receipt_sha256": record["use_receipt_sha256"],
        }
        for record in artifact["macro_source_use_receipts"]
    ]
    price_digest = sha256(
        json.dumps(price_summary_rows, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()
    macro_digest = sha256(
        json.dumps(macro_summary_rows, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()
    assert price_digest == artifact["summary"]["price"]["use_receipts_sha256"]
    assert macro_digest == artifact["summary"]["macro"]["use_receipts_sha256"]


def test_daily_live_feature_lookup_revalidates_latest_human_review(monkeypatch, tmp_path):
    """The daily path must pass the investigation Store into the registry."""
    class FakeStore:
        closed = False

        def close(self):
            self.closed = True

    store = FakeStore()
    received = {}

    class FakeRegistry:
        def __init__(self, root):
            received["root"] = root

        def promoted_features(self, actual_store=None):
            received["store"] = actual_store
            return [type("Candidate", (), {"name": "approved-factor"})()]

    monkeypatch.setattr(daily, "Store", lambda: store)
    monkeypatch.setattr(daily, "Registry", FakeRegistry)

    assert daily._live_feature_names(tmp_path / "research") == ["approved-factor"]
    assert received["root"] == tmp_path / "research"
    assert received["store"] is store
    assert store.closed is True
