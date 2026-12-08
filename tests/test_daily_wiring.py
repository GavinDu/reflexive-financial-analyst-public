"""Daily-loop wiring: offhours gauge attached; regime honesty when the
macro feed is missing (quant-lead review N2/N4, 2026-10-23)."""

from pathlib import Path

import pandas as pd
import pytest

from reflexive.core.state import build_state_from_frames, make_synthetic_bars
from reflexive.platform import daily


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
