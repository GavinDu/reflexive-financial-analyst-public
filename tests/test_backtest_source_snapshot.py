"""P55: the analyzed EOD bytes must equal the immutable run-manifest input."""
from hashlib import sha256
import io

import pytest

import rfa.backtest as research_backtest


def inputs(tmp_path):
    prices = tmp_path / "prices.csv"
    targets = tmp_path / "targets.csv"
    prices.write_text(
        "timestamp,SPY,GLD\n"
        "2026-10-01,100,200\n2026-10-02,101,201\n"
        "2026-10-05,102,199\n2026-10-06,104,203\n"
    )
    targets.write_text("timestamp,SPY\n2026-10-01,0.4\n")
    return prices, targets


def test_both_analyzed_sources_have_exact_local_manifest_hashes(tmp_path):
    prices, targets = inputs(tmp_path)
    report = research_backtest.apply(
        {"schema": "rfa/1"}, prices=prices, weights=targets)
    p = report["backtest"]["provenance"]
    assert p["locally_analyzed_bytes_match_manifest"] is True
    assert p["point_in_time_vendor_data_verified"] is False
    assert p["data_sha256"]["prices"] == sha256(prices.read_bytes()).hexdigest()
    assert p["data_sha256"]["targets"] == sha256(targets.read_bytes()).hexdigest()
    assert report["backtest"]["broker_execution_allowed"] is False


def test_panel_parses_header_and_numbers_from_same_snapshot(tmp_path, monkeypatch):
    prices, targets = inputs(tmp_path)
    original = research_backtest.pd.read_csv
    actual = []

    def checked(source, *args, **kwargs):
        assert isinstance(source, io.BytesIO)
        actual.append(source.getvalue())
        return original(source, *args, **kwargs)

    monkeypatch.setattr(research_backtest.pd, "read_csv", checked)
    out = research_backtest.apply(
        {"schema": "rfa/1"}, prices=prices, weights=targets)
    assert actual == [prices.read_bytes(), targets.read_bytes()]
    assert out["broker_execution_allowed"] is False


@pytest.mark.parametrize("change", ["prices", "targets"])
def test_local_file_swap_before_manifest_is_rejected(tmp_path, monkeypatch, change):
    prices, targets = inputs(tmp_path)
    original_build_manifest = research_backtest.build_manifest

    def swapped(**kwargs):
        if change == "prices":
            prices.write_text(prices.read_text().replace("2026-10-06,104,203",
                                                          "2026-10-06,999,203"))
        else:
            targets.write_text(targets.read_text().replace("0.4", "0.9"))
        return original_build_manifest(**kwargs)

    monkeypatch.setattr(research_backtest, "build_manifest", swapped)
    with pytest.raises(ValueError, match="source bytes changed since analysis"):
        research_backtest.apply(
            {"schema": "rfa/1"}, prices=prices, weights=targets)


def test_bounded_snapshot_rejects_unreasonably_large_source(tmp_path, monkeypatch):
    prices, targets = inputs(tmp_path)
    monkeypatch.setattr(research_backtest, "MAX_EOD_PANEL_BYTES", 30)
    with pytest.raises(ValueError, match="exceeds research input byte limit"):
        research_backtest.apply(
            {"schema": "rfa/1"}, prices=prices, weights=targets)
