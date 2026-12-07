import json
import subprocess
import sys
from pathlib import Path

from data_loader.crypto_network import CryptoNetworkSignal, analyze, apply_to_rfa

ROOT = Path(__file__).resolve().parents[1]


def signals():
    base = [
        {
            "id": "b1",
            "observed_at": "2026-10-26T10:00:00Z",
            "available_at": "2026-10-26T10:01:00Z",
            "network": "binance",
            "product": "BTC",
            "signal_type": "exchange_net_flow",
            "value": 1.0,
            "unit": "billion_usd",
            "risk_score": -0.2,
            "source": "fixture",
            "reliability": 0.9,
        },
        {
            "id": "b2",
            "observed_at": "2026-10-27T10:00:00Z",
            "available_at": "2026-10-27T10:01:00Z",
            "network": "binance",
            "product": "BTC",
            "signal_type": "exchange_net_flow",
            "value": 1.1,
            "unit": "billion_usd",
            "risk_score": -0.2,
            "source": "fixture",
            "reliability": 0.9,
        },
        {
            "id": "b3",
            "observed_at": "2026-10-28T10:00:00Z",
            "available_at": "2026-10-28T10:01:00Z",
            "network": "binance",
            "product": "BTC",
            "signal_type": "exchange_net_flow",
            "value": 0.9,
            "unit": "billion_usd",
            "risk_score": -0.2,
            "source": "fixture",
            "reliability": 0.9,
        },
        {
            "id": "hack",
            "observed_at": "2026-10-29T20:05:00Z",
            "available_at": "2026-10-29T20:06:00Z",
            "network": "binance",
            "product": "BTC",
            "signal_type": "exploit_drain",
            "value": 6.3,
            "unit": "billion_usd",
            "risk_score": 1.0,
            "source": "verified",
            "reliability": 0.95,
            "hypothesis_results": {"H1": "support", "H2": "contradict"},
        },
        {
            "id": "late",
            "observed_at": "2026-10-29T21:00:00Z",
            "available_at": "2026-10-29T22:00:00Z",
            "network": "binance",
            "product": "BTC",
            "signal_type": "stablecoin_freeze",
            "value": 1.7,
            "unit": "billion_usd",
            "risk_score": 0.8,
            "source": "verified",
            "reliability": 0.9,
        },
    ]
    return [CryptoNetworkSignal.from_dict(x) for x in base]


def test_plugin_keeps_only_signals_available_before_reaction():
    out = analyze(
        signals(), asof="2026-10-29T20:20:00Z", reaction_start="2026-10-29T20:20:00Z"
    )
    assert out["summary"]["eligible_count"] == 4
    assert out["excluded_after_reaction_start"] == ["late"]
    assert out["research_only"] is True
    assert out["evidence"]["observations"][-1]["hypothesis_results"] == {
        "H1": "support",
        "H2": "contradict",
    }


def test_plugin_appends_rfa_evidence_without_replacing_existing():
    doc = {
        "schema": "rfa/1",
        "evidence": {"observations": [{"id": "news:N1", "family": "news"}]},
    }
    out = apply_to_rfa(doc, signals(), asof="2026-10-29T20:20:00Z")
    ids = {x["id"] for x in out["evidence"]["observations"]}
    assert "news:N1" in ids
    assert "crypto:hack" in ids
    assert out["crypto_network"]["summary"]["status"] == "research_signal_only"


def test_unix_plugin_outputs_json(tmp_path):
    source = tmp_path / "signals.json"
    source.write_text(
        json.dumps(
            {
                "signals": [
                    {
                        "id": "x",
                        "observed_at": "2026-10-29T20:05:00Z",
                        "available_at": "2026-10-29T20:06:00Z",
                        "network": "binance",
                        "product": "BTC",
                        "signal_type": "exploit_drain",
                        "value": 6.3,
                        "unit": "billion_usd",
                        "risk_score": 1,
                        "source": "verified",
                    }
                ]
            }
        )
    )
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/rfa-crypto-network",
            "--input",
            str(source),
            "--asof",
            "2026-10-29T20:20:00Z",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    result = json.loads(proc.stdout)
    assert result["schema"] == "rfa/crypto-network/1"
    assert result["summary"]["status"] == "research_signal_only"
