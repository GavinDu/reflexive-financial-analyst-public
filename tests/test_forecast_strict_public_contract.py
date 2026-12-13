"""P45 skeptical quant challenger: no numeric coercion or executable flags."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rfa.forecast import apply

ROOT = Path(__file__).resolve().parents[1]


def files(tmp_path, weights=None):
    dates = pd.bdate_range("2023-01-02", periods=300)
    rng = np.random.default_rng(29)
    prices = pd.DataFrame({
        "SPY": 100 * np.exp(np.cumsum(rng.normal(0.0003, .008, len(dates)))),
        "GLD": 180 * np.exp(np.cumsum(rng.normal(0.0001, .006, len(dates)))),
    }, index=dates)
    regimes = pd.DataFrame({"regime": ["growth" if k % 40 < 20
                                      else "stress" for k in range(len(dates))]},
                           index=dates)
    p, r, w = (tmp_path / name for name in
               ("prices.csv", "regimes.csv", "weights.json"))
    prices.to_csv(p)
    regimes.to_csv(r)
    w.write_text(json.dumps(weights if weights is not None
                            else {"SPY": .6, "GLD": .4}))
    return p, r, w


def run(tmp_path, doc=None, weights=None, **opts):
    p, r, w = files(tmp_path, weights)
    return apply(doc if doc is not None else {"schema": "rfa/1"},
                 prices=p, regimes=r, weights=w,
                 horizon=21, n_sim=100, seed=5, **opts)


def test_numeric_valid_portfolio_is_research_only(tmp_path):
    out = run(tmp_path)["forecast"]
    assert out["status"] == "research_only"
    assert out["promotion_authorized"] is False
    assert out["broker_execution_allowed"] is False
    assert out["data_provenance_verified"] is False
    assert sum(out["regime_probabilities"].values()) == pytest.approx(1.0)


@pytest.mark.parametrize("weights", [
    {"SPY": True, "GLD": 0},
    {"SPY": "0.6", "GLD": "0.4"},
    {"SPY": None, "GLD": 1},
    {"SPY": 0.6, "GLD": False},
    {"SPY": 1.5, "GLD": 0.1},
    {"SPY": 0.6, "UNKNOWN": 0.4},
    {"SPY": 0.6, "GLD": -0.4},
])
def test_invalid_or_coercible_weights_never_run_model(tmp_path, weights):
    with pytest.raises(ValueError, match="weights|portfolio"):
        run(tmp_path, weights=weights)


def test_duplicate_raw_portfolio_keys_are_rejected(tmp_path):
    p, r, w = files(tmp_path)
    w.write_text('{"SPY":0.7,"SPY":0.6,"GLD":0.4}')
    with pytest.raises(ValueError, match="duplicate forecast portfolio"):
        apply({"schema": "rfa/1"}, prices=p, regimes=r, weights=w,
              n_sim=100)


@pytest.mark.parametrize("opts", [
    {"horizon": True}, {"horizon": 1.5},
    {"horizon": 253}, {"n_sim": "100"}, {"n_sim": True},
    {"seed": False}, {"seed": -1}, {"min_train": 99},
    {"min_train": 100.5}, {"validate": "false"},
])
def test_forecast_sampling_contract_requires_bounded_exact_types(tmp_path, opts):
    p, r, w = files(tmp_path)
    with pytest.raises(ValueError, match="invalid forecast horizon"):
        apply({"schema": "rfa/1"}, prices=p, regimes=r, weights=w,
              **opts)


@pytest.mark.parametrize("doc", [
    {"schema": "rfa/1", "broker_execution_allowed": True},
    {"schema": "rfa/1", "broker_execution_allowed": 1},
    {"schema": "rfa/1", "execution_gate": {"broker_execution_allowed": True}},
    {"schema": "rfa/1", "execution_gate": None},
    {"schema": "rfa/1", "execution_gate": False},
    {"schema": "untrusted/2"},
])
def test_research_forecast_never_inherits_executable_authority(tmp_path, doc):
    p, r, w = files(tmp_path)
    with pytest.raises(ValueError, match="research forecast|forecast requires"):
        apply(doc, prices=p, regimes=r, weights=w, n_sim=100)


def test_direct_python_and_cli_both_refuse_boolean_weights(tmp_path):
    p, r, w = files(tmp_path, {"SPY": True, "GLD": 0})
    with pytest.raises(ValueError, match="typed finite"):
        apply({"schema": "rfa/1"}, prices=p, regimes=r, weights=w,
              n_sim=100)
    command = [sys.executable, "scripts/rfa-forecast",
               "--prices", str(p), "--regimes", str(r),
               "--weights", str(w), "--n-sim", "100"]
    result = subprocess.run(
        command, input=json.dumps({"schema": "rfa/1"}),
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert result.returncode != 0
    assert "weights require typed finite" in result.stderr
