"""Atomic source-CSV gate: no extra H5 sessions from intraday observations."""
from __future__ import annotations

import importlib.util
import sys
from types import ModuleType

import pandas as pd
import pytest

# The unchanged full scoring engine is not present in this isolated source
# checkout. These tests exercise the actual source reader, not the scorer.
producer_name = "reflexive.research.hidden.walkforward"
if producer_name not in sys.modules and importlib.util.find_spec(producer_name) is None:
    stub = ModuleType(producer_name)
    def _never_score(*args, **kwargs):
        raise AssertionError("full fitted scorer is not part of the source-loader test")
    stub.walk_forward_event_score = _never_score
    sys.modules[producer_name] = stub

from reflexive.research.hidden.walkforward_replay import (
    _observed_utc_prices,
    evaluate_hidden_oos_replay,
)


def csv(*rows: str) -> bytes:
    return ("timestamp,GLD,SPY\n" + "\n".join(rows) + "\n").encode("utf-8")


@pytest.mark.parametrize("rows", [
    ("2026-11-02T14:00:00Z,100,200", "2026-11-02T21:00:00Z,101,201"),
    ("2026-11-02T00:00:00+00:00,100,200", "2026-11-02T23:59:59Z,101,201"),
    ("2026-11-02T14:00:00Z,100,200", "2026-11-02T14:00:00+00:00,101,201"),
])
def test_multiple_source_bars_on_one_utc_day_do_not_create_h5_sessions(rows):
    with pytest.raises(ValueError, match="one.*UTC.*day|duplicate.*source.*day"):
        _observed_utc_prices(csv(*rows))


def test_unique_utc_daily_closes_preserve_values_order_and_source_bytes():
    source = csv("2026-11-02T21:00:00Z,100,200", "2026-11-03T21:00:00Z,101,201",
                 "2026-11-04T21:00:00+00:00,102,202")
    original = bytes(source)
    result = _observed_utc_prices(source)
    assert list(result.columns) == ["GLD", "SPY"]
    assert result["GLD"].tolist() == [100.0, 101.0, 102.0]
    assert result.index.tz is not None
    assert result.index.normalize().is_unique
    assert source == original


@pytest.mark.parametrize("bad", [
    "2026-11-02,100,200",              # no offset
    "2026-11-02T16:00:00-05:00,100,200",  # non-UTC offset
    "2026-11-02T21:00:00Z,NaN,200",    # no fabricated values
    "2026-11-02T21:00:00Z,0,200",
])
def test_original_utc_and_finite_positive_contract_stays_fail_closed(bad):
    with pytest.raises(ValueError):
        _observed_utc_prices(csv(bad))


def test_minimal_unique_day_price_source_retains_numeric_shape():
    src = csv("2026-11-02T21:00:00Z,100,200", "2026-11-03T21:00:00Z,101,201")
    frame = _observed_utc_prices(src)
    assert isinstance(frame, pd.DataFrame)
    assert frame.shape == (2, 2)


def test_full_replay_entry_rejects_duplicate_session_before_model_call():
    data = csv("2026-11-02T14:00:00Z,100,200", "2026-11-02T21:00:00Z,101,201")
    spec = {
        "source_revision_ids": {"prices": "local-input-unverified"},
        "config": {"target": "GLD", "horizon": 5, "step": 1, "n_factors": 1,
                   "min_events": 1, "min_assets": 1, "factor_basis": "train_frozen"},
        "decision_asof": "2026-11-03T21:00:00+00:00",
    }
    with pytest.raises(ValueError, match="one observed UTC source bar per day"):
        evaluate_hidden_oos_replay(spec, {"prices": data})
