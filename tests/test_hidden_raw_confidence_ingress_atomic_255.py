"""#255 explicit source confidence cannot be coerced into plausible evidence."""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.events import make_events
from reflexive.research.hidden.synthetic import synthetic_event


def _source():
    idx = pd.bdate_range("2026-10-01", periods=14)
    neutral = pd.DataFrame({"GLD": [0.0, .01, 0., .02, -.01, .01,
                                     0., -.02, .01, .0, .01, 0., 0., -.01]}, index=idx)
    factors = pd.DataFrame({"LF1": np.arange(len(idx), dtype=float)}, index=idx)
    return idx, neutral, factors


@pytest.mark.parametrize("invalid", [
    None, True, False, "0.5", "1.2", np.nan, np.inf, -np.inf,
    -.0001, 1.00001, {}, [],
])
def test_explicit_invalid_raw_confidence_refuses_before_event_record(invalid):
    idx, neutral, factors = _source()
    raw = [{"date": idx[2], "confidence": invalid, "source": "newsdb"}]
    original = deepcopy(raw)
    with pytest.raises(ValueError, match="^invalid raw event confidence$"):
        make_events(raw, neutral, factors)
    assert raw[0].keys() == original[0].keys()
    assert raw[0]["date"] == original[0]["date"]


def test_external_news_or_manual_without_confidence_is_inconclusive():
    idx, neutral, factors = _source()
    for source in ["newsdb", "manual", "unverified_feed"]:
        with pytest.raises(ValueError, match="^missing raw event confidence$"):
            make_events([{"date": idx[1], "source": source}], neutral, factors)


def test_local_price_shock_legacy_half_is_explicitly_research_only():
    idx, neutral, factors = _source()
    raw = [{"date": idx[1], "event_type": "price_shock"}]
    output = make_events(raw, neutral, factors)
    assert len(output) == 1
    assert output[0].confidence == 0.5
    assert output[0].source == "price_detector"
    assert "confidence" not in raw[0]


def test_true_numeric_zero_and_one_preserved_without_fabricated_prior():
    idx, neutral, factors = _source()
    raw = [{"date": idx[1], "confidence": 0.0, "source": "newsdb"},
           {"date": idx[3], "confidence": 1, "source": "newsdb"}]
    original = deepcopy(raw)
    records = make_events(raw, neutral, factors)
    assert [r.confidence for r in records] == [0.0, 1.0]
    assert [r.source for r in records] == ["newsdb", "newsdb"]
    assert len({r.event_id for r in records}) == 2
    assert np.isfinite(records[0].response_5d["GLD"])
    assert records[0].response_1d["GLD"] == pytest.approx(.01)
    result = synthetic_event(pd.Series({"LF1": 2.0}), records, ["GLD"])
    assert len(result["weights"]) == 1
    assert records[1].event_id in result["weights"].index
    assert records[0].event_id not in result["weights"].index
    assert np.isfinite(result["response"]["GLD"])
    assert raw == original


def test_locally_observed_price_shock_with_explicit_bad_input_denied():
    idx, neutral, factors = _source()
    with pytest.raises(ValueError, match="^invalid raw event confidence$"):
        make_events([{"date": idx[1], "source": "price_detector",
                      "event_type": "price_shock", "confidence": "0.5"}],
                    neutral, factors)


def test_true_explicit_bounded_float_stays_exact_in_record():
    idx, neutral, factors = _source()
    recs = make_events([{"date": idx[2], "confidence": 0.375,
                         "source": "newsdb"}], neutral, factors)
    assert recs[0].confidence == 0.375
    assert recs[0].response_5d.notna().all()


def test_off_calendar_input_remains_ignored_not_forged_as_past_news():
    _idx, neutral, factors = _source()
    recs = make_events([{"date": pd.Timestamp("2020-01-01"),
                         "source": "newsdb", "confidence": 0.7}],
                       neutral, factors)
    assert recs == []
