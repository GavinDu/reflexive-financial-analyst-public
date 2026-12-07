"""#251 strict heuristic confidence source; no implied calibrated alpha."""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.events import EventRecord
from reflexive.research.hidden.synthetic import similar_events, synthetic_event


def _event(i: int, confidence: object, *, response: float = 0.1,
           missing_state: bool = False) -> EventRecord:
    return EventRecord(
        event_id=f"EV-{i}", date=pd.Timestamp("2026-10-01"),
        label="hypothetical", event_type="labeled",
        response_5d=pd.Series({"GLD": response, "VOO": -response}),
        response_1d=pd.Series({"GLD": 0.01, "VOO": -0.01}),
        factor_state=pd.Series({"LF1": np.nan if missing_state else float(i)}),
        confidence=confidence,
    )


def _blend(e, **kw):
    return synthetic_event(pd.Series({"LF1": 0.0}), e,
                           ["GLD", "VOO"], **kw)


@pytest.mark.parametrize("invalid", [
    None, True, False, "0.5", "1", -0.001, 1.00001,
    float("nan"), float("inf"), -float("inf"), np.float64(0.5), np.int64(1), [], {},
])
def test_invalid_comparable_event_confidence_never_forged(invalid):
    event = [_event(0, .5), _event(1, invalid)]
    original = deepcopy(event)
    with pytest.raises(ValueError, match="^invalid synthetic event confidence$"):
        _blend(event)
    assert event[1].confidence == original[1].confidence or (
        isinstance(invalid, float) and np.isnan(invalid))


def test_legitimate_measured_zero_is_not_replaced_by_half():
    event = [_event(0, 0.0, response=0.80),
             _event(1, 1.0, response=0.03),
             _event(2, 0.5, response=-0.02)]
    result = _blend(event)
    assert "EV-0" not in result["weights"]
    assert set(result["weights"].index) == {"EV-1", "EV-2"}
    assert result["response"]["GLD"] < 0.04
    assert result["response"]["GLD"] > -0.03
    assert result["weights"].sum() == pytest.approx(1.0)
    assert result["ess"] >= 1.0


def test_zero_confidence_missing_response_does_not_poison_valid_analog():
    event = [_event(0, 0., response=np.nan),
             _event(1, .4, response=0.03),
             _event(2, .5, response=-0.01)]
    result = _blend(event)
    assert set(result["weights"].index) == {"EV-1", "EV-2"}
    assert np.isfinite(result["response"]).all()


def test_all_measured_zero_confidence_refuses_blend():
    event = [_event(0, 0.), _event(1, 0.)]
    with pytest.raises(ValueError, match="positive finite event weights"):
        _blend(event)


def test_explicit_half_and_one_weight_proportion_preserved():
    event = [_event(0, .5), _event(1, 1.0)]
    result = _blend(event, sigma=1.0)
    expected = np.exp(-1) * 1.0 / 0.5
    assert result["weights"]["EV-1"] / result["weights"]["EV-0"] == pytest.approx(expected)


def test_top_k_excludes_zero_contributors_and_preserves_horizon():
    event = [_event(0, 0.0), _event(1, 1.), _event(2, .8)]
    result = _blend(event, top_k=1, horizon="1d")
    assert len(result["weights"]) == 1
    assert result["weights"].sum() == pytest.approx(1)
    assert result["horizon"] == "1d"
    assert result["ess"] == pytest.approx(1)


def test_invalid_confidence_on_noncomparable_event_is_rejected_before_state_filter():
    event = [_event(0, .5), _event(1, .5),
             _event(2, True, missing_state=True)]
    with pytest.raises(ValueError, match="^invalid synthetic event confidence$"):
        _blend(event)


def test_zero_confidence_event_cannot_change_similarity_scale_or_rank():
    event = [_event(0, 1.0), _event(1, 0.8), _event(2, 0.0)]
    state = pd.Series({"LF1": 0.5})
    before = similar_events(state, event, n=5)
    event[2].factor_state.loc["LF1"] = 1e50
    after = similar_events(state, event, n=5)
    pd.testing.assert_frame_equal(before, after)
    assert "EV-2" not in after["event_id"].tolist()


def test_valid_measured_source_is_not_mutated():
    event = [_event(0, .2), _event(1, 1.)]
    before = [(e.factor_state.copy(deep=True), e.response_5d.copy(deep=True),
               e.confidence) for e in event]
    result = _blend(event)
    for e, (f, r, conf) in zip(event, before):
        pd.testing.assert_series_equal(e.factor_state, f)
        pd.testing.assert_series_equal(e.response_5d, r)
        assert e.confidence == conf
    assert result["weights"].sum() == pytest.approx(1)
