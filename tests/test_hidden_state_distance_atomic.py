"""Issue #249: synthetic-event similarity cannot invent factor-state evidence."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.state_distance import state_distances


@dataclass(frozen=True)
class Event:
    event_id: str
    factor_state: pd.Series
    confidence: object = 1.0


def events(*vals):
    return [Event(f"e{i}", pd.Series(v)) for i, v in enumerate(vals)]


def test_finite_scalar_states_have_expected_order_and_self_distance():
    e = events({"LF1": 0.0}, {"LF1": 1.0}, {"LF1": 2.0})
    now = pd.Series({"LF1": 1.0})
    result = state_distances(now, e)
    assert result.index.tolist() == ["e0", "e1", "e2"]
    assert result["e1"] == pytest.approx(0)
    assert result["e0"] == pytest.approx(result["e2"])
    assert result["e0"] > 0


def test_partial_event_factor_state_is_never_imputed_as_matching_zero():
    e = events({"LF1": 0.0, "LF2": 0.1},
               {"LF1": 1.0, "LF2": 0.2},
               {"LF1": 1.0, "LF2": np.nan},
               {"LF1": 2.0, "LF2": 0.4})
    now = pd.Series({"LF1": 1.0, "LF2": 0.2})
    before = [x.factor_state.copy(deep=True) for x in e]
    result = state_distances(now, e)
    assert np.isposinf(result["e2"])
    assert np.isfinite(result[["e0", "e1", "e3"]]).all()
    assert result["e1"] == pytest.approx(0)
    for x, orig in zip(e, before):
        pd.testing.assert_series_equal(x.factor_state, orig)


def test_unobserved_current_factor_refuses_all_analog_weights():
    with pytest.raises(ValueError, match="not fully observed"):
        state_distances(pd.Series({"LF1": np.nan}),
                        events({"LF1": 1.0}, {"LF1": 2.0}))


def test_zero_variance_factor_cannot_be_misread_as_equal():
    e = events({"LF1": 0.0, "LF2": 3.0},
               {"LF1": 1.0, "LF2": 3.0},
               {"LF1": 2.0, "LF2": 3.0})
    with pytest.raises(ValueError, match="unidentifiable"):
        state_distances(pd.Series({"LF1": 1.0, "LF2": 500.0}), e)


def test_all_incomplete_or_only_one_complete_is_inconclusive():
    e = events({"LF1": 0.0}, {"LF1": np.nan}, {"LF1": np.inf})
    with pytest.raises(ValueError, match="lacks two comparable"):
        state_distances(pd.Series({"LF1": 0.0}), e)


@pytest.mark.parametrize("bad", [True, "1", None, np.nan, np.inf])
def test_current_factor_must_be_typed_finite(bad):
    with pytest.raises(ValueError, match="fully observed"):
        state_distances(pd.Series({"LF1": bad}),
                        events({"LF1": 0.0}, {"LF1": 1.0}))


def test_reordered_labels_are_matched_by_identity_not_position():
    e = events({"LF2": 0.1, "LF1": 0.0},
               {"LF1": 1.0, "LF2": 0.2},
               {"LF1": 2.0, "LF2": 0.4})
    now = pd.Series({"LF1": 1.0, "LF2": 0.2})
    result = state_distances(now, e)
    assert result["e1"] == pytest.approx(0)


def test_missing_or_extra_dimensions_are_excluded():
    e = events({"LF1": 0.0, "LF2": 0.1},
               {"LF1": 1.0, "LF2": 0.2},
               {"LF1": 1.0},
               {"LF1": 1.0, "LF2": 0.2, "LF3": 9.0},
               {"LF1": 2.0, "LF2": 0.4})
    d = state_distances(pd.Series({"LF1": 1.0, "LF2": 0.2}), e)
    assert np.isposinf(d["e2"]) and np.isposinf(d["e3"])
    assert d["e1"] == pytest.approx(0)


def test_duplicate_event_identity_denied():
    e = events({"LF1": 0.0}, {"LF1": 2.0})
    with pytest.raises(ValueError, match="unique event"):
        state_distances(pd.Series({"LF1": 0.0}), [e[0], e[0]])


def test_bool_or_string_event_is_ineligible_not_coerced():
    e = events({"LF1": 0.0}, {"LF1": 1.0},
               {"LF1": True}, {"LF1": "1"})
    d = state_distances(pd.Series({"LF1": 0.0}), e)
    assert np.isposinf(d["e2"]) and np.isposinf(d["e3"])


def test_single_valid_event_rejected_without_estimated_bandwidth():
    with pytest.raises(ValueError, match="lacks two comparable"):
        state_distances(pd.Series({"LF1": 2.0}),
                        events({"LF1": 1.0}, {"LF1": np.nan}))



def test_zero_confidence_event_is_not_used_to_fit_distance_scale():
    now = pd.Series({"LF1": 1.0})
    positive = events({"LF1": 0.0}, {"LF1": 2.0})
    zero = Event("zero", pd.Series({"LF1": 1e50}), 0.0)
    before = state_distances(now, [*positive, zero])
    revised = Event("zero", pd.Series({"LF1": -1e50}), 0.0)
    after = state_distances(now, [*positive, revised])
    pd.testing.assert_series_equal(before, after)
    assert np.isposinf(after["zero"])


def test_malformed_confidence_is_rejected_before_missing_state_filter():
    cohort = [*events({"LF1": 0.0}, {"LF1": 2.0}),
              Event("forged", pd.Series({"LF1": np.nan}), True)]
    with pytest.raises(ValueError, match="invalid synthetic event confidence"):
        state_distances(pd.Series({"LF1": 1.0}), cohort)


def test_input_series_not_modified_on_success():
    now = pd.Series({"LF2": 0.2, "LF1": 1.0})
    orig = now.copy(deep=True)
    e = events({"LF1": 0.0, "LF2": 0.1},
               {"LF1": 1.0, "LF2": 0.2},
               {"LF1": 2.0, "LF2": 0.3})
    state_distances(now, e)
    pd.testing.assert_series_equal(now, orig)


def test_missing_event_confidence_is_rejected_before_state_filtering():
    class MissingConfidence:
        event_id = "missing-confidence"
        factor_state = pd.Series({"LF1": np.nan})

    cohort = [*events({"LF1": 0.0}, {"LF1": 2.0}), MissingConfidence()]
    with pytest.raises(ValueError, match="invalid synthetic event confidence"):
        state_distances(pd.Series({"LF1": 1.0}), cohort)
