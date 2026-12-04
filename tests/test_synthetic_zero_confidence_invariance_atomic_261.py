"""#261: a zero-confidence historical event must not move a fitted kernel."""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.events import EventRecord
from reflexive.research.hidden.state_distance import UnidentifiableAnalogStateError
from reflexive.research.hidden.synthetic import synthetic_event


def _event(eid, x, confidence, response, *, second=None):
    state = {"LF1": x}
    if second is not None:
        state["LF2"] = second
    return EventRecord(
        event_id=eid,
        date=pd.Timestamp("2026-10-01"),
        label="synthetic test event",
        event_type="labeled",
        factor_state=pd.Series(state),
        confidence=confidence,
        response_5d=pd.Series({"GLD": response, "VOO": -response}),
        response_1d=pd.Series({"GLD": response / 5, "VOO": -response / 5}),
    )


def _base():
    return [_event("E0", 0.0, .6, .10),
            _event("E1", 1.5, .8, -.25),
            _event("E2", 3.0, .9, .50)]


def _run(events, **kwargs):
    return synthetic_event(pd.Series({"LF1": 1.0}), events,
                           ["GLD", "VOO"], **kwargs)


def _same(a, b):
    pd.testing.assert_series_equal(a["weights"], b["weights"], check_exact=True)
    pd.testing.assert_series_equal(a["response"], b["response"], check_exact=True)
    assert a["sigma"] == b["sigma"]
    assert a["ess"] == b["ess"]
    pd.testing.assert_frame_equal(a["contributors"], b["contributors"], check_exact=True)


def test_zero_confidence_extreme_event_cannot_flip_a_valid_synthetic_return():
    baseline = _run(_base())
    contaminated = _run(_base() + [_event("ZERO", 1_000_000., 0.0, 120.)])
    assert baseline["response"]["GLD"] < 0
    _same(baseline, contaminated)
    assert "ZERO" not in contaminated["weights"]


def test_zero_confidence_current_state_or_close_state_has_no_bandwidth_effect():
    baseline = _run(_base())
    for val in [0.0, 1.0, 1.5000001, 3.0, 10_000.0]:
        _same(baseline, _run(_base() + [_event("ZERO", val, 0.0, np.nan)]))


def test_zero_confidence_never_changes_explicit_bandwidth_or_top_k():
    baseline = _run(_base(), sigma=.7, top_k=2, horizon="1d")
    other = _run(_base() + [_event("Z", 1e6, 0.0, 999)],
                 sigma=.7, top_k=2, horizon="1d")
    _same(baseline, other)
    assert baseline["horizon"] == "1d"
    assert len(baseline["weights"]) == 2


def test_zero_event_cannot_manufacture_scale_for_constant_positive_states():
    e = [_event("E1", 1.0, .6, .01), _event("E2", 1.0, .7, -.02)]
    with pytest.raises(UnidentifiableAnalogStateError, match="unidentifiable"):
        _run(e + [_event("Z", 100.0, 0.0, .99)])


def test_two_good_states_and_zero_with_missing_factor_is_ignored():
    e = [_event("E1", 1.0, .6, .01), _event("E2", 2.0, .7, -.02)]
    baseline = _run(e)
    ghost = _event("MISSING", np.nan, 0.0, 7)
    _same(baseline, _run(e + [ghost]))


def test_one_positive_with_zero_retains_legacy_direct_descriptive_weight_one():
    e = [_event("GOOD", .5, 1.0, .02),
         _event("Z", 1e12, 0.0, np.nan)]
    r = _run(e)
    assert list(r["weights"].index) == ["GOOD"]
    assert r["weights"].iloc[0] == 1.0
    assert r["ess"] == 1.0
    assert r["response"]["GLD"] == .02


def test_one_positive_direct_analog_independent_of_zero_distance_position():
    e = [_event("GOOD", .5, 1.0, .02)]
    expected = _run(e)
    for v in [-1e15, 0.5, 1e15]:
        _same(expected, _run(e + [_event("Z", v, 0.0, 2)]))


def test_all_zero_confidence_refuses_with_no_invented_response():
    with pytest.raises(ValueError, match="positive finite event weights"):
        _run([_event("E1", 0.0, 0.0, .10),
              _event("E2", 2.0, 0.0, .20)])


@pytest.mark.parametrize("bad", [None, True, False, "0.5", np.inf, np.nan,
                                      -0.01, 1.01])
def test_malformed_comparable_confidence_fails_closed(bad):
    with pytest.raises(ValueError, match="invalid synthetic event confidence"):
        _run(_base() + [_event("BAD", 1.0, bad, .03)])


def test_invalid_confidence_for_truly_uncomparable_factor_is_rejected():
    ghost = _event("GHOST", np.nan, "not-a-number", .03)
    with pytest.raises(ValueError, match="invalid synthetic event confidence"):
        _run(_base() + [ghost])


def test_valid_confidence_for_uncomparable_factor_does_not_get_weight():
    baseline = _run(_base())
    ghost = _event("GHOST", np.nan, .5, .03)
    _same(baseline, _run(_base() + [ghost]))


def test_source_factors_and_responses_not_mutated():
    e = _base()
    original = deepcopy(e)
    _run(e + [_event("Z", 100.0, 0.0, .5)])
    for item, ref in zip(e, original):
        pd.testing.assert_series_equal(item.factor_state, ref.factor_state)
        pd.testing.assert_series_equal(item.response_5d, ref.response_5d)
        assert item.confidence == ref.confidence


def test_duplicate_event_ids_remain_refused_even_for_zero_weight():
    with pytest.raises(ValueError, match="duplicate synthetic"):
        _run(_base() + [_event("E1", 100.0, 0.0, .5)])


def test_single_contributor_never_authorizes_unknown_current_latent_state():
    ev = [_event("POS", 1.0, 1.0, .08), _event("ZERO", 2.0, 0.0, .99)]
    with pytest.raises(ValueError, match="current state is not fully observed"):
        synthetic_event(pd.Series({"LF1": np.nan}), ev, ["GLD"])
    with pytest.raises(ValueError, match="current state is not fully observed"):
        synthetic_event(pd.Series({"LF1": np.inf}), ev, ["GLD"])
    with pytest.raises(ValueError, match="current state is not fully observed"):
        synthetic_event(pd.Series({"LF1": True}), ev, ["GLD"])


def test_single_contributor_requires_actual_nonempty_unique_current_factors():
    e = [_event("POS", 1.0, 1.0, .02)]
    for current in (pd.Series(dtype=float), pd.Series([1., 2.], index=["LF1", "LF1"]),
                    pd.Series([1.], index=[False])):
        with pytest.raises(ValueError, match="requires named current factors"):
            synthetic_event(current, e, ["GLD"])


def test_single_positive_path_cannot_bypass_bounded_event_inventory():
    e = _event("POS", 1.0, 1.0, .02)
    with pytest.raises(ValueError, match="bounded historical events"):
        _run([e] + [_event(f"Z{i}", float(i), 0.0, .1) for i in range(10000)])
    with pytest.raises(ValueError, match="bounded historical events"):
        _run([])
