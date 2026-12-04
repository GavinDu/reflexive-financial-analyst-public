"""#253 event x asset matrix must not silently collapse evidence identities."""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.events import EventRecord, build_event_matrix


def _e(eid="E1", gl=0.01, voo=0.03):
    return EventRecord(event_id=eid, date=pd.Timestamp("2026-10-12"),
                       label="hypothetical", event_type="labeled",
                       response_5d=pd.Series({"VOO": voo, "GLD": gl}),
                       response_1d=pd.Series({"VOO": voo/5, "GLD": gl/5}))


@pytest.mark.parametrize("b", [0.9, 0.01])
def test_duplicate_event_ids_cannot_overwrite_different_or_same_receipt(b):
    event = [_e("EV-1", 0.01), _e("EV-1", b)]
    with pytest.raises(ValueError, match="duplicate hidden event"):
        build_event_matrix(event, ["GLD", "VOO"])


@pytest.mark.parametrize("invalid", [None, True, 42, "", "  "])
def test_untyped_or_blank_event_identity_denied(invalid):
    with pytest.raises(ValueError, match="event identity"):
        build_event_matrix([_e(invalid)], ["GLD"])


@pytest.mark.parametrize("assets", [
    None, "GLD", (), [], ["GLD", "GLD"], ["GLD", None], ["GLD", True],
    ["GLD", ""], ["GLD", "  "],
])
def test_source_asset_identity_must_be_unique_explicit_list(assets):
    with pytest.raises(ValueError, match="asset identity"):
        build_event_matrix([_e()], assets)


def test_empty_history_is_typed_and_inconclusive_not_one_zero_event():
    result = build_event_matrix([], ["VOO", "GLD"])
    assert result.empty
    assert list(result.columns) == ["VOO", "GLD"]
    assert result.index.name == "event_id"
    assert pd.api.types.is_float_dtype(result["GLD"])


def test_matrix_enforces_explicit_input_order_on_both_axes():
    e = [_e("B", .01, .02), _e("A", -.01, .06)]
    original = deepcopy(e)
    out = build_event_matrix(e, ["GLD", "VOO"])
    assert out.index.tolist() == ["B", "A"]
    assert out.columns.tolist() == ["GLD", "VOO"]
    assert out.loc["B", "GLD"] == pytest.approx(.01)
    assert out.loc["A", "VOO"] == pytest.approx(.06)
    for v, before in zip(e, original):
        pd.testing.assert_series_equal(v.response_5d, before.response_5d)


def test_actual_1d_horizon_retains_distinct_outcome_economics():
    e = [_e("X", 0.05), _e("Y", -.02)]
    m = build_event_matrix(e, ["GLD", "VOO"], horizon="1d")
    assert m.loc["X", "GLD"] == pytest.approx(0.01)
    assert m.loc["Y", "GLD"] == pytest.approx(-0.004)


def test_missing_response_is_missing_not_zero():
    e = [_e("X", gl=np.nan), _e("Y", gl=0.0)]
    m = build_event_matrix(e, ["GLD", "VOO"])
    assert np.isnan(m.loc["X", "GLD"])
    assert m.loc["Y", "GLD"] == 0.0


def test_bad_series_identity_denied_not_pandas_uncaught_exception():
    e = _e()
    e.response_5d = pd.Series([0.1, 0.2], index=["GLD", "GLD"])
    with pytest.raises(ValueError, match="response identity"):
        build_event_matrix([e], ["GLD"])


def test_source_budget_enforced_before_materialization():
    e = [_e(f"EV{i}") for i in range(252)]
    # 252 * 1000 > the 250k input-cell budget.
    with pytest.raises(ValueError, match="source budget"):
        build_event_matrix(e, [f"ASSET{i}" for i in range(1000)])
    with pytest.raises(ValueError, match="source budget"):
        build_event_matrix([_e()] * 10001, ["GLD"])


def test_no_override_of_valid_empty_larger_event_universe():
    assert build_event_matrix([_e()], ["GLD"]).shape == (1, 1)
    assert build_event_matrix([_e("EV2")], ["GLD"]).loc["EV2", "GLD"] == .01
