"""#265 peer grouping must not count or normalize zero-confidence responses."""
import numpy as np
import pytest
from test_hidden_mvp_positive_kernel_atomic_263 import record, run


def test_zero_confidence_response_excluded_from_peer_matrix(monkeypatch):
    seen = []
    def capture(mat):
        seen.append(tuple(mat.index))
        return {a: 0 for a in mat.columns}
    r = run(monkeypatch, [record(0, 0., .7), record(1, 2., .9),
                          record(2, 1e12, 0.)], group_probe=capture)
    assert seen == [("E0", "E1")]
    assert r["n_peer_source_events"] == 2
    assert r["n_zero_confidence_peer_events_excluded"] == 1


def test_two_source_peer_groups_invariant_to_zero_outlier(monkeypatch):
    def groups(mat):
        return {"GLD": len(mat), "VOO": len(mat)}
    a = run(monkeypatch, [record(0, 0., .7), record(1, 2., .9)], group_probe=groups)
    b = run(monkeypatch, [record(0, 0., .7), record(1, 2., .9),
                          record(2, -1e12, 0.)], group_probe=groups)
    assert a["groups"] == b["groups"]
    assert a["n_peer_source_events"] == b["n_peer_source_events"] == 2


def test_one_positive_response_does_not_assign_artificial_peer_group(monkeypatch):
    def unexpected(_mat):
        raise AssertionError("peer group callback must not run on one source event")
    r = run(monkeypatch, [record(0, 0., .8), record(1, 1., 0.)], group_probe=unexpected)
    assert r["groups"] == {} and r["group_coherence"].empty
    assert r["n_peer_source_events"] == 1


def test_positive_missing_factor_retains_valid_response_peer_evidence(monkeypatch):
    observed = []
    def capture(mat):
        observed.append(tuple(mat.index))
        return {a: 0 for a in mat.columns}
    r = run(monkeypatch, [record(0, 0., .7), record(1, 2., .9),
                          record(2, np.nan, .5)], group_probe=capture)
    assert observed == [("E0", "E1", "E2")]
    assert r["n_peer_source_events"] == 3
    assert r["n_positive_comparable_analogs"] == 2


@pytest.mark.parametrize("bad", [True, None, "0.5", np.nan, np.inf, 1.1])
def test_invalid_response_event_confidence_refused_even_without_factor_state(monkeypatch,bad):
    with pytest.raises(ValueError, match="invalid synthetic event confidence"):
        run(monkeypatch, [record(0, 0., .7), record(1, 2., .9),
                          record(2, np.nan, bad)])


def test_zero_confidence_is_not_a_peer_event_for_one_day_horizon(monkeypatch):
    rows = []
    def capture(mat):
        rows.append(tuple(mat.index))
        return {a: 0 for a in mat.columns}
    r = run(monkeypatch, [record(0, 0., .8), record(1, 1., .5),
                          record(2, 2., 0.)], horizon=1, group_probe=capture)
    assert rows == [("E0", "E1")]
    assert r["synthetic"]["horizon"] == "1d"
