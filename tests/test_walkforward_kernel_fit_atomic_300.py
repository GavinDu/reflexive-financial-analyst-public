"""#300: do not silently select only OOS folds whose KDE fit succeeds."""
import numpy as np
import pandas as pd
import pytest
from test_frozen_walkforward_routing_atomic_290 import _inject, _prices
from test_walkforward_density_integrity_atomic_298 import _wire_scoring_path

import reflexive.research.hidden.walkforward as wf


def score(source):
    return wf.walk_forward_event_score(
        source, 'GLD', factor_basis='train_frozen',
        horizon=5, step=63, n_factors=1, min_events=8, min_assets=3)


def test_true_gaussian_kde_singular_target_is_explicit_inconclusive(monkeypatch):
    _wire_scoring_path(monkeypatch)
    source = _prices()
    source['GLD'] = 100.0  # valid raw prices, but all target H5 returns are exactly 0
    unchanged = source.copy(deep=True)
    with pytest.raises(ValueError, match='kernel fit unavailable'):
        score(source)
    pd.testing.assert_frame_equal(source, unchanged)


@pytest.mark.parametrize('exc', [ValueError('singular covariance'),
                                      np.linalg.LinAlgError('singular matrix')])
def test_mathematically_unidentified_kde_does_not_disappear_from_fold_cohort(monkeypatch, exc):
    _wire_scoring_path(monkeypatch)
    def broken_fit(*args, **kwargs):
        raise exc
    monkeypatch.setattr(wf, 'gaussian_kde', broken_fit)
    with pytest.raises(ValueError, match='kernel fit unavailable'):
        score(_prices())


def test_unexpected_programmer_error_is_not_silently_swallowed(monkeypatch):
    _wire_scoring_path(monkeypatch)
    def broken_fit(*args, **kwargs):
        raise RuntimeError('unexpected KDE integration bug')
    monkeypatch.setattr(wf, 'gaussian_kde', broken_fit)
    with pytest.raises(RuntimeError, match='unexpected KDE integration bug'):
        score(_prices())


def test_no_eligible_events_still_returns_typed_empty_evidence(monkeypatch):
    _inject(monkeypatch)
    result = score(_prices())
    assert result.empty
    assert list(result.columns) == ['date', 'll_cond', 'll_uncond',
                                    'll_gain', 'n_events', 'ess']
    assert isinstance(result.date.dtype, pd.DatetimeTZDtype)
    assert str(result.date.dtype.tz) == "UTC"
    assert result["ll_gain"].dtype.kind == "f"
