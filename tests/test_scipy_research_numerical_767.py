"""Strict numerical controls for the SciPy-backed research functions."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.cluster.hierarchy import linkage
from scipy.optimize import minimize
from scipy.spatial.distance import pdist
from scipy.stats import gaussian_kde

from reflexive.research.hidden.distributions import kl_divergence
from reflexive.research.hidden.groups import group_coherence
from reflexive.research.probability_calibration import _fit_platt
from reflexive.research.regime_experiment import _logistic_fit


@pytest.mark.parametrize("p,q", [
    ([0, 0], [1, 1]), ([1, 1], [0, 0]),
    ([-1, 2], [1, 1]), ([1, 2], [float("nan"), 1]),
    ([1, 2], [1]), ([True, False], [1, 1]), ([], []),
])
def test_invalid_entropy_input_is_rejected_before_scipy(p, q):
    with pytest.raises(ValueError, match="KL requires"):
        kl_divergence(p, q)


def test_entropy_finite_large_mass_does_not_overflow():
    assert kl_divergence([1e308, 1e308], [1e308, 1e308]) == pytest.approx(0)
    assert np.isinf(kl_divergence([1, 0], [0, 1]))


def test_single_member_and_no_cross_group_are_undefined_not_warning():
    data = pd.DataFrame({"A": [1., 2., 3.], "B": [2., 1., 4.]})
    singles = group_coherence(data, {"A": 0, "B": 1})
    assert singles["within_corr"].isna().all()
    one_group = group_coherence(data, {"A": 0, "B": 0})
    assert one_group["cross_corr"].isna().all()


def test_kde_valid_and_singular_covariance():
    valid = gaussian_kde(np.array([-1., 0., 1., 2.]))
    assert np.isfinite(valid([0.])).all()
    with pytest.raises(np.linalg.LinAlgError):
        gaussian_kde(np.ones(8))


def test_scipy_clustering_and_optimizer_positive_controls():
    points = np.array([[0., 0.], [0., 1.], [3., 3.]])
    assert np.isfinite(linkage(pdist(points), method="average")).all()
    result = minimize(lambda x: float((x[0] - 2.) ** 2), [0.], method="L-BFGS-B")
    assert result.success
    assert result.x[0] == pytest.approx(2., abs=1e-5)


def test_application_logistic_and_platt_fit_finite_synthetic_cases():
    scores = np.array([-2., -1., -.5, .5, 1., 2.])
    labels = np.array([0., 0., 0., 1., 1., 1.])
    assert np.isfinite(_fit_platt(scores, labels)).all()
    assert np.isfinite(_logistic_fit(scores[:, None], labels)).all()
