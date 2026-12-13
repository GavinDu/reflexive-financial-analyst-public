"""Independent covariance-eigensolver audit against train-only SVD model values."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.pca_optimality import verify_frozen_pca_optimality


def source(n=350, p=4, seed=17):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 0.009, size=(n, p))
    # Separated eigenvalues and nontrivial true loadings, without exact ties.
    x[:, 1] = 0.7 * x[:, 0] + 0.3 * x[:, 1]
    x[:, 2] = -0.35 * x[:, 0] + 0.7 * x[:, 2]
    return pd.DataFrame(x, index=pd.bdate_range("2024-01-01", periods=n, tz="UTC"),
                        columns=[f"A{i}" for i in range(p)])


def svd_model(frame, k=2):
    values = frame.to_numpy(dtype=float)
    mean = values.mean(axis=0)
    std = values.std(axis=0, ddof=1)
    z = (values - mean) / std
    _, s, vt = np.linalg.svd(z, full_matrices=False)
    components = vt[:k].copy()
    for row in components:
        idx = np.argmax(np.abs(row))
        if row[idx] < 0:
            row *= -1
    scores = z @ components.T
    return SimpleNamespace(means=tuple(mean), asset_scales=tuple(std),
                           components=tuple(tuple(v) for v in components),
                           factor_scales=tuple(scores.std(axis=0, ddof=0)),
                           explained_variance=tuple((s[:k] ** 2) / (s ** 2).sum()))


@pytest.mark.parametrize("rank", [1, 2, 3])
def test_genuine_train_only_svd_passes_covariance_optimality(rank):
    frame = source()
    model = svd_model(frame, rank)
    verify_frozen_pca_optimality(frame, model)


@pytest.mark.parametrize("rank", [1, 2, 3])
def test_later_source_edits_dont_change_prior_fit_identity(rank):
    frame = source()
    old = frame.iloc[:180].copy()
    witness = svd_model(old, rank)
    later = frame.copy()
    later.iloc[200:, 0] *= 9
    verify_frozen_pca_optimality(later.iloc[:180], witness)
    with pytest.raises(ValueError, match="source|leading"):
        verify_frozen_pca_optimality(later.iloc[:280], witness)


@pytest.mark.parametrize("rank", [1, 2])
def test_forged_nonleading_orthonormal_basis_is_rejected(rank):
    frame = source()
    genuine = svd_model(frame, rank)
    # A *different* but fully orthonormal and internally consistent set of
    # factors can still reproduce self-consistent scores and share source SHA.
    # The top-p eigenproblem must detect it even if all projection checks pass.
    z = (frame.to_numpy() - genuine.means) / genuine.asset_scales
    _, s, vt = np.linalg.svd(z, full_matrices=False)
    bad = vt[-rank:].copy()
    for row in bad:
        pivot = int(np.argmax(np.abs(row)))
        if row[pivot] < 0:
            row *= -1
    bad_model = SimpleNamespace(**vars(genuine))
    bad_model.components = tuple(tuple(row) for row in bad)
    bad_model.factor_scales = tuple((z @ bad.T).std(axis=0, ddof=0))
    bad_model.explained_variance = tuple((s[-rank:]**2)/(s**2).sum())
    with pytest.raises(ValueError, match="leading source eigenvectors"):
        verify_frozen_pca_optimality(frame, bad_model)


@pytest.mark.parametrize("attribute,mutate,expected", [
    ("means", lambda x: (x[0] + 0.01,) + x[1:], "means"),
    ("asset_scales", lambda x: (x[0] * 1.2,) + x[1:], "scales"),
    ("factor_scales", lambda x: (x[0] * 1.2,) + x[1:], "factor scales"),
    ("explained_variance", lambda x: (x[0] / 2,) + x[1:], "variance"),
    ("components", lambda x: tuple(tuple(-v for v in row) if i == 0 else row
                                   for i, row in enumerate(x)), "sign anchor"),
])
def test_individual_parameter_tamper_denied(attribute, mutate, expected):
    frame = source()
    model = svd_model(frame, 2)
    setattr(model, attribute, mutate(getattr(model, attribute)))
    with pytest.raises(ValueError, match=expected):
        verify_frozen_pca_optimality(frame, model)


def test_unidentifiable_equal_eigenvalues_fail_closed():
    # Four orthogonal equal-energy columns: no single stable factor axis.
    values = np.array([[1.,1.,1.,1.],[1.,-1.,1.,-1.],
                       [-1.,1.,-1.,1.],[-1.,-1.,-1.,-1.]])
    frame = pd.DataFrame(values, index=pd.date_range("2026-01-01", periods=4, tz="UTC"),
                         columns=list("ABCD"))
    model = svd_model(frame, 1)
    with pytest.raises(ValueError, match="eigenbasis is not identifiable"):
        verify_frozen_pca_optimality(frame, model)


@pytest.mark.parametrize("bad", ["naive", "duplicate", "missing", "bool_column"])
def test_bad_training_source_is_not_a_pca_fit(bad):
    frame = source()
    model = svd_model(frame)
    frame = frame.copy()
    if bad == "naive":
        frame.index = frame.index.tz_localize(None)
    elif bad == "duplicate":
        index = frame.index.to_list()
        index[-1] = index[-2]
        frame.index = pd.DatetimeIndex(index)
    elif bad == "missing":
        frame.iloc[1, 1] = np.nan
    else:
        frame["A0"] = frame["A0"] > 0
    with pytest.raises(ValueError, match="source|numeric|dimensions"):
        verify_frozen_pca_optimality(frame, model)


def test_rotated_top_two_basis_with_exact_same_source_and_self_consistent_scores_rejected():
    frame = source()
    model = svd_model(frame, 2)
    z = (frame.to_numpy() - model.means) / model.asset_scales
    original = np.asarray(model.components)
    angle = np.pi / 6
    rot = np.array([[np.cos(angle), -np.sin(angle)],
                    [np.sin(angle), np.cos(angle)]])
    forged = rot @ original
    for row in forged:
        if row[np.argmax(np.abs(row))] < 0:
            row *= -1
    model.components = tuple(tuple(v) for v in forged)
    model.factor_scales = tuple((z @ forged.T).std(axis=0, ddof=0))
    # The source SHA, dates, K, asset order, and score projections would all
    # match a self-consistent model witness. The missing check is PCA optimality.
    with pytest.raises(ValueError, match="leading source eigenvectors"):
        verify_frozen_pca_optimality(frame, model)


def test_tampered_mathematical_rank_or_loadings_fail():
    frame = source()
    model = svd_model(frame, 2)
    model.components = (model.components[0], model.components[0])
    with pytest.raises(ValueError, match="orthonormal"):
        verify_frozen_pca_optimality(frame, model)


def test_near_tied_selected_eigenspace_matches_strict_svd_denial():
    n = 512
    t = np.arange(n) * 2 * np.pi / n
    frame = pd.DataFrame({"A": np.sin(t),
                          "B": np.cos(t) + 7e-9 * np.sin(t)},
                         index=pd.bdate_range("2025-01-01", periods=n, tz="UTC"))
    model = svd_model(frame, 1)
    with pytest.raises(ValueError, match="eigenbasis is not identifiable"):
        verify_frozen_pca_optimality(frame, model)
