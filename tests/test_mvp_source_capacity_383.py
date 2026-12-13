"""Validate source dimensions before PCA, matching later shock detector capacity."""
import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.source_preflight import validate_mvp_source


def source(nrows, nassets):
    days = pd.date_range('1800-01-01', periods=nrows, freq='D', tz='UTC')
    names = [f'A{i:03d}' for i in range(nassets)]
    return pd.DataFrame(np.ones((nrows, nassets), dtype=float),
                        columns=names, index=days)


def check(frame, names=None):
    selected = list(frame.columns) if names is None else names
    return validate_mvp_source(frame, assets=selected,
                               focus=(selected[0],), n_factors=1)


def test_over_256_selected_assets_refused_before_pca_and_shock_detector():
    frame = source(4, 257)
    with pytest.raises(ValueError, match='source budget'):
        check(frame)


def test_over_one_million_selected_cells_refused_without_numeric_materialization():
    frame = source(5001, 201)
    with pytest.raises(ValueError, match='source budget'):
        check(frame)


def test_over_100k_source_days_refused_even_with_only_two_assets():
    frame = source(100001, 2)
    with pytest.raises(ValueError, match='source budget'):
        check(frame)


def test_256_asset_limit_is_valid_boundary_and_source_is_not_mutated():
    frame = source(4, 256)
    old = frame.copy(deep=True)
    assert check(frame) == list(frame.columns)
    pd.testing.assert_frame_equal(frame, old)


def test_unselected_extra_asset_does_not_count_against_downstream_budget():
    frame = source(4, 257)
    assert check(frame, list(frame.columns[:256])) == list(frame.columns[:256])


def test_required_three_real_one_step_returns_still_denied():
    frame = source(3, 2)
    with pytest.raises(ValueError, match='three observed one-session returns'):
        check(frame)
