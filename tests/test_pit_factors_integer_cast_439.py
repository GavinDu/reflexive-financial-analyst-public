"""Frozen PCA source return integers cannot silently collapse when converted to binary64."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.pit_factors import fit_frozen_latent_pca
from test_pit_factors_source_day_437 import panel, train


def input_with_ints(values, *, dtype="int64"):
    ts = pd.bdate_range("2026-11-02", periods=len(values), tz="UTC") + pd.Timedelta(hours=21)
    return pd.DataFrame({"GLD": np.asarray(values, dtype=dtype),
                         "SPY": np.arange(len(values), dtype="int64") * 3 + 1}, index=ts)


@pytest.mark.parametrize("values,dtype", [
    ([2**53+i for i in range(10)], "int64"),
    ([2**63-1-i for i in range(10)], "int64"),
    ([2**64-1-i for i in range(10)], "uint64"),
])
def test_integer_source_precision_loss_is_rejected_before_training(values, dtype):
    frame = input_with_ints(values, dtype=dtype)
    original = frame.copy(deep=True)
    with pytest.raises(ValueError, match="integer.*precision|lossy"):
        fit_frozen_latent_pca(frame, 1, decision_asof=frame.index[-1])
    pd.testing.assert_frame_equal(frame, original)


def test_frozen_transform_denies_lossy_integer_source_from_heldout():
    model = train(panel())
    ts = pd.bdate_range(start=model.last_train_bar + pd.Timedelta(days=1), periods=3, tz="UTC")
    future = pd.DataFrame({"GLD": np.array([2**53, 2**53+1, 2**53+2], dtype="int64"),
                           "SPY": np.array([1,2,3], dtype="int64")}, index=ts)
    with pytest.raises(ValueError, match="integer.*precision|lossy"):
        model.transform_future(future)


def test_exactly_representable_large_integer_returns_remain_eligible():
    source = input_with_ints([2**53+2*i for i in range(10)])
    m = fit_frozen_latent_pca(source, 1, decision_asof=source.index[-1])
    assert m.n_train_sessions == len(source)
    assert m.source_first_known_attested is False
    assert m.broker_execution_allowed is False


def test_regular_float_return_training_and_future_remain_unchanged():
    model = train(panel())
    assert model.n_train_sessions == 12
    assert model.training_digest_sha256 == train(panel()).training_digest_sha256
