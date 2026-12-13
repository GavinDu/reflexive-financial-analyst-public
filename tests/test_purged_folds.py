"""Purge, embargo and insufficient-history regression tests."""
import itertools

import pytest

from reflexive.research.purged_folds import purged_folds


def test_21_session_labels_never_overlap_test():
    folds = purged_folds(n_sessions=300, train_sessions=100,
                         test_sessions=21, label_horizon=21,
                         embargo_sessions=5)
    assert len(folds) > 1
    for fold in folds:
        assert fold.train_end + 21 + 5 == fold.test_start
        assert fold.test_end <= 300
    assert all(a.test_end == b.test_start for a, b in itertools.pairwise(folds))


@pytest.mark.parametrize("args", [
    {"n_sessions": 100, "train_sessions": 100, "test_sessions": 21, "label_horizon": 21},
    {"n_sessions": 300, "train_sessions": 100, "test_sessions": 21, "label_horizon": 0},
    {"n_sessions": 300, "train_sessions": 100, "test_sessions": 21, "label_horizon": 21,
         "embargo_sessions": -1},
])
def test_bad_or_insufficient_fold_spec_rejected(args):
    with pytest.raises(ValueError):
        purged_folds(**args)
