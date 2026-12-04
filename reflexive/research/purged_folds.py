"""Purged chronological fold contract for overlapping forward labels.

Research-only. The caller must separately attest data provenance and costs.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Fold:
    train_start: int
    train_end: int
    test_start: int
    test_end: int


def purged_folds(*, n_sessions: int, train_sessions: int,
                 test_sessions: int, label_horizon: int,
                 embargo_sessions: int = 0) -> list[Fold]:
    """Half-open indices; training labels must end before test features begin.

    For a training decision at index i, a forward label uses observations
    through i + label_horizon. Thus train_end <= test_start - horizon.
    """
    params = (n_sessions, train_sessions, test_sessions,
              label_horizon, embargo_sessions)
    if (any(type(x) is not int for x in params)
            or n_sessions < 1 or train_sessions < 1 or test_sessions < 1
            or label_horizon < 1 or embargo_sessions < 0):
        raise ValueError("invalid fold specification")
    gap = label_horizon + embargo_sessions
    folds: list[Fold] = []
    test_start = train_sessions + gap
    while test_start + test_sessions <= n_sessions:
        train_end = test_start - gap
        train_start = train_end - train_sessions
        fold = Fold(train_start, train_end, test_start, test_start + test_sessions)
        if fold.train_end + label_horizon > fold.test_start:
            raise AssertionError("training labels leak into test")
        folds.append(fold)
        test_start += test_sessions
    if not folds:
        raise ValueError("insufficient sessions for a purged OOS fold")
    return folds
