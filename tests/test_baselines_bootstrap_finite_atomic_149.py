"""#149: baseline OOS paired-bootstrap must not select away invalid folds."""

from __future__ import annotations

import numpy as np
import pytest

from reflexive.research.baselines import paired_block_bootstrap


def test_legitimate_deterministic_seeded_better_worse_inconclusive():
    positive = np.full(64, 0.002)
    a = paired_block_bootstrap(positive, seed=149)
    b = paired_block_bootstrap(positive.copy(), seed=149)
    assert a == b
    assert a["verdict"] == "BETTER"
    assert paired_block_bootstrap(-positive, seed=149)["verdict"] == "WORSE"
    assert paired_block_bootstrap(np.zeros(64), seed=149)["verdict"] == "INCONCLUSIVE"
    few = paired_block_bootstrap(np.array([0.01, -0.01]), seed=149)
    assert few["verdict"].startswith("INCONCLUSIVE")
    assert few["n_folds"] == 2


@pytest.mark.parametrize(
    "bad",
    [
        [0.01] * 30 + [float("nan")] + [0.01] * 29,
        [0.01] * 30 + [float("inf")] + [0.01] * 29,
        [0.01] * 30 + [-float("inf")] + [0.01] * 29,
        np.array([".01"] * 60),
        np.array([True] * 60),
        np.array([0.01] * 60, dtype=object),
        [[0.01, 0.03] for _ in range(60)],
        [float("nan")],
        np.array([False, True]),
    ],
)
def test_contaminated_or_coerced_paired_folds_rejected_not_filtered(bad):
    with pytest.raises(ValueError, match="finite typed numerical evidence"):
        paired_block_bootstrap(bad)


@pytest.mark.parametrize(
    "options",
    [
        {"block": 0},
        {"block": -1},
        {"block": 101},
        {"block": True},
        {"block": 1.5},
        {"block": "4"},
        {"block": 70},
        {"n_boot": 0},
        {"n_boot": -1},
        {"n_boot": True},
        {"n_boot": "2000"},
        {"n_boot": 100_001},
        {"seed": -1},
        {"seed": True},
        {"seed": "1"},
        {"seed": 2**32},
        {"seed": 0.5},
    ],
)
def test_invalid_compute_and_seed_contract_rejected(options):
    expected = (
        "bounded fold/work budget"
        if options.get("block", 4) == 70
        else "invalid paired bootstrap compute controls"
    )
    with pytest.raises(ValueError, match=expected):
        paired_block_bootstrap(np.full(64, 0.01), **options)


def test_work_budget_denies_before_any_bootstrap_rng(monkeypatch):
    monkeypatch.setattr(
        np.random,
        "default_rng",
        lambda seed: (_ for _ in ()).throw(
            AssertionError("unbounded bootstrap should not run")
        ),
    )
    with pytest.raises(ValueError, match="bounded fold/work budget"):
        paired_block_bootstrap(np.ones(10_001), n_boot=2_000, block=4)


def test_zero_or_one_valid_fold_still_inconclusive_not_approval():
    assert paired_block_bootstrap(np.array([]))["verdict"].startswith("INCONCLUSIVE")
    assert paired_block_bootstrap(np.array([0.01]))["verdict"].startswith(
        "INCONCLUSIVE"
    )
