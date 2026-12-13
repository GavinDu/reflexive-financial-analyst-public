"""#767: local fold evidence must bind exact UTC instants, not pandas units."""
import json
from hashlib import sha256

import numpy as np
import pandas as pd

from reflexive.research.hidden.fold_audit_seal import _source_sha
from reflexive.research.hidden.fold_factors import fit_frozen_asof_fold
from reflexive.research.hidden.walkforward import _frozen_fold_audit_identity


def _source():
    idx = pd.bdate_range("2025-01-02", periods=35, tz="UTC").as_unit("ns")
    rng = np.random.default_rng(767)
    return pd.DataFrame(rng.normal(0, .01, (len(idx), 3)), index=idx,
                        columns=["GLD", "VOO", "TLT"])


def _audit(source):
    fold = fit_frozen_asof_fold(source, decision_asof=source.index[-1],
                               n_factors=2, label_horizon_sessions=5)
    audit = _frozen_fold_audit_identity(
        fold, source, decision_asof=source.index[-1],
        assets=list(source.columns), n_factors=2, horizon=5)
    return fold, audit


def test_real_frozen_model_and_auditor_match_independent_ns_witness():
    source = _source()
    fold, audit = _audit(source)
    train = source.iloc[:-5]
    header = json.dumps({
        "schema": "rfa/frozen-latent-pca/1", "assets": list(train.columns),
        "cutoff": train.index[-1].isoformat(),
        "sessions": [stamp.value for stamp in train.index],
        "n_factors": 2,
    }, sort_keys=True, separators=(",", ":"))
    expected = sha256(header.encode("utf-8") + b"\x00" +
                      np.ascontiguousarray(train.to_numpy(dtype="<f8")).tobytes()).hexdigest()
    assert fold.model.training_digest_sha256 == expected
    assert audit["fold_training_sha256"] == expected
    assert fold.broker_execution_allowed is False


def test_equivalent_pandas_units_and_timezone_keep_same_training_identity():
    ns = _source()
    base, _ = _audit(ns)
    for unit in ("us", "ms", "s"):
        other = ns.copy()
        other.index = other.index.as_unit(unit).tz_convert("America/New_York")
        fold, audit = _audit(other)
        assert fold.model.training_digest_sha256 == base.model.training_digest_sha256
        assert audit["fold_training_sha256"] == base.model.training_digest_sha256
        np.testing.assert_array_equal(fold.scores.to_numpy(), base.scores.to_numpy())


def test_ns_source_seal_is_unit_invariant_but_not_instant_invariant():
    source = _source() + 100
    base = _source_sha(source)
    for unit in ("us", "ms", "s"):
        other = source.copy()
        other.index = other.index.as_unit(unit).tz_convert("America/New_York")
        assert _source_sha(other) == base
    shifted = source.copy()
    shifted.index = shifted.index + pd.Timedelta(1, unit="ns")
    assert _source_sha(shifted) != base


def test_one_ns_train_clock_mutation_changes_training_identity():
    source = _source()
    base, _ = _audit(source)
    shifted = source.copy()
    idx = list(shifted.index)
    idx[2] += pd.Timedelta(1, unit="ns")
    shifted.index = pd.DatetimeIndex(idx).as_unit("ns")
    changed, _ = _audit(shifted)
    assert changed.model.training_digest_sha256 != base.model.training_digest_sha256
