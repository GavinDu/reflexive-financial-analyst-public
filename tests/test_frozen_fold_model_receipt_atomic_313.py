"""#313: audited frozen folds require a reproducible, chronologically aligned PCA basis.

Source-matched scorer calls with strict synthetic fold objects, not a native
broker backtest or original market first-known receipt.
"""
from __future__ import annotations

import json
import sys

import pandas as pd
import pytest
from test_frozen_walkforward_routing_atomic_290 import _inject, _prices
from test_hidden_oos_replay_atomic_309 import create as replay_create

from reflexive.research.hidden.walkforward import walk_forward_event_score


def _score(prices, *, audit):
    return walk_forward_event_score(
        prices, "GLD", horizon=5, step=63, n_factors=1,
        min_assets=3, min_events=8, factor_basis="train_frozen",
        fold_audit=audit,
    )


def test_actual_audited_fold_exposes_its_mature_train_and_heldout_identity(monkeypatch):
    _inject(monkeypatch)
    prices = _prices(410)
    original = prices.copy(deep=True)
    audit = []
    result = _score(prices, audit=audit)
    assert result.empty
    assert [v["status"] for v in audit] == [
        "insufficient_history", "insufficient_mature_events",
        "insufficient_mature_events",
    ]
    assert "fold_training_sha256" not in audit[0]
    for index, record in [(320, audit[1]), (383, audit[2])]:
        assert record["fold_model_schema"] == "rfa/frozen-latent-pca/1"
        assert record["fold_train_end"] == prices.index[index - 5].isoformat()
        assert record["fold_heldout_start"] == prices.index[index - 4].isoformat()
        assert record["fold_heldout_end"] == prices.index[index].isoformat()
        assert record["fold_model_assets"] == ["GLD", "VOO", "TLT"]
        assert record["fold_factor_columns"] == ["LF1"]
        assert record["fold_basis_comparable_across_folds"] is False
        assert len(record["fold_training_sha256"]) == 64
        assert all(c in "0123456789abcdef" for c in record["fold_training_sha256"])
    assert audit[1]["fold_training_sha256"] != audit[2]["fold_training_sha256"]
    assert json.loads(json.dumps(audit)) == audit
    pd.testing.assert_frame_equal(prices, original)


def test_future_source_edit_preserves_prior_model_digest_but_changes_later(monkeypatch):
    _inject(monkeypatch)
    original = _prices(410)
    changed = original.copy(deep=True)
    changed.loc[changed.index[350]:, "GLD"] *= 1.17
    a, b = [], []
    _score(original, audit=a)
    _score(changed, audit=b)
    assert [r["decision_date"] for r in a] == [r["decision_date"] for r in b]
    assert a[1]["fold_training_sha256"] == b[1]["fold_training_sha256"]
    assert a[2]["fold_training_sha256"] != b[2]["fold_training_sha256"]


@pytest.mark.parametrize("tamper", [
    "wrong_digest", "wrong_train_end", "wrong_decision", "reordered_assets",
    "wrong_train_scores", "wrong_heldout_values", "wrong_factor_label",
    "forged_provider_attestation", "bad_model_shape", "wrong_schema",
    "wrong_means", "wrong_factor_scale", "wrong_projected_training",
])
def test_frozen_fold_identity_tampering_denied_before_event_research(monkeypatch, tamper):
    _inject(monkeypatch)
    frozen_module = sys.modules["reflexive.research.hidden.fold_factors"]
    event_module = sys.modules["reflexive.research.hidden.events"]
    original_fit = frozen_module.fit_frozen_asof_fold
    reached_event = []
    event_module.make_events = lambda *args: reached_event.append(True) or []

    def tampered(*args, **kwargs):
        fold = original_fit(*args, **kwargs)
        if tamper == "wrong_digest":
            fold.model.training_digest_sha256 = "0" * 64
        elif tamper == "wrong_train_end":
            fold.model.last_train_bar = fold.decision_asof
        elif tamper == "wrong_decision":
            fold.decision_asof = fold.last_label_mature_train_bar
        elif tamper == "reordered_assets":
            fold.model.assets = tuple(reversed(fold.model.assets))
        elif tamper == "wrong_train_scores":
            fold.train_scores = fold.train_scores.iloc[::-1].copy()
        elif tamper == "wrong_heldout_values":
            fold.heldout_scores.iloc[0, 0] += 20.0
        elif tamper == "wrong_factor_label":
            fold.scores = fold.scores.rename(columns={"LF1": "LF_BAD"})
        elif tamper == "forged_provider_attestation":
            fold.original_source_first_known_attested = True
        elif tamper == "bad_model_shape":
            fold.model.components = ((1.0, 0.0),)  # three source assets
        elif tamper == "wrong_schema":
            fold.schema = "not-the-frozen-fold-v1"
        elif tamper == "wrong_means":
            fold.model.means = (0.1,) + fold.model.means[1:]
        elif tamper == "wrong_factor_scale":
            fold.model.factor_scales = (2.0,)
        elif tamper == "wrong_projected_training":
            # Both score partitions and the concatenated value now agree,
            # but no longer arise from the model's frozen loadings.
            fold.train_scores.iloc[0, 0] += 0.5
            fold.scores.iloc[0, 0] += 0.5
        return fold

    frozen_module.fit_frozen_asof_fold = tampered
    audit = []
    with pytest.raises(ValueError, match="audited frozen fold (model/source identity|score index/basis|model parameter basis|projected scores) mismatch"):
        _score(_prices(), audit=audit)
    assert [r["status"] for r in audit] == ["insufficient_history", "scheduled_unresolved"]
    assert reached_event == []
    assert "fold_training_sha256" not in audit[-1]


def test_local_replay_refuses_forged_factor_training_digest_before_receipt(monkeypatch, tmp_path):
    _inject(monkeypatch)
    frozen_module = sys.modules["reflexive.research.hidden.fold_factors"]
    original_fit = frozen_module.fit_frozen_asof_fold

    def bogus(*args, **kwargs):
        fold = original_fit(*args, **kwargs)
        fold.model.training_digest_sha256 = "f" * 64
        return fold

    frozen_module.fit_frozen_asof_fold = bogus
    with pytest.raises(ValueError, match="audited frozen fold model/source identity mismatch"):
        replay_create(tmp_path, _prices())
    assert not (tmp_path / "manifests").exists()


def test_unaudited_score_output_remains_compatible_with_original_research_mode(monkeypatch):
    _inject(monkeypatch)
    out = walk_forward_event_score(
        _prices(), "GLD", horizon=5, step=63, n_factors=1,
        min_assets=3, min_events=8, factor_basis="train_frozen",
    )
    assert out.empty
    assert list(out.columns) == ["date", "ll_cond", "ll_uncond", "ll_gain", "n_events", "ess"]


@pytest.mark.parametrize("tamper_second_factor", [False, True])
def test_two_factor_audit_uses_same_source_basis_for_both_coordinates(monkeypatch, tamper_second_factor):
    """K=2 proof: LF2 cannot be silently swapped or altered after PCA fitting."""
    from hashlib import sha256
    from types import SimpleNamespace

    import numpy as np

    _inject(monkeypatch)
    fold_module = sys.modules["reflexive.research.hidden.fold_factors"]

    def two_factor_project(r, *, decision_asof, n_factors, label_horizon_sessions):
        assert n_factors == 2 and label_horizon_sessions == 5
        train = r.iloc[:-5]
        scores = pd.DataFrame({"LF1": r.iloc[:, 0].to_numpy(dtype=float),
                               "LF2": r.iloc[:, 1].to_numpy(dtype=float)}, index=r.index)
        train_scores = scores.iloc[:-5].copy()
        heldout_scores = scores.iloc[-5:].copy()
        if tamper_second_factor:
            # Consistent partition concatenation but FALSE frozen LF2 value.
            heldout_scores.iloc[0, 1] += 0.2
            scores.iloc[-5, 1] += 0.2
        header = json.dumps({
            "schema": "rfa/frozen-latent-pca/1", "assets": list(r.columns),
            "cutoff": train.index[-1].tz_convert("UTC").isoformat(),
            "sessions": train.index.tz_convert("UTC").map(lambda stamp: stamp.value).tolist(),
            "n_factors": n_factors,
        }, sort_keys=True, separators=(",", ":"))
        digest = sha256(header.encode("utf-8") + b"\x00" +
                        np.ascontiguousarray(train.to_numpy(dtype="<f8")).tobytes()).hexdigest()
        model = SimpleNamespace(
            schema="rfa/frozen-latent-pca/1", training_digest_sha256=digest,
            assets=tuple(r.columns), n_train_sessions=len(train),
            training_cutoff=train.index[-1], last_train_bar=train.index[-1],
            components=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
            means=(0.0, 0.0, 0.0), asset_scales=(1.0, 1.0, 1.0),
            factor_scales=(1.0, 1.0),
            source_first_known_attested=False, broker_execution_allowed=False,
        )
        return SimpleNamespace(
            schema="rfa/frozen-fold-projection/1", model=model,
            scores=scores, train_scores=train_scores, heldout_scores=heldout_scores,
            decision_asof=decision_asof,
            last_label_mature_train_bar=train.index[-1],
            label_horizon_sessions=5,
            original_source_first_known_attested=False,
            broker_execution_allowed=False, promotion_authorized=False,
        )

    fold_module.fit_frozen_asof_fold = two_factor_project
    audit = []
    if tamper_second_factor:
        with pytest.raises(ValueError, match="audited frozen fold projected scores mismatch"):
            walk_forward_event_score(_prices(), "GLD", horizon=5, n_factors=2,
                                     min_assets=3, min_events=8,
                                     factor_basis="train_frozen", fold_audit=audit)
        assert audit[-1]["status"] == "scheduled_unresolved"
    else:
        result = walk_forward_event_score(_prices(), "GLD", horizon=5, n_factors=2,
                                          min_assets=3, min_events=8,
                                          factor_basis="train_frozen", fold_audit=audit)
        assert result.empty
        assert audit[-1]["fold_factor_columns"] == ["LF1", "LF2"]
        assert audit[-1]["fold_model_assets"] == ["GLD", "VOO", "TLT"]
        assert audit[-1]["fold_basis_comparable_across_folds"] is False
