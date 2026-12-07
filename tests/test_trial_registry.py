from __future__ import annotations

from hashlib import sha256

import pytest
from pydantic import ValidationError

from reflexive.research.trial_registry import (
    TrialFamilyManifest,
    TrialRegistration,
    make_trial_family_manifest,
    verify_trial_family_manifest,
)

_PANEL = sha256(b"registered source panel").hexdigest()


def _trials(n=3):
    return [
        TrialRegistration(
            trial_id=f"candidate-{i}",
            parameter_sha256=sha256(f"parameters-{i}".encode()).hexdigest(),
            source_panel_sha256=_PANEL,
            registered_at="2026-01-01T12:00:00Z",
        )
        for i in range(n)
    ]


def _manifest(**changes):
    values = {
        "family_id": "momentum-family-2026q1",
        "hypothesis_family": "cross-asset momentum",
        "primary_metric": "net_21_session_return",
        "source_panel_sha256": _PANEL,
        "registered_at": "2026-01-02T12:00:00Z",
        "first_holdout_access_at": "2026-01-05T12:00:00Z",
        "trials": _trials(),
    }
    values.update(changes)
    return make_trial_family_manifest(**values)


def test_trial_family_manifest_is_deterministic_and_verifiable():
    first = _manifest()
    second = _manifest()
    assert first == second
    assert first.manifest_sha256 == second.manifest_sha256
    assert len(first.trials) == 3
    verify_trial_family_manifest(first)


def test_trial_family_manifest_binds_every_registered_trial():
    first = _manifest()
    changed = _manifest(trials=_trials(2))
    assert first.manifest_sha256 != changed.manifest_sha256


def test_trial_family_rejects_duplicate_ids_and_unregistered_late_trials():
    trials = _trials()
    trials[1] = trials[0]
    with pytest.raises(ValueError, match="duplicate trial identifier"):
        _manifest(trials=trials)

    late = _trials()
    late[0] = late[0].model_copy(
        update={"registered_at": "2026-01-03T00:00:00Z"}
    )
    with pytest.raises(ValueError, match="registered after"):
        _manifest(trials=late)


def test_trial_family_must_be_frozen_before_first_holdout_access():
    with pytest.raises(ValueError, match="before holdout access"):
        _manifest(first_holdout_access_at="2026-01-02T11:59:59Z")


def test_trial_family_rejects_mixed_source_panels_and_invalid_digest():
    trials = _trials()
    trials[0] = trials[0].model_copy(update={"source_panel_sha256": "b" * 64})
    with pytest.raises(ValueError, match="source panel differs"):
        _manifest(trials=trials)

    manifest = _manifest()
    tampered = manifest.model_copy(update={"hypothesis_family": "changed family"})
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_trial_family_manifest(tampered)


def test_trial_registration_rejects_invalid_hash_and_naive_clock():
    with pytest.raises(ValidationError):
        TrialRegistration(
            trial_id="bad",
            parameter_sha256="not-a-hash",
            source_panel_sha256=_PANEL,
            registered_at="2026-01-01T12:00:00Z",
        )
    with pytest.raises(ValueError, match="timezone-aware"):
        _manifest(registered_at="2026-01-02T12:00:00")


def test_manifest_revalidates_trial_model_copies_that_bypass_pydantic_validation():
    forged = _trials()
    forged[0] = forged[0].model_copy(update={"parameter_sha256": "not-a-hash"})
    with pytest.raises(ValidationError):
        _manifest(trials=forged)
