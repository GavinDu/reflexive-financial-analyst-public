"""Immutable, preregistered trial-family manifests for OOS research.

The manifest proves internal consistency and chronology of the declared trial
family. It does not independently prove that no undeclared experiments were
run or that a holdout was never viewed; those require external governance.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

_HASH = re.compile(r"[a-f0-9]{64}")


def _clock(value: str, field: str) -> datetime:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a timezone-aware ISO timestamp")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"invalid {field}") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"{field} must be timezone-aware")
    return parsed


def _digest(value: object) -> str:
    raw = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class TrialRegistration(BaseModel):
    """One uniquely identified research trial registered before holdout access."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    trial_id: str = Field(min_length=1, max_length=160)
    parameter_sha256: str
    source_panel_sha256: str
    registered_at: str

    @model_validator(mode="after")
    def validate_registration(self):
        if not self.trial_id.strip():
            raise ValueError("trial identifier cannot be blank")
        if not _HASH.fullmatch(self.parameter_sha256):
            raise ValueError("invalid trial parameter SHA-256")
        if not _HASH.fullmatch(self.source_panel_sha256):
            raise ValueError("invalid trial source-panel SHA-256")
        _clock(self.registered_at, "trial registration time")
        return self


class TrialFamilyManifest(BaseModel):
    """Frozen declaration of the complete claimed hypothesis-search family."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    schema_version: Literal["rfa/trial-family-manifest/1"] = (
        "rfa/trial-family-manifest/1"
    )
    family_id: str = Field(min_length=1, max_length=160)
    hypothesis_family: str = Field(min_length=1, max_length=240)
    primary_metric: str = Field(min_length=1, max_length=120)
    source_panel_sha256: str
    registered_at: str
    first_holdout_access_at: str
    trials: tuple[TrialRegistration, ...] = Field(min_length=1, max_length=10000)
    manifest_sha256: str

    @model_validator(mode="after")
    def validate_family(self):
        if not self.family_id.strip() or not self.hypothesis_family.strip():
            raise ValueError("trial family identity cannot be blank")
        if not self.primary_metric.strip():
            raise ValueError("trial family primary metric cannot be blank")
        if not _HASH.fullmatch(self.source_panel_sha256):
            raise ValueError("invalid trial-family source-panel SHA-256")
        registered = _clock(self.registered_at, "trial-family registration time")
        holdout = _clock(self.first_holdout_access_at, "first holdout access time")
        if registered > holdout:
            raise ValueError("trial family must be registered before holdout access")
        ids = [trial.trial_id for trial in self.trials]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate trial identifier in declared family")
        for trial in self.trials:
            if trial.source_panel_sha256 != self.source_panel_sha256:
                raise ValueError("trial source panel differs from family manifest")
            if _clock(trial.registered_at, "trial registration time") > registered:
                raise ValueError("trial registered after its family manifest was frozen")
        if not _HASH.fullmatch(self.manifest_sha256):
            raise ValueError("invalid trial-family manifest SHA-256")
        return self


def make_trial_family_manifest(
    *,
    family_id: str,
    hypothesis_family: str,
    primary_metric: str,
    source_panel_sha256: str,
    registered_at: str,
    first_holdout_access_at: str,
    trials: list[TrialRegistration | dict],
) -> TrialFamilyManifest:
    """Create a deterministic manifest over every declared trial registration."""
    if not isinstance(trials, list):
        raise TypeError("trial registrations must be supplied as a list")
    frozen_trials = tuple(
        TrialRegistration.model_validate(
            trial.model_dump() if isinstance(trial, TrialRegistration) else trial
        )
        for trial in trials
    )
    payload = {
        "schema_version": "rfa/trial-family-manifest/1",
        "family_id": family_id,
        "hypothesis_family": hypothesis_family,
        "primary_metric": primary_metric,
        "source_panel_sha256": source_panel_sha256,
        "registered_at": registered_at,
        "first_holdout_access_at": first_holdout_access_at,
        "trials": [trial.model_dump(mode="json") for trial in frozen_trials],
    }
    return TrialFamilyManifest(
        **{**payload, "trials": frozen_trials},
        manifest_sha256=_digest(payload),
    )


def verify_trial_family_manifest(manifest: TrialFamilyManifest) -> None:
    """Verify typed fields, chronology, family membership and content digest."""
    if not isinstance(manifest, TrialFamilyManifest):
        raise TypeError("validated trial-family manifest required")
    payload = manifest.model_dump(mode="json", exclude={"manifest_sha256"})
    if _digest(payload) != manifest.manifest_sha256:
        raise ValueError("trial-family manifest checksum mismatch")
    TrialFamilyManifest.model_validate(manifest.model_dump())
