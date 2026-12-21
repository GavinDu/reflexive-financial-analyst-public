"""The frozen pb-2027.1 public-belief cohort loads and matches its digest (#107)."""

from __future__ import annotations

import json
from pathlib import Path

from reflexive.research.hypothesis_registry import FrozenCohort

COHORT = Path(__file__).resolve().parents[1] / "research/hypotheses/pb-2027.1"


def _load() -> FrozenCohort:
    return FrozenCohort.model_validate(
        json.loads((COHORT / "frozen_cohort.json").read_text())
    )


def test_cohort_matches_recorded_digest():
    frozen = _load()
    frozen.verify((COHORT / "frozen_cohort.sha256").read_text().strip())


def test_cohort_shape():
    frozen = _load()
    hs = frozen.cohort.hypotheses
    assert frozen.cohort.protocol_version == "pb-2027.1"
    assert len(hs) == 24
    assert frozen.reviewer == "gavin"
    assert all(h.owner != frozen.reviewer for h in hs)
