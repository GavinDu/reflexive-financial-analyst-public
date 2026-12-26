"""The parts of scripts/ci/lean_rules.py that run without Lean."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from reflexive.research.hypothesis_registry import FrozenCohort

ROOT = Path(__file__).resolve().parents[1]


def _load():
    path = ROOT / "scripts/ci/lean_rules.py"
    spec = importlib.util.spec_from_file_location("lean_rules", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


lean_rules = _load()


def test_every_frozen_cohort_is_read_and_proved_sound(tmp_path):
    assert lean_rules.cohort_problems() == []
    folder = tmp_path / "later"
    folder.mkdir()
    (folder / "frozen_cohort.json").write_text("{}")
    path = "research/hypotheses/later/frozen_cohort.json"
    cohorts = tmp_path / "Cohorts.lean"

    cohorts.write_text("")
    assert "not read" in lean_rules.cohort_problems(tmp_path, tmp_path)[0]
    cohorts.write_text(f'cohort later from "{path}"\n')
    assert "not proved sound" in lean_rules.cohort_problems(tmp_path, tmp_path)[0]
    cohorts.write_text(
        f'cohort later from "{path}"\n'
        "theorem later_is_sound : Sound later [] := by constructor <;> decide +kernel\n"
    )
    assert lean_rules.cohort_problems(tmp_path, tmp_path) == []


def test_every_lean_file_is_built():
    names = {p.stem for p in lean_rules.LEAN_DIR.glob("*.lean")}
    assert names == {*lean_rules.FILES, "Compare"}


def test_the_made_up_cohort_is_valid_here_too():
    doc = json.loads((ROOT / lean_rules.EXAMPLE).read_text())
    frozen = FrozenCohort.model_validate(doc)
    assert [h.resolution.for_period for h in frozen.cohort.hypotheses] == [
        "2027-03-31",
        "2027-06-30",
    ]


@pytest.mark.parametrize("label", lean_rules.PLANTED)
def test_each_planted_mistake_changes_an_answer(label):
    cases = lean_rules.settle_cases()
    right = lean_rules.python_settles(lean_rules.registry(), cases)
    wrong = lean_rules.python_settles(
        lean_rules.registry(lean_rules.PLANTED[label]), cases
    )
    assert lean_rules.differences(right, wrong) > 0
