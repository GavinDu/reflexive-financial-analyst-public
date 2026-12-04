"""Prevent recurrence of the missing Torch runtime setuptools dependency."""
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_setuptools_runtime_pin_is_explicit():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "setuptools==80.9.0" in project["project"]["dependencies"]


def test_setuptools_requirements_pin_matches_runtime_manifest():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    pins = [line for line in requirements if line.startswith("setuptools")]
    assert pins == ["setuptools==80.9.0"]
    assert pins[0] in project["project"]["dependencies"]
