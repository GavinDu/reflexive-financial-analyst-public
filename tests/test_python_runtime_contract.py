"""Python 3.12 is the sole supported project interpreter/CI target."""
from pathlib import Path
import sys
import tomllib


ROOT = Path(__file__).resolve().parents[1]


def test_python312_only_runtime_contract():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert project["project"]["requires-python"] == ">=3.12,<3.13"
    assert "Programming Language :: Python :: 3.12" in project["project"]["classifiers"]
    assert sys.version_info[:2] == (3, 12)


def test_ci_does_not_implicitly_add_other_interpreters():
    workflow = (ROOT / ".github/workflows/tests.yml").read_text()
    assert 'python-version: "3.12"' in workflow
    assert "matrix:" not in workflow
    assert "python -m pytest -q" in workflow
    assert "sys.version_info[:2] == (3, 12)" in workflow
