"""Release metadata must agree with the single CPython 3.13.5 test runtime."""
from __future__ import annotations

import sys
import tomllib
from pathlib import Path

import pytest
from packaging.specifiers import SpecifierSet

ROOT = Path(__file__).resolve().parents[1]


def test_runtime_is_exact_cpython3135():
    assert sys.implementation.name == "cpython"
    assert sys.version_info[:3] == (3, 13, 5)


def test_python_version_file_is_exact():
    assert (ROOT / ".python-version").read_bytes() == b"3.13.5\n"


def _python_requirement():
    with (ROOT / "pyproject.toml").open("rb") as stream:
        return tomllib.load(stream)["project"]["requires-python"]


def test_package_metadata_is_exact():
    assert _python_requirement() == "==3.13.5"


@pytest.mark.parametrize(
    ("version", "admitted"),
    [
        ("3.12.12", False),
        ("3.13.0", False),
        ("3.13.4", False),
        ("3.13.5", True),
        ("3.13.6", False),
        ("3.14.0", False),
        ("3.13.5rc1", False),
    ],
)
def test_package_python_admission(version, admitted):
    assert SpecifierSet(_python_requirement()).contains(version) is admitted
