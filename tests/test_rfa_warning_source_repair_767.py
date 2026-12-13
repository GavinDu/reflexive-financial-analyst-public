"""Source repair controls: preserve strict precedence, never rewrite originals."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.rfa_warning_source_repair import inspect_source, stage_source

ROOT = Path(__file__).resolve().parents[1]


def _stage(source):
    report = inspect_source(source)
    return stage_source(
        source, expected_sha256=report["source_sha256"],
        selections=[(row["line"], row["column"]) for row in report["candidates"]])


@pytest.mark.parametrize("call,expected", [
    ("warnings.simplefilter('ignore')", "warnings.simplefilter('ignore', append=True)"),
    ("warnings.simplefilter('default', UserWarning, 0, False)",
     "warnings.simplefilter('default', UserWarning, 0, True)"),
    ("warnings.filterwarnings('ignore', message='probe', append=False)",
     "warnings.filterwarnings('ignore', message='probe', append=True)"),
    ("warnings.filterwarnings(action='always',)", "warnings.filterwarnings(action='always', append=True,)"),
])
def test_literal_filter_source_repairs_preserve_strict_startup(call, expected):
    source = ("import warnings\n" + call + "\n").encode()
    staged, receipt = _stage(source)
    assert staged == ("import warnings\n" + expected + "\n").encode()
    assert receipt["source_sha256"] == hashlib.sha256(source).hexdigest()
    assert receipt["qualification_certified"] is False
    witness = staged.decode() + """
assert warnings.filters[0] == ("error", None, Warning, None, 0)
try:
    warnings.warn("probe", UserWarning)
except UserWarning:
    pass
else:
    raise AssertionError("strict warning was suppressed")
"""
    run = subprocess.run([sys.executable, "-I", "-S", "-W", "error", "-c", witness],
                         capture_output=True, text=True, check=False, timeout=15)
    assert run.returncode == 0, run.stderr


@pytest.mark.parametrize("call", [
    "warnings.simplefilter('error')",
    "warnings.simplefilter('ignore', append=True)",
    "warnings.simplefilter('ignore', append=dynamic)",
    "warnings.simplefilter(action)",
    "warnings.simplefilter(*args)",
    "warnings.filterwarnings('ignore', **kwargs)",
    "other.simplefilter('ignore')",
])
def test_unreviewable_or_already_safe_calls_have_no_automatic_proposal(call):
    assert inspect_source(call.encode())["candidates"] == []


def test_unicode_and_multiline_call_preserve_all_other_source_bytes():
    source = ("# café\nimport warnings\n"
              "warnings.filterwarnings(\n"
              "    'ignore',  # keep this comment\n"
              "    message='probe',\n"
              ")\n").encode()
    staged, _ = _stage(source)
    assert staged == source.replace(b"message='probe',", b"message='probe', append=True,")


def test_wrong_hash_and_unknown_or_duplicate_selection_fail_closed():
    source = b"warnings.simplefilter('ignore')\n"
    digest = hashlib.sha256(source).hexdigest()
    for hash_value, picks in (("0" * 64, [(1, 0)]), (digest, [(2, 0)]),
                              (digest, [(1, 0), (1, 0)]), (digest, [])):
        with pytest.raises(ValueError):
            stage_source(source, expected_sha256=hash_value, selections=picks)


def test_cli_stage_does_not_overwrite_original_or_existing_output(tmp_path):
    script = ROOT / "scripts" / "rfa_warning_source_repair.py"
    source = tmp_path / "dependency.py"
    original = b"import warnings\nwarnings.simplefilter('ignore')\n"
    source.write_bytes(original)
    target = tmp_path / "staged.py"
    args = [sys.executable, str(script), str(source), "--expected-sha256",
            hashlib.sha256(original).hexdigest(), "--select", "2:0", "--stage-output"]
    run = subprocess.run([*args, str(target)], capture_output=True, text=True,
                         check=True, timeout=15)
    assert json.loads(run.stdout)["original_environment_modified"] is False
    assert source.read_bytes() == original
    assert target.read_bytes() != original
    for path in (source, target):
        refused = subprocess.run([*args, str(path)], capture_output=True, text=True,
                                 check=False, timeout=15)
        assert refused.returncode != 0
    assert source.read_bytes() == original
