"""Test attribution in an isolated strict interpreter, without real dependencies."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DRIVER = """
import json
import sys
import warnings

sys.path.insert(0, sys.argv[1])
from scripts.rfa_warning_filter_attribution import trace_imports

mode = sys.argv[2]
original = warnings.filters[:]


def importer(name):
    if mode == 'api':
        warnings.filterwarnings('ignore', message='attribution control')
    elif mode == 'transient':
        warnings.simplefilter('ignore', UserWarning)
        warnings.filters.pop(0)
    elif mode == 'item':
        warnings.filters[0] = ('ignore', None, UserWarning, None, 0)
    elif mode == 'error':
        warnings.simplefilter('ignore', UserWarning)
        raise ImportError('synthetic import failure')


receipt = {}
try:
    trace_imports(receipt, ('synthetic',), importer)
except ImportError:
    receipt['import_error_propagated'] = True
receipt['filters_unchanged'] = warnings.filters == original
print(json.dumps(receipt))
"""


def _run(mode):
    process = subprocess.run(
        [sys.executable, "-I", "-S", "-W", "error", "-c", DRIVER, str(ROOT), mode],
        check=True, capture_output=True, text=True, timeout=15,
    )
    return json.loads(process.stdout)


def test_clean_import_does_not_change_filters_or_certify_policy():
    report = _run("clean")
    assert report["complete"] is True
    assert report["filters_unchanged"] is True
    assert report["attribution"]["observed_changes"] == 0
    assert report["observed_policy_clean"] is True
    assert report["qualification_certified"] is False


@pytest.mark.parametrize("mode", ["api", "transient"])
def test_warning_api_mutation_has_actual_caller_attribution(mode):
    report = _run(mode)
    assert report["observed_policy_clean"] is False
    assert report["attribution"]["ever_observed_non_strict"] is True
    event = report["attribution"]["events"][0]
    assert event["stage"] == "synthetic"
    assert event["origin"]["function"] == "importer"
    assert event["origin"]["module"] == "__main__"
    assert event["before"] != event["after"]
    assert event["error_first_after"] is False
    assert report["filters_unchanged"] is (mode == "transient")


def test_direct_item_write_is_unattributed_boundary_not_guessed_caller():
    report = _run("item")
    assert report["observed_policy_clean"] is False
    event = report["attribution"]["events"][0]
    assert event["boundary"] == "import-boundary"
    assert event["origin"] is None
    assert report["attribution"]["unattributed_changes"] == 1


def test_import_failure_propagates_and_preserves_partial_evidence():
    report = _run("error")
    assert report["import_error_propagated"] is True
    assert report["complete"] is False
    assert report["observed_policy_clean"] is False
    assert report["attribution"]["events"][0]["origin"]["function"] == "importer"
