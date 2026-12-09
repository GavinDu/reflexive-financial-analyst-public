"""Isolated warning diagnostics: do not mutate the pytest process's filters."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "scripts" / "rfa_warning_policy_audit.py"
PROBE = ROOT / "scripts" / "rfa_warning_instruction_probe.py"

DRIVER = """
import subprocess
import sys
import types
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(sys.argv[1]).parent))
import rfa_warning_policy_audit as audit

behavior = sys.argv[2]
if behavior == 'startup':
    warnings.simplefilter('ignore', UserWarning)
if behavior in ('probe-clean', 'probe-suppressed'):
    for module, name in (('urllib3.exceptions', 'DependencyWarning'),
                         ('numba.core.errors', 'NumbaExperimentalFeatureWarning'),
                         ('torch.jit._trace', 'TracerWarning')):
        dependency = types.ModuleType(module)
        setattr(dependency, name, type(name, (Warning,), {}))
        sys.modules[module] = dependency
    if behavior == 'probe-suppressed':
        warnings.filterwarnings('ignore', message='numpy.dtype size changed')


def fake_import(name):
    if behavior == 'item':
        previous = warnings.filters[0]
        warnings.filters[0] = ('ignore', None, UserWarning, None, 0)
        warnings.filters[0] = previous
    elif behavior == 'slice':
        previous = warnings.filters[:1]
        warnings.filters[:1] = [('ignore', None, UserWarning, None, 0)]
        warnings.filters[:1] = previous
    elif behavior == 'child':
        subprocess.run([sys.executable, '-I', '-S', '-W', 'error', '-c',
                        'import warnings; warnings.simplefilter("ignore"); '
                        'warnings.warn("child suppression", UserWarning)'], check=True)
    return None


audit.DEPENDENCIES = ('synthetic_dependency',)
audit.importlib.import_module = fake_import
sys.argv = [sys.argv[1], '--imports-only', '--report', sys.argv[3], *sys.argv[4:]]
raise SystemExit(audit.main())
"""


def _run_audit(tmp_path, behavior, *, instruction=True, dependency_probes=False):
    report = tmp_path / "audit.json"
    flags = ["--instruction-monitor"] if instruction else []
    if dependency_probes:
        flags.append("--dependency-probes")
    process = subprocess.run(
        [sys.executable, "-S", "-W", "error", "-c", DRIVER,
         str(AUDIT), behavior, str(report), *flags],
        cwd=ROOT, check=False, capture_output=True, text=True, timeout=30,
    )
    assert report.is_file(), process.stderr
    return process.returncode, json.loads(report.read_text(encoding="utf-8"))


def test_instruction_audit_clean_control(tmp_path):
    code, report = _run_audit(tmp_path, "clean")
    assert code == 0
    assert report["controls"]["startup_filters_preserved"] is True
    assert report["instruction_monitor_requested"] is True
    assert report["instruction_monitor"]["observed_policy_clean"] is True
    assert report["observed_policy_clean"] is True
    assert report["qualification_certified"] is False


@pytest.mark.parametrize("behavior", ["item", "slice"])
def test_instruction_audit_detects_transient_filter_mutation(tmp_path, behavior):
    code, report = _run_audit(tmp_path, behavior)
    assert code == 1
    assert report["instruction_monitor"]["unsafe_instructions"] > 0
    assert report["imports"]["initial_filters"] == report["imports"]["final_filters"]
    assert report["observed_policy_clean"] is False
    assert report["qualification_certified"] is False


def test_self_check_does_not_repair_startup_filters(tmp_path):
    code, report = _run_audit(tmp_path, "startup")
    assert code == 1
    assert report["startup"]["error_first"] is False
    assert report["controls"]["startup_filters_preserved"] is True
    assert report["startup"]["filters"] == report["imports"]["initial_filters"]
    assert report["startup"]["filters"] == report["imports"]["final_filters"]
    assert report["observed_policy_clean"] is False


def test_unverified_child_launch_blocks_observed_clean(tmp_path):
    code, report = _run_audit(tmp_path, "child")
    assert code == 1
    assert report["imports"]["external_process_events"] >= 1
    assert report["observed_policy_clean"] is False
    assert report["qualification_certified"] is False


def test_legacy_profile_mode_labels_absent_instruction_coverage(tmp_path):
    code, report = _run_audit(tmp_path, "clean", instruction=False)
    assert code == 0
    assert report["instruction_monitor_requested"] is False
    assert report["instruction_monitor"] is None
    assert report["qualification_certified"] is False


def test_separate_instruction_and_child_controls():
    process = subprocess.run(
        [sys.executable, "-I", "-S", "-W", "error", str(PROBE)],
        cwd=ROOT, check=True, capture_output=True, text=True, timeout=30,
    )
    result = json.loads(process.stdout)
    assert result["controls_passed"] is True
    assert result["monitor_disable_detected"] is True
    assert result["child_controls"]["strict"]["exit_code"] == 0
    assert result["child_controls"]["suppressed"]["exit_code"] == 1
    assert result["qualification_certified"] is False


@pytest.mark.parametrize("behavior,code,raised,unavailable,suppressed", [
    ("probe-clean", 0, 8, 0, 0),
    ("probe-suppressed", 1, 7, 0, 1),
    ("clean", 1, 5, 3, 0),
])
def test_dependency_witnesses_fail_closed(tmp_path, behavior, code, raised,
                                         unavailable, suppressed):
    actual, report = _run_audit(tmp_path, behavior, dependency_probes=True)
    assert actual == code
    witnesses = report["dependency_probes"]
    assert witnesses["expected_count"] == 8
    assert witnesses["raised_count"] == raised
    assert witnesses["unavailable_count"] == unavailable
    assert witnesses["suppressed_count"] == suppressed
    assert witnesses["filters_preserved"] is True
    assert report["observed_policy_clean"] is (code == 0)
    assert report["qualification_certified"] is False
