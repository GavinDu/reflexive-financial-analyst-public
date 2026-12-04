"""Batch 15J source alias and isolated import probe contracts."""
from __future__ import annotations

from scripts.rfa_dependency_cold_imports import probe_module
from scripts.rfa_warning_source_repair import inspect_source, stage_source


def test_scipy_style_direct_warning_alias_is_reviewable():
    source = (b"from warnings import catch_warnings, simplefilter as sf\n"
              b"with catch_warnings():\n    sf('ignore', UserWarning)\n")
    report = inspect_source(source)
    assert len(report["candidates"]) == 1
    row = report["candidates"][0]
    assert row["api"] == "simplefilter"
    assert row["binding_review_required"] is True
    staged, receipt = stage_source(source, expected_sha256=report["source_sha256"],
                                   selections=[(row["line"], row["column"])])
    assert b"sf('ignore', UserWarning, append=True)" in staged
    assert receipt["qualification_certified"] is False


def test_unimported_bare_alias_not_proposed():
    assert inspect_source(b"simplefilter('ignore')\n")["candidates"] == []


def test_clean_cold_import_control(tmp_path):
    receipt = probe_module("math", tmp_path, isolated_startup=True)
    assert receipt["exit_code"] == 0
    assert receipt["startup_error_first"] is True
    assert receipt["final_error_first"] is True
    assert receipt["witnesses"][0]["raised"] is True
    assert receipt["qualification_certified"] is False


def test_failed_cold_import_preserves_exception_and_nonzero_exit(tmp_path):
    receipt = probe_module("rfa_nonexistent_module_767", tmp_path, isolated_startup=True)
    assert receipt["exit_code"] != 0
    assert receipt["import_completed"] is False
    assert receipt["observed_policy_clean"] is False
    assert receipt["exception"]["type"] == "builtins.ModuleNotFoundError"
    assert "Traceback" in receipt["exception"]["traceback"]
