"""Inventory completeness and detection behavior (not a runtime proof)."""
from pathlib import Path

from rfa.execution_surface_inventory import inventory


ROOT = Path(__file__).resolve().parents[1]


def test_inventory_includes_declared_console_entrypoints():
    result = inventory(ROOT)
    assert result["python_files_scanned"] > 0
    assert "rfa-approved-paper-stage" in result["console_scripts"]
    assert "rfa-paper-release" in result["console_scripts"]
    assert "rfa-anomaly-scan" in result["console_scripts"]
    assert result["schema"] == "rfa/static-entrypoint-inventory/1"


def test_inventory_detects_new_broker_import_and_dynamic_call(tmp_path):
    (tmp_path / "pyproject.toml").write_text(
        '[project.scripts]\nprobe = "rfa.probe:main"\n')
    for directory in ("rfa", "reflexive", "data_loader", "scripts"):
        (tmp_path / directory).mkdir()
    (tmp_path / "rfa" / "probe.py").write_text(
        "import alpaca\nfrom importlib import import_module\n"
        "def main():\n    return import_module('broker')\n")
    result = inventory(tmp_path)
    assert result["console_scripts"]["probe"] == "rfa.probe:main"
    assert result["findings"][0]["broker_imports"] == ["alpaca"]
    assert result["findings"][0]["dynamic_calls"] == ["import_module"]
