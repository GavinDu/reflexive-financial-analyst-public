"""Exercise isolation admission, including real CPython venv configurations."""
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.rfa_replit_venv_guard import require_isolated_venv


@pytest.mark.parametrize("config", [
    "", "include-system-site-packages = true\n",
    "include-system-site-packages = false\ninclude-system-site-packages = true\n",
    "include-system-site-packages = false\ninclude-system-site-packages = false\n",
    "include-system-site-packages = maybe\n", "x" * 16385,
])
def test_invalid_configuration(tmp_path, config):
    prefix = tmp_path / "venv"
    prefix.mkdir()
    (prefix / "pyvenv.cfg").write_text(config, encoding="utf-8")
    with pytest.raises(ValueError):
        require_isolated_venv(prefix, tmp_path / "base", tmp_path / "repo", False)


def test_missing_config(tmp_path):
    with pytest.raises(OSError):
        require_isolated_venv(tmp_path, tmp_path / "base", tmp_path / "repo", False)


@pytest.mark.parametrize("user_site", [True, None, 0])
def test_user_site_must_be_disabled(tmp_path, user_site):
    (tmp_path / "pyvenv.cfg").write_text("include-system-site-packages = false\n", encoding="utf-8")
    with pytest.raises(ValueError):
        require_isolated_venv(tmp_path, tmp_path / "base", tmp_path / "repo", user_site)


def test_prefix_must_be_external_and_not_base(tmp_path):
    (tmp_path / "pyvenv.cfg").write_text("include-system-site-packages = false\n", encoding="utf-8")
    with pytest.raises(ValueError):
        require_isolated_venv(tmp_path, tmp_path, tmp_path / "repo", False)
    with pytest.raises(ValueError):
        require_isolated_venv(tmp_path, tmp_path / "base", tmp_path, False)


@pytest.mark.parametrize("inherit", [False, True])
def test_actual_interpreter_venv_config(tmp_path, inherit):
    prefix = tmp_path / "venv"
    command = [sys.executable, "-m", "venv", "--without-pip"]
    if inherit:
        command.append("--system-site-packages")
    subprocess.run([*command, str(prefix)], check=True, timeout=30)
    module = Path(__file__).resolve().parents[1] / "scripts/rfa_replit_venv_guard.py"
    code = (
        "import pathlib, runpy, site, sys; "
        "runpy.run_path(sys.argv[1])['require_isolated_venv']("
        "sys.prefix, sys.base_prefix, pathlib.Path(sys.argv[2]), site.ENABLE_USER_SITE)"
    )
    result = subprocess.run([str(prefix / "bin/python"), "-s", "-W", "error", "-c", code,
                             str(module), str(tmp_path / "repo")],
                            check=False, capture_output=True, text=True, timeout=30)
    if inherit:
        assert result.returncode != 0
        assert "venv must explicitly disable system site packages" in result.stderr
    else:
        assert result.returncode == 0, result.stderr
