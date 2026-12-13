"""Installed-application synthetic E2E contract tests."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def test_synthetic_application_runs_end_to_end_offline(tmp_path: Path) -> None:
    """Exercise the real CLI while making every socket connection fail closed."""
    root = Path(__file__).resolve().parents[1]
    guard = tmp_path / "offline_guard"
    guard.mkdir()
    (guard / "sitecustomize.py").write_text(
        """
import http.client
import socket
import urllib.request

def _deny_network(*args, **kwargs):
    raise RuntimeError("offline E2E forbids network access")

socket.socket.connect = _deny_network
socket.create_connection = _deny_network
http.client.HTTPConnection.connect = _deny_network
urllib.request.urlopen = _deny_network
""".lstrip(),
        encoding="utf-8",
    )
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(guard), str(root), existing_pythonpath) if part
    )
    env.update(
        {
            "RFA_OFFLINE": "1",
            "RFA_E2E": "1",
            "PYTHONWARNINGS": "error",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    result = subprocess.run(
        [sys.executable, "reflexive_macro_strategy.py", "--synthetic"],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output[-12000:]
    assert "S1 short-term shock continuation" in output
    assert "S5 yearly risk budget" in output
    assert "Done. Next:" in output
