"""Independent source-file safety review: no untrusted receipt can block the triage CLI."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.rfa_replit_receipt_gate import main

HEAD = 'a' * 40


def test_symlinked_receipt_is_not_an_accepted_source(tmp_path: Path) -> None:
    target = tmp_path / 'target.json'
    target.write_text('{}', encoding='utf-8')
    candidate = tmp_path / 'receipt.json'
    candidate.symlink_to(target)
    with pytest.raises(SystemExit) as exc:
        main(['--receipt', str(candidate), '--expected-head', HEAD])
    assert exc.value.code == 2


def test_deeply_nested_json_is_cleanly_rejected_without_traceback(tmp_path: Path) -> None:
    candidate = tmp_path / 'deep.json'
    candidate.write_text('[' * 20000 + '0' + ']' * 20000, encoding='utf-8')
    with pytest.raises(SystemExit) as exc:
        main(['--receipt', str(candidate), '--expected-head', HEAD])
    assert exc.value.code == 2


@pytest.mark.skipif(sys.platform != 'linux', reason='POSIX FIFO semantics')
def test_fifo_receipt_cannot_hang_cli(tmp_path: Path) -> None:
    candidate = tmp_path / 'receipt.fifo'
    os.mkfifo(candidate)
    runner = Path(__file__).resolve().parents[1] / 'scripts' / 'rfa_replit_receipt_gate.py'
    process = subprocess.run(
        [sys.executable, str(runner), '--receipt', str(candidate), '--expected-head', HEAD],
        capture_output=True, text=True, timeout=1.5, check=False,
    )
    assert process.returncode == 2
    assert 'invalid local receipt' in process.stderr
