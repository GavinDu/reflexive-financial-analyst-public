"""Real local subprocess diagnostics, not a Replit or native engine run."""
import fcntl
import os
import sys
import time

import pytest

from scripts.rfa_replit_stage_process import run_logged_process


@pytest.mark.parametrize('code', [0, 7])
def test_exit_and_combined_log_are_preserved(tmp_path, code):
    log = tmp_path / 'stage.log'
    command = [sys.executable, '-c',
               f'import sys; print("stdout", flush=True); print("stderr", file=sys.stderr); sys.exit({code})']
    with log.open('wb') as stream:
        actual = run_logged_process(command, cwd=tmp_path, env=os.environ.copy(),
                                    stream=stream, timeout=5)
    assert actual == code
    assert log.read_bytes() == b'stdout\nstderr\n'


# The descendant keeps an exclusive lock and stdout open until explicitly
# released. No guessed sleep interval can make the pipe close prematurely.
CHILD = '''import fcntl, pathlib, sys, time
ready, release, late, lock = map(pathlib.Path, sys.argv[1:])
with lock.open("wb") as held:
    fcntl.flock(held, fcntl.LOCK_EX)
    print("child ready", flush=True)
    ready.touch()
    while not release.exists():
        time.sleep(0.01)
    late.touch()
    print("late output", flush=True)
'''
PARENT = '''import pathlib, subprocess, sys, time
mode = sys.argv[1]
subprocess.Popen([sys.executable, "-c", *sys.argv[2:]])
ready = pathlib.Path(sys.argv[3])
while not ready.exists():
    time.sleep(0.01)
if mode == "wait":
    while True:
        time.sleep(0.1)
print("parent exiting", flush=True)
sys.exit(int(mode))
'''


def _assert_live_writer_blocked(tmp_path, mode):
    log = tmp_path / 'stage.log'
    ready, release, late, lock = [tmp_path / name for name in ('ready', 'release', 'late', 'lock')]
    command = [sys.executable, '-c', PARENT, str(mode), CHILD,
               str(ready), str(release), str(late), str(lock)]
    with log.open('wb') as stream:
        code = run_logged_process(command, cwd=tmp_path, env=os.environ.copy(),
                                  stream=stream, timeout=5)
    assert code == 124
    assert ready.is_file(), 'the descendant must have acquired its lock and started'
    original = log.read_bytes()
    assert b'child ready\n' in original
    assert (b'parent exiting\n' in original) == (mode != 'wait')
    # killpg may return before the descendant has processed SIGKILL. Wait
    # for observable lock release with a finite deadline, not a fixed delay.
    with lock.open('rb') as held:
        deadline = time.monotonic() + 3
        while True:
            try:
                fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    pytest.fail('descendant still holds log-writer liveness lock')
                time.sleep(0.01)
        release.touch()
        assert not late.exists()
        assert log.read_bytes() == original


def test_timed_out_child_cannot_append_to_completed_stage_log(tmp_path):
    _assert_live_writer_blocked(tmp_path, 'wait')


@pytest.mark.parametrize('parent_code', [0, 7])
def test_exited_parent_with_live_log_writer_is_not_complete(tmp_path, parent_code):
    _assert_live_writer_blocked(tmp_path, parent_code)
