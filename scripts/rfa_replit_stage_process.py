"""Collect stage output until the process and its log stream both finish."""
import os
import selectors
import signal
import subprocess
import time


def run_logged_process(argv, *, cwd, env, stream, timeout):
    """Return exit status; 124 means process or output exceeded the deadline.

    Only the collector writes the evidence file. A descendant retaining the
    output pipe prevents successful completion until EOF. On timeout or an
    interrupted wait, kill the process group and reap the direct child.
    """
    if os.name != "posix":
        raise ValueError("stage process-group cleanup requires POSIX")
    deadline = time.monotonic() + timeout
    with subprocess.Popen(argv, cwd=cwd, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, start_new_session=True) as process:
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not selector.select(remaining):
                        raise subprocess.TimeoutExpired(argv, timeout)
                    chunk = os.read(process.stdout.fileno(), 65536)
                    if not chunk:
                        break
                    stream.write(chunk)
                    stream.flush()
            return process.wait(timeout=max(0, deadline - time.monotonic()))
        except BaseException as exc:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            finally:
                process.wait()
            if isinstance(exc, subprocess.TimeoutExpired):
                return 124
            raise
