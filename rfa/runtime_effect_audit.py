"""Audited effect-denial *test harness* for four pure research decision routes.

This observes selected Python operations on tested paths. It is NOT a secure
OS sandbox, exhaustive reachability proof, or independently signed authority.
Uninstrumented native code, dynamic paths not invoked, credentials in other
processes, and real broker systems remain explicitly outside this claim.
"""

from __future__ import annotations

import builtins
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
from contextlib import ExitStack, contextmanager, redirect_stdout
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

from rfa.entrypoint_inventory import LOCAL, REVIEWED_ROUTES, audit_published_routes

# Deliberately NOT the entire 21-route registry. Network source loaders,
# dynamic research jobs and public direct Python APIs require separate audits.
PURE_ROUTES: dict[str, tuple[str, str]] = {
    "rfa-gate": ("rfa.cli.rfa_tools:gate_main", "rfa.gate:apply"),
    "rfa-orders": ("rfa.cli.rfa_tools:orders_main", "rfa.orders:apply"),
    "rfa-execution-gate": (
        "rfa.cli.rfa_tools:execution_gate_main",
        "rfa.execution_gate:apply",
    ),
    "rfa-brief": ("rfa.cli.rfa_tools:brief_main", "rfa.brief:apply"),
}


def _encoded(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _sha(value: bytes) -> str:
    return sha256(value).hexdigest()


@contextmanager
def deny_research_effects():
    """Deny and record Python-level network/process/filesystem writes.

    Every intercepted attempt is recorded *before* raising, so a tested
    function swallowing exceptions still fails the higher-level harness.
    """
    attempted: list[str] = []

    def block(operation: str):
        def refuse(*args, **kwargs):
            attempted.append(operation)
            raise RuntimeError("attempted forbidden research effect: " + operation)

        return refuse

    original_builtin_open = builtins.open
    original_io_open = io.open
    original_os_open = os.open

    def deny_write_open(original):
        def guarded(file, mode="r", *args, **kwargs):
            if not isinstance(mode, str) or any(
                flag in mode for flag in ("w", "a", "x", "+")
            ):
                return block("filesystem_open_write")(file, mode, *args, **kwargs)
            return original(file, mode, *args, **kwargs)

        return guarded

    def guarded_os_open(path, flags, *args, **kwargs):
        write_bits = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
        if type(flags) is not int or flags & write_bits:
            return block("filesystem_os_open_write")(path, flags, *args, **kwargs)
        return original_os_open(path, flags, *args, **kwargs)

    with ExitStack() as stack:
        stack.enter_context(
            patch.object(builtins, "open", deny_write_open(original_builtin_open))
        )
        stack.enter_context(patch.object(io, "open", deny_write_open(original_io_open)))
        stack.enter_context(patch.object(os, "open", guarded_os_open))
        # Opening a new writable FD is only one path to mutating custody.
        # Path.unlink/rename/mkdir, descriptor writes and chmod/utime do not
        # need builtins.open. Record every attempted effect BEFORE denying it
        # so suppressing the exception cannot yield a clean audit receipt.
        # This remains Python-level test instrumentation, NOT an OS sandbox.
        namespace_mutations = (
            "rename",
            "renames",
            "replace",
            "remove",
            "unlink",
            "mkdir",
            "makedirs",
            "rmdir",
            "removedirs",
            "symlink",
            "link",
            "mkfifo",
            "mknod",
            "chmod",
            "lchmod",
            "chown",
            "lchown",
            "utime",
            "truncate",
            "chflags",
        )
        descriptor_mutations = (
            "write",
            "writev",
            "pwrite",
            "pwritev",
            "ftruncate",
            "fchmod",
            "fchown",
            "fchflags",
            "futimes",
        )
        for name in namespace_mutations:
            if hasattr(os, name):
                stack.enter_context(patch.object(os, name, block("filesystem_" + name)))
        for name in descriptor_mutations:
            if hasattr(os, name):
                stack.enter_context(
                    patch.object(os, name, block("filesystem_fd_" + name))
                )
        for name in (
            "system",
            "popen",
            "fork",
            "forkpty",
            "posix_spawn",
            "posix_spawnp",
            "execv",
            "execve",
            "execl",
            "execlp",
            "execvp",
            "execvpe",
            "spawnv",
            "spawnve",
            "spawnl",
            "spawnle",
            "spawnvp",
            "spawnvpe",
            "spawnlp",
            "spawnlpe",
        ):
            if hasattr(os, name):
                stack.enter_context(patch.object(os, name, block("process_" + name)))
        stack.enter_context(
            patch.object(subprocess, "Popen", block("process_subprocess_Popen"))
        )
        stack.enter_context(
            patch.object(socket.socket, "connect", block("network_socket_connect"))
        )
        stack.enter_context(
            patch.object(
                socket.socket, "connect_ex", block("network_socket_connect_ex")
            )
        )
        stack.enter_context(
            patch.object(
                socket, "create_connection", block("network_create_connection")
            )
        )
        stack.enter_context(
            patch.object(socket, "getaddrinfo", block("network_getaddrinfo"))
        )
        yield attempted


def _assert_research_only(document: dict) -> None:
    if not isinstance(document, dict):
        raise TypeError("runtime research route returned non-document")
    surfaces = (
        (
            document,
            (
                "broker_execution_allowed",
                "new_risk_authorized",
                "order_submission_authorized",
                "tool_execution_allowed",
            ),
        ),
        (
            document.get("gate"),
            ("act", "broker_execution_allowed", "new_risk_authorized"),
        ),
        (
            document.get("execution_gate"),
            (
                "broker_execution_allowed",
                "new_risk_authorized",
                "order_submission_authorized",
            ),
        ),
        (
            document.get("order_plan"),
            (
                "broker_execution_allowed",
                "new_risk_authorized",
                "order_submission_authorized",
            ),
        ),
    )
    for entry, flags in surfaces:
        if entry is None:
            continue
        if not isinstance(entry, dict):
            raise TypeError("runtime research route malformed authorization mapping")
        if any(flag in entry and entry[flag] is not False for flag in flags):
            raise ValueError("runtime research route emitted authority fields")


def _target(value: str):
    module, function = value.split(":", maxsplit=1)
    return getattr(import_module(module), function)


def _run_worker(route: str, mode: str, document: dict) -> dict:
    if route not in PURE_ROUTES or mode not in ("cli", "api"):
        raise ValueError("unreviewed runtime route/mode")
    if (
        sys.implementation.name != "cpython"
        or sys.version_info[:2] != (3, 13)
        or sys.version_info[:3] == (3, 13, 11)
    ):
        raise RuntimeError(
            "runtime effect review requires CPython 3.13 excluding 3.13.11"
        )
    static_target, api_target = PURE_ROUTES[route]
    if route not in REVIEWED_ROUTES or REVIEWED_ROUTES[route] != (static_target, LOCAL):
        raise ValueError("static route contract changed without runtime review")
    sys.dont_write_bytecode = True
    original_stdin = sys.stdin
    stream = io.StringIO()
    with deny_research_effects() as attempted:
        if mode == "cli":
            sys.stdin = io.StringIO(_encoded(document).decode("utf-8"))
            try:
                with redirect_stdout(stream):
                    _target(static_target)([])
            finally:
                sys.stdin = original_stdin
            result = json.loads(stream.getvalue())
        else:
            result = _target(api_target)(document)
        _assert_research_only(result)
    if attempted:
        raise ValueError(
            "runtime research route attempted forbidden effects: " + ",".join(attempted)
        )
    return {
        "route": route,
        "invocation": mode,
        "actual_target": static_target if mode == "cli" else api_target,
        "output_sha256": _sha(_encoded(result)),
        "attempted_effect_count": 0,
        "research_only_test_path": True,
        "broker_execution_allowed": False,
    }


def audit_critical_runtime_routes(root: str | Path, document: dict) -> dict:
    """Run explicit API/CLI routes in fresh, credential-free workers.

    Every result is intentionally limited to a concrete invocation of one
    reviewed route, not global Python behavior or live-custody authority.
    """
    if (
        sys.implementation.name != "cpython"
        or sys.version_info[:2] != (3, 13)
        or sys.version_info[:3] == (3, 13, 11)
    ):
        raise RuntimeError(
            "runtime route audit requires CPython 3.13 excluding 3.13.11"
        )
    if not isinstance(document, dict) or document.get("schema") != "rfa/1":
        raise ValueError("runtime route audit needs a research document")
    root = Path(root)
    inventory = audit_published_routes(root)
    if set(PURE_ROUTES) - set(REVIEWED_ROUTES) or any(
        REVIEWED_ROUTES[name] != (target, LOCAL)
        for name, (target, _) in PURE_ROUTES.items()
    ):
        raise ValueError("unreviewed runtime route registry change")
    encoded_doc = _encoded(document)
    if len(encoded_doc) > 1024 * 1024:
        raise ValueError("runtime route fixture exceeds byte budget")
    rows = {}
    with tempfile.TemporaryDirectory(prefix="rfa-runtime-no-credentials-") as home:
        env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": home,
            "PYTHONIOENCODING": "utf-8",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONHASHSEED": "0",
        }
        for route in sorted(PURE_ROUTES):
            static_target, api_target = PURE_ROUTES[route]
            source_file = root.joinpath(
                "rfa", *api_target.split(":")[0].split(".")[1:]
            ).with_suffix(".py")
            if not source_file.is_file() or source_file.is_symlink():
                raise ValueError("missing reviewed direct API source")
            receipts = []
            for mode in ("api", "cli"):
                run = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "rfa.runtime_effect_audit",
                        "--worker",
                        route,
                        mode,
                    ],
                    input=encoded_doc,
                    capture_output=True,
                    cwd=root,
                    env=env,
                    timeout=30,
                    check=False,
                )
                if run.returncode != 0:
                    raise ValueError(
                        f"runtime effect review rejected {route}/{mode}: "
                        + run.stderr.decode("utf-8", errors="replace")[-600:]
                    )
                try:
                    report = json.loads(run.stdout)
                except (UnicodeDecodeError, ValueError) as exc:
                    raise ValueError("invalid subprocess effect receipt") from exc
                if (
                    report.get("route") != route
                    or report.get("invocation") != mode
                    or report.get("actual_target")
                    != (api_target if mode == "api" else static_target)
                    or report.get("attempted_effect_count") != 0
                    or report.get("broker_execution_allowed") is not False
                ):
                    raise ValueError(
                        "runtime effect receipt differs from reviewed route"
                    )
                receipts.append(report)
            if receipts[0]["output_sha256"] != receipts[1]["output_sha256"]:
                raise ValueError("runtime direct API and installed CLI outputs differ")
            rows[route] = {
                "cli_source_sha256": inventory["entries"][route]["source_sha256"],
                "direct_api_source_sha256": _sha(source_file.read_bytes()),
                "api": receipts[0],
                "cli": receipts[1],
                "modeled_research_only": True,
            }
    summary = {
        "schema": "rfa/runtime-four-route-effect-audit/1",
        "runtime": "cpython-3.13-except-3.13.11",
        "fixture_sha256": _sha(encoded_doc),
        "static_registry_sha256": inventory["report_sha256"],
        "tested_routes": rows,
        "tested_route_count": len(rows),
        "unreviewed_or_untested_route_count": len(REVIEWED_ROUTES) - len(rows),
        "credential_free_worker_environment": True,
        "observed_side_effects_in_tested_paths": 0,
        "other_dynamic_or_native_effects_attested": False,
        "full_route_or_operating_system_isolation_proven": False,
        "external_approval_attested": False,
        "broker_execution_allowed": False,
    }
    summary["report_sha256"] = _sha(_encoded(summary))
    return summary


def _main() -> None:
    if len(sys.argv) != 4 or sys.argv[1] != "--worker":
        raise SystemExit("runtime audit worker requires reviewed route and mode")
    body = sys.stdin.buffer.read(1024 * 1024 + 1)
    if len(body) > 1024 * 1024:
        raise ValueError("runtime worker document exceeds byte budget")
    document = json.loads(body)
    out = _run_worker(sys.argv[2], sys.argv[3], document)
    sys.stdout.write(_encoded(out).decode("utf-8") + "\n")


if __name__ == "__main__":
    _main()
