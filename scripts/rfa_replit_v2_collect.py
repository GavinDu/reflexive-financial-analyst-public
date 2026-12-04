"""Run a local, operator-admitted v2 qualification; never call the Replit Agent.

The admission record is a caller assertion, not proof of free billing. The
collector never authorizes release and never asserts post-run no-charge status.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import site
import stat
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from scripts.rfa_replit_stage_process import run_logged_process
from scripts.rfa_replit_v2_pytest_evidence import COUNTS, parse_summary
from scripts.rfa_replit_venv_guard import require_isolated_venv

SHA = re.compile(r"[0-9a-f]{40}\Z")
APP = "b623b915-5302-4951-85b7-092616a0b80c"
REPO = "Synthetic-RFA/reflexive-financial-analyst"


def utc_now():
    return datetime.now(UTC).isoformat()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def child_env():
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("GIT_", "PYTEST_", "PYTHON", "PIP_"))}
    env.update(PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1", NO_COLOR="1",
               TERM="dumb", PIP_DISABLE_PIP_VERSION_CHECK="1")
    return env


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args],
                                   env=child_env(), timeout=30)


def verify_tracked_bytes(root, tree):
    """Verify raw regular-file blobs and executable bits, not Git stat cache."""
    entries = git(root, "ls-tree", "-r", "-z", tree).split(b"\0")
    count = 0
    for entry in entries:
        if not entry:
            continue
        meta, name = entry.split(b"\t", 1)
        mode, kind, expected = meta.split(b" ")
        path = root / os.fsdecode(name)
        if (kind != b"blob" or mode not in (b"100644", b"100755")
                or path.resolve() != path or not path.is_relative_to(root)):
            raise ValueError("unsupported tracked path or mode")
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            before = os.fstat(stream.fileno())
            executable = bool(before.st_mode & stat.S_IXUSR)
            if (not stat.S_ISREG(before.st_mode) or executable != (mode == b"100755")):
                raise ValueError("tracked file mode mismatch")
            hasher = hashlib.sha1(b"blob " + str(before.st_size).encode("ascii") + b"\0")
            size = 0
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                hasher.update(chunk)
                size += len(chunk)
            after = os.fstat(stream.fileno())
            current = path.lstat()
            def fingerprint(st):
                return (st.st_dev, st.st_ino, st.st_mode, st.st_size,
                        st.st_mtime_ns, st.st_ctime_ns)

            if (fingerprint(before) != fingerprint(after)
                    or fingerprint(after) != fingerprint(current)
                    or size != before.st_size or hasher.hexdigest().encode() != expected):
                raise ValueError("tracked file bytes mismatch")
        count += 1
    if not count:
        raise ValueError("empty tracked tree")
    return count


def source_state(root, head, tree, *, pristine=False):
    actual_root = Path(os.fsdecode(git(root, "rev-parse", "--show-toplevel").strip())).resolve()
    actual_head = git(root, "rev-parse", "HEAD").decode().strip()
    actual_tree = git(root, "rev-parse", "HEAD^{tree}").decode().strip()
    status = git(root, "status", "--porcelain=v1", "--untracked-files=all",
                 *(["--ignored=matching"] if pristine else []))
    origin = git(root, "remote", "get-url", "origin").decode().strip()
    allowed = (f"https://github.com/{REPO}", f"https://github.com/{REPO}.git",
               f"git@github.com:{REPO}.git", f"ssh://git@github.com/{REPO}.git")
    if origin not in allowed:
        raise ValueError("unexpected source repository origin")
    flags = git(root, "ls-files", "-v", "-z").split(b"\0")
    clean = not status and all(not entry or entry.startswith(b"H ") for entry in flags)
    if actual_root != root or actual_head != head or actual_tree != tree or not clean:
        raise ValueError("source is not the exact clean expected checkout")
    count = verify_tracked_bytes(root, actual_tree)
    return {"head": actual_head, "tree": actual_tree, "clean": clean,
            "tracked_blobs_verified": count}


def require_admission(record, head, tree):
    if (type(record) is not dict or record.get("app_id") != APP
            or record.get("agent_model") != "free agent model"
            or record.get("free_mode_verified") is not True
            or record.get("head") != head or record.get("tree") != tree):
        raise ValueError("exact-source operator Free Agent Model admission required")


def write_json(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def runtime_pins():
    return {"python": ".".join(map(str, sys.version_info[:3])),
            "implementation": sys.implementation.name,
            "releaselevel": sys.version_info.releaselevel, "serial": sys.version_info.serial,
            **{name: importlib.metadata.version(name) for name in
               ("pandas", "pgmpy", "vectorbt", "nautilus_trader")}}


def run_stage(root, output, name, argv, timeout, max_log):
    path = output / (name + ".log")
    started = utc_now()
    with path.open("xb") as stream:
        code = run_logged_process([sys.executable, *argv[1:]], cwd=root,
                                  env=child_env(), stream=stream, timeout=timeout)
    item = {"argv": list(argv), "exit_code": code, "started_utc": started,
            "finished_utc": utc_now()}
    if not 0 < path.stat().st_size <= max_log:
        return item | {"status": "BLOCKED", "reason": "EMPTY_OR_OVERSIZED_LOG"}
    raw = path.read_bytes()
    item["sha256"] = digest(raw)
    if code != 0:
        return item | {"status": "BLOCKED", "reason": "NONZERO_EXIT"}
    if name in ("pytest", "nautilus", "comparison"):
        try:
            item.update(parse_summary(raw))
        except ValueError:
            return item | {"status": "BLOCKED", "reason": "UNCLEAN_PYTEST_SUMMARY"}
    return item | {"status": "REVIEW_ONLY"}


def main(argv=None):
    from scripts.rfa_replit_manifest_gate import derive_native_pins, git_blob_sha
    from scripts.rfa_replit_receipt_gate import parse_receipt, read_receipt
    from scripts.rfa_replit_v2_qualification_gate import (
        COMMANDS,
        MAX_LOG,
        PINS,
        evaluate_v2,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "output", "admission"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in ("head", "tree", "manifest-blob", "requirements-blob"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--timeout", type=int, default=3600)
    args = parser.parse_args(argv)
    root, output = args.root.resolve(), args.output.resolve()
    if (sys.implementation.name != "cpython" or tuple(sys.version_info) != (3, 13, 5, "final", 0)
            or sys.prefix == sys.base_prefix or Path(sys.prefix).resolve().is_relative_to(root)):
        parser.error("use an isolated external CPython 3.13.5 final venv")
    if (Path(__file__).resolve().parents[1] != root or output.is_relative_to(root)
            or args.admission.resolve().is_relative_to(root)
            or not 1 <= args.timeout <= 7200
            or not all(SHA.fullmatch(x) for x in
                       (args.head, args.tree, args.manifest_blob, args.requirements_blob))):
        parser.error("invalid source identities, timeout or external evidence paths")
    try:
        require_isolated_venv(sys.prefix, sys.base_prefix, root, site.ENABLE_USER_SITE)
        admission = read_receipt(args.admission)
        require_admission(parse_receipt(admission), args.head, args.tree)
        before = source_state(root, args.head, args.tree, pristine=True)
        manifest, requirements = (root / "pyproject.toml").read_bytes(), (root / "requirements.txt").read_bytes()
        pins = derive_native_pins(manifest, expected_head=args.head, manifest_head=args.head,
                                  expected_blob=args.manifest_blob)
        if pins["nautilus_trader"] != PINS["nautilus_trader"] or git_blob_sha(requirements) != args.requirements_blob:
            raise ValueError("wrong target runtime or requirements")
        # Exercise the v2 manifest policy before installation, not after spending time.
        evaluate_v2({}, expected_head=args.head, expected_tree=args.tree, manifest=manifest,
                    expected_manifest_blob=args.manifest_blob, requirements=requirements,
                    expected_requirements_blob=args.requirements_blob, logs={})
        output.mkdir(mode=0o700, parents=False, exist_ok=False)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))
    (output / "admission.json").write_bytes(admission.encode("utf-8"))
    progress = {"head": args.head, "tree": args.tree, "started_utc": utc_now(),
                "status": "RUNNING", "stages": {}}
    runtime = {}
    after = {}
    try:
        for name, command in COMMANDS.items():
            source_state(root, args.head, args.tree)
            progress["active_stage"] = name
            write_json(output / "progress.json", progress)
            stage = run_stage(root, output, name, command, args.timeout, MAX_LOG)
            progress["stages"][name] = stage
            if stage["status"] != "REVIEW_ONLY":
                break
            if name == "cold_import":
                runtime = runtime_pins()
                if runtime != PINS:
                    raise ValueError("installed runtime does not match exact pins")
        after = source_state(root, args.head, args.tree)
    except (OSError, ValueError, subprocess.SubprocessError, importlib.metadata.PackageNotFoundError) as exc:
        progress["blocker"] = type(exc).__name__ + ": " + str(exc)
    finally:
        progress["active_stage"] = None
        progress["finished_utc"] = utc_now()
        progress["status"] = "BLOCKED"
        write_json(output / "progress.json", progress)
    source = json.dumps({"before": before, "after": after}, sort_keys=True).encode()
    raw_runtime = json.dumps(runtime, sort_keys=True).encode()
    (output / "source.log").write_bytes(source)
    (output / "runtime.log").write_bytes(raw_runtime)
    stages = progress["stages"]
    full = stages.get("pytest", {})

    def native(name):
        item = stages.get(name, {})
        return {"status": "passed" if item.get("status") == "REVIEW_ONLY" else "blocked",
                "executed": item.get("passed", 0), "actual_import": bool(runtime == PINS)}
    receipt = {
        "replit": {"app_id": APP, "agent_model": "free agent model", "free_mode_verified": True,
                   "no_charge_verified": False, "workspace_repo": REPO, "workspace_head": args.head,
                   "clean_checkout": bool(after.get("clean")), **runtime},
        "tests": {"head_sha": args.head, "executed_locally": bool(stages),
                  "pytest": {**{k: full.get(k) for k in COUNTS},
                             "status": "passed" if full.get("status") == "REVIEW_ONLY" else "blocked"},
                  "ruff": {"status": "passed" if stages.get("ruff", {}).get("status") == "REVIEW_ONLY" else "blocked",
                           "executed": "ruff" in stages},
                  "nautilus_native": native("nautilus"), "vectorbt_native": native("comparison"),
                  "source_receipt_sha256": digest(source), "started_utc": progress["started_utc"],
                  "finished_utc": progress["finished_utc"]},
        "qualification_v2": {"schema": "rfa/replit-qualification/2", "head_before": before["head"],
                             "head_after": after.get("head"), "tree_before": before["tree"],
                             "tree_after": after.get("tree"), "clean_before": before["clean"],
                             "clean_after": after.get("clean"), "manifest_blob": args.manifest_blob,
                             "requirements_blob": args.requirements_blob, "runtime": runtime,
                             "runtime_sha256": digest(raw_runtime), "stages": stages},
    }
    logs = {name: path.read_bytes() for name in (*COMMANDS, "source", "runtime")
            if (path := output / (name + ".log")).is_file() and path.stat().st_size <= MAX_LOG}
    report = evaluate_v2(receipt, expected_head=args.head, expected_tree=args.tree, manifest=manifest,
                         expected_manifest_blob=args.manifest_blob, requirements=requirements,
                         expected_requirements_blob=args.requirements_blob, logs=logs)
    write_json(output / "receipt.json", receipt)
    write_json(output / "triage.json", report)
    print(json.dumps(report, sort_keys=True))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
