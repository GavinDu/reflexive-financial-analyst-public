"""Apply two hash-pinned string-escape fixes to pgmpy 1.0.0 for Python 3.13.

Upstream provenance: pgmpy tag v1.0.0, commit
d1c4923674c430a61986dfcfe59f72fc8bbf79e8.
The FactorSet docstring is escaped and the LaTeX table formatter's ``\\hline``
is preserved as intended. Other runtime logic and dependency versions are
unchanged; no warning filter is installed.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import stat
import sys
import tempfile
from pathlib import Path

PATCHES = (
    {
        "file": "factors/base.py",
        "upstream_sha256": "8a105d4bf0f76ef4225b493daa629335b9cc83979e2d092724445f842851dd6d",
        "patched_sha256": "96aa68c09b078c86fec419e688aabe19ad393d54d38ca850b7ef60a2d8423d29",
        "escape_lines": (81,),
    },
    {
        "file": "extern/tabulate.py",
        "upstream_sha256": "93f3aef7d5c9347da2b7a859e0dceddd8bf32e0cf75ca1b50fdfaa2b39f80cb8",
        "patched_sha256": "b56d9f487130da84e474cb252f5caad6aade4c325f1b9dbdbadeef300be21d13",
        "escape_lines": (),
        "replacements": (
            (
                b'    return "\\\\begin{tabular}{" + tabular_columns_fmt + "}\\n\\hline"',
                b'    return "\\\\begin{tabular}{" + tabular_columns_fmt + "}\\n\\\\hline"',
            ),
            (
                b'_invisible_codes = re.compile("\\x1b\\[\\d*m")  # ANSI color codes',
                b'_invisible_codes = re.compile(r"\\x1b\\[\\d*m")  # ANSI color codes',
            ),
            (
                b'_invisible_codes_bytes = re.compile(b"\\x1b\\[\\d*m")  # ANSI color codes',
                b'_invisible_codes_bytes = re.compile(rb"\\x1b\\[\\d*m")  # ANSI color codes',
            ),
        ),
    },
    {
        "file": "inference/ExactInference.py",
        "upstream_sha256": "a88fe336059bd92071f6052e74a0bbe55cbf681e4a8b3c1c740842242e26c6b4",
        "patched_sha256": "f09ee5f90fa5d194408f827615979bdebda41f4d7065f90ed8c2402f6fd194f7",
        "escape_lines": (784, 788),
    },
    {
        "file": "inference/mplp.py",
        "upstream_sha256": "da37ae1650b8ae013d74afe3d75cf50bade58b40921960ffc18c14c9417a2fe3",
        "patched_sha256": "3745a6982501e68edf05bf4d2554c6448af2f7bc952fd4339d3b087f54998235",
        "escape_lines": (111,),
    },
    {
        "file": "models/FactorGraph.py",
        "upstream_sha256": "3592e62b4b4eea2b538901f3f1b08563275048bf011655a223258cdc812a0811",
        "patched_sha256": "47b9ff52829e9e5b2eba63f9299ae81a52ef08c653f0bbcbe6ff85fc0ea8a90f",
        "escape_lines": (409,),
    },
    {
        "file": "models/MarkovNetwork.py",
        "upstream_sha256": "9717ea88a94fb9c1651005f18e34bae53a19ac999851014770ebce52cfaa8956",
        "patched_sha256": "7d198017de311797f86b4daca2fff087730f30c3acc35045bc4b6af777ba1122",
        "escape_lines": (629, 744),
    },
    {
        "file": "models/SEM.py",
        "upstream_sha256": "b3ff33c623237952cad26975bd33b58c8b132395e981167f04fc3c0fa59ae37f",
        "patched_sha256": "b31774f932c0ab7d624f4a66a2ec003356e2ec5eab502e0c42dcc364834c5152",
        "escape_lines": (646, 647, 648, 649, 650),
    },
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _package_root() -> Path:
    spec = importlib.util.find_spec("pgmpy")
    if spec is None or spec.origin is None:
        raise RuntimeError("pgmpy is not importable in this interpreter")
    return Path(spec.origin).parent


def _patch_file(path: Path, *, check_only: bool) -> dict[str, str]:
    relative = path.name
    original = path.read_bytes()
    digest = _sha256(original)
    for patch in PATCHES:
        if path.as_posix().endswith(patch["file"]):
            relative = patch["file"]
            break
    else:
        raise RuntimeError(f"unrecognized pgmpy repair path: {path}")

    patch = next(item for item in PATCHES if item["file"] == relative)
    upstream_sha = patch["upstream_sha256"]
    patched_sha = patch["patched_sha256"]
    if digest == patched_sha:
        return {"file": relative, "status": "already_patched", "sha256": digest}
    if check_only:
        raise RuntimeError(
            f"pgmpy patch check failed for {relative}: "
            f"expected {patched_sha}, found {digest}"
        )
    if digest != upstream_sha:
        raise RuntimeError(
            f"refusing unexpected pgmpy source for {relative}: "
            f"sha256={digest}, expected={upstream_sha}"
        )
    source_lines = original.splitlines(keepends=True)
    for line_number in patch["escape_lines"]:
        if not 1 <= line_number <= len(source_lines):
            raise RuntimeError(f"pgmpy patch line is out of range: {relative}:{line_number}")
        line = source_lines[line_number - 1]
        if b"\\" not in line or b"\\\\" in line:
            raise RuntimeError(
                f"unexpected escape content in pgmpy source: {relative}:{line_number}"
            )
        source_lines[line_number - 1] = line.replace(b"\\", b"\\\\")
    patched = b"".join(source_lines)
    for source_line, patched_line in patch.get("replacements", ()):
        if patched.count(source_line) != 1:
            raise RuntimeError(
                f"expected one exact pgmpy patch target in {relative}"
            )
        patched = patched.replace(source_line, patched_line, 1)
    patched_digest = _sha256(patched)
    if patched_digest != patched_sha:
        raise RuntimeError(
            f"patched source hash mismatch for {relative}: {patched_digest}"
        )
    mode = stat.S_IMODE(path.stat().st_mode)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as temp:
        temp.write(patched)
        temp_path = Path(temp.name)
    os.chmod(temp_path, mode)
    os.replace(temp_path, path)
    if _sha256(path.read_bytes()) != patched_sha:
        raise RuntimeError(f"pgmpy patch verification failed for {relative}")
    return {
        "file": relative,
        "status": "patched",
        "upstream_sha256": digest,
        "patched_sha256": patched_sha,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check", action="store_true",
        help="verify the patched file without changing it",
    )
    args = parser.parse_args()
    if (sys.implementation.name != "cpython"
            or sys.version_info[:3] != (3, 13, 5)):
        raise RuntimeError("this repair is audited only for CPython 3.13.5")
    installed = importlib.metadata.version("pgmpy")
    if installed != "1.0.0":
        raise RuntimeError(f"expected pinned pgmpy 1.0.0, found {installed}")

    root = _package_root()
    changes = []
    for patch in PATCHES:
        relative = patch["file"]
        path = root / relative
        if path.is_symlink():
            raise RuntimeError(
                f"refusing to patch symlinked/shared pgmpy source: {relative}"
            )
        changes.append(_patch_file(path, check_only=args.check))
    result = {"version": installed, "package_root": str(root),
              "status": "verified" if args.check else "patched_or_verified",
              "files": changes}
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
