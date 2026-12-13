"""Verify an evidence-only publication against two independent source snapshots.

This gate checks local bytes, modes and actual Ruff diagnostics, not remote Git
custody, native execution, model tier, or release authorization.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import stat
import subprocess
import sys
from collections import Counter
from pathlib import Path

ALLOWED_SUFFIXES = frozenset({".csv", ".json", ".jsonl", ".log", ".md", ".txt"})
EVIDENCE_ROOTS = ("verification/rfa-e2e/", "verification/local-contracts/")


def _snapshot(root: Path) -> dict[str, tuple[str, int]]:
    if root.is_symlink() or not root.is_dir():
        raise ValueError("snapshot root must be a real directory")
    files = {}
    def fail_walk(error: OSError) -> None:
        raise error

    for directory, dirs, names in root.walk(on_error=fail_walk):
        for name in sorted(dirs + names):
            path = directory / name
            mode = path.lstat()
            if path.is_symlink() or name == ".git":
                raise ValueError("linked paths and Git metadata are not permitted in snapshots")
            if stat.S_ISDIR(mode.st_mode):
                continue
            if not stat.S_ISREG(mode.st_mode) or mode.st_nlink != 1:
                raise ValueError("snapshot requires single-link regular files")
            with path.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            files[path.relative_to(root).as_posix()] = (digest, stat.S_IMODE(mode.st_mode))
    return files


def _diagnostics(root: Path) -> Counter[str]:
    result = subprocess.run(
        [sys.executable, "-I", "-m", "ruff", "check", ".", "--no-cache", "--output-format", "json"],
        cwd=root, capture_output=True, text=True, timeout=180, check=False,
    )
    if result.returncode not in (0, 1):
        raise ValueError("Ruff failed to produce an admissible diagnostic receipt")
    rows = json.loads(result.stdout)
    if not isinstance(rows, list) or bool(rows) != (result.returncode == 1):
        raise ValueError("Ruff exit status and diagnostic count disagree")
    normalized = Counter()
    for row in rows:
        if (not isinstance(row, dict) or not isinstance(row.get("filename"), str)
                or not isinstance(row.get("code"), str) or not row["code"]
                or not isinstance(row.get("message"), str)
                or not isinstance(row.get("location"), dict)):
            raise ValueError("malformed Ruff diagnostic")
        path = Path(row["filename"])
        path = path if path.is_absolute() else root / path
        relative = path.resolve().relative_to(root).as_posix()
        if not path.is_file():
            raise ValueError("Ruff diagnostic does not identify a snapshot file")
        normalized[json.dumps({**row, "filename": relative}, sort_keys=True)] += 1
    return normalized


def verify_publication(source: Path, candidate: Path) -> dict:
    """Reject any non-evidence change or change in the diagnostic multiset."""
    if (
        sys.version_info[:2] != (3, 13)
        or sys.version_info[:3] == (3, 13, 11)
        or sys.version_info.releaselevel != "final"
        or sys.implementation.name != "cpython"
    ):
        raise RuntimeError("evidence lint gate requires supported CPython 3.13.x final")
    if source.is_symlink() or candidate.is_symlink():
        raise ValueError("snapshot roots cannot be symlinks")
    source, candidate = source.resolve(), candidate.resolve()
    if source == candidate or source.is_relative_to(candidate) or candidate.is_relative_to(source):
        raise ValueError("source and candidate must be independent snapshots")
    before, after = _snapshot(source), _snapshot(candidate)
    if any(after.get(path) != value for path, value in before.items()):
        raise ValueError("candidate removes or changes existing bytes or modes")
    added = sorted(after.keys() - before.keys())
    if not before or not added:
        raise ValueError("publication requires a nonempty source and new evidence")
    for path in added:
        if (not path.startswith(EVIDENCE_ROOTS) or Path(path).suffix not in ALLOWED_SUFFIXES
                or after[path][1] & 0o111):
            raise ValueError("candidate contains a non-inert evidence addition")
    baseline, prospective = _diagnostics(source), _diagnostics(candidate)
    if _snapshot(source) != before or _snapshot(candidate) != after:
        raise ValueError("snapshot changed during verification")
    if baseline != prospective:
        raise ValueError("evidence publication changes Ruff diagnostics")
    return {
        "schema": "rfa/evidence-lint-gate/1",
        "source_files": len(before),
        "candidate_files": len(after),
        "added_evidence": [{"path": path, "sha256": after[path][0], "mode": after[path][1]}
                           for path in added],
        "ruff_findings": sum(baseline.values()),
        "evidence_only_passed": True,
        "full_ruff_passed": not baseline,
        "release_authorized": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify_publication(args.source, args.candidate), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
