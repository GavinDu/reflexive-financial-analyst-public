"""Stage the four reviewed Batch 15I patches from exact installed bytes.

No installation, dependency execution, baseline writes or qualification certification.
The default output is a source-file staging area, NOT a runnable environment.
An explicitly requested apply operation writes only to a separate disposable
candidate root after checking all source identities and alias boundaries.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import stat
import tempfile
from importlib.metadata import distributions
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "dependency_patches" / "batch15j"
MAX_BYTES = 8 * 1024 * 1024


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _read(path: Path) -> bytes:
    with path.open("rb") as handle:
        raw = handle.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("source exceeds staged byte limit")
    return raw


def _contained(root: Path, relative: str) -> Path:
    path = root / relative
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("dependency path escapes source root")
    return path


def apply_exact_hunk(source: bytes, patch: bytes, row: dict) -> bytes:
    """Accept exactly the recorded single unified hunk, never fuzzy apply."""
    if digest(source) != row["before_sha256"]:
        raise ValueError("original dependency source hash mismatch")
    blob = hashlib.sha1(b"blob " + str(len(patch)).encode("ascii") + b"\0" + patch,
                        usedforsecurity=False).hexdigest()
    if blob != row["git_blob"]:
        raise ValueError("review patch blob identity mismatch")
    lines = patch.splitlines(keepends=True)
    headers = [i for i, line in enumerate(lines) if line.startswith(b"--- ")]
    if len(headers) != 1:
        raise ValueError("expected one patch file")
    index = headers[0]
    target = row["path"].encode("utf-8")
    if lines[index:index + 2] != [b"--- a/" + target + b"\n", b"+++ b/" + target + b"\n"]:
        raise ValueError("patch target mismatch")
    match = re.fullmatch(rb"@@ -(\d+),(\d+) \+(\d+),(\d+) @@\n", lines[index + 2])
    if match is None:
        raise ValueError("unsupported patch hunk")
    old_start, old_count, new_start, new_count = map(int, match.groups())
    if old_start != new_start or old_start < 1:
        raise ValueError("unexpected hunk position")
    before, after = [], []
    for line in lines[index + 3:]:
        if line[:1] not in (b" ", b"-", b"+"):
            raise ValueError("unsupported patch content")
        if line[:1] != b"+":
            before.append(line[1:])
        if line[:1] != b"-":
            after.append(line[1:])
    original = source.splitlines(keepends=True)
    offset = old_start - 1
    if (len(before) != old_count or len(after) != new_count
            or original[offset:offset + old_count] != before):
        raise ValueError("exact patch context mismatch")
    staged = b"".join(original[:offset] + after + original[offset + old_count:])
    if digest(staged) != row["after_sha256"]:
        raise ValueError("staged dependency hash mismatch")
    ast.parse(staged.decode("utf-8"))
    return staged


def _disjoint(*roots: Path) -> None:
    for i, left in enumerate(roots):
        for right in roots[i + 1:]:
            if left.is_relative_to(right) or right.is_relative_to(left):
                raise ValueError("dependency roots must be separate and nonoverlapping")


def _versions(site: Path) -> dict:
    installed = {}
    for dist in distributions(path=[str(site)]):
        name = re.sub(r"[-_.]+", "-", dist.metadata["Name"]).lower()
        if name in installed:
            raise ValueError("duplicate installed distribution metadata")
        installed[name] = dist.version
    return installed


def _manifest() -> dict:
    return json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))


def stage(site: Path, output: Path) -> dict:
    site = site.resolve(strict=True)
    output = output.resolve()
    _disjoint(site, output)
    if output.exists():
        raise FileExistsError("staging output must be a new directory")
    manifest = _manifest()
    installed = _versions(site)
    staged_files = []
    for row in manifest["patches"]:
        if installed.get(row["package"]) != row["version"]:
            raise ValueError(f"dependency version mismatch: {row['package']}")
        original = _read(_contained(site, row["path"]))
        patch = _read(ROOT / row["artifact"])
        staged = apply_exact_hunk(original, patch, row)
        staged_files.append((row, staged))
    # All four must pass preflight before any output is created.
    output.mkdir(parents=False, exist_ok=False)
    for row, staged in staged_files:
        destination = _contained(output, row["path"])
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as handle:
            handle.write(staged)
    receipt = {"status": "staged_not_applied", "source_root": str(site),
               "patches": manifest["patches"],
               "additional_dependency": manifest["additional_dependency"],
               "original_environment_modified": False, "qualification_certified": False}
    with (output / "receipt.json").open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2)
        handle.write("\n")
    return receipt


def _candidate_file(root: Path, relative: str) -> Path:
    path = _contained(root, relative)
    for part in (path, *path.parents):
        if part == root:
            break
        if part.is_symlink():
            raise ValueError("candidate source path contains a symlink")
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("candidate source must be an independent regular file")
    # Do not delete caches or permit an unchecked-hash pyc to hide a patch.
    cache = path.parent / "__pycache__"
    if cache.is_symlink() or (cache.exists() and any(cache.glob(path.stem + ".*.pyc"))):
        raise ValueError("candidate contains matching bytecode; prepare a fresh copy")
    if path.with_suffix(".pyc").exists():
        raise ValueError("candidate contains adjacent bytecode")
    return path


def apply_candidate(site: Path, candidate: Path, staged_root: Path,
                    receipt_path: Path) -> dict:
    """Explicit, preflighted application to an independent disposable copy."""
    site, candidate, staged_root = (
        root.resolve(strict=True) for root in (site, candidate, staged_root))
    _disjoint(site, candidate, staged_root)
    receipt_path = receipt_path.resolve()
    if any(receipt_path.is_relative_to(root) for root in (site, candidate, staged_root)):
        raise ValueError("application receipt must be outside all dependency roots")
    manifest = _manifest()
    installed = _versions(candidate)
    original_versions = _versions(site)
    stage_receipt = json.loads((staged_root / "receipt.json").read_text(encoding="utf-8"))
    if (stage_receipt.get("status") != "staged_not_applied"
            or stage_receipt.get("patches") != manifest["patches"]
            or stage_receipt.get("source_root") != str(site)
            or stage_receipt.get("additional_dependency") != manifest["additional_dependency"]):
        raise ValueError("staged receipt does not match exact baseline and manifest")
    work = []
    for row in manifest["patches"]:
        if (installed.get(row["package"]) != row["version"]
                or original_versions.get(row["package"]) != row["version"]):
            raise ValueError("baseline or candidate package version mismatch")
        original = _contained(site, row["path"])
        target = _candidate_file(candidate, row["path"])
        if original.samefile(target):
            raise ValueError("candidate aliases baseline source")
        before = _read(original)
        expected = apply_exact_hunk(before, _read(ROOT / row["artifact"]), row)
        if _read(target) != before or _read(_contained(staged_root, row["path"])) != expected:
            raise ValueError("candidate or staged source does not match exact repair")
        work.append((row, target, before, expected))
    result = {"status": "incomplete_discard_candidate", "applied": [],
              "baseline_root": str(site), "candidate_root": str(candidate),
              "qualification_certified": False}
    # The candidate is a disposable environment; a partial write must not
    # be mistaken for a transaction. Reserve and flush its receipt first.
    with receipt_path.open("x", encoding="utf-8") as handle:
        try:
            for row, target, before, expected in work:
                _candidate_file(candidate, row["path"])
                if _read(target) != before:
                    raise ValueError("candidate changed during patch application")
                with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temp:
                    temporary = Path(temp.name)
                    try:
                        temp.write(expected)
                        temp.flush()
                        os.fsync(temp.fileno())
                    except OSError:
                        temporary.unlink(missing_ok=True)
                        raise
                try:
                    temporary.chmod(stat.S_IMODE(target.stat().st_mode))
                    os.replace(temporary, target)
                finally:
                    temporary.unlink(missing_ok=True)
                result["applied"].append(row["path"])
            if any(digest(_read(_contained(site, row["path"]))) != row["before_sha256"]
                   or digest(_read(target)) != row["after_sha256"]
                   for row, target, _, _ in work):
                raise ValueError("dependency post-application hash mismatch")
            result["status"] = "applied_to_candidate_not_qualified"
        finally:
            json.dump(result, handle, indent=2)
            handle.write("\n")
            handle.flush()
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-site-packages", type=Path, required=True)
    parser.add_argument("--stage-output", type=Path, required=True)
    parser.add_argument("--apply-to-candidate", type=Path)
    parser.add_argument("--application-receipt", type=Path)
    args = parser.parse_args()
    if (args.apply_to_candidate is None) != (args.application_receipt is None):
        parser.error("candidate application requires an explicit receipt path")
    if args.apply_to_candidate is None:
        result = stage(args.source_site_packages, args.stage_output)
    else:
        result = apply_candidate(args.source_site_packages, args.apply_to_candidate,
                                 args.stage_output, args.application_receipt)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
