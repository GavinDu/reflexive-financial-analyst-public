#!/usr/bin/env python3.14
"""Guarded, exact-head GitHub branch retirement for the RFA reconciliation snapshot.

This is a *branch cleanup tool*, not a merger, rebasing agent, or CI substitute.
It never deletes on a dry run. In apply mode it uses Git's force-with-lease
rather than a racing REST DELETE call. No dependencies beyond gh and git.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass

REPO = "Synthetic-RFA/reflexive-financial-analyst"
SHA40 = re.compile(r"[a-f0-9]{40}\Z")
SHA256 = re.compile(r"[a-f0-9]{64}\Z")


class ReconciliationError(RuntimeError):
    pass


def run(argv: list[str]) -> str:
    result = subprocess.run(argv, check=True, capture_output=True, text=True)
    return result.stdout.strip()


def api(path: str) -> object:
    return json.loads(
        run(
            [
                "gh",
                "api",
                "-H",
                "Accept: application/vnd.github+json",
                f"repos/{REPO}/{path}",
            ]
        )
    )


def pages(endpoint: str, getter: Callable[[str], object] = api) -> list[dict]:
    rows: list[dict] = []
    for page in range(1, 100):
        chunk = getter(
            f"{endpoint}{'&' if '?' in endpoint else '?'}per_page=100&page={page}"
        )
        if not isinstance(chunk, list):
            raise ReconciliationError(
                f"Unexpected response listing {endpoint}, page {page}"
            )
        if any(not isinstance(x, dict) for x in chunk):
            raise ReconciliationError("Invalid branch/PR item")
        rows.extend(chunk)
        if len(chunk) < 100:
            return rows
    raise ReconciliationError("Refusing incomplete pagination")


@dataclass(frozen=True)
class Candidate:
    name: str
    sha: str
    provenance: str


def _valid_sha(value: object) -> bool:
    return isinstance(value, str) and SHA40.fullmatch(value) is not None


def _pr_branch(pr: Mapping, key: str) -> str | None:
    ref = pr.get(key)
    return (
        ref.get("ref")
        if isinstance(ref, dict) and isinstance(ref.get("ref"), str)
        else None
    )


def _head_sha(pr: Mapping) -> str | None:
    head = pr.get("head")
    return head.get("sha") if isinstance(head, dict) else None


def _is_same_repo_head(pr: Mapping) -> bool:
    head = pr.get("head")
    head_repo = head.get("repo") if isinstance(head, dict) else None
    return isinstance(head_repo, dict) and head_repo.get("full_name") == REPO


def select_direct_merged(
    branches: list[dict], opened: list[dict], closed: list[dict]
) -> dict[str, Candidate]:
    by_name = {b.get("name"): b for b in branches}
    if len(by_name) != len(branches):
        raise ReconciliationError("Duplicate branch names")
    busy = {_pr_branch(p, k) for p in opened for k in ("head", "base")}
    safe: dict[str, Candidate] = {}
    for pr in closed:
        name = _pr_branch(pr, "head")
        if (
            not pr.get("merged_at")
            or _pr_branch(pr, "base") != "main"
            or not _is_same_repo_head(pr)
            or not name
            or name in busy
            or name in ("main", "master")
        ):
            continue
        record = by_name.get(name)
        if not record or record.get("protected") is not False:
            continue
        sha = record.get("commit", {}).get("sha")
        if not _valid_sha(sha) or sha != _head_sha(pr):
            continue
        number = pr.get("number")
        if type(number) is not int or number < 1:
            continue
        prior = safe.get(name)
        if prior and prior.sha != sha:
            raise ReconciliationError(f"Inconsistent PR heads for {name}")
        safe[name] = Candidate(name, sha, f"already merged PR #{number} into main")
    return safe


def select_obsolete_unassociated(
    branches: list[dict],
    opened: list[dict],
    closed: list[dict],
    getter: Callable[[str], object] = api,
) -> dict[str, Candidate]:
    referenced = {
        _pr_branch(p, k) for p in [*opened, *closed] for k in ("head", "base")
    }
    safe: dict[str, Candidate] = {}
    for b in branches:
        name = b.get("name")
        if (
            not isinstance(name, str)
            or name in referenced
            or name in ("main", "master")
            or b.get("protected") is not False
        ):
            continue
        sha = b.get("commit", {}).get("sha")
        if not _valid_sha(sha):
            continue
        # These paths were verified from the Nov 21 source snapshot and must not
        # broaden automatically to arbitrary future orphaned branches.
        if name not in {
            "epic-2/18-deterministic-manifest-archive-replay",
            "epic-2/22-tri-engine-model-divergence",
            "feature/drive-news-plugin-rfa-tools",
        }:
            continue
        from urllib.parse import quote

        result = getter(f"compare/main...{quote(name, safe='')}")
        if (
            not isinstance(result, dict)
            or type(result.get("ahead_by")) is not int
            or result["ahead_by"] != 0
        ):
            continue
        safe[name] = Candidate(name, sha, "no PR; zero commits ahead of main")
    return safe


def candidates(
    branches: list[dict],
    opened: list[dict],
    closed: list[dict],
    getter: Callable[[str], object] = api,
) -> list[Candidate]:
    direct = select_direct_merged(branches, opened, closed)
    obsolete = select_obsolete_unassociated(branches, opened, closed, getter)
    overlap = set(direct).intersection(obsolete)
    if overlap:
        raise ReconciliationError(f"Overlapping candidate evidence: {sorted(overlap)}")
    return sorted([*direct.values(), *obsolete.values()], key=lambda x: x.name)


def inventory_digest(
    main_sha: str, branches: list[dict], selections: list[Candidate]
) -> str:
    """Canonical approval fingerprint binds *entire* dry-run candidate set and main."""
    if not _valid_sha(main_sha):
        raise ReconciliationError("Invalid main commit SHA")
    if len({c.name for c in selections}) != len(selections):
        raise ReconciliationError("Duplicate candidate in inventory")
    for c in selections:
        if not _valid_sha(c.sha) or not c.name or c.name in ("main", "master"):
            raise ReconciliationError("Malformed deletion candidate")
    payload = {
        "schema": 1,
        "repo": REPO,
        "main": main_sha,
        "branches": len(branches),
        "candidates": [
            {"name": c.name, "sha": c.sha, "reason": c.provenance}
            for c in sorted(selections, key=lambda x: x.name)
        ],
    }
    return hashlib.sha256(
        json.dumps(
            payload, ensure_ascii=True, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


def check_tools(*, apply: bool = False) -> None:
    if sys.implementation.name != "cpython" or sys.version_info[:3] != (3, 14, 10):
        raise ReconciliationError(
            "Only CPython 3.14.10 is admitted for RFA reconciliation"
        )
    for tool in ("gh", "git") if apply else ("gh",):
        if not shutil.which(tool):
            raise ReconciliationError(
                f"Missing {tool}; install/configure before running"
            )


def verify_remote(remote: str) -> None:
    url = run(["git", "remote", "get-url", remote])
    allowed = {
        f"https://github.com/{REPO}",
        f"https://github.com/{REPO}.git",
        f"git@github.com:{REPO}",
        f"git@github.com:{REPO}.git",
        f"ssh://git@github.com/{REPO}.git",
    }
    if url not in allowed:
        raise ReconciliationError(f"Refusing unexpected remote URL: {url}")


def ls_remote(remote: str, ref: str) -> str:
    raw = run(["git", "ls-remote", "--heads", remote, ref])
    fields = raw.split()
    if len(fields) != 2 or fields[1] != ref or not _valid_sha(fields[0]):
        raise ReconciliationError(f"Remote ref missing or ambiguous: {ref}")
    return fields[0]


def delete_with_lease(remote: str, item: Candidate, expected_main: str) -> None:
    if ls_remote(remote, "refs/heads/main") != expected_main:
        raise ReconciliationError("main changed during deletion; halt and re-audit")
    ref = f"refs/heads/{item.name}"
    if ls_remote(remote, ref) != item.sha:
        raise ReconciliationError(f"Branch moved since audit: {item.name}")
    # --force-with-lease rejects concurrent branch movement. No force pushes,
    # commits, rebases, or changes to main are performed.
    run(["git", "push", f"--force-with-lease={ref}:{item.sha}", remote, f":{ref}"])
    print(f"DELETED {item.name}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Actually delete verified refs (default is dry-run)",
    )
    parser.add_argument(
        "--remote", default="origin", help="Git remote for lease-checked deletions"
    )
    parser.add_argument(
        "--expect-main", help="Exact main commit SHA from immediately prior dry-run"
    )
    parser.add_argument(
        "--expect-digest", help="SHA256 of dry-run inventory (all candidate names/SHAs)"
    )
    parser.add_argument(
        "--expect-count",
        type=int,
        help="Candidate count from immediately prior dry-run",
    )
    args = parser.parse_args()
    check_tools(apply=args.apply)
    if (
        args.apply
        and (
            not args.expect_main
            or not _valid_sha(args.expect_main)
            or not args.expect_digest
            or not SHA256.fullmatch(args.expect_digest)
            or type(args.expect_count) is not int
            or args.expect_count < 1
        )
    ):
            raise ReconciliationError(
                "--apply requires valid --expect-main, --expect-digest, and --expect-count from dry-run"
            )
    branches = pages("branches")
    opened = pages("pulls?state=open")
    closed = pages("pulls?state=closed")
    main_rows = [b for b in branches if b.get("name") == "main"]
    if len(main_rows) != 1:
        raise ReconciliationError("Exactly one main branch is required")
    actual_main = main_rows[0].get("commit", {}).get("sha")
    if not _valid_sha(actual_main):
        raise ReconciliationError("Invalid current main commit")
    selections = candidates(branches, opened, closed)
    digest = inventory_digest(actual_main, branches, selections)
    print(
        f"Repository {REPO}; main {actual_main}; branches {len(branches)}; eligible {len(selections)}"
    )
    print(f"Inventory SHA256: {digest}")
    for c in selections:
        print(
            f"{('DELETE' if args.apply else 'DRY-RUN')}  {c.name}  {c.sha}  {c.provenance}"
        )
    if not args.apply:
        print(
            "Dry run only. No branches changed. Review every candidate before deciding to apply."
        )
        print("To apply this exact inventory (on an authenticated local checkout):")
        print(
            f"python3.14 scripts/rfa_branch_cleanup.py --apply --expect-main {actual_main} --expect-digest {digest} --expect-count {len(selections)}"
        )
        return 0
    if (
        actual_main != args.expect_main
        or digest != args.expect_digest
        or len(selections) != args.expect_count
    ):
        raise ReconciliationError(
            "Branch inventory differs from reviewed dry-run; stop and re-audit"
        )
    verify_remote(args.remote)
    if ls_remote(args.remote, "refs/heads/main") != actual_main:
        raise ReconciliationError("Git remote main differs from verified GitHub main")
    for c in selections:
        # Re-check active PR references before every irreversible operation.
        # Concurrent PR creation in the last millisecond remains a race; GitHub
        # does not provide a transaction spanning these APIs and ref deletion.
        current_open = pages("pulls?state=open")
        if any(
            c.name in (_pr_branch(p, "head"), _pr_branch(p, "base"))
            for p in current_open
        ):
            raise ReconciliationError(f"A new open PR depends on {c.name}; halt")
        delete_with_lease(args.remote, c, actual_main)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        ReconciliationError,
        subprocess.CalledProcessError,
        json.JSONDecodeError,
    ) as exc:
        print(f"HALTED (fail-closed): {exc}", file=sys.stderr)
        raise SystemExit(2) from None
