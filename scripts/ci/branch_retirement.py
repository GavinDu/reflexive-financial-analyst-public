"""Fail-closed retirement of branches whose work is already in main.

Default mode is read-only. Apply mode deletes only unprotected refs that are
either unchanged heads of merged PRs directly into main, or have zero commits
ahead of main with a common ancestor. Divergent and unrelated histories stay.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

API = "https://api.github.com"
NEXT_LINK = re.compile(r'<([^>]+)>;\s*rel="next"')


class RetirementError(RuntimeError):
    pass


def api_json(method: str, url: str, token: str):
    request = Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "rfa-branch-retirement",
        },
        method=method,
    )
    try:
        with urlopen(request, timeout=30) as response:
            body = response.read()
            return (json.loads(body) if body else None), response.headers
    except HTTPError as exc:
        if method == "GET" and exc.code == 404:
            return None, exc.headers
        raise RetirementError(f"GitHub API {method} failed ({exc.code})") from None
    except (URLError, TimeoutError) as exc:
        raise RetirementError(f"GitHub API request failed: {exc}") from None


def paginate(url: str, token: str) -> list[dict]:
    rows: list[dict] = []
    while url:
        payload, headers = api_json("GET", url, token)
        if not isinstance(payload, list) or any(not isinstance(x, dict) for x in payload):
            raise RetirementError(f"Invalid paginated response: {url}")
        rows.extend(payload)
        link = headers.get("Link", "")
        match = NEXT_LINK.search(link)
        url = match.group(1) if match else ""
    return rows


def endpoint(repo: str, path: str) -> str:
    return f"{API}/repos/{repo}/{path.lstrip('/')}"


def branch_url(repo: str, name: str) -> str:
    return endpoint(repo, f"branches/{quote(name, safe='')}")


def open_pr_refs(pulls: list[dict]) -> set[str]:
    refs: set[str] = set()
    for pr in pulls:
        if pr.get("state") != "open":
            continue
        for side in ("head", "base"):
            ref = pr.get(side, {}).get("ref")
            if isinstance(ref, str) and ref:
                refs.add(ref)
    return refs


def merged_head_index(pulls: list[dict], repo: str) -> dict[str, set[str]]:
    index: dict[str, set[str]] = {}
    for pr in pulls:
        head = pr.get("head") or {}
        base = pr.get("base") or {}
        head_repo = head.get("repo") or {}
        name, sha = head.get("ref"), head.get("sha")
        if (
            pr.get("merged_at")
            and base.get("ref") == "main"
            and head_repo.get("full_name") == repo
            and isinstance(name, str)
            and isinstance(sha, str)
        ):
            index.setdefault(name, set()).add(sha)
    return index


def merged_pr_heads(pulls: list[dict], repo: str) -> list[dict]:
    heads = []
    for pr in pulls:
        head = pr.get("head") or {}
        base = pr.get("base") or {}
        head_repo = head.get("repo") or {}
        if (
            pr.get("merged_at")
            and base.get("ref") == "main"
            and head_repo.get("full_name") == repo
            and isinstance(head.get("ref"), str)
            and isinstance(head.get("sha"), str)
        ):
            heads.append({
                "number": pr.get("number"),
                "branch": head["ref"],
                "sha": head["sha"],
            })
    return heads


def merged_pr_ancestor(
    repo: str, branch_sha: str, merged_heads: list[dict], token: str
) -> dict | None:
    for merged in merged_heads:
        if branch_sha == merged["sha"]:
            return merged
        url = endpoint(
            repo,
            f"compare/{quote(branch_sha, safe='')}...{quote(merged['sha'], safe='')}",
        )
        comparison, _ = api_json("GET", url, token)
        if (
            isinstance(comparison, dict)
            and comparison.get("behind_by") == 0
            and isinstance(comparison.get("ahead_by"), int)
        ):
            return merged
    return None


def branch_decision(
    branch: dict,
    merged_heads: dict[str, set[str]],
    active_refs: set[str],
    comparison: dict | None,
    merged_ancestor: dict | None = None,
) -> tuple[str, str]:
    name = branch.get("name")
    sha = (branch.get("commit") or {}).get("sha")
    if not isinstance(name, str) or not isinstance(sha, str):
        return "preserve", "invalid branch identity"
    if name in ("main", "master"):
        return "preserve", "default or historical protected name"
    if branch.get("protected") is not False:
        return "preserve", "protected or protection status unknown"
    if name in active_refs:
        return "preserve", "referenced by an open pull request"
    if sha in merged_heads.get(name, set()):
        return "delete", "unchanged head of a merged PR directly into main"
    if merged_ancestor is not None:
        return "delete", (
            f"branch is an ancestor of merged PR #{merged_ancestor.get('number')} "
            f"({merged_ancestor.get('branch')})"
        )
    if comparison is None:
        return "preserve", "unrelated history or comparison unavailable"
    ahead = comparison.get("ahead_by")
    behind = comparison.get("behind_by")
    if type(ahead) is int and ahead == 0 and type(behind) is int:
        return "delete", "zero commits ahead of main; branch work is already contained"
    if type(ahead) is int and ahead > 0:
        return "preserve", f"{ahead} unique commit(s) remain ahead of main"
    return "preserve", "comparison did not prove redundancy"


def compare_branch(repo: str, branch: str, token: str) -> dict | None:
    url = endpoint(
        repo,
        f"compare/main...{quote(branch, safe='')}",
    )
    payload, _ = api_json("GET", url, token)
    if payload is None:
        return None
    if not isinstance(payload, dict):
        raise RetirementError(f"Invalid compare response for {branch}")
    return payload


def write_report(outdir: Path, report: dict) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "branch-retirement-inventory.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    columns = (
        "branch", "head_sha", "protected", "ancestry", "ahead_by",
        "behind_by", "decision", "reason", "deleted",
    )
    with (outdir / "branch-retirement-inventory.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(report["branches"])
    lines = [
        "# Branch retirement inventory",
        "",
        f"- Repository: `{report['repository']}`",
        f"- Main SHA: `{report['main_sha']}`",
        f"- Branches inspected: **{report['summary']['branches_inspected']}**",
        f"- Proven deletion candidates: **{report['summary']['candidates']}**",
        f"- Branches deleted: **{report['summary']['deleted']}**",
        "",
        "| Branch | Decision | Ahead | Behind | Reason |",
        "|---|---|---:|---:|---|",
    ]
    for row in report["branches"]:
        ahead = row["ahead_by"] if row["ahead_by"] is not None else "—"
        behind = row["behind_by"] if row["behind_by"] is not None else "—"
        lines.append(
            f"| `{row['branch']}` | {row['decision']} | {ahead} | {behind} | {row['reason']} |"
        )
    (outdir / "branch-retirement-inventory.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], capture_output=True, text=True, check=False
    )
    if result.returncode:
        raise RetirementError(f"Git command failed: {' '.join(args)}: {result.stderr.strip()}")
    return result.stdout.strip()


def verify_remote(repo: str) -> None:
    remote = git("remote", "get-url", "origin")
    allowed = {
        f"https://github.com/{repo}",
        f"https://github.com/{repo}.git",
        f"git@github.com:{repo}",
        f"git@github.com:{repo}.git",
        f"ssh://git@github.com/{repo}.git",
    }
    if remote not in allowed:
        raise RetirementError(f"Refusing unexpected origin URL: {remote}")


def delete_with_lease(repo: str, row: dict, main_sha: str, token: str) -> None:
    current_main, _ = api_json("GET", branch_url(repo, "main"), token)
    if not current_main or current_main["commit"]["sha"] != main_sha:
        raise RetirementError("main moved during cleanup; stop and re-audit")
    current, _ = api_json("GET", branch_url(repo, row["branch"]), token)
    if not current:
        row["deleted"] = True
        row["reason"] += "; already absent before lease"
        return
    if (
        current["commit"]["sha"] != row["head_sha"]
        or current.get("protected") is not False
    ):
        raise RetirementError(f"Branch changed or protected during cleanup: {row['branch']}")
    latest_pulls = paginate(endpoint(repo, "pulls?state=open&per_page=100"), token)
    if row["branch"] in open_pr_refs(latest_pulls):
        raise RetirementError(f"An open PR now references {row['branch']}; stop")
    ref = f"refs/heads/{row['branch']}"
    # The explicit lease makes GitHub reject deletion if the ref moved after
    # the API recheck; this is safer than an unconditional REST DELETE.
    git(
        "push",
        f"--force-with-lease={ref}:{row['head_sha']}",
        "origin",
        f":{ref}",
    )
    row["deleted"] = True


def run(repo: str, token: str, *, apply: bool, outdir: Path) -> dict:
    branches = paginate(endpoint(repo, "branches?per_page=100"), token)
    pulls = paginate(endpoint(repo, "pulls?state=all&per_page=100"), token)
    active_refs = open_pr_refs(pulls)
    merged_heads = merged_head_index(pulls, repo)
    merged_heads_for_ancestry = merged_pr_heads(pulls, repo)
    main_rows = [b for b in branches if b.get("name") == "main"]
    if len(main_rows) != 1:
        raise RetirementError("Expected exactly one main branch")
    main_sha = (main_rows[0].get("commit") or {}).get("sha")
    if not isinstance(main_sha, str) or len(main_sha) != 40:
        raise RetirementError("Invalid main SHA")

    rows: list[dict] = []
    candidates: list[dict] = []
    for branch in branches:
        name = branch.get("name")
        sha = (branch.get("commit") or {}).get("sha")
        comparison = None
        if (
            isinstance(name, str)
            and name not in ("main", "master")
            and branch.get("protected") is False
            and name not in active_refs
            and sha not in merged_heads.get(name, set())
        ):
            comparison = compare_branch(repo, name, token)
        ancestor = None
        if (
            comparison is not None
            and isinstance(comparison.get("ahead_by"), int)
            and comparison["ahead_by"] > 0
            and isinstance(sha, str)
        ):
            ancestor = merged_pr_ancestor(
                repo, sha, merged_heads_for_ancestry, token
            )
        decision, reason = branch_decision(
            branch, merged_heads, active_refs, comparison, ancestor
        )
        row = {
            "branch": name,
            "head_sha": sha,
            "protected": branch.get("protected"),
            "ancestry": (
                comparison.get("status") if comparison
                else "unrelated" if "unrelated history" in reason
                else "merged-pr" if "merged PR" in reason
                else "not-compared"
            ),
            "ahead_by": comparison.get("ahead_by") if comparison else None,
            "behind_by": comparison.get("behind_by") if comparison else None,
            "decision": decision,
            "reason": reason,
            "deleted": False,
        }
        rows.append(row)
        if decision == "delete":
            candidates.append(row)

    report = {
        "schema": "rfa/branch-retirement-inventory/1",
        "repository": repo,
        "main_sha": main_sha,
        "summary": {
            "branches_inspected": len(branches),
            "candidates": len(candidates),
            "deleted": 0,
        },
        "branches": rows,
    }
    write_report(outdir, report)
    print(
        f"Repository {repo}; main {main_sha}; inspected {len(branches)}; "
        f"safe candidates {len(candidates)}; apply={apply}"
    )
    for row in candidates:
        print(f"{'DELETE' if apply else 'DRY-RUN'} {row['branch']} {row['head_sha']} — {row['reason']}")

    if apply:
        verify_remote(repo)
        for row in candidates:
            delete_with_lease(repo, row, main_sha, token)
            if row["deleted"]:
                report["summary"]["deleted"] += 1
                print(f"DELETED {row['branch']}")
            write_report(outdir, report)

    write_report(outdir, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Delete only proven redundant branch refs")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/branch-retirement"))
    args = parser.parse_args()
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    token = os.environ.get("GITHUB_TOKEN", "")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
        raise RetirementError("GITHUB_REPOSITORY is missing or invalid")
    if not token:
        raise RetirementError("GITHUB_TOKEN is required")
    run(repo, token, apply=args.apply, outdir=args.output_dir)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RetirementError as exc:
        raise SystemExit(f"HALTED (fail-closed): {exc}") from None
