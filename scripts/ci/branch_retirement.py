"""Fail-closed retirement of branches whose work is already in main.

Default mode is read-only. Apply mode deletes only unprotected refs proven
redundant by merged-PR provenance or ancestry, exact file-tree identity to
main or a merged PR, reviewed duplicate-tree mappings, or zero commits ahead
of main with a common ancestor. Distinct root snapshots remain preserved.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

API = "https://api.github.com"
NEXT_LINK = re.compile(r'<([^>]+)>;\s*rel="next"')


DUPLICATE_TREE_CANONICAL_BY_BRANCH = {
    "qualification/767-warning-numpy": "qualification/767-warning-vectorbt",
    "qualification/767-warning-requests-experimental": "qualification/767-warning-vectorbt",
    "qualification/767-warning-torch": "qualification/767-warning-vectorbt",
    "feat/issue-35-engine-lifecycle-state-machine": "feat/issue35-engine-lifecycle-qualified",
    "epic-2/14-news-append-only-revisions": "epic-2/18-deterministic-manifest-archive-replay",
    "fix/epic2-hidden-pca-identifiability-215": "feat/epic2-frozen-asof-pca-259",
    "chore/python-3135-only": "feat/epic2-latent-pca-identifiability-371",
    "fix/epic2-base-cash-tax-funding-229": "fix/epic2-cvar-sell-tax-lp-direction-231",
    "fix/epic2-latent-state-comparability-249": "feat/epic2-raw-price-h5-325",
    "epic-2/21-nautilus-native-order-clock": "epic-2/22-tri-engine-model-divergence",
    "fix/epic2-tax-cost-reconcile-211": "fix/epic2-tax-evaluator-source-contract-217",
    "feat/epic2-event-record-car-320": "feat/epic2-local-research-audit-chain-360",
    "feature/drive-news-plugin-rfa-tools": "master",
}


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


def fetch_tree_blob_map(repo: str, tree_sha: str, token: str) -> dict[str, str]:
    """Fetch a complete immutable path-to-blob map for a Git tree."""
    payload, _ = api_json(
        "GET", endpoint(repo, f"git/trees/{tree_sha}?recursive=1"), token
    if not isinstance(payload, dict):
        raise RetirementError(f"Cannot verify complete Git tree {tree_sha}")
    entries = payload.get("tree")
    if payload.get("truncated") is True or not isinstance(entries, list):
        raise RetirementError(f"Cannot verify complete Git tree {tree_sha}")
        raise RetirementError(f"Cannot verify complete Git tree {tree_sha}")
    blobs = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise RetirementError(f"Invalid entry in Git tree {tree_sha}")
        if entry.get("type") != "blob":
            continue
        if not isinstance(name, str) or not isinstance(sha, str) or len(sha) != 40:
            raise RetirementError(f"Invalid blob entry in Git tree {tree_sha}")
        blobs[name] = sha
    return blobs


def fetch_branch_details(repo: str, branches: list[dict], token: str) -> dict[str, dict | None]:
    """Fetch immutable commit/tree fingerprints for every listed branch head."""
    def fetch_one(branch: dict) -> tuple[str, dict | None]:
        name = branch.get("name")
        if not isinstance(name, str):
            raise RetirementError("Branch inventory contains an invalid name")
        payload, _ = api_json("GET", branch_url(repo, name), token)
        if payload is None:
            return name, None
        commit = payload.get("commit") or {}
        commit_data = commit.get("commit") or {}
        tree = commit_data.get("tree") or {}
        parents = commit.get("parents")
        if (
            not isinstance(commit.get("sha"), str)
            or not isinstance(tree.get("sha"), str)
            or not isinstance(parents, list)
        ):
            raise RetirementError(f"Invalid commit/tree metadata for {name}")
        return name, {
            "sha": commit["sha"],
            "tree_sha": tree["sha"],
            "parent_count": len(parents),
            "protected": payload.get("protected"),
        }

    details = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for name, detail in pool.map(fetch_one, branches):
            details[name] = detail
    return details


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


def merged_pr_tree_index(
    repo: str, merged_heads: list[dict], details: dict[str, dict | None], token: str
) -> dict[str, dict]:
    """Map exact file-tree fingerprints of PR heads already merged into main."""
    index: dict[str, dict] = {}
    for merged in merged_heads:
        detail = details.get(merged["branch"])
        tree_sha = (
            detail.get("tree_sha")
            if detail and detail.get("sha") == merged["sha"]
            else None
        )
        if tree_sha is None:
            payload, _ = api_json(
                "GET",
                endpoint(repo, f"git/commits/{quote(merged['sha'], safe='')}"),
                token,
            )
            tree_sha = (payload or {}).get("tree", {}).get("sha")
        if isinstance(tree_sha, str):
            index.setdefault(tree_sha, merged)
    return index


def duplicate_tree_reason(
    branch_name: str, tree_sha: str | None, details: dict[str, dict | None]
) -> str | None:
    canonical = DUPLICATE_TREE_CANONICAL_BY_BRANCH.get(branch_name)
    if canonical is None or tree_sha is None:
        return None
    canonical_detail = details.get(canonical)
    if canonical_detail and canonical_detail.get("tree_sha") == tree_sha:
        return f"exact duplicate file tree of {canonical}; canonical ref retained"
    return None


def branch_decision(
    branch: dict,
    merged_heads: dict[str, set[str]],
    active_refs: set[str],
    comparison: dict | None,
    merged_ancestor: dict | None = None,
    tree_equivalent_reason: str | None = None,
    root_commit: bool = False,
    snapshot_consistent: bool = True,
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
    if not snapshot_consistent:
        return "preserve", "branch moved or disappeared during inventory"
    if sha in merged_heads.get(name, set()):
        return "delete", "unchanged head of a merged PR directly into main"
    if merged_ancestor is not None:
        return "delete", (
            f"branch is an ancestor of merged PR #{merged_ancestor.get('number')} "
            f"({merged_ancestor.get('branch')})"
        )
    if tree_equivalent_reason:
        return "delete", tree_equivalent_reason
    if root_commit and comparison is None:
        return "preserve", "root snapshot with no Git parents; tree-level reconciliation required"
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
        "branch", "head_sha", "tree_sha", "parent_count", "tree_group_size",
        "duplicate_tree_canonical", "protected", "ancestry", "ahead_by",
        "behind_by", "decision",
        "reason", "deleted",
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
        f"- Root snapshots: **{report['summary']['root_snapshots']}**",
        f"- Unique file trees: **{report['summary']['unique_tree_count']}**",
        f"- Duplicate tree groups: **{report['summary']['duplicate_tree_groups']}**",
        "",
        "| Branch | Tree SHA | Parents | Decision | Ahead | Behind | Reason |",
        "|---|---|---:|---|---:|---:|---|",
    ]
    for row in report["branches"]:
        ahead = row["ahead_by"] if row["ahead_by"] is not None else "—"
        behind = row["behind_by"] if row["behind_by"] is not None else "—"
        tree_prefix = (row["tree_sha"] or "—")[:12]
        parents = row["parent_count"] if row["parent_count"] is not None else "—"
        lines.append(
            f"| `{row['branch']}` | `{tree_prefix}` | {parents} | "
            f"{row['decision']} | {ahead} | {behind} | {row['reason']} |"
        )
    if report["tree_groups"]:
        lines.extend(["", "## Duplicate file-tree groups", ""])
        for group in report["tree_groups"]:
            lines.append(
                f"- `{group['tree_sha']}` ({group['count']} refs): "
                + ", ".join(f"`{name}`" for name in group["branches"])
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


def remote_ref_sha(ref: str) -> str | None:
    output = git("ls-remote", "origin", ref)
    if not output:
        return None
    fields = output.split()
    if len(fields) != 2 or fields[1] != ref:
        raise RetirementError(f"Unexpected ls-remote response for {ref}")
    return fields[0]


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
    current_main_sha = remote_ref_sha("refs/heads/main")
    if current_main_sha != main_sha:
        raise RetirementError("main moved during cleanup; stop and re-audit")
    ref = f"refs/heads/{row['branch']}"
    current_sha = remote_ref_sha(ref)
    if current_sha is None:
        row["deleted"] = True
        row["reason"] += "; already absent before lease"
        return
    if current_sha != row["head_sha"]:
        raise RetirementError(f"Branch SHA changed during cleanup: {row['branch']}")
    current, _ = api_json("GET", branch_url(repo, row["branch"]), token)
    if (
        not current
        or current["commit"]["sha"] != row["head_sha"]
        or current.get("protected") is not False
    ):
        raise RetirementError(f"Branch changed or protected during cleanup: {row['branch']}")
    canonical = row.get("duplicate_tree_canonical")
    if canonical:
        canonical_branch, _ = api_json("GET", branch_url(repo, canonical), token)
        canonical_tree = (
            ((canonical_branch or {}).get("commit") or {})
            .get("commit", {})
            .get("tree", {})
            .get("sha")
        )
        if not canonical_branch or canonical_tree != row.get("tree_sha"):
            raise RetirementError(
                f"Canonical tree changed; refusing to delete {row['branch']}"
            )
    latest_pulls = paginate(endpoint(repo, "pulls?state=open&per_page=100"), token)
    if row["branch"] in open_pr_refs(latest_pulls):
        raise RetirementError(f"An open PR now references {row['branch']}; stop")
    # The explicit lease makes GitHub reject deletion if the ref moved after
    # the ls-remote/API rechecks; no unconditional REST DELETE is used.
    git(
        "push",
        f"--force-with-lease={ref}:{row['head_sha']}",
        "origin",
        f":{ref}",
    )
    row["deleted"] = True


def write_manifest_report(outdir: Path, report: dict) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "branch-retirement-apply.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    columns = (
        "branch", "head_sha", "tree_sha", "duplicate_tree_canonical",
        "provenance", "decision", "reason", "deleted",
    )
    with (outdir / "branch-retirement-apply.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in columns} for row in report["branches"])
    lines = [
        "# Branch retirement manifest application",
        "",
        f"- Repository: `{report['repository']}`",
        f"- Main SHA: `{report['main_sha']}`",
        f"- Manifest candidates: **{report['summary']['manifest_candidates']}**",
        f"- Batch PR branch candidates: **{report['summary']['batch_branch_candidates']}**",
        f"- Deleted or already absent: **{report['summary']['deleted']}**",
        "",
        "| Branch | Provenance | Decision | Deleted | Reason |",
        "|---|---|---|---:|---|",
    ]
    for row in report["branches"]:
        lines.append(
            f"| `{row['branch']}` | {row['provenance']} | {row['decision']} | "
            f"{row['deleted']} | {row['reason']} |"
        )
    (outdir / "branch-retirement-apply.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def run_manifest(
    repo: str, token: str, manifest_path: Path, outdir: Path
) -> dict:
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RetirementError(f"Cannot read retirement manifest: {exc}") from None
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema") != "rfa/branch-retirement-manifest/1"
        or manifest.get("repository") != repo
        or not isinstance(manifest.get("expected_main_sha"), str)
        or len(manifest.get("expected_main_sha", "")) != 40
        or not isinstance(manifest.get("candidates"), list)
        or manifest.get("candidate_count") != len(manifest.get("candidates", []))
    ):
        raise RetirementError("Invalid branch-retirement manifest schema or repository")
    candidate_names = [
        item.get("branch") for item in manifest["candidates"] if isinstance(item, dict)
    ]
    if (
        len(candidate_names) != len(manifest["candidates"])
        or len(set(candidate_names)) != len(candidate_names)
        or any(name in ("main", "master") for name in candidate_names)
    ):
        raise RetirementError("Manifest candidates must be unique non-default branches")

    event_path = os.environ.get("GITHUB_EVENT_PATH")
    if not event_path:
        raise RetirementError("GITHUB_EVENT_PATH is required for manifest application")
    try:
        event = json.loads(Path(event_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RetirementError(f"Cannot read merged-PR event payload: {exc}") from None
    pr = event.get("pull_request") or {}
    base = pr.get("base") or {}
    head = pr.get("head") or {}
    head_repo = head.get("repo") or {}
    if (
        pr.get("merged") is not True
        or base.get("ref") != "main"
        or base.get("sha") != manifest["expected_main_sha"]
        or not isinstance(head.get("ref"), str)
        or not head["ref"].startswith("ops/branch-retirement-batch-")
        or head_repo.get("full_name") != repo
    ):
        raise RetirementError("Merged PR event does not match the approved retirement batch")
    main_sha = pr.get("merge_commit_sha")
    if not isinstance(main_sha, str) or len(main_sha) != 40:
        raise RetirementError("Merged PR event has no valid merge commit SHA")

    verify_remote(repo)
    if remote_ref_sha("refs/heads/main") != main_sha:
        raise RetirementError("main does not point to the retirement batch merge commit")

    pulls = paginate(endpoint(repo, "pulls?state=all&per_page=100"), token)
    merged_heads = merged_head_index(pulls, repo)
    candidates = list(manifest["candidates"])
    candidates.append({
        "branch": head["ref"],
        "head_sha": head.get("sha"),
        "tree_sha": None,
        "provenance": "batch_pr",
        "duplicate_tree_canonical": None,
        "reason": f"branch for merged retirement batch PR #{pr.get('number')}",
    })
    content_candidates = [
        item for item in manifest["candidates"]
        if isinstance(item, dict) and item.get("provenance") == "content_reconciled"
    ]
    main_blobs = {}
    if content_candidates:
        main_branch, _ = api_json("GET", branch_url(repo, "main"), token)
        main_tree_sha = (
            ((main_branch or {}).get("commit") or {})
            .get("commit", {})
            .get("tree", {})
            .get("sha")
        )
        if not isinstance(main_tree_sha, str) or len(main_tree_sha) != 40:
            raise RetirementError("Cannot verify main Git tree for content reconciliation")
        main_blobs = fetch_tree_blob_map(repo, main_tree_sha, token)

    report = {
        "schema": "rfa/branch-retirement-apply-report/1",
        "repository": repo,
        "main_sha": main_sha,
        "manifest": str(manifest_path),
        "summary": {
            "manifest_candidates": len(manifest["candidates"]),
            "batch_branch_candidates": 1,
            "candidates": len(candidates),
            "deleted": 0,
        },
        "branches": [],
    }
    write_manifest_report(outdir, report)

    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise RetirementError("Manifest contains a malformed candidate")
        name = candidate.get("branch")
        sha = candidate.get("head_sha")
        provenance = candidate.get("provenance")
        if (
            not isinstance(name, str)
            or not isinstance(sha, str)
            or len(sha) != 40
            or provenance not in ("merged_pr", "duplicate_tree", "content_reconciled", "batch_pr")
        ):
            raise RetirementError("Manifest candidate has invalid identity or provenance")
        if provenance == "merged_pr" and sha not in merged_heads.get(name, set()):
            raise RetirementError(
                f"Manifest provenance no longer matches a merged main PR: {name}"
            )
        if provenance == "duplicate_tree" and (
            not isinstance(candidate.get("duplicate_tree_canonical"), str)
            or not isinstance(candidate.get("tree_sha"), str)
        ):
            raise RetirementError(f"Duplicate candidate lacks canonical tree proof: {name}")
        if provenance == "content_reconciled":
            tree_sha = candidate.get("tree_sha")
            reconciled_paths = candidate.get("reconciled_paths")
            if (
                not isinstance(tree_sha, str)
                or len(tree_sha) != 40
                or not isinstance(reconciled_paths, list)
                or not reconciled_paths
            ):
                raise RetirementError(f"Content-reconciled candidate lacks tree/path proof: {name}")
            source_branch, _ = api_json("GET", branch_url(repo, name), token)
            source_commit = (source_branch or {}).get("commit") or {}
            source_tree_sha = ((source_commit.get("commit") or {}).get("tree") or {}).get("sha")
            if source_commit.get('sha') != sha or source_tree_sha != tree_sha:
                raise RetirementError(f"Content-reconciled source branch changed: {name}")
            source_blobs = fetch_tree_blob_map(repo, tree_sha, token)
            seen_paths = set()
            for item in reconciled_paths:
                if not isinstance(item, dict):
                    raise RetirementError(f"Malformed reconciled path proof for {name}")
                file_path = item.get("path")
                source_blob = item.get("source_blob_sha")
                main_blob = item.get("main_blob_sha")
                if (
                    not isinstance(file_path, str)
                    or not file_path
                    or file_path in seen_paths
                    or not isinstance(source_blob, str)
                    or len(source_blob) != 40
                    or not isinstance(main_blob, str)
                    or len(main_blob) != 40
                    or source_blobs.get(file_path) != source_blob
                    or main_blobs.get(file_path) != main_blob
                ):
                    raise RetirementError(f"Reconciled source/main blob proof failed for {name}:{file_path}")
                seen_paths.add(file_path)

        if provenance == "batch_pr" and (
            name != head.get("ref") or sha != head.get("sha")
        ):
            raise RetirementError("Batch branch candidate does not match merged PR head")

        row = {
            "branch": name,
            "head_sha": sha,
            "tree_sha": candidate.get("tree_sha"),
            "parent_count": candidate.get("parent_count"),
            "tree_group_size": candidate.get("tree_group_size", 0),
            "reconciled_path_count": len(candidate.get("reconciled_paths", [])),
            "duplicate_tree_canonical": candidate.get("duplicate_tree_canonical"),
            "provenance": provenance,
            "protected": False,
            "ancestry": provenance,
            "ahead_by": None,
            "behind_by": None,
            "decision": "delete",
            "reason": candidate.get("reason", "approved by retirement manifest"),
            "deleted": False,
        }
        delete_with_lease(repo, row, main_sha, token)
        report["branches"].append(row)
        if row["deleted"]:
            report["summary"]["deleted"] += 1
        write_manifest_report(outdir, report)
        print(f"{'DELETED' if row['deleted'] else 'PRESERVED'} {name}: {row['reason']}")
    return report


def run(repo: str, token: str, *, apply: bool, outdir: Path) -> dict:
    branches = paginate(endpoint(repo, "branches?per_page=100"), token)
    pulls = paginate(endpoint(repo, "pulls?state=all&per_page=100"), token)
    active_refs = open_pr_refs(pulls)
    merged_heads = merged_head_index(pulls, repo)
    merged_heads_for_ancestry = merged_pr_heads(pulls, repo)
    details = fetch_branch_details(repo, branches, token)
    main_rows = [b for b in branches if b.get("name") == "main"]
    if len(main_rows) != 1:
        raise RetirementError("Expected exactly one main branch")
    main_sha = (main_rows[0].get("commit") or {}).get("sha")
    main_detail = details.get("main")
    if (
        not isinstance(main_sha, str)
        or len(main_sha) != 40
        or not main_detail
        or main_detail.get("sha") != main_sha
    ):
        raise RetirementError("main moved or has invalid tree metadata during inventory")
    main_tree_sha = main_detail["tree_sha"]
    merged_trees = merged_pr_tree_index(
        repo, merged_heads_for_ancestry, details, token
    )

    tree_members: dict[str, list[str]] = {}
    for name, detail in details.items():
        if detail and isinstance(detail.get("tree_sha"), str):
            tree_members.setdefault(detail["tree_sha"], []).append(name)
    tree_groups = [
        {"tree_sha": tree_sha, "count": len(names), "branches": sorted(names)}
        for tree_sha, names in tree_members.items()
        if len(names) > 1
    ]
    tree_groups.sort(key=lambda group: (-group["count"], group["tree_sha"]))
    tree_group_sizes = {
        tree_sha: len(names) for tree_sha, names in tree_members.items()
    }

    rows: list[dict] = []
    candidates: list[dict] = []
    for branch in branches:
        name = branch.get("name")
        sha = (branch.get("commit") or {}).get("sha")
        detail = details.get(name) if isinstance(name, str) else None
        snapshot_consistent = bool(detail and detail.get("sha") == sha)
        tree_sha = detail.get("tree_sha") if detail else None
        parent_count = detail.get("parent_count") if detail else None
        tree_equivalent_reason = None
        if snapshot_consistent and tree_sha == main_tree_sha and name not in ("main", "master"):
            tree_equivalent_reason = "identical file tree to main despite ancestry difference"
        elif snapshot_consistent and tree_sha in merged_trees:
            merged = merged_trees[tree_sha]
            tree_equivalent_reason = (
                f"identical file tree to merged PR #{merged.get('number')} "
                f"({merged.get('branch')})"
            )
        elif snapshot_consistent and isinstance(name, str):
            tree_equivalent_reason = duplicate_tree_reason(name, tree_sha, details)

        comparison = None
        if (
            snapshot_consistent
            and tree_equivalent_reason is None
            and parent_count != 0
            and isinstance(name, str)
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
            branch,
            merged_heads,
            active_refs,
            comparison,
            ancestor,
            tree_equivalent_reason,
            root_commit=parent_count == 0,
            snapshot_consistent=snapshot_consistent,
        )
        if comparison:
            ancestry = comparison.get("status")
        elif tree_equivalent_reason:
            ancestry = "tree-identical"
        elif parent_count == 0:
            ancestry = "root-snapshot"
        elif "unrelated history" in reason:
            ancestry = "unrelated"
        elif "merged PR" in reason:
            ancestry = "merged-pr"
        else:
            ancestry = "not-compared"
        row = {
            "branch": name,
            "head_sha": sha,
            "tree_sha": tree_sha,
            "parent_count": parent_count,
            "tree_group_size": tree_group_sizes.get(tree_sha, 0),
            "duplicate_tree_canonical": (
                DUPLICATE_TREE_CANONICAL_BY_BRANCH.get(name)
                if tree_equivalent_reason
                and tree_equivalent_reason.startswith("exact duplicate file tree of ")
                else None
            ),
            "protected": branch.get("protected"),
            "ancestry": ancestry,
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
        "schema": "rfa/branch-retirement-inventory/2",
        "repository": repo,
        "main_sha": main_sha,
        "main_tree_sha": main_tree_sha,
        "summary": {
            "branches_inspected": len(branches),
            "candidates": len(candidates),
            "deleted": 0,
            "root_snapshots": sum(
                detail is not None and detail.get("parent_count") == 0
                for detail in details.values()
            ),
            "unique_tree_count": len(tree_members),
            "duplicate_tree_groups": len(tree_groups),
            "branches_identical_to_main": sum(
                name != "main"
                and detail is not None
                and detail.get("tree_sha") == main_tree_sha
                for name, detail in details.items()
            ),
        },
        "tree_groups": tree_groups,
        "branches": rows,
    }
    write_report(outdir, report)
    print(
        f"Repository {repo}; main {main_sha}; inspected {len(branches)}; "
        f"root snapshots {report['summary']['root_snapshots']}; "
        f"duplicate tree groups {len(tree_groups)}; "
        f"safe candidates {len(candidates)}; apply={apply}"
    )
    for row in candidates:
        print(
            f"{'DELETE' if apply else 'DRY-RUN'} {row['branch']} "
            f"{row['head_sha']} — {row['reason']}"
        )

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
    parser.add_argument("--apply-manifest", type=Path, help="Apply a reviewed, SHA-pinned retirement manifest")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/branch-retirement"))
    args = parser.parse_args()
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    token = os.environ.get("GITHUB_TOKEN", "")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
        raise RetirementError("GITHUB_REPOSITORY is missing or invalid")
    if not token:
        raise RetirementError("GITHUB_TOKEN is required")
    if args.apply_manifest:
        run_manifest(repo, token, args.apply_manifest, args.output_dir)
    else:
        run(repo, token, apply=args.apply, outdir=args.output_dir)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RetirementError as exc:
        raise SystemExit(f"HALTED (fail-closed): {exc}") from None
