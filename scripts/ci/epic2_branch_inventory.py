"""Inventory every remote Git branch against main for EPIC #2 provenance."""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

E2E_BRANCH = re.compile(
    r"(e2e|offline|synthetic|fixture|archive|qualification|artifact|"
    r"entrypoint|cli|workflow|nautilus|vectorbt)",
    re.IGNORECASE,
)
E2E_PATH = re.compile(
    r"(^|/)(rfa/e2e/|scripts/ci/|tests/.*e2e|docs/.*e2e)|"
    r"(qualification|artifact_inventory|entrypoint_inventory|synthetic_.*fixture)",
    re.IGNORECASE,
)


def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if check and result.returncode:
        raise RuntimeError(
            f"git {' '.join(args)} failed ({result.returncode}): {result.stderr.strip()}"
        )
    return result


def _pull_request_index(path: Path | None) -> dict[str, list[dict[str, Any]]]:
    if path is None:
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise TypeError("open pull-request inventory must be a JSON list")
    index: dict[str, list[dict[str, Any]]] = {}
    for item in payload:
        if not isinstance(item, dict):
            raise TypeError("pull-request inventory contains a non-object")
        branch = item.get("headRefName")
        number = item.get("number")
        url = item.get("url")
        if not isinstance(branch, str) or not branch:
            continue
        if type(number) is not int or number <= 0 or not isinstance(url, str):
            raise ValueError("pull-request inventory contains invalid identity")
        index.setdefault(branch, []).append({"number": number, "url": url})
    return index


def inventory_branches(
    repo: Path,
    *,
    main_ref: str = "origin/main",
    pull_requests: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    repo = repo.resolve()
    main_sha = _git(repo, "rev-parse", main_ref).stdout.strip()
    main_tree_sha = _git(repo, "rev-parse", f"{main_ref}^{{tree}}").stdout.strip()
    pr_index: dict[str, list[dict[str, Any]]] = {}
    for item in pull_requests or []:
        branch = item.get("headRefName")
        number = item.get("number")
        url = item.get("url")
        if isinstance(branch, str) and branch:
            if type(number) is not int or number <= 0 or not isinstance(url, str):
                raise ValueError("pull-request inventory contains invalid identity")
            pr_index.setdefault(branch, []).append({"number": number, "url": url})

    refs = _git(
        repo,
        "for-each-ref",
        "--format=%(refname:short)%09%(objectname)%09%(committerdate:iso8601-strict)%09%(subject)%09%(symref)",
        "refs/remotes/origin",
    ).stdout.splitlines()
    rows: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for line in refs:
        fields = line.split("\t", 4)
        if len(fields) != 5:
            raise ValueError(f"malformed remote ref row: {line!r}")
        ref_name, head_sha, commit_date, subject, symref = fields
        if symref or ref_name.endswith("/HEAD"):
            continue
        branch = ref_name.removeprefix("origin/")
        if branch in seen_names:
            raise ValueError(f"duplicate remote branch name: {branch}")
        seen_names.add(branch)

        tree_sha = _git(repo, "rev-parse", f"{ref_name}^{{tree}}").stdout.strip()
        file_count = len(
            [
                path for path in _git(repo, "ls-tree", "-r", "--name-only", ref_name)
                .stdout.splitlines()
                if path
            ]
        )
        # Compare the two current trees directly; never use merge-base to
        # decide which files are present or changed.
        changed_paths = sorted(
            set(_git(repo, "diff", "--name-only", main_ref, ref_name).stdout.splitlines())
        )
        relevant_paths = sorted(
            path for path in changed_paths if E2E_PATH.search(path)
        )

        # Ancestry and ahead/behind remain operational metadata only.
        merge_base_result = _git(
            repo, "merge-base", main_ref, ref_name, check=False
        )
        if merge_base_result.returncode:
            ancestry = "unrelated"
            ahead = None
            behind = None
        else:
            counts = _git(
                repo, "rev-list", "--left-right", "--count",
                f"{main_ref}...{ref_name}",
            ).stdout.split()
            if len(counts) != 2:
                raise ValueError(f"unexpected rev-list count for {branch}")
            behind, ahead = (int(counts[0]), int(counts[1]))
            if ahead == 0 and behind == 0:
                ancestry = "same-as-main"
            elif ahead == 0:
                ancestry = "behind-main"
            elif behind == 0:
                ancestry = "contains-main"
            else:
                ancestry = "diverged"

        name_relevant = branch == "main" or bool(E2E_BRANCH.search(branch))
        rows.append(
            {
                "branch": branch,
                "ref": ref_name,
                "head_sha": head_sha,
                "tree_sha": tree_sha,
                "file_count": file_count,
                "tree_identical_to_main": tree_sha == main_tree_sha,
                "ancestry": ancestry,
                "ahead_of_main": ahead,
                "behind_main": behind,
                "last_commit_date": commit_date,
                "last_commit_subject": subject,
                "open_pull_requests": sorted(
                    pr_index.get(branch, []), key=lambda pr: pr["number"]
                ),
                "changed_file_count": len(changed_paths),
                "changed_paths": changed_paths,
                "e2e_relevant": bool(name_relevant or relevant_paths),
                "relevance_basis": (
                    "branch-name-and-content-paths" if name_relevant and relevant_paths
                    else "branch-name" if name_relevant
                    else "content-paths" if relevant_paths
                    else "none"
                ),
                "relevant_paths": relevant_paths,
            }
        )

    rows.sort(key=lambda row: row["branch"])
    unique_heads = {row["head_sha"] for row in rows}
    tree_counts = Counter(row["tree_sha"] for row in rows)
    duplicate_tree_groups = [
        {
            "tree_sha": tree_sha,
            "count": count,
            "branches": sorted(
                row["branch"] for row in rows if row["tree_sha"] == tree_sha
            ),
        }
        for tree_sha, count in sorted(tree_counts.items())
        if count > 1
    ]
    ancestry_counts = dict(sorted(Counter(row["ancestry"] for row in rows).items()))
    return {
        "schema": "rfa/epic2-branch-inventory/2",
        "main_ref": main_ref,
        "main_sha": main_sha,
        "main_tree_sha": main_tree_sha,
        "summary": {
            "branch_count": len(rows),
            "unique_head_count": len(unique_heads),
            "duplicate_head_references": len(rows) - len(unique_heads),
            "unique_tree_count": len(tree_counts),
            "duplicate_tree_reference_count": len(rows) - len(tree_counts),
            "duplicate_tree_groups": duplicate_tree_groups,
            "tree_identical_to_main_count": sum(
                row["tree_identical_to_main"] for row in rows
            ),
            "branches_with_content_changes": sum(
                row["changed_file_count"] > 0 for row in rows
            ),
            "total_changed_file_paths": sum(row["changed_file_count"] for row in rows),
            "e2e_relevant_branch_count": sum(row["e2e_relevant"] for row in rows),
            "branches_with_open_prs": sum(bool(row["open_pull_requests"]) for row in rows),
            "ancestry_counts": ancestry_counts,
        },
        "branches": rows,
    }


def write_reports(inventory: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "branch-inventory.json").write_text(
        json.dumps(inventory, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    columns = (
        "branch", "ref", "head_sha", "tree_sha", "file_count",
        "tree_identical_to_main", "ancestry", "ahead_of_main", "behind_main",
        "last_commit_date", "last_commit_subject", "open_pull_requests",
        "changed_file_count", "changed_paths", "e2e_relevant",
        "relevance_basis", "relevant_paths",
    )
    with (output_dir / "branch-inventory.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in inventory["branches"]:
            writer.writerow(
                {
                    **row,
                    "open_pull_requests": ";".join(
                        f"#{pr['number']} {pr['url']}"
                        for pr in row["open_pull_requests"]
                    ),
                    "changed_paths": ";".join(row["changed_paths"]),
                    "relevant_paths": ";".join(row["relevant_paths"]),
                }
            )

    summary = inventory["summary"]
    lines = [
        "# EPIC #2 branch inventory",
        "",
        f"- Main ref: `{inventory['main_ref']}`",
        f"- Main SHA: `{inventory['main_sha']}`",
        f"- Main tree SHA: `{inventory['main_tree_sha']}`",
        f"- Branches: **{summary['branch_count']}**",
        f"- Unique branch heads: **{summary['unique_head_count']}**",
        f"- Duplicate head references: **{summary['duplicate_head_references']}**",
        f"- Unique trees: **{summary['unique_tree_count']}**",
        f"- Duplicate tree references: **{summary['duplicate_tree_reference_count']}**",
        f"- Tree-identical-to-main branches: **{summary['tree_identical_to_main_count']}**",
        f"- Branches with content changes: **{summary['branches_with_content_changes']}**",
        f"- Total changed file paths: **{summary['total_changed_file_paths']}**",
        f"- E2E-relevant branches: **{summary['e2e_relevant_branch_count']}**",
        f"- Branches with open PRs: **{summary['branches_with_open_prs']}**",
        "",
        "Content changes are computed by comparing current Git trees directly. "
        "Ancestry and ahead/behind values are operational metadata only.",
        "",
        "## Ancestry classification (metadata only)",
        "",
        "| Classification | Branches |",
        "|---|---:|",
    ]
    lines.extend(
        f"| {name} | {count} |"
        for name, count in summary["ancestry_counts"].items()
    )
    lines.extend(
        [
            "",
            "## Branches",
            "",
            "| Branch | Head SHA | Tree SHA | Files | Changed files | Tree=main | Ancestry | Ahead | Behind | Open PR | E2E relevant |",
            "|---|---|---|---:|---:|---|---|---:|---:|---|---|",
        ]
    )
    for row in inventory["branches"]:
        prs = ", ".join(
            f"[#{pr['number']}]({pr['url']})"
            for pr in row["open_pull_requests"]
        ) or "—"
        subject = row["last_commit_subject"].replace("|", "\\|")
        lines.append(
            f"| `{row['branch']}` | `{row['head_sha'][:12]}` | "
            f"`{row['tree_sha'][:12]}` | {row['file_count']} | "
            f"{row['changed_file_count']} | "
            f"{'yes' if row['tree_identical_to_main'] else 'no'} | "
            f"{row['ancestry']} | {row['ahead_of_main'] if row['ahead_of_main'] is not None else '—'} | "
            f"{row['behind_main'] if row['behind_main'] is not None else '—'} | "
            f"{prs} | {'yes' if row['e2e_relevant'] else 'no'} |"
        )
    (output_dir / "branch-inventory.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--main-ref", default="origin/main")
    parser.add_argument("--pull-requests", type=Path)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/epic2-branch-audit")
    )
    args = parser.parse_args()
    pull_requests = _pull_request_index(args.pull_requests)
    flattened_prs = [
        {"headRefName": branch, **pr}
        for branch, prs in pull_requests.items()
        for pr in prs
    ]
    result = inventory_branches(
        args.repo, main_ref=args.main_ref, pull_requests=flattened_prs
    )
    write_reports(result, args.output_dir)
    print(json.dumps(result["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
