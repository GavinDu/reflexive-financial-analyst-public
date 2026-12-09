"""Compare root-snapshot branch trees with current main without merging or deleting refs."""

from __future__ import annotations

import csv
import json
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from branch_retirement import RetirementError, api_json, endpoint


def fetch_tree(repo: str, tree_sha: str, token: str) -> dict:
    url = endpoint(repo, f"git/trees/{tree_sha}?recursive=1")
    last_error = None
    for attempt in range(4):
        try:
            payload, _ = api_json("GET", url, token)
            if not isinstance(payload, dict) or not isinstance(payload.get("tree"), list):
                raise RetirementError(f"Invalid tree response for {tree_sha}")
            if payload.get("truncated"):
                raise RetirementError(f"Git tree response truncated for {tree_sha}")
            return payload
        except RetirementError as exc:
            last_error = exc
            if attempt == 3:
                break
            time.sleep(2**attempt)
    raise last_error or RetirementError(f"Unable to fetch tree {tree_sha}")


def blob_map(tree: dict) -> dict[str, str]:
    return {
        item["path"]: item["sha"]
        for item in tree["tree"]
        if item.get("type") == "blob"
        and isinstance(item.get("path"), str)
        and isinstance(item.get("sha"), str)
    }


def main() -> int:
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    token = os.environ.get("GITHUB_TOKEN", "")
    inventory_path = Path("artifacts/branch-retirement/branch-retirement-inventory.json")
    if not inventory_path.is_file():
        raise RetirementError("Branch retirement inventory is missing")
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    rows = inventory.get("branches", [])
    main_rows = [row for row in rows if row.get("branch") == "main"]
    if len(main_rows) != 1 or not main_rows[0].get("tree_sha"):
        raise RetirementError("Inventory does not contain exactly one main tree")
    main_tree_sha = main_rows[0]["tree_sha"]
    main_files = blob_map(fetch_tree(repo, main_tree_sha, token))

    snapshots = [
        row for row in rows
        if row.get("parent_count") == 0 and row.get("branch") not in ("main", "master")
        and isinstance(row.get("tree_sha"), str)
    ]

    def inspect(row: dict) -> dict:
        files = blob_map(fetch_tree(repo, row["tree_sha"], token))
        added = sorted(path for path in files if path not in main_files)
        removed = sorted(path for path in main_files if path not in files)
        changed = sorted(path for path in files if path in main_files and files[path] != main_files[path])
        return {
            "branch": row["branch"],
            "head_sha": row["head_sha"],
            "tree_sha": row["tree_sha"],
            "file_count": len(files),
            "added_count": len(added),
            "changed_count": len(changed),
            "removed_count": len(removed),
            "added_paths": added,
            "changed_paths": changed,
            "removed_paths": removed,
        }

    results = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for result in pool.map(inspect, snapshots):
            results.append(result)
    results.sort(key=lambda row: row["branch"])

    add_frequency = Counter(path for row in results for path in row["added_paths"])
    change_frequency = Counter(path for row in results for path in row["changed_paths"])
    prefix_summary = defaultdict(lambda: {"branches": 0, "added": 0, "changed": 0, "removed": 0})
    for row in results:
        prefix = row["branch"].split("/", 1)[0]
        summary = prefix_summary[prefix]
        summary["branches"] += 1
        summary["added"] += row["added_count"]
        summary["changed"] += row["changed_count"]
        summary["removed"] += row["removed_count"]

    summary = {
        "main_sha": inventory.get("main_sha"),
        "main_tree_sha": main_tree_sha,
        "root_snapshots_compared": len(results),
        "snapshots_with_additions": sum(row["added_count"] > 0 for row in results),
        "snapshots_without_additions": sum(row["added_count"] == 0 for row in results),
        "total_added_path_occurrences": sum(row["added_count"] for row in results),
        "unique_added_paths": len(add_frequency),
        "total_changed_path_occurrences": sum(row["changed_count"] for row in results),
        "unique_changed_paths": len(change_frequency),
        "top_added_paths": add_frequency.most_common(100),
        "top_changed_paths": change_frequency.most_common(100),
        "prefix_summary": dict(sorted(prefix_summary.items())),
    }
    output = {
        "schema": "rfa/branch-tree-reconciliation/1",
        "repository": repo,
        "summary": summary,
        "branches": results,
    }
    outdir = Path("artifacts/branch-tree-reconciliation")
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "branch-tree-reconciliation.json").write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    columns = (
        "branch", "head_sha", "tree_sha", "file_count", "added_count",
        "changed_count", "removed_count", "added_paths", "changed_paths",
    )
    with (outdir / "branch-tree-reconciliation.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in results:
            writer.writerow({
                **{key: row[key] for key in columns if key not in ("added_paths", "changed_paths")},
                "added_paths": ";".join(row["added_paths"]),
                "changed_paths": ";".join(row["changed_paths"]),
            })
    md = [
        "# Root-snapshot tree reconciliation",
        "",
        f"- Repository: `{repo}`",
        f"- Main SHA: `{summary['main_sha']}`",
        f"- Root snapshots compared: **{summary['root_snapshots_compared']}**",
        f"- Snapshots with additional paths: **{summary['snapshots_with_additions']}**",
        f"- Unique added paths: **{summary['unique_added_paths']}**",
        f"- Unique changed paths: **{summary['unique_changed_paths']}**",
        "",
        "| Branch | Added | Changed | Removed | Additional paths |",
        "|---|---:|---:|---:|---|",
    ]
    for row in results:
        if row["added_count"] or row["changed_count"] < 30:
            md.append(
                f"| `{row['branch']}` | {row['added_count']} | {row['changed_count']} | "
                f"{row['removed_count']} | {', '.join(row['added_paths']) or '—'} |"
            )
    md.extend(["", "## Most frequently added paths", ""])
    for path, count in summary["top_added_paths"]:
        md.append(f"- `{path}`: {count} snapshots")
    (outdir / "branch-tree-reconciliation.md").write_text(
        "\n".join(md) + "\n", encoding="utf-8"
    )

    print("TREE_RECON_SUMMARY", json.dumps(summary, sort_keys=True))
    for row in results:
        if row["added_count"]:
            print(
                "TREE_ADD|"
                + row["branch"]
                + "|"
                + str(row["added_count"])
                + "|"
                + str(row["changed_count"])
                + "|"
                + ";".join(row["added_paths"])
            )
    print("TREE_RECON_ARTIFACTS", str(outdir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
