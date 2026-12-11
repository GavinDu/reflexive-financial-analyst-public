"""Tests for the tree-based EPIC #2 remote-branch provenance inventory."""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path

from scripts.ci.epic2_branch_inventory import inventory_branches, write_reports


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def _commit(repo: Path, path: str, content: str, message: str) -> str:
    target = repo / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    _git(repo, "add", path)
    _git(repo, "commit", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def test_inventory_uses_current_tree_diff_and_keeps_ancestry_as_metadata(
    tmp_path: Path,
) -> None:
    _git(tmp_path, "init", "-b", "main")
    _git(tmp_path, "config", "user.name", "EPIC2 Audit Test")
    _git(tmp_path, "config", "user.email", "epic2-audit@example.invalid")
    base_sha = _commit(tmp_path, "README.md", "base\n", "base")
    _git(tmp_path, "switch", "-c", "feature/e2e-runner")
    feature_sha = _commit(
        tmp_path, "tests/test_e2e_probe.py", "def test_probe(): pass\n", "E2E probe"
    )
    _git(tmp_path, "switch", "main")
    main_sha = _commit(tmp_path, "main.txt", "main change\n", "main advance")

    _git(tmp_path, "checkout", "--orphan", "unrelated/root")
    _git(tmp_path, "rm", "-rf", ".")
    unrelated_sha = _commit(
        tmp_path, "README-unrelated.md", "separate root\n", "unrelated root"
    )

    _git(tmp_path, "update-ref", "refs/remotes/origin/main", main_sha)
    _git(tmp_path, "update-ref", "refs/remotes/origin/feature/e2e-runner", feature_sha)
    _git(tmp_path, "update-ref", "refs/remotes/origin/feature/e2e-alias", feature_sha)
    _git(tmp_path, "update-ref", "refs/remotes/origin/unrelated/root", unrelated_sha)

    result = inventory_branches(
        tmp_path,
        main_ref="origin/main",
        pull_requests=[
            {
                "headRefName": "feature/e2e-runner",
                "number": 42,
                "url": "https://github.com/example/repo/pull/42",
            }
        ],
    )
    rows = {row["branch"]: row for row in result["branches"]}

    assert result["main_sha"] == main_sha
    assert result["main_tree_sha"]
    assert result["summary"]["branch_count"] == 4
    assert result["summary"]["unique_head_count"] == 3
    assert result["summary"]["duplicate_head_references"] == 1
    assert result["summary"]["unique_tree_count"] == 3
    assert result["summary"]["duplicate_tree_reference_count"] == 1
    assert result["summary"]["tree_identical_to_main_count"] == 1

    assert rows["main"]["ancestry"] == "same-as-main"
    assert rows["main"]["tree_identical_to_main"] is True
    assert rows["main"]["changed_paths"] == []
    assert rows["feature/e2e-runner"]["ancestry"] == "diverged"
    assert rows["feature/e2e-runner"]["ahead_of_main"] == 1
    assert rows["feature/e2e-runner"]["behind_main"] == 1
    assert rows["feature/e2e-runner"]["e2e_relevant"] is True
    assert rows["feature/e2e-runner"]["last_commit_subject"] == "E2E probe"
    assert rows["feature/e2e-runner"]["changed_file_count"] == 2
    assert "tests/test_e2e_probe.py" in rows["feature/e2e-runner"]["changed_paths"]
    assert rows["feature/e2e-runner"]["open_pull_requests"] == [
        {
            "number": 42,
            "url": "https://github.com/example/repo/pull/42",
        }
    ]

    assert rows["feature/e2e-alias"]["head_sha"] == feature_sha
    assert rows["feature/e2e-alias"]["tree_sha"] == rows["feature/e2e-runner"]["tree_sha"]
    assert rows["unrelated/root"]["head_sha"] == unrelated_sha
    assert rows["unrelated/root"]["ancestry"] == "unrelated"
    assert rows["unrelated/root"]["ahead_of_main"] is None
    assert rows["unrelated/root"]["tree_identical_to_main"] is False
    assert "README-unrelated.md" in rows["unrelated/root"]["changed_paths"]
    assert rows["unrelated/root"]["e2e_relevant"] is False
    assert rows["unrelated/root"]["relevance_basis"] == "none"
    assert base_sha != main_sha


def test_inventory_writes_tree_and_content_delta_fields(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "EPIC2 Audit Test")
    _git(repo, "config", "user.email", "epic2-audit@example.invalid")
    sha = _commit(repo, "README.md", "fixture\n", "inventory fixture")
    _git(repo, "update-ref", "refs/remotes/origin/main", sha)
    result = inventory_branches(repo, main_ref="origin/main")

    output = tmp_path / "reports"
    write_reports(result, output)

    payload = json.loads((output / "branch-inventory.json").read_text(encoding="utf-8"))
    assert payload["schema"] == "rfa/epic2-branch-inventory/2"
    assert payload["summary"]["branch_count"] == 1
    assert payload["main_tree_sha"]
    assert payload["branches"][0]["tree_identical_to_main"] is True

    with (output / "branch-inventory.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows
    assert "tree_sha" in rows[0]
    assert "file_count" in rows[0]
    assert "changed_file_count" in rows[0]
    assert "changed_paths" in rows[0]

    markdown = (output / "branch-inventory.md").read_text(encoding="utf-8")
    assert "Tree SHA" in markdown
    assert "Content changes are computed by comparing current Git trees directly." in markdown
