import json
from unittest.mock import patch

from scripts.ci import branch_retirement
from scripts.ci.branch_retirement import (
    branch_decision,
    duplicate_tree_reason,
    merged_head_index,
    merged_pr_heads,
    merged_pr_tree_index,
    open_pr_refs,
)

REPO = "GavinDu/reflexive-financial-analyst-public"
SHA_A = "a" * 40
SHA_B = "b" * 40


def branch(name="feature/a", sha=SHA_A, protected=False):
    return {"name": name, "commit": {"sha": sha}, "protected": protected}


def pull(number=1, head="feature/a", sha=SHA_A, base="main", merged="2026-12-01", state="closed", own=True):
    return {
        "number": number,
        "state": state,
        "merged_at": merged,
        "head": {
            "ref": head,
            "sha": sha,
            "repo": {"full_name": REPO if own else "other/repo"},
        },
        "base": {"ref": base},
    }


def test_merged_pr_candidate_requires_unchanged_same_repo_head():
    pulls = [pull()]
    index = merged_head_index(pulls, REPO)
    action, reason = branch_decision(branch(), index, set(), None)
    assert action == "delete"
    assert "merged PR" in reason


def test_moved_merged_branch_is_not_deleted_without_zero_ahead_proof():
    index = merged_head_index([pull()], REPO)
    action, _ = branch_decision(branch(sha=SHA_B), index, set(), {"ahead_by": 2, "behind_by": 4})
    assert action == "preserve"


def test_zero_ahead_unprotected_branch_is_redundant():
    action, reason = branch_decision(branch(), {}, set(), {"ahead_by": 0, "behind_by": 9, "status": "behind"})
    assert action == "delete"
    assert "zero commits ahead" in reason


def test_any_unique_commit_preserves_branch():
    action, _ = branch_decision(branch(), {}, set(), {"ahead_by": 1, "behind_by": 9})
    assert action == "preserve"


def test_unrelated_history_is_preserved():
    action, reason = branch_decision(branch(), {}, set(), None)
    assert action == "preserve"
    assert "unrelated" in reason


def test_open_pr_head_or_base_preserves_branch():
    action, _ = branch_decision(branch(), {"feature/a": {SHA_A}}, {"feature/a"}, None)
    assert action == "preserve"


def test_protected_and_default_branches_are_never_deleted():
    for item in (branch(protected=True), branch(name="main"), branch(name="master")):
        action, _ = branch_decision(item, {"main": {SHA_A}, "master": {SHA_A}}, set(), {"ahead_by": 0, "behind_by": 0})
        assert action == "preserve"


def test_merged_pr_index_requires_direct_main_merge_and_same_repository():
    pulls = [
        pull(number=1, head="direct"),
        pull(number=2, head="other-base", base="release"),
        pull(number=3, head="foreign", own=False),
        pull(number=4, head="unmerged", merged=None),
    ]
    index = merged_head_index(pulls, REPO)
    assert index == {"direct": {SHA_A}}


def test_open_pr_refs_include_both_head_and_base():
    refs = open_pr_refs([
        pull(head="feature/head", base="main", state="open", merged=None),
        pull(head="another", base="feature/base", state="open", merged=None),
    ])
    assert refs == {"feature/head", "main", "another", "feature/base"}



def test_ancestor_of_merged_pr_head_is_safe_to_delete():
    action, reason = branch_decision(
        branch("feat/issue20-old"),
        {},
        set(),
        {"ahead_by": 9, "behind_by": 1},
        {"number": 59, "branch": "feat/issue20-new"},
    )
    assert action == "delete"
    assert "ancestor of merged PR #59" in reason


def test_merged_pr_heads_only_include_same_repo_merged_main():
    heads = merged_pr_heads(
        [
            pull(number=59, head="feat/merged"),
            pull(number=60, head="other-base", base="release"),
            pull(number=61, head="foreign", own=False),
            pull(number=62, head="unmerged", merged=None),
        ],
        REPO,
    )
    assert heads == [{"number": 59, "branch": "feat/merged", "sha": SHA_A}]


def test_merged_pr_ancestor_requires_zero_behind_count():
    merged = {"number": 59, "branch": "feat/issue20-v5", "sha": SHA_B}
    with patch.object(
        branch_retirement,
        "api_json",
        return_value=({"ahead_by": 4, "behind_by": 0}, {}),
    ) as request:
        result = branch_retirement.merged_pr_ancestor(REPO, SHA_A, [merged], "token")
    assert result == merged
    assert request.call_args.args[0] == "GET"


def test_diverged_branch_is_not_a_merged_pr_ancestor():
    merged = {"number": 59, "branch": "feat/issue20-v5", "sha": SHA_B}
    with patch.object(
        branch_retirement,
        "api_json",
        return_value=({"ahead_by": 4, "behind_by": 2}, {}),
    ):
        result = branch_retirement.merged_pr_ancestor(REPO, SHA_A, [merged], "token")
    assert result is None



def test_delete_with_lease_pins_exact_branch_sha_and_rechecks_open_prs():
    current = {"commit": {"sha": SHA_A}, "protected": False}
    with (
        patch.object(branch_retirement, "api_json", return_value=(current, {})),
        patch.object(branch_retirement, "paginate", return_value=[]),
        patch.object(
            branch_retirement,
            "git",
            side_effect=[
                f"{SHA_B}\trefs/heads/main",
                f"{SHA_A}\trefs/heads/feature/a",
                "",
            ],
        ) as git_command,
    ):
        row = {
            "branch": "feature/a",
            "head_sha": SHA_A,
            "deleted": False,
            "reason": "verified",
        }
        branch_retirement.delete_with_lease(REPO, row, SHA_B, "token")
    assert row["deleted"] is True
    assert git_command.call_args_list[-1].args == (
        "push",
        f"--force-with-lease=refs/heads/feature/a:{SHA_A}",
        "origin",
        ":refs/heads/feature/a",
    )


def test_delete_with_lease_aborts_when_branch_sha_changes():
    with patch.object(
        branch_retirement,
        "git",
        side_effect=[
            f"{SHA_B}\trefs/heads/main",
            f"{'c' * 40}\trefs/heads/feature/a",
        ],
    ) as git_command:
        row = {
            "branch": "feature/a",
            "head_sha": SHA_A,
            "deleted": False,
            "reason": "verified",
        }
        try:
            branch_retirement.delete_with_lease(REPO, row, SHA_B, "token")
        except branch_retirement.RetirementError:
            pass
        else:
            raise AssertionError("changed branch SHA must halt deletion")
    assert git_command.call_count == 2


def test_delete_with_lease_aborts_when_open_pr_appears():
    current = {"commit": {"sha": SHA_A}, "protected": False}
    open_pr = {
        "state": "open",
        "head": {"ref": "feature/a"},
        "base": {"ref": "main"},
    }
    with (
        patch.object(branch_retirement, "api_json", return_value=(current, {})),
        patch.object(branch_retirement, "paginate", return_value=[open_pr]),
        patch.object(
            branch_retirement,
            "git",
            side_effect=[
                f"{SHA_B}\trefs/heads/main",
                f"{SHA_A}\trefs/heads/feature/a",
            ],
        ) as git_command,
    ):
        row = {
            "branch": "feature/a",
            "head_sha": SHA_A,
            "deleted": False,
            "reason": "verified",
        }
        try:
            branch_retirement.delete_with_lease(REPO, row, SHA_B, "token")
        except branch_retirement.RetirementError:
            pass
        else:
            raise AssertionError("new open PR must halt deletion")
    assert git_command.call_count == 2



def test_tree_identical_to_main_is_safe_even_with_unrelated_root_history():
    action, reason = branch_decision(
        branch("legacy/root-snapshot"),
        {},
        set(),
        None,
        tree_equivalent_reason="identical file tree to main despite ancestry difference",
        root_commit=True,
    )
    assert action == "delete"
    assert "identical file tree to main" in reason


def test_unrelated_root_snapshot_with_different_tree_is_preserved():
    action, reason = branch_decision(
        branch("legacy/unique-root-snapshot"),
        {},
        set(),
        None,
        root_commit=True,
    )
    assert action == "preserve"
    assert "root snapshot" in reason


def test_tree_identical_to_merged_pr_head_is_safe():
    action, reason = branch_decision(
        branch("legacy/merged-snapshot"),
        {},
        set(),
        None,
        tree_equivalent_reason="identical file tree to merged PR #59 (feat/source-vintage)",
        root_commit=True,
    )
    assert action == "delete"
    assert "merged PR #59" in reason


def test_tree_equivalence_does_not_override_open_pr_or_protection():
    for item, active in (
        (branch("legacy/open-pr"), {"legacy/open-pr"}),
        (branch("legacy/protected", protected=True), set()),
    ):
        action, _ = branch_decision(
            item,
            {},
            active,
            None,
            tree_equivalent_reason="identical file tree to main",
            root_commit=True,
        )
        assert action == "preserve"


def test_merged_pr_tree_index_uses_matching_branch_fingerprint():
    merged = {"number": 59, "branch": "feat/merged", "sha": SHA_A}
    details = {"feat/merged": {"sha": SHA_A, "tree_sha": "tree-sha-a"}}
    index = merged_pr_tree_index(REPO, [merged], details, "token")
    assert index == {"tree-sha-a": merged}



def test_duplicate_snapshot_is_retired_only_when_canonical_tree_matches():
    details = {"qualification/767-warning-vectorbt": {"tree_sha": "same-tree"}}
    reason = duplicate_tree_reason(
        "qualification/767-warning-numpy", "same-tree", details
    )
    assert reason == (
        "exact duplicate file tree of qualification/767-warning-vectorbt; "
        "canonical ref retained"
    )
    assert duplicate_tree_reason(
        "qualification/767-warning-numpy", "different-tree", details
    ) is None
    assert duplicate_tree_reason(
        "qualification/767-warning-numpy", None, details
    ) is None



def test_delete_with_lease_rechecks_canonical_tree_for_duplicate_ref():
    current = {"commit": {"sha": SHA_A}, "protected": False}
    canonical = {"commit": {"commit": {"tree": {"sha": "same-tree"}}}}
    with (
        patch.object(
            branch_retirement,
            "api_json",
            side_effect=[(current, {}), (canonical, {})],
        ),
        patch.object(branch_retirement, "paginate", return_value=[]),
        patch.object(
            branch_retirement,
            "git",
            side_effect=[
                f"{SHA_B}\trefs/heads/main",
                f"{SHA_A}\trefs/heads/legacy/duplicate",
                "",
            ],
        ) as git_command,
    ):
        row = {
            "branch": "legacy/duplicate",
            "head_sha": SHA_A,
            "tree_sha": "same-tree",
            "duplicate_tree_canonical": "canonical/kept",
            "deleted": False,
            "reason": "exact duplicate",
        }
        branch_retirement.delete_with_lease(REPO, row, SHA_B, "token")
    assert row["deleted"] is True
    assert git_command.call_args_list[-1].args[0] == "push"


def test_delete_with_lease_aborts_if_canonical_tree_changes():
    current = {"commit": {"sha": SHA_A}, "protected": False}
    canonical = {"commit": {"commit": {"tree": {"sha": "different-tree"}}}}
    with (
        patch.object(
            branch_retirement,
            "api_json",
            side_effect=[(current, {}), (canonical, {})],
        ),
        patch.object(branch_retirement, "paginate", return_value=[]),
        patch.object(
            branch_retirement,
            "git",
            side_effect=[
                f"{SHA_B}\trefs/heads/main",
                f"{SHA_A}\trefs/heads/legacy/duplicate",
            ],
        ) as git_command,
    ):
        row = {
            "branch": "legacy/duplicate",
            "head_sha": SHA_A,
            "tree_sha": "same-tree",
            "duplicate_tree_canonical": "canonical/kept",
            "deleted": False,
            "reason": "exact duplicate",
        }
        try:
            branch_retirement.delete_with_lease(REPO, row, SHA_B, "token")
        except branch_retirement.RetirementError:
            pass
        else:
            raise AssertionError("changed canonical tree must halt deletion")
    assert git_command.call_count == 2



def test_remote_ref_sha_parses_exact_remote_ref():
    with patch.object(
        branch_retirement,
        "git",
        return_value=f"{SHA_A}\trefs/heads/main",
    ):
        assert branch_retirement.remote_ref_sha("refs/heads/main") == SHA_A
    with patch.object(branch_retirement, "git", return_value=""):
        assert branch_retirement.remote_ref_sha("refs/heads/missing") is None



def test_manifest_application_rejects_unexpected_merge_base(tmp_path, monkeypatch):
    manifest = {
        "schema": "rfa/branch-retirement-manifest/1",
        "repository": REPO,
        "expected_main_sha": SHA_A,
        "candidate_count": 0,
        "candidates": [],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    event = {
        "pull_request": {
            "number": 61,
            "merged": True,
            "merge_commit_sha": SHA_B,
            "base": {"ref": "main", "sha": "c" * 40},
            "head": {
                "ref": "ops/branch-retirement-batch-test",
                "sha": SHA_A,
                "repo": {"full_name": REPO},
            },
        }
    }
    event_path = tmp_path / "event.json"
    event_path.write_text(json.dumps(event), encoding="utf-8")
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event_path))
    try:
        branch_retirement.run_manifest(
            REPO, "token", manifest_path, tmp_path / "out"
        )
    except branch_retirement.RetirementError as exc:
        assert "does not match" in str(exc)
    else:
        raise AssertionError("unexpected merge base must halt manifest application")


def test_manifest_application_rejects_candidate_count_mismatch(tmp_path):
    manifest = {
        "schema": "rfa/branch-retirement-manifest/1",
        "repository": REPO,
        "expected_main_sha": SHA_A,
        "candidate_count": 1,
        "candidates": [],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    try:
        branch_retirement.run_manifest(
            REPO, "token", manifest_path, tmp_path / "out"
        )
    except branch_retirement.RetirementError as exc:
        assert "Invalid branch-retirement manifest" in str(exc)
    else:
        raise AssertionError("candidate count mismatch must halt manifest application")


def _content_reconciled_manifest_fixture(tmp_path):
    source_head = "c" * 40
    source_tree = "d" * 40
    main_tree = "e" * 40
    source_blob = "f" * 40
    main_blob = "1" * 40
    manifest = {
        "schema": "rfa/branch-retirement-manifest/1",
        "repository": REPO,
        "expected_main_sha": SHA_A,
        "candidate_count": 1,
        "candidates": [
            {
                "branch": "legacy/ported",
                "head_sha": source_head,
                "tree_sha": source_tree,
                "provenance": "content_reconciled",
                "reconciled_paths": [
                    {
                        "path": "reflexive/research/ported.py",
                        "source_blob_sha": source_blob,
                        "main_blob_sha": main_blob,
                    }
                ],
                "reason": "all reviewed source blobs were ported to main",
            }
        ],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    event = {
        "pull_request": {
            "number": 72,
            "merged": True,
            "merge_commit_sha": SHA_B,
            "base": {"ref": "main", "sha": SHA_A},
            "head": {
                "ref": "ops/branch-retirement-batch-test",
                "sha": "2" * 40,
                "repo": {"full_name": REPO},
            },
        }
    }
    event_path = tmp_path / "event.json"
    event_path.write_text(json.dumps(event), encoding="utf-8")
    payloads = {
        "main_branch": {
            "commit": {"commit": {"tree": {"sha": main_tree}}}
        },
        "main_tree": {
            "truncated": False,
            "tree": [
                {"path": "reflexive/research/ported.py", "type": "blob", "sha": main_blob}
            ],
        },
        "source_branch": {
            "commit": {
                "sha": source_head,
                "commit": {"tree": {"sha": source_tree}},
            },
            "protected": False,
        },
        "source_tree": {
            "truncated": False,
            "tree": [
                {"path": "reflexive/research/ported.py", "type": "blob", "sha": source_blob}
            ],
        },
    }
    return manifest_path, event_path, payloads


def test_content_reconciled_manifest_requires_source_and_main_blob_proofs(
    tmp_path, monkeypatch
):
    manifest_path, event_path, payloads = _content_reconciled_manifest_fixture(tmp_path)
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event_path))

    def api(method, url, token):
        if url.endswith("/branches/main"):
            return payloads["main_branch"], {}
        if url.endswith("/git/trees/" + "e" * 40 + "?recursive=1"):
            return payloads["main_tree"], {}
        if url.endswith("/branches/legacy%2Fported"):
            return payloads["source_branch"], {}
        if url.endswith("/git/trees/" + "d" * 40 + "?recursive=1"):
            return payloads["source_tree"], {}
        raise AssertionError(url)

    with (
        patch.object(branch_retirement, "api_json", side_effect=api),
        patch.object(branch_retirement, "paginate", return_value=[]),
        patch.object(branch_retirement, "verify_remote"),
        patch.object(branch_retirement, "remote_ref_sha", return_value=SHA_B),
        patch.object(
            branch_retirement,
            "delete_with_lease",
            side_effect=lambda repo, row, main_sha, token: row.update(deleted=True),
        ) as delete,
    ):
        report = branch_retirement.run_manifest(
            REPO, "token", manifest_path, tmp_path / "out"
        )

    assert report["summary"]["deleted"] == 2
    assert report["branches"][0]["reconciled_path_count"] == 1
    assert delete.call_count == 2


def test_content_reconciled_manifest_rejects_missing_main_blob(tmp_path, monkeypatch):
    manifest_path, event_path, payloads = _content_reconciled_manifest_fixture(tmp_path)
    payloads["main_tree"]["tree"][0]["sha"] = "9" * 40
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event_path))

    def api(method, url, token):
        if url.endswith("/branches/main"):
            return payloads["main_branch"], {}
        if url.endswith("/git/trees/" + "e" * 40 + "?recursive=1"):
            return payloads["main_tree"], {}
        if url.endswith("/branches/legacy%2Fported"):
            return payloads["source_branch"], {}
        if url.endswith("/git/trees/" + "d" * 40 + "?recursive=1"):
            return payloads["source_tree"], {}
        raise AssertionError(url)

    with (
        patch.object(branch_retirement, "api_json", side_effect=api),
        patch.object(branch_retirement, "paginate", return_value=[]),
        patch.object(branch_retirement, "verify_remote"),
        patch.object(branch_retirement, "remote_ref_sha", return_value=SHA_B),
        patch.object(branch_retirement, "delete_with_lease") as delete,
    ):
        try:
            branch_retirement.run_manifest(
                REPO, "token", manifest_path, tmp_path / "out"
            )
        except branch_retirement.RetirementError as exc:
            assert "Reconciled source/main blob proof failed" in str(exc)
        else:
            raise AssertionError("missing main blob proof must halt deletion")
    delete.assert_not_called()
