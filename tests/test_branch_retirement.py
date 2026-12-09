from scripts.ci.branch_retirement import branch_decision, merged_head_index, open_pr_refs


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
