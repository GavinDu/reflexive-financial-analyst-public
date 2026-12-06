"""Adversarial source-independent selector tests for the RFA branch-retirement tool."""

import unittest
from unittest.mock import patch

from scripts.rfa_branch_cleanup import (
    Candidate,
    ReconciliationError,
    candidates,
    delete_with_lease,
    inventory_digest,
    select_direct_merged,
    select_obsolete_unassociated,
)

SHA_A = "a" * 40
SHA_B = "b" * 40
SHA_C = "c" * 40


def branch(name, sha=SHA_A, protected=False):
    return {"name": name, "commit": {"sha": sha}, "protected": protected}


def pr(n, name, base="main", sha=SHA_A, merged="2026-11-21", own=True):
    return {
        "number": n,
        "head": {
            "ref": name,
            "sha": sha,
            "repo": {
                "full_name": "Synthetic-RFA/reflexive-financial-analyst"
                if own
                else "other/repo"
            },
        },
        "base": {"ref": base},
        "merged_at": merged,
    }


class TestBranchDeletionSelector(unittest.TestCase):
    def test_only_unchanged_direct_to_main_merged(self):
        branches = [
            branch("x"),
            branch("y"),
            branch("z", SHA_B),
            branch("locked", protected=True),
            branch("main", SHA_C),
        ]
        closed = [
            pr(10, "x"),
            pr(11, "y", base="staging"),
            pr(12, "z"),
            pr(13, "locked"),
        ]
        result = select_direct_merged(branches, [], closed)
        self.assertEqual(list(result), ["x"])

    def test_never_delete_open_pr_base_or_head(self):
        branches = [branch("x"), branch("y")]
        closed = [pr(10, "x"), pr(11, "y")]
        opened = [pr(12, "feature", base="x", merged=None), pr(13, "y", merged=None)]
        self.assertEqual(select_direct_merged(branches, opened, closed), {})

    def test_never_delete_foreign_repo_head_or_unmerged(self):
        branches = [branch("x"), branch("y")]
        closed = [pr(1, "x", own=False), pr(2, "y", merged=None)]
        self.assertEqual(select_direct_merged(branches, [], closed), {})

    def test_no_duplicate_branch_names(self):
        with self.assertRaises(ReconciliationError):
            select_direct_merged([branch("x"), branch("x")], [], [pr(1, "x")])

    def test_three_known_orphans_only_when_reachable_from_main(self):
        stale = "epic-2/18-deterministic-manifest-archive-replay"
        unsafe = "feature/tax-and-costs"
        rows = [branch(stale), branch(unsafe), branch("master")]

        def getter(path):
            return {"ahead_by": 0} if path.startswith("compare/main...") else None

        self.assertEqual(
            list(select_obsolete_unassociated(rows, [], [], getter)), [stale]
        )

    def test_orphan_with_ahead_commit_is_not_deleted(self):
        stale = "epic-2/22-tri-engine-model-divergence"
        result = select_obsolete_unassociated(
            [branch(stale)], [], [], lambda path: {"ahead_by": 1}
        )
        self.assertEqual(result, {})

    def test_orphan_still_referenced_is_not_deleted(self):
        stale = "feature/drive-news-plugin-rfa-tools"
        result = select_obsolete_unassociated(
            [branch(stale)],
            [pr(8, "new", base=stale, merged=None)],
            [],
            lambda _: {"ahead_by": 0},
        )
        self.assertEqual(result, {})

    def test_merged_doc_branch_and_three_redundant_orphans(self):
        rows = [
            branch("docs/research-2026-11-04"),
            branch("epic-2/18-deterministic-manifest-archive-replay"),
            branch("epic-2/22-tri-engine-model-divergence"),
            branch("feature/drive-news-plugin-rfa-tools"),
            branch("main", SHA_C),
        ]
        merged = [pr(670, "docs/research-2026-11-04")]
        result = candidates(rows, [], merged, lambda _: {"ahead_by": 0})
        self.assertEqual(len(result), 4)
        self.assertTrue(any("PR #670" in x.provenance for x in result))

    def test_merged_branch_moved_after_merge_is_not_deleted(self):
        self.assertEqual(
            select_direct_merged([branch("x", SHA_B)], [], [pr(1, "x", sha=SHA_A)]), {}
        )

    def test_strict_sha_must_be_40_lower_hex(self):
        self.assertEqual(
            select_direct_merged(
                [branch("x", "badsha")], [], [pr(1, "x", sha="badsha")]
            ),
            {},
        )

    def test_orphan_false_is_not_zero_ahead(self):
        stale = "epic-2/22-tri-engine-model-divergence"
        result = select_obsolete_unassociated(
            [branch(stale)], [], [], lambda _: {"ahead_by": False}
        )
        self.assertEqual(result, {})

    def test_inventory_digest_is_deterministic_and_changes_on_sha_or_main(self):
        a = Candidate("branch-a", SHA_A, "already merged PR #1 into main")
        b = Candidate("branch-b", SHA_B, "already merged PR #2 into main")
        rows = [branch("main", SHA_C), branch("branch-a"), branch("branch-b", SHA_B)]
        one = inventory_digest(SHA_C, rows, [a, b])
        self.assertEqual(one, inventory_digest(SHA_C, rows, [b, a]))
        self.assertNotEqual(one, inventory_digest(SHA_B, rows, [a, b]))
        self.assertNotEqual(
            one,
            inventory_digest(
                SHA_C, rows, [a, Candidate("branch-b", SHA_C, b.provenance)]
            ),
        )
        self.assertNotEqual(one, inventory_digest(SHA_C, rows[:-1], [a, b]))
        with self.assertRaises(ReconciliationError):
            inventory_digest(SHA_C, rows, [a, a])

    def test_deletion_uses_exact_lease_and_prechecks_heads(self):
        target = Candidate("feature/test", SHA_A, "already merged PR #9 into main")
        calls = []

        def fake_remote(remote, ref):
            calls.append(("lookup", remote, ref))
            return SHA_C if ref == "refs/heads/main" else SHA_A

        def fake_run(cmd):
            calls.append(("command", cmd))
            return ""

        with (
            patch("scripts.rfa_branch_cleanup.ls_remote", fake_remote),
            patch("scripts.rfa_branch_cleanup.run", fake_run),
        ):
            delete_with_lease("origin", target, SHA_C)
        self.assertEqual(
            calls[-1],
            (
                "command",
                [
                    "git",
                    "push",
                    f"--force-with-lease=refs/heads/feature/test:{SHA_A}",
                    "origin",
                    ":refs/heads/feature/test",
                ],
            ),
        )

    def test_deletion_refuses_concurrent_head_mutation(self):
        target = Candidate("feature/test", SHA_A, "already merged PR #9 into main")
        for results in ((SHA_B, SHA_A), (SHA_C, SHA_B)):
            remote_values = iter(results)
            with (
                patch(
                    "scripts.rfa_branch_cleanup.ls_remote",
                    side_effect=lambda *_, remote_values=remote_values: next(remote_values),
                ),
                patch("scripts.rfa_branch_cleanup.run") as writer,
            ):
                with self.assertRaises(ReconciliationError):
                    delete_with_lease("origin", target, SHA_C)
                writer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
