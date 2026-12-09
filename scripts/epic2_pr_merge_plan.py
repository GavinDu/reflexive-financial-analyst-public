"""Focused offline merge-plan validation for the reconciled Epic 2 snapshot.

This tool uses synthetic inputs only and never contacts GitHub or Replit.
"""Fail-closed, read-only dependency planner for open Epic #2 pull requests.

This is a planning aid, NOT an E2E gate, GitHub client, or merge authorization.
Never invoke git, network, subprocess, or broker operations from this module.
"""
from __future__ import annotations

import argparse
import json
import re
from heapq import heappop, heappush
from pathlib import Path
from typing import Any

SHA = re.compile(r"[0-9a-f]{40}\Z")
REF = re.compile(r"[A-Za-z0-9_.\-/]{1,240}\Z")
MAX_PULLS = 500
EXPECTED_REPO = "Synthetic-RFA/reflexive-financial-analyst"


class InvalidPullGraph(ValueError):
    """Input cannot support an unambiguous, bounded dependency graph."""


def _need(condition: bool, reason: str) -> None:
    if not condition:
        raise InvalidPullGraph(reason)


def _text(value: Any, reason: str) -> str:
    _need(type(value) is str and bool(REF.fullmatch(value))
          and not value.startswith("/") and ".." not in value.split("/"), reason)
    return value


def plan_open_prs(payload: Any, *, root: str = "main") -> dict[str, Any]:
    """Return deterministic parent-before-child review order, no merge verdict.

    Each item must be a GitHub REST pull object containing number, state,
    draft, head.ref, head.sha, base.ref and immutable repository identity.
    All dependent base branches must be
    present among the supplied open PR heads (or equal to root).
    """
    root = _text(root, "invalid_root")
    _need(type(payload) is list and 0 < len(payload) <= MAX_PULLS,
          "invalid_or_unbounded_pr_inventory")
    by_number: dict[int, dict[str, Any]] = {}
    by_head: dict[str, int] = {}
    for raw in payload:
        _need(type(raw) is dict, "invalid_pr_record")
        n = raw.get("number")
        _need(type(n) is int and 0 < n <= 10_000_000, "invalid_pr_number")
        _need(n not in by_number, "duplicate_pr_number")
        _need(raw.get("state") == "open", "non_open_pr")
        _need(type(raw.get("draft")) is bool, "invalid_draft_flag")
        head, base = raw.get("head"), raw.get("base")
        _need(type(head) is dict and type(base) is dict,
              "invalid_pr_branch_record")
        # Branch names are not globally unique: a fork can reuse an existing
        # feature ref and otherwise impersonate a dependency or base.
        _need(type(head.get("repo")) is dict
              and type(base.get("repo")) is dict
              and head["repo"].get("full_name") == EXPECTED_REPO
              and base["repo"].get("full_name") == EXPECTED_REPO,
              "untrusted_or_cross_repository_pr")
        ref = _text(head.get("ref"), "invalid_head_ref")
        base_ref = _text(base.get("ref"), "invalid_base_ref")
        sha = head.get("sha")
        _need(type(sha) is str and bool(SHA.fullmatch(sha)), "invalid_head_sha")
        _need(ref != base_ref and ref != root, "self_or_root_head")
        _need(ref not in by_head, "duplicate_head_ref")
        by_number[n] = {"number": n, "head": ref, "base": base_ref,
                        "sha": sha, "draft": raw["draft"]}
        by_head[ref] = n
    children: dict[int, list[int]] = {n: [] for n in by_number}
    indegree: dict[int, int] = {n: 0 for n in by_number}
    roots = []
    for n, item in by_number.items():
        if item["base"] == root:
            roots.append(n)
        else:
            parent = by_head.get(item["base"])
            _need(parent is not None, "missing_open_parent_branch")
            children[parent].append(n)
            indegree[n] += 1
    _need(bool(roots), "missing_root_pr")
    q = []
    for n, d in indegree.items():
        if d == 0:
            heappush(q, n)
    order = []
    while q:
        n = heappop(q)
        item = by_number[n]
        parent = by_head.get(item["base"])
        order.append({**item, "parent_pr": parent,
                      "merge_authorized": False,
                      "e2e_attested": False,
                      "human_release_authorized": False,
                      "reason": "draft_pr" if item["draft"] else "unverified_exact_head_e2e_and_review"})
        for child in children[n]:
            indegree[child] -= 1
            if indegree[child] == 0:
                heappush(q, child)
    _need(len(order) == len(by_number), "cyclic_pr_dependency")
    return {
        "schema": "rfa/epic2-pr-dependency-review/1",
        "root": root,
        "repository": EXPECTED_REPO,
        "count": len(order),
        "root_prs": sorted(roots),
        "stacked_prs": len(order) - len(roots),
        "draft_prs": sum(x["draft"] for x in order),
        "merge_authorized": False,
        "native_e2e_attested": False,
        "original_vendor_or_broker_evidence_attested": False,
        "human_release_authorized": False,
        "warning": "Read-only snapshot; a live exact-head and clean-checkout E2E gate plus independent review are required before any merge.",
        "review_order": order,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Saved open GitHub REST pulls JSON array")
    parser.add_argument("--root", default="main")
    args = parser.parse_args(argv)
    try:
        _need(args.input.is_file() and not args.input.is_symlink(),
              "invalid_input_path")
        _need(args.input.stat().st_size <= 1_000_000, "oversized_input")
        obj = json.loads(args.input.read_text(encoding="utf-8"))
        result = plan_open_prs(obj, root=args.root)
    except (InvalidPullGraph, OSError, UnicodeError, json.JSONDecodeError) as exc:
        print(json.dumps({"schema": "rfa/epic2-pr-dependency-review/1",
                          "merge_authorized": False,
                          "error": str(exc)}, sort_keys=True))
        return 2
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
