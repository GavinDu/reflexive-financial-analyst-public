# RFA branch-retirement guard (research and maintenance only)

This self-contained, **CPython 3.14.10-only** maintenance command is not part of the RFA trading, simulation, sizing, model-promotion, or execution path. Its purpose is to identify branch references that are demonstrably redundant and—only after explicit operator authorization—delete those references.

The tool does not merge feature work. It cannot establish original point-in-time data custody, net-of-cost alpha, genuine NautilusTrader fill/clock correctness, native vectorbt order fidelity, or broker/order-release approval.

## Use

Run inside an authenticated local clone of `GavinDu/reflexive-financial-analyst-public` with GitHub CLI (`gh`) installed:

```bash
python scripts/rfa_branch_cleanup.py
```

The default mode is **read-only** and prints every deletion candidate and a SHA-256 fingerprint of the entire snapshot (main SHA, total branch count, names, current branch head SHAs, and source PR provenance). Re-run with the complete `--apply --expect-main ... --expect-digest ... --expect-count ...` command shown by that dry run **only after manual review**.

A feature branch qualifies only if one of these is true:

1. It is the unchanged recorded head of a *closed, actually merged PR directly targeting `main`* from this exact repository; or
2. It is one of three explicitly allowlisted November 21 abandoned no-PR refs whose GitHub comparison shows **zero commits ahead of main**.

In either case, the branch must be unprotected, cannot be `main` or `master`, and cannot appear as the head or base of an active PR. The tool rechecks active PR dependencies immediately before each irreversible deletion, confirms the `main` and target Git remote head SHAs, and sends the delete via an explicit SHA-pinned `git push --force-with-lease` rather than an unconditional ref deletion. It aborts upon any unexpected change in the reviewed manifest.

The `--apply` operation may partially complete if a newer PR or branch update is detected after some prior deletions; the operator must start a new dry-run rather than resuming the old manifest. GitHub does not offer an atomic transaction between PR inspection and Git ref deletion, so a tiny concurrency race remains; perform deletion only in a coordinated maintenance window. Historical merged PRs and their commits remain queryable after branch deletion.

## Validation and restrictions

- Local CPython **3.14.10**: `PYTHONPATH=. python -m pytest -q -W error tests/test_rfa_branch_cleanup_guard.py` and `python -m compileall -q`.
- Adversarial tests exercise stale heads, unknown repos, unmerged/open PRs, protected branches, Boolean spoofed zero-ahead, fingerprint changes, and exact-lease deletion and failure paths.
- This is a local maintenance utility; the offline E2E qualification is run through GitHub Actions, not Replit.
- A successful maintenance-tool test is **not** an engine E2E pass, proof of feature integration, or permission for broker/paper/live orders.
