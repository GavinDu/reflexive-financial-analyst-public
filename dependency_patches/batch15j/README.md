# Batch 15J combined candidate (NOT QUALIFIED)

These four immutable patch artifacts are copied byte-for-byte from the separate
review branches identified in manifest.json. Requests remains experimental.
This directory is not a release lockfile or approval to install dependencies.

1. Use an isolated copy of the exact original Python 3.13.5 environment;
   retain the original, package inventory, caches and records.
2. Stage all four exact source files, using:
   python scripts/rfa_dependency_candidate.py --source-site-packages ORIGINAL_SITE --stage-output NEW_STAGE
3. Review receipt.json and the exact patch diffs. Staging is not application.
   Prepare an independent disposable candidate without affected bytecode, never
   remove existing baseline caches. Explicitly apply the reviewed staging area:
   python scripts/rfa_dependency_candidate.py --source-site-packages ORIGINAL_SITE --stage-output NEW_STAGE --apply-to-candidate CANDIDATE_SITE --application-receipt NEW_RECEIPT.json
   This preflights versions, both source hashes, patch identity, symlink and
   hardlink boundaries, and matching bytecode. A partial apply is not qualified;
   discard that candidate, never repair the baseline. Preserve original and
   candidate RECORD discrepancies and changed-file hashes.
4. Add the one hash-pinned PySocks wheel to that isolated candidate using:
   CANDIDATE_PYTHON -m pip install --no-deps --only-binary=:all: --require-hashes -r dependency_patches/batch15j/pysocks-candidate.txt
   No other dependency install or version change. Check wheel origin and pip check.
5. Run fresh strict import probes and numerical controls; then all eight original
   witnesses and the existing full warning audit. Capture baseline and candidate
   separately. Native/process coverage and SciPy attribution remain blockers.
6. Do not treat the candidate as an unmodified upstream environment. No release,
   merge, deployment or broker authorization follows from a synthetic probe.
