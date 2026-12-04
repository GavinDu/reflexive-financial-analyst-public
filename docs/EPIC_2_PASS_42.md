# EPIC #2 — Principal Quant Architect Challenger Pass 42

Date: 2026-11-13. Runtime: **Python 3.12 only**.
Scope: #7 content-addressed deterministic replay, #8 CLI/API integrity,
#12 adversarial artifact test discipline.

## Confirmed: same-byte filesystem indirection could pass local replay

The bundled deterministic replay hashes the manifest, stage outputs,
input document, and archived attachment bytes against an externally pinned
expected SHA. It previously did not refuse a **symbolic or hard link** in
the stored artifact files. An actor could replace `input.json` or the
manifest with a symlink/hardlink to outside the content-addressed folder
that had identical bytes, and the replay still returned "verified".
The bytes matched, but the claimed archive was not private/locally
self-contained and could mutate indirectly later. Pre-existing symlink
folders could also redirect writes. Extra unmanifested local files
were ignored by verification.

## P42 implemented

- At record/re-record, fail closed if the target archive directory or
  artifact path is a symlink, or a pre-existing artifact is hardlinked.
  Never accept a symlink just because it currently has the right bytes.
- At verify, require the expected SHA to match the folder basename,
  that the folder and any files subdirectory are not links, and that
  manifest/input/output/attachment files are ordinary, single-link
  local files. Check exact expected root and attachment filename
  inventories—unrecorded files must not be silently ignored.
- Adversarial tests replace the input with a symlink to identical
  bytes, hardlink a valid manifest, symlink an entire `files` folder
  or bundle, and add untracked extra files, plus success controls
  for deterministic reproduction.

## Picky quant architect's residual design

This is a local filesystem verification and has a possible
time-of-check/time-of-use race against a concurrent privileged actor.
For true immutable custody, use descriptor-relative file opens with
`O_NOFOLLOW` and integrity checking on the same FD, atomic sealed
read-only/WORM object storage with external digest witness,
source/prompt/model/cost artifacts and receipt lineage, independent
replay signer identities, clean commit and dependency-lock pinning,
protected process sandbox and fully audited human review.
None of these local safeguards attest upstream source truth or real
portfolio execution; a privileged host attacker can still replace
the whole archive with independently rehashed content unless the
expected SHA is genuinely held separately.

**Verdict:** #7/#8/#12 PARTIAL; #9 remains BLOCKED; epic OPEN.
PR #1 draft/unmerged, no authorized broker writes or risk-on paper.

**Verified P41–P42 code CI:** [GitHub Actions 43417091411](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43417091411) **SUCCESS** on [SHA `8521306`](https://github.com/Synthetic-RFA/reflexive-financial-analyst/commit/8521306d057f8ec64a2651596e93aa449ca97316): **774 passed, 1 skipped, 9 warnings**, Ruff, scoped mypy and CLI routing audit green. Final documentation-only head requires its own check.
