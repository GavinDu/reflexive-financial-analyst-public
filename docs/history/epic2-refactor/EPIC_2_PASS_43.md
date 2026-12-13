# EPIC #2 — Principal Quant Architecture Challenger Pass 43

Date: 2026-11-13. Python **3.12 ONLY**. Scope #7/#8/#12.

## Vulnerability: file-check and byte-read were not the same operation

P42 checked file symlink/hardlink metadata and later read with
`Path.read_bytes`, allowing a possible privileged time-of-check/
time-of-use file replacement between those actions. A malicious named
pipe could block a naive file read if a verifier followed a replaced
file path. Original archive creation also relied on a path-level
exclusive open after a separate symlink check.

## P43 conservative descriptor-based enforcement

- Verifier opens the parent and digest-named bundle using
  directory file descriptors with `O_NOFOLLOW|O_DIRECTORY` before
  opening manifest, input, output and listed attachments by **relative
  directory FD**.
- Every artifact is opened `O_NOFOLLOW|O_NONBLOCK`, tested on that
  exact FD for regular file and private link count, read with an upper
  resource bound and checked for consistent inode/size/mtime/ctime
  on the **same descriptor** before/after reading. FIFO, symlink,
  hardlink, large files and changed inodes fail closed.
- Re-recording files uses `O_EXCL|O_NOFOLLOW` relative to the pinned
  archive directory, and rechecks byte equality through a descriptor.
  Verification rejects missing/extra recorded directory entries.
- Adversarial tests cover same-byte links, named FIFO, symlinked
  parent root, symlinked writable artifact, unexpected files,
  noncanonical digest folder and valid deterministic replay.

## Picky principal quant architect: limits and required next design

Descriptor checks substantially narrow ordinary per-file TOCTOU.
A privileged attacker may still modify a regular file IN PLACE after
the verification snapshot is read or replace the entire archive root;
source bytes and manifest SHA remain caller-provided rather than an
independent WORM attestation. Parent ancestors beyond the opened root
may contain symlinks; Unix O_NOFOLLOW is required and availability is
fail-closed, not a universal platform abstraction. Further strengthen
with exclusively owned private archive directories, immutable object
storage/retention, off-host signer+trusted timestamp, separately pinned
manifest and source-to-calculation lineage, clean dependency locks and
concurrent attack/recovery exercises. No proof of real broker fills,
performance or genuine vendor PIT provenance follows.

**Verdict:** #7/#8/#12 PARTIAL, Epic #2 OPEN, PR #1 DRAFT.
No broker execution or approved risk-increasing paper trades.
**P43 exact-code verification:** [Actions 43419344030](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43419344030) **SUCCESS** at `44e2b81`: **781 passed, 1 skipped, 9 warnings**, Ruff, scoped mypy and 34 CLI / 120-module audit passed. An earlier P43 SHA passed tests but failed one Ruff TRY004 type-warning; corrected before accepted. Combined P43–P45 [CI 43420415050](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43420415050) SUCCESS on `b5a0f4d`: **837 passed, 1 skipped**. Final documentation head requires its own CI.

**Challenger CI correction:** Initial P43 exact-code CI [run 43419016857](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43419016857) reported **781 passed, 1 skipped**, but Ruff's `TRY004` check correctly failed because a manifest type refusal used `ValueError` instead of `TypeError`. The refusal semantics are unchanged; the typed exception has been corrected. The failed intermediate SHA does NOT count as accepted. Re-run exact-head CI required.
