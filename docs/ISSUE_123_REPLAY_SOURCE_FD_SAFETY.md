# Epic #2 atomic #123 — source attachment snapshot uses replay verification's safe FD reader

## Verified mismatch

The existing `reflexive.research.replay.verify_bundle` reads archived input/output/attachments via the bounded `_archive_bytes` descriptor reader (regular inode, `O_NOFOLLOW|O_NONBLOCK`, 128 MiB cap, `fstat` signature and `st_nlink=1`), while `record_bundle` performed `file.is_symlink()/is_file()/stat().st_size` and subsequently used `Path.read_bytes()` on the original external source. A data loader or malicious actor could replace a regular file with a symlink, FIFO, or oversized source between those two separate filesystem operations. The resulting self-declared source receipt would not be adequate archival evidence.

## Narrow implementation

`record_bundle` now uses the **same existing descriptor reader** on the attached source that verification already uses on the archive, opening the parent directory via `_archive_directory` and reading the named source via `_archive_bytes`. No extra unsafe read parser is introduced. This preserves the existing attachment digest, `decision_source_binding=self_declared_source_digest_match_only`, stage allowlist and hash-pinned bundle schema, while rejecting nested source directory symlinks, final source file symlinks, hardlinks, FIFOs, oversized sparse files and ordinary concurrent metadata changes before writing any archive.

Regression tests challenge actual direct `record_bundle`/ `verify_bundle` parity, symlink replacement at descriptor-open time, special FIFO, hardlink, oversized sparse file, changed source `fstat` signature and no partial archive after denial. All reports remain research-only; no broker calls.

## Skeptical quant limitations

This closes an **offline local source-file read path**, not source provenance. It does not independently authenticate vendor market/news publication timestamps or revisions, validate exchange calendars/corporate actions, prove that attached source bytes were consumed by the decision's features, or acquire true broker/custody fill/cash receipts. Actual first-known provider data #25, account receipts #26, independent human signoff #27, source-consumption #18 and the rest of Epic #2 remain OPEN. An attacker with full local write privilege could replace sources before freezing them, and external immutable evidence custody still needs a separate independent implementation.
