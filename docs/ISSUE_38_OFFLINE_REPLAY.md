# Epic #2 Atomic #38 — deterministic, offline RFA stage replay

Local replay bundles canonical input/output JSON, per-stage SHA-256 hashes,
source code Python-tree digest, installed version metadata, decision as-of
UTC time and caller-declared attachment receipts. An externally pinned
expected SHA-256 digest is required to replay. Only allowlisted pure
`constrain`, `gate`, `execution_gate`, `brief` RFA Python API
transforms can be executed; no user-selected arbitrary import, news fetch,
broker API or network path.

The fixture tests prove reproducibility of the named local decision transforms
and reject altered output, source attachments, source/runtime mismatches,
noncanonical paths, symlinks, hardlinks, FIFOs and untracked archive entries.
Pinned file descriptors restrict archive-file race attacks. No executable
trading approval is granted by a successful replay.

## Limitations and remaining work

The input can include externally owned metadata, but this focused slice does
not require all full model/config/graph/seed/calendar/train-test split version
fields, secret-redaction policy, vendor-signed first-known data, external WORM
custody or a paper-broker reconciliation. The externally pinned expected
digest must come from a separately secured source; local hashes alone cannot
resist a fully privileged actor. Replaying a *declared* attachment receipt
does not prove that a decision calculated with the attached bytes. These
remain parent #18, external #25/#26 and release #27.

Research-only implementation. Python 3.12 ONLY. No CLI installation in
this focused slice: direct typed-ish Python API is the verified surface.
