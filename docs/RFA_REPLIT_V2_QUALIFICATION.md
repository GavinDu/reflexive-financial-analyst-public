# RFA v2 qualification receipt contract (#767)

This is an additional offline triage layer, not a replacement for the legacy
v1/v2 receipt reader. It does not start Replit, GitHub Actions or any other
execution, and cannot establish billing mode or authorize a merge.

Use the separately retrieved exact Git commit/tree, pyproject.toml and
requirements.txt blob identities and bytes. Replit Free Agent Model admission
must be established independently before submitting a run. Preserve the raw
source and runtime receipts plus the complete per-stage logs (stdout/stderr)
outside the checkout, with their SHA-256 digests.

Call scripts.rfa_replit_v2_qualification_gate.evaluate_v2 with the original
receipt, expected head/tree, manifest and requirements bytes and trusted blob
IDs, and a dict of raw log bytes indexed by the stage names in COMMANDS plus
source and runtime. The qualification_v2 section must supply the schema
rfa/replit-qualification/2, before/after head and tree, clean-before/after
flags, manifest/requirements blob IDs, the exact PINS dictionary, runtime
receipt digest and a stages dictionary. Each stage records exact argv,
integer exit_code, REVIEW_ONLY status and SHA-256 of its raw log. Full and
native pytest stages additionally record positive passed count and zero adverse
counts, matching the single final raw pytest summary and legacy receipt.
The existing tests.source_receipt_sha256 binds the source receipt bytes.

REVIEW_UNTRUSTED_RECEIPT means only that the declared fields and supplied
bytes are internally consistent. It cross-checks the final pytest summaries, stage status and declared counters,
but does not independently authenticate log content or verify that a process executed. The challenger
must inspect original complete logs, command provenance, actual package
metadata and clean checkout, and separately verify free-mode admission and
billing. BLOCKED identifies missing or inconsistent stages. Neither state
permits merging, trading, or deletion of branches.

Commands intentionally require the full strict pytest run plus the native
Nautilus and comparison suites, full-repository Ruff, pgmpy repair and
check, dependency install, pip check and strict cold imports. If any test
fails or skips, preserve the original evidence and fix on a new candidate;
do not replace the original logs or relax the acceptance policy.


## Operator-admitted collector

From the exact clean checkout root, create a fresh CPython 3.13.5 final venv
outside the repository (no system site packages). The collector checks the actual
interpreter prefix, disabled user site and an explicit unambiguous false setting
for include-system-site-packages in pyvenv.cfg before reading admission or
starting stages. This is a local configuration check, not a hermetic sandbox.
Independently inspect the
Replit Free Agent Model selection before any agent request. The collector
does not call or choose an agent. Use an external admission JSON record with
app_id, agent_model ("free agent model"), literal free_mode_verified true,
and the exact head and tree. It is a caller assertion, never billing proof.
Do not create this record when free-mode admission is uncertain.

Run the external venv interpreter with -B -m scripts.rfa_replit_v2_collect
and --root, --output, --admission, --head, --tree, --manifest-blob,
--requirements-blob. The output directory must not exist, must be outside
the checkout and have an existing parent. -B avoids generating pycache
before the pristine check. Use separately authenticated Git object IDs.
The collector executes the exact stage commands from COMMANDS with the
selected venv interpreter, captures combined stdout/stderr, timestamps,
exit codes and SHA-256 hashes, and atomically replaces progress.json at
stage boundaries. It stops after the first failed stage or source mismatch.
Cold imports print a completion marker only after all four imports succeed.
Receipt and triage files are local, not independently authenticated.

Post-run no_charge_verified always remains false in the original collected
receipt; the process exits nonzero even when all local stages appear clean.
Independently confirm billing and review original evidence separately.
Never rewrite the original receipt or logs to manufacture a passing result.
Stages run in a separate POSIX process group. Only the collector writes the
stage log, streaming the combined output pipe in bounded chunks. A stage
must finish and its output pipe must reach EOF within the same deadline.
An exited parent with a descendant retaining the pipe is not sufficient.
On timeout or interruption, the collector sends SIGKILL to the group and
reaps the direct subprocess. Timeout logs contain only captured output and
may be incomplete. Descendants that escape the group or close the pipe may
still survive; this is not complete process containment. No external polling, full
process-tree containment, disk quota enforcement, transitive lock or release
authority is implemented by this collector.
Do not use it on a live trading workspace.
