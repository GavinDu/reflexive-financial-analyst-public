# Epic #2 atomic #48 — governed public research run identity

This focused Python **3.12-only** library is a versioned, local,
non-authorizing, **public** metadata contract for the existing independent
artifact inventory (#34) and descriptor-pinned offline stage replay (#38).

The canonical SHA-256 covers every required identity: code commit, dirty
source-tree SHA, Python 3.12 dependency lock; named model, feature, graph,
prompt, scenario/calibration policy and stage hashes; literal universe;
venue calendar version and inventoried bytes; source revision IDs and
self-declared first-known timestamps; UTC decision clock, 21-session or
other explicit horizon, seed, chronological train/test split with purge; exact
local artifact byte inventory, and the separately recorded replay bundle
digest. Missing, noncanonical or mutated metadata fails verification.

A config can contain secrets in the caller's private in-memory input. The
public result auto-redacts nested credential/token/password/key fields and
records only the **digest of the redacted public view** plus paths of
redactions. **No raw unsalted secret hashes** appear in the manifest. Such
secrets are intentionally *not covered* by the public identity fingerprint:
recording run-time secret change requires separate externally held verifier
material and security authority. Unmasked known bearer/API token patterns
under unrelated string keys are rejected.

Use \`build_governed_run_identity(...)\` and
\`verify_governed_run_identity(..., expected_sha256=externally_pinned_sha)\`.
Both are pure research APIs, not order or broker gateways. Verification
rechecks exact local source/calendar bytes, metadata causal order, public
digest and a separately pinned expected SHA. A test records an actual
allowlisted \`record_bundle\`, binds its SHA, verifies the run identity and
independently replays the archive.

## Principal quant / security challenger limitations

- A caller can lie about the model, graph, market source ID, first-availability,
  code SHA or calendar selection before the first hash. Local SHA-256 only
  proves that **the same claims and bytes** were seen again.
- Record-level replay receipt binding is not proof the computation consumed
  every archived byte. There is no upstream timestamp or WORM/signed custody.
- Redaction masks credentials by field name and known token patterns; arbitrary
  strings can still leak sensitive data. Treat upstream config schema as
  trusted input from an authorized producer; a hardened deployment must use a
  strict secret manager, schema allowlist and human security signoff.
- The file inventory inherits its local-file safety boundaries from #34.
  Stronger replay archive inode/FD-pinned checks are provided by #38, not by
  this public metadata-only contract.
- Risk and alpha calibration, realistic fills, actual paper custody,
  forward live operations and human release remain issues #17, #25–27.
  A passed local manifest can **never** authorize broker or new-risk actions.

Review fixture coverage includes secret non-disclosure and stable public SHA
under secret rotation, identity tampering, future-available snapshots,
misordered folds, code/model/calendar/seed and dependency fingerprints,
source byte corruption/deletion, and real local bundle reconciliation.
