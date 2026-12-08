# EPIC #12 — Issue #23 operational observability and durable run receipts

## Versioned run receipts

The `rfa.operations.observability` module defines immutable `rfa/operational-run-receipt/1` records. A receipt binds:

- Exact source SHA and branch.
- CPython version and sorted dependency versions.
- Synthetic fixture seed and fixture SHA-256.
- Source-vintage receipt hashes when available.
- Canonical configuration SHA-256.
- Explicit execution mode and outcome.
- Start and finish timestamps.

`stable_run_sha256` excludes run ID and wall-clock timestamps so repeated runs with the same source, environment, fixture, configuration, execution mode and outcome can be compared. `receipt_sha256` includes the complete receipt and is unique to that run instance. This is a comparability digest, not proof that the input source or environment was externally attested.

The offline E2E runner writes `run-receipt.json` for successful and failed runs. GitHub Actions supplies the tested commit SHA and branch. Local runs without GitHub source metadata use an all-zero source-SHA sentinel and must not be described as exact-HEAD qualification.

The current synthetic E2E receipt records the fixture digest. The source-vintage hash list is empty until an upstream data source supplies typed vintage-use receipts; synthetic fixture hashes are not vendor first-known attestations.

## Structured operational events

`OperationsLedger` provides a local SQLite ledger with:

- Append-only run receipts and per-run event records.
- Transactional writes, WAL and FULL synchronous durability.
- Idempotent run and event identifiers.
- Monotonic event timestamps and contiguous per-run sequences.
- SHA-256 hash chaining and independent event/bundle verification.
- Correlation, engine, strategy, ingestion, order and trace identifiers.
- Strict event-type and payload-field allowlists; arbitrary log messages, raw provider payloads and credential-like fields are rejected.

The E2E runner exports a verified `operations-run-bundle.json` containing stage outcomes, a final duration metric and a redacted incident event on failure. Failure artifacts and workflow summaries retain exception types/codes, not arbitrary exception messages. The SQLite ledger itself is not placed in the artifact; the verified JSON bundle is included in the deterministic evidence archive as volatile execution evidence.

## Alerts and operator action

`evaluate_operational_alerts` evaluates deterministic default thresholds:

| Signal | Threshold | Severity | Required response |
|---|---:|---|---|
| Market-data age | 120,000 ms | Critical | Pause affected strategies and quarantine stale observations |
| Clock drift | 1,000 ms | High | Stop event-time-sensitive calculations until clocks are reconciled |
| Queue depth | 1,000 | High | Throttle ingestion and inspect consumer lag |
| Retry count | 10 | High | Open provider circuit breaker and apply bounded backoff |
| Provider error rate | 5% | High | Degrade provider readiness and investigate upstream errors |
| Stuck orders | Any | Critical | Halt new order release and reconcile outstanding orders |
| Reconciliation mismatch | Any | Critical | Keep execution disabled until cash and positions reconcile |
| Risk-limit breach | Any | Critical | Keep execution disabled and escalate |
| Engine unhealthy | False | Critical | Stop the engine and run recovery diagnostics |
| Provider unhealthy | False | High | Quarantine the provider and prevent silent source substitution |

The evaluator returns structured alerts and operator actions. It does not send remote notifications; paging integrations and threshold calibration remain deployment-specific.

## Retention, custody and security

- The local ledger is append-only and retained indefinitely by default; there is no automatic purge.
- Export and verify a run bundle before any operator-managed archival or storage rotation.
- The ledger directory must have mode `0700`; the SQLite database must have mode `0600`. Symlinks, hard-linked database files and non-private directories are rejected.
- Event payloads use a strict scalar allowlist. Secrets, account identifiers, free-form messages and raw provider responses must never be logged.
- Offline E2E subprocesses receive a private temporary home and have token, secret, password, credential, key, broker/provider, account, proxy and URL-bearing environment variables stripped before execution.
- GitHub artifacts must follow repository retention and access policies. This code does not configure remote artifact retention or WORM storage.

## Recovery and limitations

An incomplete run can retain a `FAILED` run receipt, completed stage events, an incident event and a verified diagnostic bundle. Event identifiers make repeated writes idempotent. Tampering with an event, receipt or bundle is detected by checksum verification.

SHA-256 hash chains detect accidental and ordinary database alteration; they are not digital signatures, trusted timestamp authority or WORM custody. A privileged operator who can replace the database and recompute hashes can rewrite local history. Filesystem permissions are defense-in-depth, not a substitute for a separately governed remote audit store, identity provider or trusted clock.

No remote alert delivery, production deployment, external operator identity proof, live data provider, broker SDK or live order-release capability is implemented by this issue. Paper-only and offline execution boundaries remain in force.
