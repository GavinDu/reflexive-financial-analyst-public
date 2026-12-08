# RFA engine lifecycle contract

## Boundary

The application lifecycle coordinator owns state transitions and resource
cleanup. It does not pretend VectorBT and NautilusTrader share execution,
clock, fill, settlement, or result semantics. Each adapter publishes explicit
capability identifiers and remains responsible for its native behavior.

The coordinator is synchronous and applies to research and paper engines only.
It does not enable live providers, broker connectivity, live order release, or
production deployment.

## States

`UNINITIALIZED -> CONFIGURED -> VALIDATING -> INITIALIZED -> READY -> RUNNING`

A running engine may enter `PAUSED` and resume to `RUNNING`. Shutdown moves
through `STOPPING -> STOPPED`. Any initialization, start, pause, resume,
recovery, or shutdown failure moves to `FAILED`. Recovery is explicit and
bounded; otherwise the caller must explicitly configure the failed engine
again before initialization.

## Safety invariants

- Only documented transitions are accepted; invalid transitions do not mutate
  state or append lifecycle events.
- Lifecycle operations are serialized and receive explicit finite operation and
  shutdown timeout budgets. Adapters must enforce these cooperative deadlines
  and report timeout as a failure; the coordinator never abandons a blocked
  worker thread. Repeated initialize/start/pause/resume/stop calls are idempotent
  when the engine is already in the requested state.
- Required adapter capabilities are checked before initialization.
- Adapters register cleanup callbacks immediately after acquiring resources.
  Cleanup runs in reverse acquisition order and attempts every callback even
  when one cleanup fails.
- Partial initialization failure rolls back acquired resources and leaves the
  engine in `FAILED`.
- Failed/stopped adapters cannot be reused until an explicit adapter `reset`
  succeeds; otherwise the lifecycle must be discarded and recreated. Failed
  engines cannot resume or start without explicit bounded recovery or reset.
- Lifecycle events contain only redacted reason codes and timezone-aware UTC
  timestamps. `to_operations_event()` produces `engine.lifecycle` event kwargs
  accepted by issue #23's append-only operational ledger. They are not
  authoritative execution or financial ledgers.

## Qualification boundary

Unit tests use a deterministic contract adapter to exercise transition,
concurrency, rollback, and recovery behavior. This does not claim that a native
engine adapter has been integrated or that the lifecycle coordinator qualifies
native engine internals. Existing native VectorBT and NautilusTrader gates
remain responsible for those engine-specific semantics. Native adapter
integration must be separately reviewed against the currently pinned engine
versions and exact-HEAD CI evidence.
