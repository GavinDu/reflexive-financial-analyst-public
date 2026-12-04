# Atomic #43 — static CLI wiring and forbidden direct writes

Python 3.12-only source inventory, not a runtime taint analysis.
`python scripts/audit_wiring.py --check` prints canonical JSON (stable
ordering, no wall-clock values) for each currently registered console script,
its exact source handler/module and conservative AST import reachability.
The CLI checks include explicit known critical adapters and a direct AST
ban for broker SDK imports/order-send calls in the RFA application facade.
An adversarial unit test injects a forbidden method and import into a
synthetic AST and proves it fails the static check. The test suite runs the
command, so reviewed route changes must update the expected source contract.

**Quant/security challenger limitation:** import reachability is not actual
runtime invocation; dynamic imports, Python -m daily jobs, foreign plugin
entrypoints, SDK monkeypatching and indirect/broker-side calls are not
enumerated. Static absence of a prohibited method is not human permission.
The report explicitly records broker write authorization as NOT attested.
Parent #13/#3 still require real call-path tracing and default-deny
execution safety verification; this issue does not authorize trades.

No multi-version Python support. Focused acceptance requires exact-head
CI, skeptical code review and squash merge.
