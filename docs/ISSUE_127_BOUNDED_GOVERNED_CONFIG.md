# Epic #2 atomic #127 — bounded public replay configuration redaction

## Production architecture defect

The governed run identity builder hashes a redacted view of caller-supplied local research configuration. Previously, `_public_config` recursively walked nested Python dict/list structures without any nesting, node count, byte-size or cycle limit. A valid Python object containing a circular list/dict could recurse forever until a `RecursionError`; a large but valid config could consume considerable memory and CPU during hashing. Mixed-type mapping keys also triggered Python's `sorted(...)` TypeError before the intended audit contract could produce a deterministic denial. This is a public-model-identity hygiene issue, not a market-data or capital authority issue.

## Narrow validated contract

The projection now bounds nesting depth to 64 levels, expanded nodes to 20,000 and canonical UTF-8 JSON representation to 2 MiB. It tracks only ancestors for container-cycle rejection, so shared but acyclic reusable structures remain valid. Mapping keys are validated as genuine printable strings no longer than 128 characters **before** sorting; malformed keys fail with deterministic ValueError rather than unpredictable raw sorting exceptions. Existing recognized secret-bearing key redaction, stable canonical digest, independent pinned manifest verification and false broker/new-risk flags remain unchanged.

Python 3.12 direct regression tests cover cyclic list/dict, deep nesting, too many nodes, oversized valid textual config, mixed key types, nonprintable and oversized mapping keys, valid shared acyclic objects, secret redaction paths, stable manifest verification, and zero promotion or broker permission. Genuine NautilusTrader native and vectorbt model-comparison jobs remain separate pinned CI regressions.

## Principal quant security caveats

This only checks the **public local configuration projection**, not an independent signing service or WORM custody. A secret encoded under a misleading, non-secret-looking key could still leak unless the upstream model documents and validates all credential fields. Configuration alone is not evidence of first-known vendor source #25, broker order/fill/custody receipts #26, a complete consumed-source feature DAG #18, or independent human release #27. More complete secret scanning, production key management and audit access policy remain open parent design requirements. No risk-increasing paper or live trading is authorized.
