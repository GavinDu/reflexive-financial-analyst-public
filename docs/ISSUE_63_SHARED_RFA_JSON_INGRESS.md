# Epic #2 atomic #63 — shared RFA document JSON ingress

## Verified gap

Unlike the newly hardened external hypothesis proposal file (#61), all installed
`rfa-*` document streams reached `rfa.io.load_doc`, which previously called
`json.loads` without duplicate-key or finite-number controls. Python accepts
`NaN`, `Infinity`, and overflowed `1e999` under the default decoder; a
repeated nested `gate`, `policy`, `context`, or evidence key silently wins.
That makes claimed policy/decision evidence ambiguous **before** validation.

## Independently testable guard

`load_doc` now bounds bytes before parsing both file and stream inputs
(8 MiB for ordinary full research documents; independent 256 KiB model-output
envelope remains unchanged), decodes UTF-8 strictly, rejects duplicate JSON
object keys at all depths, and rejects nonstandard/nonfinite or overflowed
float values. Ordinary `rfa/1` JSON and rich research keys are preserved.
Direct tests and the actual installed `rfa-regime` CLI exercise malformed
policy, gates, evidence, ambiguous case ID, and valid pipes.

## Skeptical quant/security limits

This is **syntactic document integrity**, NOT proof a document was produced by
an authorized source, policy owner, human approver, or first-known vendor.
`load_doc` may preserve a forged but syntactically unambiguous `gate.act`;
every downstream risk/authorization boundary MUST recompute and ignore it.
Direct Python API calls supplied with already-parsed dictionaries do not pass
through this parser; static/dynamic call inventory remains open (#13).
A permissive but finite policy threshold remains possible without a
separately signed policy (parent #3/#12 and independent release #27). Source
custody (#25), genuine fills (#26), real OOS lift (#9) and any paper/live
capital authorization are **NOT established**. This patch has no broker-write
code and does not promote research signals.
