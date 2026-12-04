# Epic #2 atomic #89 — fail-closed, all-or-nothing RFA JSON output

## Independently observed output integrity gap

The shared rfa/1 parser now rejects duplicate keys and nonfinite numbers at ingress (#63), but rfa.io.dump_doc previously replaced arbitrary nested Python NaN/Infinity with `null`, used `str(k)` for dictionary keys (silently collapsing 1 and "1"), and wrote using streaming json.dump. An invalid deep field could therefore partially write a document to stdout before raising. This can mask an undefined quant metric or an ambiguous evidence key, even if no broker action follows.

## Fix and acceptance

The existing date/time conversion is retained, but nested nonfinite floats and non-string mapping keys are now rejected explicitly instead of being modified to apparently meaningful JSON. The complete, sorted deterministic JSON string is rendered with `allow_nan=False` BEFORE any output is emitted. Malformed nested object values trigger a controlled Python exception with zero output bytes. Valid finite RFA documents, schema and untrusted research text round-trip without mutation. Unit and actual installed RFA CLI parity checks cover normal data and invalid values. Python 3.12 only.

## Challenger / model-risk limitations

An all-or-nothing UTF-8 JSON output does not authenticate who produced its data, whether a quote or news item was first available before the decision clock, whether a run artifact was preserved in signed immutable storage, or whether a claimed policy/approval was genuinely authorized. This patch is an error-surfacing and auditability guard, not a decision scoring or broker risk boundary. Direct outputs with syntactically valid forged policy values remain untrusted and are recomputed by downstream gate APIs. Complete source-to-calculation/replay integration #18, vendor PIT #25, original broker receipts #26 and separate human release #27 remain OPEN; no paper-risk escalation, live orders, or OOS economic edge is established.