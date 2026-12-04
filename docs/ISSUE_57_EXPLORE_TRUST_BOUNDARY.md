# Epic #2 atomic #57 — untrusted LLM exploration containment

The RFA \`rfa-explore\` provider request already specifies a JSON schema,
but the consumer previously only validated the hypothesis sublist and
**copied arbitrary nested \`raw["exploration"]\` values** into its output.
Its \`{"schema":trusted,..., **raw_proposal}\` merge also let untrusted model
keys overwrite trusted \`proposer\` metadata. A fake provider, proxy,
version skew or partial response could supply \`tool_calls\`, fake approval
and malformed planning objects that survived the Python API.

Now \`rfa.explore_contract\` explicitly validates/bounds the full envelope
and typed nested decomposition/evidence-request schemas, with
\`extra="forbid"\`, \`strict=True\`, nonfinite rejection, ID uniqueness,
source-evidence family restrictions, bounded strings and arrays, and
a 256 KiB maximum JSON payload. Hypothesis data from the LLM must have
**only** the expected keys; the legacy human-directed hypothesis validator
continues to strip optional extra fields for compatibility. No model output
can override trusted \`schema\`, \`case_id\` or \`proposer\`. Every plan is
\`data_only=true\`, \`model_evidence_eligible=false\`,
\`tool_execution_allowed=false\`,
\`new_risk_authorized=false\`,
\`broker_execution_allowed=false\`. Stale caller-passed approval aliases
are explicitly overwritten in the generated research document.

Adversarial fake LLM tests do **not** call a network service; they inject
nested broker writes, spoofed human provenance, malformed JSON, NaN, enormous
payloads, duplicate evidence IDs, booleans instead of text and instruction-like
strings requesting broker orders. The latter are preserved **only as data
strings**, with no ability to call tools or mutate policy/manifest.

## Principal quant/security challenge and limits

This boundary validates Python response structure and ensures the plan itself
does not execute tools. It **cannot guarantee that a model will ignore
adversarial news text or that downstream consumers never erroneously elevate
research text**. Programmatic tool authorization and separately issued human
approval must remain external to every model/news source, not inferred from
its response structure. Source-family legitimacy, original news timestamps
and independent vendor custody also remain unresolved (#24/#25/#27).
This does not certify real probabilities, alpha, partial fills or order safety.
Python 3.12 only; unrelated native NautilusTrader/VectorBT regression CI
remains pinned.
