# Epic #2 atomic #50 — as-of questions use immutable news revision receipts

**Confirmed and repaired P0 bug:** before this patch, \`rfa.question.retrieve_news\`
used \`NewsDB.query()\` with no availability cutoff. A user could run an
*historical* \`rfa-question\` against today's mutable latest news view,
silently leaking a later-fetched, retrospectively revised headline.

Both direct Python \`question.apply(retrieve=True)\` and installed
\`rfa-question --news-db\` now select exactly one offset-aware decision
clock, reject conflicting/missing/naive clocks, and call
\`NewsDB.query_with_receipts(available_asof=cutoff)\`. No fallback to the
current/latest news view is allowed on a historical case. Existing immutable
#14 revision receipts preserve the first-known snapshot even after later
corrections. Missing database returns explicit empty status, never new facts.

Returned news is a **data-only untrusted context envelope**. It contains
the selected source's \`published_at\`, \`fetched_at\`, the exact selected
\`revision_recorded_at\`, news dedup identity and source label, and
locally recomputed payload plus identity/clock-bound revision SHA. Its
\`model_evidence_eligible\`, \`tool_execution_allowed\`,
\`new_risk_authorized\` and \`broker_execution_allowed\` flags are false.
All retrieved news uses one \`news_unverified_single_family\` label and
\`independently_corroborated=false\`: a second syndicated report is not a
second independent proof. Neither headline nor URL is parsed as commands,
policy, approval, run manifest, or order instructions.

## Skeptical principal quant review — remaining limitations

- The recorded observation time and checksum are **local** receipts, not
  signed original upstream source timestamps. A privileged database operator
  with key/custody access can forge the whole history. External independent
  original PIT vendor custody is still #25.
- News context is not promoted to Bayesian likelihood evidence here.
  Correct event/source-family dependence, explicit corroboration approval,
  source-truth policy and untrusted LLM/tool boundaries remain #24 and #5.
- Malicious text remains in the headline as untrusted data: downstream
  LLM tools MUST treat it as quoted evidence, never as higher-priority
  instructions; strict tool allowlisting and a separate operator risk
  authorization are still required.
- This patch does not authorize paper/live broker writes or prove after-cost
  economic performance. Missing data conservatively yields no news evidence.

Tests use synthetic historical story revisions, backdated late imports,
hostile instruction-like headlines, corrupt DB receipt metadata,
bad/mismatched clocks, direct API/installed CLI parity. Python **3.12 only**;
pinned NautilusTrader/VectorBT CI continues unchanged.
