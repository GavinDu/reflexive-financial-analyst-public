# Epic #2 atomic #103 — the human research brief must not allow forged Markdown decisions

## Reproducible attack surface

The numerical research-brief display contract was tightened in #101, but `rfa.brief.apply` still interpolated caller-provided regime labels, candidate asset identifiers, cost/tax statuses and confirmations, and paper-plan status/blocked strings directly into Markdown. An untrusted research field containing line breaks could inject a second `Decision: **ACT**` or `Paper submission approved` line after the recomputed actual advisory gate said HOLD. Raw `<script>`/link/emphasis markup could also be presented as executable-looking HTML or an approval link. A locally reproducible report should not make such narrative data look authoritative.

## Scoped mitigation

All source-derived text interpolated into the Markdown brief now goes through bounded printable **single-line** validation. Newlines, Unicode line/paragraph separators, control characters, non-string fields and overlarge values fail with a deterministic ValueError **before** output serialization. Literal HTML/entities are escaped, along with Markdown inline emphasis, code spans and link delimiters, without mutating the underlying RFA document. Asset lists, tax confirmation/blocked-sale lists and paper-plan blocked items are type/size-checked before use; nonmapping blocked orders and mismatched allocation arrays cannot smuggle multiline text.

Direct `rfa.brief.apply` and actual installed `rfa-brief` subprocess tests cover hostile text masquerading as `Decision: ACT`, injected HTML and links, malformed collections, input nonmutation, zero partial stdout on invalid values and valid text rendering with independent HOLD/no broker/new-risk authority. Python 3.12 exclusively. Genuine NautilusTrader native and vectorbt comparison tests remain separate software regression gates.

## Skeptical principal quant limits

This is **display formatting only**, not a proof against all downstream Markdown renderers, social engineering or prompt injection when someone feeds the brief back into an LLM. Regime, tax and market data are still caller-supplied; even safe text and correctly typed cash do not prove independently witnessed original vendor publication timestamps (#25), brokerage cash/fee/fill receipts (#26), or human approval (#27). Full #24 agent/tool isolation and parent #8/#12, true after-cost OOS edge #9 and Epic #2 remain OPEN. No real paper/live broker submission has been added or authorized.
