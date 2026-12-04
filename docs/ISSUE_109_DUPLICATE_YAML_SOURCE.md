# Epic #2 atomic #109 — duplicate YAML source keys are not revisions

## Reproduced research-source integrity gap

Input JSON and quote-sidecar JSON now reject duplicate keys (#63/#69), but the canonical book loader still used PyYAML `safe_load` on portfolio and per-ticker price source YAML. Duplicate mapping keys silently resolve last-wins, so the input `SPY: 100` followed by `SPY: 1` can replace the apparent quote before account NAV weights are computed. Nested duplicates like `market_value: 5000` and a later `market_value: 1` on a security row likewise silently change the portfolio and render local byte-level sources ambiguous.

## Focused implementation

A dedicated subclass of PyYAML **SafeLoader** recursively rejects duplicate mapping keys at any level before returning either portfolio or prices content. A skeptical first-pass review also required a bounded source: UTF-8 input is now read with an 8 MiB cap before parsing, and YAML composition rejects nesting deeper than 64 levels. Only this safe loader is used; there is no unsafe YAML object construction or executing research text. Duplicate key aliases with equivalent Python/hash semantics are rejected rather than selecting a winner. Ordinary unique YAML, nested security/cash mappings and safe aliases continue to load as data. Tests exercise direct `rfa.book.apply`, actual installed `rfa-book` CLI with zero stdout on malformed sources, nested/ticker duplicates, valid numeric price and book parity, and unchanged input document.

Python 3.12 only; NautilusTrader is the separate pinned genuine native event-driven *model* regression and vectorbt is the pinned fast vectorized research comparator.

## Principal quant evidence limits

Detecting duplicate YAML fields does NOT attest a vendor-published first-known price, authentic broker share inventory, or separately pinned immutable source bytes. Two different syntactically unique YAML files can still be forged; original PIT market data #25, independent broker custody #26, signed human go/no-go #27, and source-consumption/replay binding #18 remain OPEN. This is a local parser provenance guard; no real risk-increasing paper/live broker operation is introduced.
