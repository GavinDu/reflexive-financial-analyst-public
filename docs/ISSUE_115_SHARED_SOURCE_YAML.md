# Epic #2 atomic #115 — regime and scenario sidecars use one safe YAML contract

## Reproduced CLI source-integrity mismatch

The installed `rfa-regime --file` and `rfa-scenarios --returns` still read arbitrary external YAML/JSON with `yaml.safe_load(Path(path).read_text())`. SafeLoader prevents Python-object execution but **does not** reject duplicate keys: the later regime `trend` or scenario `returns` silently overrides the earlier value. Reading unbounded YAML or deeply nested data is also not a production-grade input boundary. The prior #109 book path already checks duplicates, UTF-8, input length and nesting; the same trust requirements should apply to all these external research CLI sidecars.

## Implemented narrow, independently testable refactor

Shared `rfa.source_yaml.load_source_yaml` is now the single source of truth for book portfolio/price YAML and the installed regime/scenario CLI mapping sidecars. It uses only a PyYAML SafeLoader subclass (no `unsafe_load`, arbitrary Python object execution or network access), with recursive duplicate-key denial, bounded 8 MiB read *before parsing*, UTF-8 validation and a 64-level nesting limit. `rfa.book` keeps its legacy `_load_unique_yaml` and `MAX_BOOK_YAML_BYTES` compatibility wrappers so the previous audited #109 regressions still apply without multiple implementation copies. The CLI imports the shared parser and still requires a top-level mapping.

Direct loader and real installed `rfa-regime`/`rfa-scenarios` CLI tests cover duplicated JSON or YAML keys including nested values, malformed UTF-8, excessive depth, oversized files, no partial output, valid regime/scenario outputs, and preservation of original strict book behavior. Python 3.12 only.

## Principal quant/security limitations

This is a local **research input-shape and resource** guard, not an independently witnessed first-available market feature, an immutable vendor timestamp, a proof of source-to-calculation consumption, or a strategy backtest. Valid `trend` and historical `returns` entries can still be self-declared or fabricated; no new source or agent is trusted. True PIT market/news data #25, broker partial fills/custody #26, independent human approval #27, full CLI/job tool-graph inventory #13, and net-of-cost OOS performance #9 remain OPEN with Epic #2. No broker order or risk-on paper execution is authorized.
