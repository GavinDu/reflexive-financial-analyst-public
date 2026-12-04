# Epic #2 atomic #107 — never silently discard unidentified holdings

## Verified source identity gap

The canonical `rfa.book._read_holdings` previously skipped any nonempty CSV row whose `ticker` was missing or blank. Since total NAV is built by summing the remaining rows, a real holding with a missing identifier could silently disappear from book exposure before downstream risk checks. Python `csv.DictReader` also permits duplicate headers to overwrite earlier values and unlabeled surplus fields, making a source row ambiguous. The fallback YAML portfolio path cast arbitrary ticker values with `str()`, meaning `true`/numeric IDs could become fabricated symbols.

## Focused engineering fix

Every supplied nonblank source row now requires a genuine bounded, printable string ticker, canonically trimmed and uppercased. Missing/blank, overlong or control-character identifiers fail rather than being skipped. Holdings CSV must have an unambiguous `ticker` field, unique named columns, no surplus unlabeled values, and a bounded number of rows. YAML `securities` and `cash` sections are bounded lists of mappings; ticker values must be real strings. Valid ETF/crypto/USD symbols and original input document remain unchanged except intentional normalization. **Duplicate symbols across different accounts are retained**, not silently deduplicated, because legal account aggregation, cost basis and independently attestable ownership require separate work.

Direct `rfa.book.apply` and installed `rfa-book` CLI adversarial tests reject blank/multiline/overlong tickers, duplicate/ambiguous headers, extra columns and malformed fallback securities/cash; valid CSV book, total NAV and CLI parity remain supported. Python 3.12 only; pinned genuine NautilusTrader and vectorbt comparators remain separate research regressions.

## Skeptical quant architect limits

A well-named position and finite reported market value can be entirely self-reported; this does not establish broker ownership, valid share lots, settled cash, original quote source or source first availability. Multiple records for a ticker across accounts require authenticated account-level aggregation and exposure reconciliation before any trading. Vendor PIT #25, actual original broker/custody receipts #26, source-consumption replay integration #18 and independent human release #27 remain OPEN. No live or risk-increasing paper broker order can be authorized by this loader.
