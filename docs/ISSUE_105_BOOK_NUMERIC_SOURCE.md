# Epic #2 atomic #105 — local book measurement integrity

## Reproduced data-loader gap

The canonical `rfa.book._number` previously converted every unparseable string to `None` and called `float(value)` without finite or boolean checks. For user portfolio CSV/YAML inputs, this erased the difference between explicit unknown fields (`TBD`, empty, null) and corrupted financial measurements (`garbled`, `NaN`, `Infinity`, `True`, oversized numbers), potentially emitting a missing or nonfinite share quantity, derived USD price/value or overall NAV. The independently gated final-target screen may reject the book later (#71/#73), but loader evidence must not silently fabricate an unknown field.

## Focused repair

Only intentionally missing `None`, empty and case-insensitive `TBD`/`null`/`None` placeholders become `None`. Finite Python int/float and numeric strings from real CSV/YAML sources are supported; boolean, nonfinite, malformed objects and invalid nonempty numbers produce a deterministic `ValueError`. The long-only research book rejects negative quantity/mark/market value and overflowed position arithmetic or aggregate total. Existing missing quantity stays unknown until an explicit price source is supplied, and the independent owned-share gate still blocks any unsupported risk submission. Direct `rfa.book.apply`, actual installed `rfa-book` CLI, malformed CSV/YAML, overflow and valid-input parity tests are independently executable.

Python 3.12 only; the pinned genuine NautilusTrader EOD event model and vectorbt baseline are unaffected engine-comparison layers, not alternative source custodians.

## Skeptical quant architect residuals

Local numerical validity cannot prove a holding is owned in a real broker account or reconcile its settlement, cost basis, custody, short borrow or true mark. A valid owner CSV can be false or stale, and a numeric price YAML is not original exchange data with a first-known timestamp. Signed vendor PIT #25, independent broker/custodian order and balance receipts #26, human release #27 and complete portfolio risk/economic proof #6/#9 remain OPEN. No paper-risk increase or live broker operation is authorized.
