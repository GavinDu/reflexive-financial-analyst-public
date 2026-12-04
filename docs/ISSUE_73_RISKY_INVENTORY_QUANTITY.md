# Epic #2 atomic #73 — non-CASH inventory quantity completeness

## Confirmed narrow gap

After #71 made all dollar market values/NAV/weights mandatory,
`rfa.gate._book_prior` still did not validate that the book declared
a nonnegative *owned quantity* for each risky holding. A self-consistent
weight+NAV with GLD `quantity=-10` or missing/NaN shares could pass the
research-risk screen. The later ladder only partially protected sell actions.
As-of portfolio integrity should be screened before any candidate paper plan.

## Engineering slice

For every non-CASH asset, the shared `rfa.gate` now requires an explicit
finite, strictly numeric (non-bool, non-string), nonnegative `quantity`.
If a position carries positive reported market value, the quantity must be
strictly positive. A zero-valued/worthless holding can have zero quantity;
fractional shares remain supported because some assets/markets allow them.
CASH is a USD book balance, not an equity share, and is still required to
have a finite nonnegative `market_value` under #71 rather than an invented
share count. Invalid owned-risky inventory continues to map to
`missing_or_invalid_final_target_evidence` and **never** authorizes
orders. Tests exercise direct API, installed `rfa-gate` CLI, pending paper
ladder and independent final screen, including bogus numeric coercion,
negative/NaN/Infinity, missing, zero and fractional quantities.

## Quant challenger limits

Both `market_value` and `quantity` are still **caller-asserted**; this
does not prove source truth, broker/custodian ownership, settlement,
borrowing privileges, tax lots, or whether a stated share count matches
a separately witnessed historic quote/FX conversion. We deliberately do
not infer true portfolio cost basis or P&L from an unverified price.
Source-custody #25, original broker/inventory/fill receipts #26, external
human model-risk/security approval #27 and broader last-moment gate #17/#6
remain OPEN. No broker/API write, paper risk increase or alpha evidence
is introduced; Python 3.12 only.
