# Provider-backed paper evaluation (#106)

The simulation bench checks the paper pipeline's mechanics on synthetic
prices. `reflexive/research/papers/provider_evaluator.py` evaluates a
candidate on point-in-time prices and main-flow holdings from a data
provider instead. Everything stays advisory: promotion still needs a human
approval through `approval.integrate_into_main`.

## Inputs

Two observation datasets from one provider (see `docs/DATA_PROVIDERS.md`):

| Dataset | `series` | `value` |
|---|---|---|
| prices | instrument | closing price |
| holdings | instrument | main-flow weight from that date's close until the next record |

```python
from reflexive.research.papers.provider_evaluator import (
    ProviderEvaluator, load_provider_world)

world = load_provider_world(provider, prices_dataset="closes",
                            holdings_dataset="holdings", asof=date(2026, 12, 11))
evaluate = ProviderEvaluator(world, cost_bps=5.0)   # pass to run_daily
```

## What is checked

- Each dataset is replayed into a fresh `VintageStore` up to the end of the
  as-of day (`build_observation_replay_store(require_complete=True)`), so
  snapshots generated later, late corrections and retractions cannot leak in.
- The licence must be known, the dataset must hold observations, and prices
  and holdings must be separate datasets.
- Every instrument needs a positive close on every session; holdings must be
  priced and within the gross-exposure limit (`max_gross`, default 1.0).
- The candidate is re-run on truncated panels (look-ahead check), and the
  candidate, the exposure-matched equal-weight B1 baseline and the main flow
  share the panel, cutoff and `cost_bps`.
- Candidates that need news are refused: this evaluator carries none.

## Reason codes

`DATASET_MISSING`, `WRONG_RECORD_KIND`, `LICENSE_UNVERIFIED`,
`PROVIDER_<SYNC CODE>` (for example `PROVIDER_PARTIAL_SNAPSHOT_REFUSED`),
`PROVIDER_UNAVAILABLE`, `NO_DATA_ASOF`, `INCOMPLETE_PANEL`, `BAD_PRICE`,
`BAD_HOLDINGS`, `HOLDINGS_UNPRICED`, `HOLDINGS_LEVERAGED`,
`NEWS_NOT_PROVIDED`, `NO_POST_PUBLICATION_DATA`, `LOOKAHEAD_DETECTED`.
There is no fallback to synthetic data.

## Evidence labels

`EvidenceBundle.evidence_kind` is `synthetic` (the default, used by the
simulation bench), `replication` or `post_publication_oos`. Post-publication
evidence must carry the data panel digest and the lineage digest of a
`rfa/provenance-envelope/1` envelope that binds the source snapshots
(provider, snapshot id, content digest, revision, licence) and both pivots.
Reports record both fields, and `integrate_into_main` refuses anything that
is not post-publication evidence with lineage.

Sources are marked `local_first_observed`: a replay knows when the provider
generated each snapshot, not when the vendor first published the values.

## Integration test

`tests/test_paper_provider_evaluator.py::test_local_provider_integration`
runs only when `RFA_DATA_PROVIDERS`, `RFA_PAPER_EVAL_PROVIDER`,
`RFA_PAPER_EVAL_PRICES` and `RFA_PAPER_EVAL_HOLDINGS` are set (optionally
`RFA_PAPER_EVAL_ASOF`). It never promotes. Do not commit provider data or
credentials.
