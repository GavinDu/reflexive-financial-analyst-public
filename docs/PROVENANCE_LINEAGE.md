# Provenance envelope and transformation lineage

Schema: `rfa/provenance-envelope/1`, implemented in
[`data_loader/provenance_lineage.py`](../data_loader/provenance_lineage.py)
(issue #33). It extends the provider contract (`data_loader.providers`, #103)
and source vintages (`data_loader.source_vintage`, #20); it does not replace
either.

## Fields

`SourceRef`, one immutable source snapshot:

| Field | Required | Meaning |
| --- | --- | --- |
| `provider_id`, `dataset_id` | yes | Canonical lowercase identifiers |
| `snapshot_id`, `content_sha256` | yes | Snapshot identity and content digest |
| `generated_at` | yes | Provider knowledge time (UTC offset required) |
| `attestation` | yes | `vendor_attested`, `local_first_observed` or `synthetic` |
| `ingested_at`, `ingestion_id` | for completeness | When and as which receipt RFA ingested it |
| `provider_revision` | no | Provider commit or API version |
| `license_id`, `redistribution_allowed` | defaults `unknown`, `false` | Redistribution needs a known licence |

`LineageStep`, one transformation: `transform_id`, `transform_version`,
`parents` (digests of sources or earlier outputs), `output_sha256`, optional
`params_sha256`, and `performed_at`.

`ProvenanceEnvelope`: `sources`, ordered `steps`, `semantics`
(`instrument_map` canonical to provider symbol, `frequency`, `timezone`,
`calendar`), `validation` (`status` plus rule and result digests) and
`decision_asof`.

## Rules enforced on construction

* Every timestamp carries an offset and is stored in UTC.
* A source cannot be ingested before it was generated.
* With a `decision_asof`, every source must be both generated and ingested by
  the cutoff. Vendor availability alone is not enough.
* Each step's parents must be a source or an earlier step's output, steps run
  in time order, and no output digest repeats. Editing any source or step
  breaks the chain or changes `lineage_sha256`.

## Completeness

`completeness_problems()` is empty only when every source was ingested and is
vendor attested, instruments, frequency, timezone and calendar are recorded,
validation passed and a decision cutoff is set. Synthetic and local
first-observed sources are never complete.

## Reports

`public_summary()` gives source identities, content digests, transform names
and versions, validation status and the lineage digest. It carries no records,
parameters, symbol maps or ingestion identifiers. When
`MarketState.data_provenance["lineage"]` holds an envelope, the daily briefing
re-verifies it and shows the summary; one that fails verification is reported
as unverified and not used as evidence.

## Not covered yet

* `build_state_from_frames` does not build an envelope by itself yet; callers
  attach one. Provider-backed evaluation (#106) is where it gets built.
* Research outputs and operational run receipts don't carry the summary yet.
