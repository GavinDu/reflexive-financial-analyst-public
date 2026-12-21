# Public-belief hypothesis cohort pb-2027.1

The first confirmatory cohort for the public-belief track (epic #101, issue #107),
in the format of `reflexive/research/hypothesis_registry.py`. Decisions:
[RFA-PUBLIC-BELIEF-DECISIONS-1](../../../docs/research/public-belief-decision-record-2026-12-13.md).

* 24 hand-written hypotheses, outcome windows from 27 January to 28 July 2027.
* Owner `claude-draft` (the drafter); reviewer `gavin`. Merging this cohort is the
  reviewer's sign-off on the freeze.
* `frozen_cohort.sha256` is the digest of `frozen_cohort.json`; the test in
  `tests/test_hypothesis_cohort_pb_2027_1.py` fails on any edit. Later hypotheses
  go into a successor cohort with a new protocol version.
* Hypotheses that emerge from the learned narrative tracker are exploratory and
  never join this cohort.

## Derived observables

Some observables are computed from a source's first releases rather than
published directly. The base value is the source's first release for
18 December 2026; the end value is its first release for the window's end date.

| Observable | Calculation |
| --- | --- |
| `smh_minus_spy_return_since_2026_12_18_pp` | SMH total return minus SPY total return, close 18 Dec 2026 to close 30 Jun 2027, percentage points |
| `spx_change_since_2026_12_18_pct` | S&P 500 close 30 Jun 2027 over close 18 Dec 2026, minus 1, percent |
| `gold_pm_change_since_2026_12_18_pct` | LBMA Gold Price PM 31 Mar 2027 over 18 Dec 2026, minus 1, percent |
| `btc_brr_change_since_2026_12_18_pct` | CME CF Bitcoin Reference Rate 31 Mar 2027 over 18 Dec 2026, minus 1, percent |
| `broad_usd_index_change_since_2026_12_18_pct` | H.10 nominal broad dollar index 31 Mar 2027 over 18 Dec 2026, minus 1, percent |
| `jpy_per_usd_change_since_2026_12_18_pct` | H.10 yen per dollar 31 Mar 2027 over 18 Dec 2026, minus 1, percent |
| `hy_oas_change_since_2026_12_18_pp` | ICE BofA US High Yield OAS 31 Mar 2027 minus 18 Dec 2026, percentage points |

The `published_at` of a derived release is the later of its two inputs' first
releases. A missing input voids the hypothesis.

## Open before resolution

* Access to LBMA gold, the CME CF bitcoin rate and ICE spreads is not yet confirmed.
* The registry has no fields for the competing set or the prior method; they are
  tracked outside this file until the schema adds them.
