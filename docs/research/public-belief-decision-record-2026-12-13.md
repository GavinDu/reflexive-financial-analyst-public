# Public-belief research decision record

**Record:** RFA-PUBLIC-BELIEF-DECISIONS-1  
**Date:** 2026-12-13  
**Scope:** Phase 0–2 protocol defaults for EPIC #101  
**Status:** Defaults selected for preregistration; independent review is required before the Phase 0 registry is frozen or any predictive result is interpreted.

## Decisions

### 1. Primary signal

- **Primary:** belief momentum, measured as the change in the public-belief log-odds series B(H,t) over the preregistered horizon.
- **Secondary, separately preregistered:** belief gap, B(H,t) minus the market-implied probability Π(H,t), only for hypotheses with a defensible, timestamped market mapping.
- **Separate research question, not a public-belief feature:** truth gap, P(H,t) minus Π(H,t). P is the evidence-based Bayesian estimate and must not be blended into B.

Rationale: momentum directly tests whether changes in public discussion lead market repricing. The gap is useful but mixes two series with different coverage and calibration requirements. Keeping the truth gap separate prevents evidence-based truth estimates from being mislabelled as public opinion. Both secondary tests count toward the trial registry and multiplicity correction.

### 2. Outcome horizon

- **Primary:** five trading sessions after the signal cutoff.
- **Secondary:** one and twenty trading sessions, reported separately and included in the multiple-testing family.
- Use exchange-calendar sessions for the instrument/venue; do not substitute calendar days. Freeze the signal cutoff, close/next-session convention, return definition, benchmark and cost model before outcome inspection.

Rationale: five sessions is a single operationally interpretable short-horizon default; one and twenty sessions test near-term and slower response without allowing post-hoc horizon selection. If an instrument has no defensible trading calendar or market mapping, it is excluded from that outcome rather than assigned an invented calendar.

### 3. Population

- **Primary population:** one explicitly labelled *observable public-news aggregate*.
- Do not infer institutional or retail audience composition from publisher identity, author title, domain, or content style.
- Separate institutional/retail series are deferred until direct, licensed and point-in-time audience evidence exists. They are not estimated proxies in Phase 0–2.

Rationale: the current archive does not reliably identify who read or believed a story. A public-news aggregate is narrower than “all public belief” but is reproducible and avoids unsupported audience attribution.

### 4. Hypothesis universe

- Retain the epic's target of **20–30** resolvable hypotheses as a recruitment target, not a quota.
- Freeze only hypotheses that pass an independent review of: stable identity; binary or otherwise mechanically scored outcome; explicit resolution source and timestamp rule; non-overlapping scope; factor/instrument mapping; and a no-hindsight amendment policy.
- Start with the complete eligible set available at the freeze date. If fewer than 20 qualify, freeze the smaller set and report the shortfall; do not weaken resolution criteria to meet the target.
- Hypotheses added later receive a new protocol version and cannot be backfilled into the original confirmatory cohort.

Rationale: resolvability and independence are more important than sample count. The frozen cohort must be auditable before any forward outcome is observed.

### 5. Data budget and source scope

- **No paid data commitments** for Phases 0–2.
- Use only the existing licensed/entitled news archive after its provenance, retention and point-in-time eligibility checks pass.
- No social, video, engagement, follower, or audience-demographic collection in this phase.
- Reconsider incremental sources only after the news-only Phase 2 result passes preregistered out-of-sample, reverse-causality, cost and multiple-testing gates. Any source expansion requires a separate entitlement, privacy, retention, provenance and budget review.

Rationale: the current question is whether news-only belief measurement has incremental value. Additional sources add cost and bias channels before that premise is established.

## Protocol controls

1. Freeze the hypothesis cohort, signal definitions, horizons, market mappings, controls, folds, benchmark, costs and multiplicity family before looking at forward outcomes.
2. Preserve B, P and Π as separate typed quantities with separate calibration and provenance.
3. Count every hypothesis, signal, horizon, model and sensitivity trial in the trial registry; exploratory results cannot be relabelled confirmatory.
4. Use point-in-time source availability and ingestion constraints. Current search results, later edits, engagement counts or later model versions cannot rewrite historical observations.
5. Report effective independent information-origin clusters, attention, disagreement, novelty and missingness; repost volume alone cannot increase evidence weight.
6. Phase 1 is a measurement and reliability exercise, not a prediction claim. Phase 2 is the first confirmatory predictive test.

## Alternatives considered

- **Momentum only vs both momentum and gap:** choose momentum as primary and gap as separately preregistered secondary; do not collapse them into one score.
- **One horizon vs a horizon sweep:** choose one primary five-session horizon and two named secondary horizons; no unregistered sweep.
- **Retail/institutional split vs aggregate:** choose observable public-news aggregate until audience evidence exists.
- **Fixed 20–30 vs quality-gated cohort:** choose quality-gated cohort with 20–30 as a target, never a minimum.
- **Paid multi-source ingestion vs news-only:** choose news-only until the news-only premise clears Phase 2.

## Ownership and approval

Implementation owner: RFA research implementation. The repository maintainer and independent quant/data-governance reviewers must review this record before the protocol is frozen. This record does not authorize paid collection, social/video access, a trading signal, broker connectivity, or execution.
