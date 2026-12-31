# Module boundaries of the research stack (2026-12-19)

This document says what each module of the research stack owns, what it takes in and gives out (always by a named contract), and what it may depend on. `tests/test_module_boundaries.py` enforces it: the map in that test is this document in code, and a change to one needs the same change to the other.

Scope: the modules that turn data into hypotheses, beliefs, strategies, verdicts and allocation proposals. Engines, execution ledgers, the platform and `rfa` are covered by [ARCHITECTURE.md](../ARCHITECTURE.md) and [RFA_LAYERED_QUANT_ARCHITECTURE.md](RFA_LAYERED_QUANT_ARCHITECTURE.md).

Standing rule: this repository defines contracts and schemas; it does not collect or store market data. Real data comes from providers through the data contracts.

## 1. The modules

| Module | Owns | Takes in (contracts) | Gives out (contracts) | May depend on |
|---|---|---|---|---|
| **core** (`rfa_core`; the code is Rust, in `crates/`) | the one door to the core library: value path, drawdown, news weights, portfolio simulator, bootstrap loops, tax brackets, the tax on a sale, the rules around a target mix, the check for causes of big moves, how the effect of an event grows and fades, and more. Installing the project compiles it. Only this package loads the extension, and it stops on a missing build or one of another version | numbers | numbers | nothing internal |
| **data_contracts** (`data_loader.providers.schema`, `.contract`, `data_loader.news`, `.vintages`, `.provenance_lineage`, `.receipts`, `.source_vintage`) | record shapes and their invariants: `NewsEvent`, `VintageValue` (observations), `ContentItem`, `Claim`, `StanceObservation`, `PriceBar`, `ImpliedProbability`, `HoldingPosition`, `SourceProfile`; dataset descriptors, snapshot manifests, provenance envelopes; the `DataProvider` interface | — | the records above; JSON Schemas in `schemas/data-contract/` | itself |
| **data_adapters** (rest of `data_loader`) | turning provider snapshots into point-in-time stores; syncs; CLIs | provider snapshots | point-in-time views of data_contracts records | data_contracts |
| **research_contracts** (`belief_contracts`, `causal_claims`, `probability_contract`, `model_training`, `skill_contracts`, `stand_in_contracts`, `papers.intake`, `exploration.contracts`, `event_analogs.contracts`, `event_analogs.curve_contracts`, `ideas.contracts`, `ideas.vocabulary`, `causes.contracts`) | the shapes research produces and consumes: `BeliefState`, `LearnedSourceWeight`, `BeliefGameEstimate`, `AllocationImplication`, `CausalEdgeHypothesis`, `PaperRef`/`IdeaSpec`, `PaperDigest`, `StrategySpec`, `StrategyReturns`, `ProductionStrategy`, `ConditionSeries`, `FactSchema`, `DecomposedEvent`, `StudyBoundary`, `EventStudy`, `ImpactKind`, `CurvePolicy`, `ImpactCurveReport`, `IdeaRecord`, `TryRecord`, `IdeaBatch`, `BigMove`, `CauseList`, `CauseOccurrence`, `CauseReport`, `CaseFile`, `ToldReason`, `ForwardCount`, `PretrainedModel`, `ModelExposure`, `SkillPanel`, `SkillChecks`, `StandIns`, `StandIn` | — | the shapes above; JSON Schemas in `schemas/research-exploration/`, `schemas/event-analogs/`, `schemas/idea-discovery/` and `schemas/cause-discovery/` | data_contracts, shared_tools |
| **shared_tools** (`selection_bias`, `skill_checks`, `stand_ins`, `purged_folds`, `research_splits`, `papers.sandbox`, `papers.errors`) | pure statistics, the baseline and made-up holdings that stand in for a missing input, fold splitting, the static sandbox check, shared error types | arrays and strings | numbers and reason codes | nothing internal |
| **belief** (`hypothesis_registry`, `public_belief`) | the resolvable hypothesis registry and its frozen cohorts; the point-in-time public-belief series B | `NewsEvent`, `ContentItem`, `Claim`, `StanceObservation`, `SourceProfile` | hypotheses, resolutions, belief points (towards `BeliefState`) | research_contracts, data_contracts, shared_tools; `approvals` only to record a cohort's reviewer |
| **belief_game** (`reflexive.research.belief_game`, reserved) | fitting the P / B / Π belief game, learned source weights, causal-graph tests | `BeliefState` series, `ImpliedProbability` (Π), `PriceBar`, `CausalEdgeHypothesis` | `BeliefGameEstimate`, `LearnedSourceWeight`, updated `CausalEdgeHypothesis.status` | belief, research_contracts, data_contracts, shared_tools |
| **backtest** (`backtest`, `risk`, `baselines`, `winloss`) | the canonical return engine, risk reports, the B0/B1/B2 baseline ladder | weight and return frames | net returns, turnover, risk metrics | shared_tools |
| **paper_pipeline** (`papers.fates`, `papers.pipeline`, `papers.skill`, ...) | the daily paper run: screen, sandbox, trial ledger, fate rule; the four fake-skill checks and what they do to an approval | `IdeaSpec`, `EvidenceBundle`, `SkillPanel` | `FateRecommendation`, `SkillChecks`, run manifests | research_contracts, shared_tools, registry |
| **paper_evaluators** (`papers.simulation`, `papers.provider_evaluator`) | the only code that turns provider data into paper evidence | provider records through data_adapters | `EvidenceBundle` (synthetic or `post_publication_oos`) | paper_pipeline, research_contracts, data_contracts, data_adapters, registry, shared_tools |
| **sandbox_candidates** | candidate signal code | price and news panels passed in | target weights | core |
| **exploration** (`reflexive.exploration`) | paper digests and grounding, comparison with production, conditions, the verdict, evolution proposals | `PaperDigest` + paper text, `StrategySpec`, `StrategyReturns` from YOUR backtest flow (`BacktestRunner`), `ProductionStrategy`, `ConditionSeries`, `SkillPanel` | `ExplorationVerdict`, `EvolutionProposal`, `ExplorationReport` | research_contracts, paper_pipeline (fate rule, fake-skill checks), shared_tools |
| **event_analogs** (`reflexive.event_analogs`) | breaking an event into facts, matching past events, impact over time, outcomes for the book, research-only picks; for a kind of event, the day its effect grows fastest, its peak and what is left | `Claim`, `NewsEvent`, `PriceBar`, `HoldingPosition`, `DecomposedEvent`, `StudyBoundary`, `ImpactKind` | `EventStudy` (picks carry no tilt), `ImpactCurveReport` (no tilt, no orders) | research_contracts, data_contracts, shared_tools |
| **ideas** (`reflexive.ideas`) | strategy ideas from any source: the source list, repeat checks, ranking on paper, the count of tries by source and the quarterly limit | `IdeaRecord`, `TryRecord`, ledger events passed in | `BatchScreen` (starts nothing) | research_contracts, paper_pipeline (reads the fate rule's thresholds), shared_tools |
| **cause_discovery** (`reflexive.causes`) | big market moves, the check of a written list of causes against ordinary days, case files with the reasons given for a move weighed side by side, claims about dates to come | `PriceBar`, `CauseList`, `CauseOccurrence`, `ToldReason`, `TopicCounts`, `BeliefState` | `CauseReport`, `CaseFile`, `ForwardCount`, proposed `CausalEdgeHypothesis` (no tilt, no orders) | research_contracts, data_contracts, shared_tools |
| **allocation** (`allocator`, `target_mix`) | CVaR-budgeted weight proposals; the bounds around your long-term target mix | scenario returns, shrunk expected returns, your target mix and band, `AllocationImplication` (tilt is zero until promoted) | weight proposals, never orders | research_contracts, shared_tools |
| **registry** (`registry`) | the candidate registry and the append-only trial ledger (the multiple-testing budget) | candidates and reports | candidate records, trial counts | not checked outward (existing dependencies on `bayes`, engines and `approvals`) |
| **approval_gate** (`approvals`, `papers.approval`, `promotion`, `broker_boundary`) | human approval records and the only path from research to anything live | an approval from you | approval bindings | not checked outward |

Your systems outside this repository plug in at three points, each by contract: **data providers** (data_contracts), **your backtest flow** (`BacktestRunner` returning `StrategyReturns`) and **your production book** (`ProductionStrategy` with its returns). Production-strategy comparison lives inside exploration (`exploration.compare`); it reads the production book and never changes it.

Every group that computes may also depend on **core**; the two contract groups and the data adapters may not, except that `data_loader.providers.contract` asks the core which snapshots a decision could have used.

## 2. How they connect

```
data providers ──► data_contracts ──► data_adapters (point in time)
                         │                     │
                         ▼                     ▼
                research_contracts ◄──── paper_evaluators ──► paper_pipeline ──► registry
                 │      │      │                                     ▲
                 │      │      ├──────────► ideas ──► BatchScreen (ranked on paper; you pick what to test)
                 │      │      ├──────────► cause_discovery ──► CauseReport, CaseFile (you read them)
                 │      │      ├──────────► event_analogs ──► EventStudy (you read it)
                 │      │      └──────────► exploration ─────────────┘ (fate rule only)
                 │      │                     ▲   │
                 │      │   your backtest ────┘   └──► ExplorationVerdict / EvolutionProposal
                 │      │   flow, prod book,
                 │      │   conditions
                 │      ▼
                 │   belief ──► belief_game ──► BeliefGameEstimate, AllocationImplication
                 ▼
             allocation (reads contracts only) ──► weight proposals
                                                        │
                                              approval_gate (you) ──► anything live
```

## 3. Rules the test enforces

1. **Outward**: a module imports only the groups in its "May depend on" column. Exceptions are listed by edge with a reason (`EXCEPTIONS`): the hypothesis registry recording a reviewer, and the paper approval path writing approvals and binding candidates.
2. **Approval gate inbound**: nothing outside the approval gate and the registry imports it, apart from those listed exceptions.
3. **Never reached, even indirectly**: exploration never reaches data adapters, the registry, the approval gate, allocation, belief, belief_game, the backtest engine or the evaluators; allocation never reaches exploration, event_analogs, cause_discovery, the paper pipeline, belief or the approval gate; event_analogs never reaches data adapters, the registry, the approval gate, allocation, exploration or the paper pipeline; ideas never reaches data adapters, the registry, the approval gate, allocation, exploration, belief or the backtest engine; cause_discovery reaches no computing module but the shared tools and the core, and no store; contracts reach no computing module at all. Stages talk to each other only through contracts.
4. **Contracts hold no I/O**: contract modules import no network, database or vendor client.
5. **Every file in the research stack is mapped**, and every prefix in the map exists (except the reserved `belief_game` package).

## 4. Existing debt the test lists rather than hides

These break a rule today. They are listed in `KNOWN_DEBT` and `CONTRACT_FILES_WITH_STORE`; a test fails if an entry is fixed but left in the list, so the list stays true and only shrinks:

- `data_loader.consumed_panels` and `data_loader.market_calendar` import `rfa.source_files`.
- `data_loader.market` imports `reflexive.core.config` and `reflexive.utils`.
- `data_loader.news` and `data_loader.vintages` hold both a contract (`NewsEvent`, `VintageValue`) and a SQLite store.

## 5. Changes made with this document

- `EvaluationRejected` moved to `papers/errors.py` (no imports), so exploration and the evaluators no longer pull in the registry just to raise it. `papers.pipeline` still exposes it.
- `export_json_schemas` for the exploration contracts moved to `exploration/schemas.py`, so `exploration.contracts` imports nothing that computes verdicts.
