# Research and strategy exploration module (2026-12-19)

`reflexive/exploration/` takes a paper from reading to a verdict: what the paper's ideas are, whether a strategy built from them works on your backtest flow and data, how it compares with the strategies already in production, the conditions it needs, the cases where it must never run, and which new candidates are worth growing from it.

It is research only. Every verdict carries `live_effect=False` and `broker_execution_allowed=False`. The best a verdict can say is `candidate_for_approval`, which means the spec may be registered and put to you through `papers.approval`; nothing reaches the live flow without your approval.

Following the rule for this repository, the module defines contracts and schemas only. It does not collect, store or load data: your backtest flow and your data providers supply every series through the contracts below.

## 1. Boundaries

```
 paper text ──► PaperDigest ──► grounding ──► StrategySpec ──► sandbox check
 (you / LLM via alphaXiv)     (quotes must be in the text)    (static AST check)
                                                                     │
                                              your backtest flow ◄───┘   run_backtest(spec)
                                                     │
            StrategyReturns (candidate) + StrategyReturns (baseline)
            + ProductionStrategy[] + ConditionSeries[]           (all through contracts)
                                                     │
                 papers.fates (same fate rule, DSR, Holm as the daily paper run)
                 conditions   (performance by state, Holm across buckets)
                 compare      (candidate vs each production strategy)
                                                     │
                                          ExplorationVerdict ──► EvolutionProposal[]
                                                     │                 (back to the top)
                                   papers.approval (human) — only for candidate_for_approval
```

What it reuses rather than duplicates:

| Existing piece | Used for |
|---|---|
| `papers.intake.PaperRef` | paper identity, version, publication date, sample end, holdout start |
| `papers.intake.screen_ideas` | `StrategySpec.to_idea_spec()` lets a spec go through the same daily screen and trial ledger |
| `papers.sandbox.check_target` | signal code must live in `sandbox_candidates` and pass the static check |
| `papers.fates.assess` / `decide_family` | the unconditional decision: post-publication holdout, replication, stressed cost, deflated Sharpe, Holm, incremental value to the book |
| `selection_bias` | block bootstrap, Holm, drawdown, break-even cost |

What the static test forbids the package to import: `data_loader`, `rfa`, network clients, broker SDKs, `papers.approval`, `approvals`, `broker_boundary`, `reflexive.platform`.

## 2. Contracts (`reflexive/exploration/contracts.py`; JSON Schemas exported by `exploration/schemas.py` into `schemas/research-exploration/`)

| Contract | Who supplies it | Key rules |
|---|---|---|
| `PaperDigest` | a person or an LLM reading the paper | every concept, stated condition and stated failure mode carries a quote and locator; `rationale_tier` A/B/C (from the strategy funnel note); text hash must match `paper.content_sha256` |
| `StrategySpec` | you, or an evolution proposal | names its papers and concepts; signal code under `sandbox_candidates`; parameters must sit inside the ranges the paper reports; optional condition gates and production overlay; `lineage` records generation, parents and the date of the data it was discovered on |
| `StrategyReturns` | your backtest flow | daily `gross` and `turnover` on one calendar, the net weight held that day (`exposure`, optional, needed to credit an edge in one condition), `cost_bps`, engine and config digest; candidate returns must name the spec hash; `post_publication_oos` requires data panel and lineage digests |
| `ProductionStrategy` | your production book | version, code and config digests, book weight, approval time, and its returns over the same window; `synthetic` marks a made-up book |
| `SkillPanel` | your backtest flow; without it nothing is put up for approval, unless `check_not_run="allowed"` | the positions and returns behind the candidate's series, and the simplest input's series; must add up to the candidate's returns, and the reported `turnover` must be enough for the positions ([reported-trading.md](reported-trading.md)) |
| `ConditionSeries` | your data (regime classifier, vol bucket, news intensity, ...) | one label per session, each known on an earlier calendar date than the session it describes |

Data requirements name provider record kinds by string (the nine kinds in `data_loader.providers.schema.RecordKind`, including `price_bar`, `implied_probability`, `holding_position` and `source_profile` from PR 129), so the module does not import the data layer. Module boundaries: [../MODULE_BOUNDARIES.md](../MODULE_BOUNDARIES.md).

A baseline or a production book you don't have can be filled in with `stand_ins`; a made-up book decides nothing: [stand-ins.md](stand-ins.md). Since `exploration/4` a book that is simply missing decides nothing either: [no-main-book.md](no-main-book.md).

If your strategy reads news, pass `news_scoring` with its returns. Since `exploration/5` news that a model scored after the fact gives `insufficient_evidence`: [news-sources-and-scoring.md](news-sources-and-scoring.md).

Your flow plugs in as one function:

```python
def run_backtest(spec: StrategySpec) -> StrategyReturns:
    # load prices / news / holdings from your providers, point in time
    # build weights with spec.signal_target and spec.params (and spec.gates)
    # run your engine (e.g. reflexive.research.backtest.backtest_from_returns)
    # return StrategyReturns(role="candidate", spec_sha256=spec.sha256(), ...)
```

The baseline series should match the candidate's net exposure: an equal-weight basket of the same net size for a directional strategy, cash for a market-neutral one (decided 2026-12-19; `papers.simulation.baseline_exposure` does this for the paper evaluators).

If the flow cannot evaluate a spec fairly, it raises `papers.errors.EvaluationRejected` with reason codes (for example `LOOKAHEAD_DETECTED`), and the spec is rejected with those codes.

## 3. Reading papers: extraction and grounding

An LLM fills in a `PaperDigest` from the paper (through the alphaXiv connector in a Claude session, or from a PDF). Rules for the extractor:

1. One concept per distinct idea: a signal, a mechanism, a risk premium, a behavioural bias, a market-structure fact, a constraint or an estimation method.
2. Quote the paper for every concept, every condition the authors say it needs, and every case where they say it fails. Short exact quotes, with a section or page.
3. Record the direction the paper claims (+1, -1, or 0 for width or structure facts), never the paper's headline Sharpe as a score.
4. List the data each concept needs by record kind and field. A field the providers do not deliver is a data gap, not something to approximate.

`grounding.check_grounding` then refuses the digest if the text hash differs from the text read or any quote is not in that text (after folding case, whitespace, line-end hyphenation and typographic quotes). An ungrounded digest stops the run before any backtest. `reviewed_by` records the person who judged the summary fair; the check cannot do that.

## 4. Comparison with production (`compare.py`)

For each production strategy, on the shared calendar: correlation, the candidate's mean on that strategy's worst 10% of days and the correlation on those days, whether the candidate beats it (`p_better`), and whether a fixed 10% sleeve beats it alone (`p_adds`, weight fixed by policy, never fitted), plus drawdown change. Both families are Holm-adjusted across the book. Relation: `better_substitute`, `complement`, `redundant`, `worse` or `unrelated`. The whole book (weighted by `book_weight`) is also the `main` series for the fate rule.

## 5. Conditions (`conditions.py`)

For each condition value with at least 63 sessions: does the candidate beat the baseline there (`supports`), does it lose money there (`harms`), or neither (`neutral`). Fewer sessions, or an `unknown` label, is `untested`. Each direction is Holm-adjusted across every tested bucket of every variable, because looking at many buckets is a search in itself. A condition found this way is a hypothesis about the next period; it becomes a gated child spec that is re-tested only on later data.

Since policy `exploration/2` (2026-12-23) the run matches exposure inside each bucket. The baseline sits at the candidate's average exposure; `exploration/1` used it unscaled everywhere, so a strategy that holds more in calm, rising markets "beat" it there only by holding more. On real prices the two regime gates held 98-100% in calm markets against 77% on average and were marked `supports`; at the exposure they had there, the gain was slightly negative. Now the baseline is scaled to the candidate's mean exposure in the bucket. A cash baseline stays cash and only matches a bucket where the candidate is within 5% of neutral. If the exposure is not declared or can't be matched, an apparent edge is `unmatched`: listed with the untested buckets, never a precondition, never a reason to evolve. `ExplorationPolicy(version="exploration/1")` still reproduces old verdicts and their hashes.

## 6. The verdict (`verdict.py`)

| Decision | When |
|---|---|
| `reject` | ungrounded digest, sandbox violation, look-ahead, in-sample or discovery-window evidence, returns that do not match the spec; replication failed; or no edge and losing money, gone at stressed cost or redundant with the book |
| `insufficient_evidence` | the evidence is `synthetic`, a named model may have been trained on it or its cutoff is unknown ([model-training-dates.md](model-training-dates.md)), or the post-publication holdout is shorter than 252 sessions |
| `candidate_for_approval` | the fate rule says integrate or keep independent on `post_publication_oos` evidence (replication-only evidence is capped at `keep_watching`), and no fake-skill check stops it |
| `evolve_and_retest` | no edge overall, but a tested condition supports it or it complements a production strategy |
| `keep_watching` | no usable edge yet, or an approval that a fake-skill check stopped; shadow-track it at zero capital |

Each verdict lists:

- **Preconditions** (all must hold): tested buckets where it beat the baseline; the spec's own gates; every required dataset delivered point in time that session; and the conditions the paper states, marked `confirmed_by_test` only when a tested bucket agrees.
- **Never-use cases** (any one switches it off): tested buckets where it lost money; failure modes the paper states; trading cost above the measured break-even; a session with missing, stale or revised data; instruments outside the universe; running it next to a production strategy it is redundant with.
- **Untested**: buckets with too few sessions. The default for them is off.

On synthetic or replication evidence every tested item is marked as not a finding about the market.

Every verdict on evidence also carries four fake-skill checks (`skill_checks`) and how much of the evidence is clean of model training (`model_exposure`). Since `exploration/3` (2026-12-23) an approval becomes `keep_watching` when one of the first three checks failed or was not run: [skill-checks.md](skill-checks.md).

## 7. Evolution (`evolution.py`)

| Mutation | What the child is | Guard |
|---|---|---|
| `gate` | run only in supporting buckets, or everywhere except harmful ones | evaluated only on returns after `discovered_through`; earlier evidence is rejected as `EVALUATED_ON_DISCOVERY_DATA` |
| `overlay` | a fixed 10% sleeve next to a production strategy it complements | weight is a policy constant |
| `recombine` | this spec's concepts plus a concept from another grounded digest (tier A or B) that needs the same data and rests on a different mechanism | needs new signal code, sandbox-checked like any other |
| `robustness` | parameter values at fixed factors inside the paper's own range | a plateau check on approval candidates: the neighbours must hold up too, and the best one is never picked alone |

At most 4 children per parent and 3 generations deep. Every child is a new trial and raises the deflated-Sharpe bar for every later one.

## 8. What can and cannot give a real verdict today

| Part | Status |
|---|---|
| Paper reading, extraction, grounding, spec building, sandbox check | works now |
| Mechanics of the whole run (fate rule, conditions, comparisons, evolution) | works now on synthetic series; tested with known answers |
| A real `candidate_for_approval`, preconditions or never-use cases | not yet. News archive: about 22 usable sessions (from Nov 2026); 252 post-publication sessions are needed, around Nov 2027 if it updates every business day. The paper simulation's prices are synthetic, which caps every verdict at `insufficient_evidence` |
| Comparison with production | needs your production book as `ProductionStrategy` records with returns; none are in this repository |
| Conditions | needs a point-in-time `ConditionSeries`; `rfa/regime.py` and `regime_experiment.py` are research-only and not attested, so they can only be used as such |
| Power | on two years of daily data, a strategy with an annual Sharpe near 1 reached `candidate_for_approval` in 2 of 12 synthetic seeds and near 2 in 9 of 12. Smaller edges will mostly come back as `keep_watching`; that is the cost of controlling false discoveries |

## 9. Worked example: arXiv 2608.14014v2

"Buy the Rumor, Sell the News: When Is News Priced In?" (Kargarzadeh et al., Oct 2026), read through alphaXiv on 19 Dec 2026, gave four grounded concepts: underreaction to quantified fundamental news (earnings, dividends, guidance, analyst actions drift for weeks), overreaction to soft story news (launches, macro read-throughs, leadership give back their move), buy the rumor / sell the news, and news widening volatility. Three lessons for this module:

1. The paper's fade-the-news strategy earns all its return from a background drift that exists with or without news. The `baseline` series should therefore be a coverage-presence placebo (the same stocks on news days with no direction), not only the B1-sized benchmark, for any news strategy. The contract already accepts any baseline series; the flow has to build that one.
2. The stated failure modes (thin relative to costs, analyst actions flip on single-tag days, effects fading by year) land in never-use as `paper_declared` until tested.
3. Data gap: the paper's concepts need per-article event tags beyond the eight `EventType` values (guidance, analyst action, launch, leadership), rumor and quantified flags, and first-report versus follow-up. `news_event` does not carry these today, so those concepts can be read and specified but not tested.
