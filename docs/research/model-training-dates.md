# When the models behind the evidence were trained (2026-12-23)

An LLM that scores a 2024 headline may already know what the stock did next. So may any pretrained forecaster. Records can now name the model, its exact version, its training cutoff and its release date (`PretrainedModel` in `reflexive/research/model_training.py`).

## The rule

- Evidence is clean only after the training cutoff. A cutoff given as a month means its last day.
- An unknown cutoff makes nothing clean. A release date does not replace it.
- A cutoff belongs to one exact version. "latest" has none.
- The error can go either way: with a later-trained version of the same model, one model's forecast changed sign in 27.9% of months, and later versions were usually worse (arXiv 2609.20554). So evidence that is not clean neither passes nor fails a strategy.

## Where it is recorded and what it does

| Record | Field | Effect |
|---|---|---|
| `StrategySpec` | `models` | evidence that touches the training period, or an unknown cutoff, gives `insufficient_evidence` with `MODEL_TRAINED_ON_EVIDENCE_PERIOD` or `MODEL_CUTOFF_UNKNOWN` |
| `IdeaSpec` (daily paper run) | `models` | the hold-out starts after the cutoff; an unknown cutoff is not selected |
| `IdeaRecord` | `models` | `clean_from` moves past the cutoff; an unknown cutoff shelves the idea and `to_ref` refuses it |
| `BeliefState` | `models` | `clean_of_model_training` says yes, no or not stated |
| `PaperDigest` | `extractor_model` | shown only |

`used_for` decides. `signal`, `news_digest` and `belief` are part of what is tested, so they move the clean date. `source_digest` (it read the paper) and `idea` (it proposed the idea) are shown beside the verdict (`readers_that_may_know`) and move nothing.

Leaving `models` out means "not stated", and the verdict says so; `()` means none was used. A method of kind `llm` with no model recorded counts as an unknown cutoff. Everything recorded before this is "not stated", so nothing on record changed.

## Models that have touched a record so far

| Where | What the record says | Cutoff |
|---|---|---|
| 26 digests of the Dec 20 paper batch, and the news paper's digest | read by an LLM; which version was not written down | unknown |
| 15 ideas of Dec 23 | all proposed by an LLM; version not written down | unknown |
| 24 frozen hypotheses `pb-2027.1` | drafted by an LLM, reviewed by Gavin; all resolve in the future | does not matter for later outcomes |
| Scores in the news archive | `NewsEvent` has no field for what scored a story | not stated |
| Stances and beliefs | fixed keyword and score rules, no model, but they read the news scores | not stated |

So no cutoff can be filled in for past records. From now on, write the exact version down when the record is made.

## Open points

- **The model that proposes an idea.** All 15 ideas came from an LLM that probably knows how they did. If its cutoff moved the clean date too, none of them would have clean history today. That would be a new rule, so it is only shown.
- **News scores.** Naming the scorer per story needs a new field in the data contract, which providers would have to fill. Until then a strategy that reads scored news should name the scorer in its own `models`.
