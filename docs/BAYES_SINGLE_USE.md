# One observation, used once (`rfa/bayes.py`)

**Before:** when one observation supported A and contradicted B, A's weight was
multiplied by the likelihood ratio and B's was divided by it. Between A and B
the ratio then counted twice: 3 to 1 worked as 9 to 1, so even odds became 90%
instead of 75%.

**After:** the observation moves the odds of the side it supports by exactly its
ratio, and the odds of the side it contradicts by exactly one over its ratio.
Results carry `method: family_capped_likelihood_v2`; saved results made before
this change say `family_capped_likelihood_v1`.

## The rule

The spec (section 8) defines `LR = P(O | H) / P(O | not H)` and
`posterior_odds(H) = prior_odds(H) * LR`. "Not H" contains the rivals, so what
an observation says about B is already part of what it says about A.

Take one observation with ratio `r` (after its reliability is applied). Let `S`
be the prior share of the hypotheses that use it as support, `D` the share of
those that use it as contradiction, and `N` the rest. Relative to `N`, the
weights are:

| Side | Before | Now |
|---|---|---|
| supports | `r` | `r * (1 - D) + D` |
| contradicts | `1 / r` | `(1 - S) / r + S` |
| says nothing | `1` | `1` |

These are the only weights that meet the spec for both sides at once: the odds
of the supported side against everything else move by `r`, and the odds of the
contradicted side by `1 / r`.

- **Two rivals, or every hypothesis named:** the two weights differ by exactly
  `r`, whatever the priors are.
- **Only one side named:** `D` or `S` is zero, and nothing changes from before.
- **Some hypotheses not named, or `unknown`:** supported and contradicted can
  then differ by more than `r`, up to `r * r` when nearly all the prior sits on
  the unnamed ones. That isn't double use: A is `r` times likelier than the
  rest and B is `r` times less likely than the rest. Here the weights depend on
  the priors. They use the case's starting priors, so the order of the
  observations doesn't matter.
- **Several hypotheses on one side:** the ratio belongs to the side as a whole,
  and their odds against each other stay as they were. It can't hold for each
  of them alone, because their chances could then add up to more than 1.

A simpler rule, supported times `r` and everything else unchanged, would treat a
contradicted hypothesis like one the observation says nothing about. Splitting
the ratio evenly, `sqrt(r)` up and `sqrt(r)` down, would move neither side by the
ratio the observation claims. On the saved cases below all three rules give the
same numbers, because every observation there that is used both ways names all
the hypotheses.

## Around it

- **Families:** each hypothesis still uses its strongest observation per family.
  `S` and `D` count only the hypotheses that use this observation, so one that
  picked another observation, or set the family aside as contested, counts as
  not named. Two different observations of one family can therefore still act on
  two different hypotheses, as before.
- **Leaving a family out** and **value of information** call the same function.
  Value of information still tries an unseen observation on one hypothesis at a
  time.
- Labels, thresholds, priors and input checks are unchanged. All results stay
  `heuristic_bayesian` and `paper_only`.

## Saved cases, before and after

Each saved case was run through the old and the new code. The old code gives
every stored chance and label back exactly. Extra fields that today's input
check refuses, such as titles and links, were left out for the rerun.

| Case | Hypothesis | Before | After | Label |
|---|---|---:|---:|---|
| Election, 2026-11-05 | H1 | 0.1407 | 0.1894 | `contested` |
| | H2 | 0.0199 | 0.0881 | `contested` |
| | H3 | 0.1873 | 0.2185 | `contested` |
| | **H4, winner** | **0.6521** | **0.5041** | **`weakly_supported` to `inconclusive`** |
| AI concern, live | H1 | 0.0870 | 0.2359 | `contested` |
| | H2 | 0.0002 | 0.0115 | `contested` |
| | H3, winner | 0.9128 | 0.7526 | `supported_for_research` |
| IPO, gold and bitcoin | H1 | 0.0097 | 0.0521 | `contested` |
| | H2, winner | 0.5025 | 0.4810 | `inconclusive` |
| | H3 | 0.4877 | 0.4669 | `inconclusive` |
| Question run 2, AI | H1 | 0.1859 | 0.2554 | `contradicted` |
| | H2, winner (tied) | 0.4071 | 0.3723 | `inconclusive` |
| | H3 | 0.4071 | 0.3723 | `inconclusive` |

| Case | Winner margin before | After |
|---|---:|---:|
| Election | 0.4648 | 0.2856 |
| AI concern, live | 0.8258 | 0.5168 |
| IPO, gold and bitcoin | 0.0148 | 0.0141 |
| Question run 2, AI | 0.0000 | 0.0000 |

No winner changes, and one label does. Three saved cases don't change at all:
question run 1 (gold and SPX), the gold repricing exploration, and the archived
bitcoin and Binance case. The follow-up figures (each family left out, and value
of information) move with these numbers; no winner among them changes.

The saved result files are records of past runs and were not rewritten. The three
reports that quote a changed number have a dated note at the top instead.
