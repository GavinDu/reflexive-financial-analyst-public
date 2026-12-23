# A backtest with no main book (2026-12-23)

With no main book there is nothing to be a copy of. Since `paper-fate/4` and `exploration/4` (the defaults) a missing main book decides nothing: a strategy with an edge of its own is `keep_independent`.

## What went wrong

When nobody supplied a main book, the rule put zeros in its place and asked its three questions about them. Against zeros the answers only describe the strategy itself:

| Question | Answer against zeros |
|---|---|
| Does it improve the book? | yes, when the strategy makes money steadily enough |
| Does it deepen the book's worst fall by more than 2 points? | yes, when the strategy itself once fell by about 20% or more, because 10% of it is blended in |
| Is it a different bet? | can't be computed, which counted as no |

So the same strategy was `integrate` at a small size and rejected as `REDUNDANT_WITH_MAIN`, a copy of a book that isn't there, at a larger one.

## What a strategy gets now

| Main book | Edge of its own | No edge of its own |
|---|---|---|
| supplied | integrate, keep independent or redundant, as before | as before |
| supplied, but flat the whole time | as before (see below) | as before |
| missing, `stand_ins` on | `keep_independent`, `STANDALONE_EDGE` + `SYNTHETIC_MAIN_BOOK`, as before | as before |
| missing, no stand-in | **`keep_independent`, `STANDALONE_EDGE` + `NO_MAIN_BOOK`** | as before |

- **It is never `integrate` either.** "Improves your main book" was as empty as "copy of your main book". In an exploration run both `integrate` and `keep_independent` are `candidate_for_approval`, so nothing is lost there, and the headline says that what it adds to your book is not known.
- **Everything else still applies:** enough days, cost, luck, the baseline, and the fake-skill checks. A check that was not run still blocks.
- **Evidence without a main book can't enter the main flow.** `integrate_into_main` refuses it, as it does for a made-up book.
- **A risk overlay** is judged by its own test, which never read the main book. It only gets `NO_MAIN_BOOK` added to its reasons.
- **A book that was supplied is not missing,** even if it earned exactly nothing. That case keeps its old answer, so a strategy that once fell 20% can still be called redundant with a flat book. Leave the book out if you don't have one.

`explore()` sets the mark by itself when `production` is empty and nothing stands in for it. A flow that builds an `EvidenceBundle` directly says `main_is_absent=True` with zeros in `main`. The daily paper run always has holdings, supplied or made up, so nothing changes there.

`exploration/4` goes only with `paper-fate/4`, and `exploration/3` with `paper-fate/3`. Earlier versions stay available and give the answers, dumps and hashes they gave. Nothing on record is decided again.

## Measured on made-up worlds (2026-12-23)

Rules, seeds and world sizes were written down before any result. The same 5,700 worlds as in [stand-ins.md](stand-ins.md): 19 kinds, 300 each, no market data. The share that goes forward to you when no main book is supplied:

| World | Truth | `paper-fate/3` | `paper-fate/4` |
|---|---|---|---|
| nothing, four kinds | no skill | 0-2% | 0-2% |
| a good mix, two kinds | no signal | 1%, 1% | 1%, 3% |
| a price trend does all the work | no skill of its own | 2% | 2% |
| a one-day reversal does all the work | no skill of its own | 2% | 2% |
| the same, wrong plain input named | no skill of its own | 21% | 21% |
| best of 20 noise strategies | no skill | 6% | 8% |
| real signal, Sharpe about 0.6, 1.1, 1.6 | skill | 24%, 52%, 70% | 31%, 70%, 93% |
| real signal, alternate years only | skill | 39% | 70% |
| real signal on top of a trend | skill | 42% | 61% |
| real signal, long only, 12 names | skill | **19%** | **82%** |
| real signal, changes about once a quarter | skill | 54% | 71% |
| news bench, small and larger effect | skill | 40%, 96% | 53%, 100% |

- **595 strategies come back:** 582 with real skill and 13 without (7 best-of-20, 5 drifting mixes, 1 trend). None is lost. In all, 1,890 of 2,700 with skill go forward (1,308 before) and 116 of 3,000 without (103 before).
- **The 13 were stopped by the depth of their fall, not by a test of skill.** They pass today whenever a main book or a stand-in is there.
- **893 were called a copy** of the missing book. The other 298 are now stopped by a fake-skill check instead (`keep_watching`, was `reject`), which is the true reason. In 845 of the 893 the strategy itself had fallen 19% or more; the rest made money too unsteadily to "improve" zeros.
- **With a main book supplied** all 5,700 verdicts are the same under both versions: decision, reasons and fate.
- **Without a book the answer is now the one a made-up book gives,** in all 5,700.

**Verdicts on record:** none changes. Every stored verdict had a main book. The 180 made-up paper-batch verdicts, the 24 news exploration verdicts and the 216 daily news verdicts were run again under both versions and match; `exploration/3` rewrites the three stored batch reports byte for byte. The 16 real-price verdicts were not rerun; their records show a main book.

Run outputs and scripts: project files `no-main-book-20261223/` (not in the repository). Tests: `tests/test_no_main_book.py`.
