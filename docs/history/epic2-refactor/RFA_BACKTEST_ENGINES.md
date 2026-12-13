# RFA Backtest Engine Architecture — Python 3.12 only

Updated: November 13, 2026. Epic #2 issues #8, #9, #10 and #12.

## Execution and research tiers

| Engine | Installed package | Research purpose | Clock and costs | Approval |
|---|---|---|---|---|
| Canonical | built into RFA | authoritative conservative self-financing EOD vectorized screening and frozen-fold walk-forward | EOD signal on t, target at observed close t+1; deduct turnover bps after drift at fill | **Never** automatically authorizes a trade |
| VectorBT | `vectorbt==1.2.1` | independent numerical portfolio-order screening and divergence measurements | explicit target-percent orders on next observed close; shared cash and per-trade modeled fees | Research only; returns parity measurements, **parity_certified=false** |
| NautilusTrader | `nautilus_trader==1.231.0` | offline event-driven order state, modeled bar replay, timestamp and fill-integrity tests | requires signals strictly before the bar; uses aggregate filled-order report with modeled posthoc turnover bps | Research only; incomplete/partial records **BLOCK**, no broker import |

**Do not install NautilusTrader 2.x for this Python 3.12 project.**
The release-candidate 2.x line dropped 3.12 and changed the public APIs.
Do not use `--pre`, unpinned wheels, or automatic API shims.

## Install (one Python version; both optional engines are isolated)

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[dev,backtest_engines]"
python -m pytest -q tests/test_vectorbt_engine.py tests/test_nautilus.py tests/test_nautilus_cli_engine.py tests/test_backtest_engine_contract.py tests/test_nautilus_event_integrity.py tests/test_paper_event_replace.py
```

Normal `pip install -e ".[dev]"` is lighter: canonical RFA tests run;
optional third-party package tests skip only in the base CI job. A separate
GitHub Actions **Python 3.12 pinned-engine job** installs both optional
packages, confirms exact versions and executes actual integration tests.
If the optional job fails, **the complete CI is red**, even if the base
pytest suite passed.

## Public VectorBT API/CLI flow

The `rfa-backtest` CLI retains `--engine canonical` as its default.
To independently replay a frozen EOD allocation CSV:

```bash
echo '{"schema":"rfa/1"}' | rfa-backtest \
  --prices observed_prices.csv \
  --weights signal_weights.csv \
  --engine vectorbt \
  --cost-bps 5 --benchmark SPY
```

The signal on a source close is **not executable on the same bar**. The
VectorBT adapter constructs no order at t, and issues the weight target
at observed close t+1. `size=0` is a requested liquidation on the
next close; a missing signal means no rebalance. Cash is the residual
allocation, not a shortable or double-yield synthetic asset. Inputs
must be finite, long-only and dated on the actual available market
sessions. It records max/mean daily and final NAV difference from
RFA's canonical calculation, but does **not** assert that VectorBT's
cash sharing, fee, and queue models are identical.

The public CLI **does not** permit using VectorBT to turn an in-sample
research strategy into "walk-forward" results. It requires explicitly
supplied prior-signal weights; strategy-based training/folds continue
using the canonical research engine.

## Public Nautilus CLI and internal event-driven flow

The public `rfa-backtest` CLI can also replay supplied EOD target
CSV files with real pinned NautilusTrader 1.231.0 on Python 3.12:

```bash
echo '{"schema":"rfa/1"}' | rfa-backtest \
  --prices observed_prices.csv --weights signal_weights.csv \
  --engine nautilus --cost-bps 5 --benchmark SPY
```

This is a *bar-event order model*, not a verified next-close auction fill.
It may fill later than the first eligible bar. The output contains
`nautilus_comparison` with matched-session daily return/terminal NAV
differences from canonical RFA, original data manifest hashes,
`parity_certified=false`, `fill_quality_attested=false` and no
trading permissions. A research strategy name is not accepted by
`--engine nautilus`; provide genuinely prior-issued target weights.

The underlying library also remains directly usable offline:

```python
from reflexive.research.nautilus import run_nautilus_backtest

out = run_nautilus_backtest(close, source_timestamped_eod_targets)
assert out["broker_execution_allowed"] is False
assert out["parity_certified"] is False
```

1. A source-received and recorded market close or experiment creates an
   **offline** target row. The adapter only considers target rows with
   timestamp **strictly earlier** than the bar being processed.
2. On an eligible future historical bar, the **v1** strategy uses
   a simulated `AccountType.CASH`/`OmsType.NETTING` account,
   marks existing inventory against last available per-asset prices
   and caps new BUY size by `balance_free` plus a modeled fee buffer.
   A native account mismatch, negative reconstructed cash, short
   funding or unavailable mark fails closed; no margin silently funds buys.
3. The adapter verifies the returned aggregate order report. Partial,
   cancelled, rejected, missing, unknown instrument, off-market-date or
   invalid economic fill records **raise**, rather than becoming a
   fabricated perfect fill or a zero-return portfolio.
4. The model aligns UTC-naive native fill session keys to the
   original close-price timezone-aware sessions, rejecting duplicate
   daily bars or missing marks. Mark-to-market NAV and modeled
   turnover costs are calculated without an actual exchange/broker
   invoice, settlement receipt or fill-quality certification.

This adapter currently forbids shorts because an original short strategy
could introduce a naked borrow/margin risk without financing, locate
or liquidation rules. Completely missing indicator warm-up rows mean
**no signal**, not zero-weight trades; partially missing rows are errors.
There is no live client, broker import, signed execution permit, or
automatic promotion. L2/L3 events, original quote availability,
partial-fill state transitions and genuine cash/FX/settlement ledgers
remain independent required work.

## Principal quantitative challenger — acceptance and next experiments

The same backtest strategy should be locked before examining OOS results.
Compare complete **21-session** matched instruments/folds and use:
a source-attested PIT vintage ledger; real ETF/FX/Treasury/BTC calendars;
next-actionable quote/auction times; venue and broker observed fills,
fees and borrow/tax/cash; order-by-order PnL and inventory reconciliation;
repeated nested purged folds with event-family clusters; pre-registered
model and parameter trial counts; strong passive/vol-weight/control
baselines and no-news placebos. Report uncertainty and every engine's
fill rejection, not just compounded NAV or Sharpe.

No library installation or synthetic CI establishes profitable alpha or
replaces human model-risk/security/operator approval. The risk gate stays
independent of the engine. `promotion_authorized=false`,
`broker_execution_allowed=false`; risk-increasing paper execution
remains unapproved. Epic #2 is OPEN.


## Offline partial-fill/cancel/replace paper event replay (P52)

The separate `reflexive.research.paper_event_ledger.replay_events`
pure state machine supports `SUBMIT`, `FILL`, `CANCEL` and now
`REPLACE` for an **already-open** order. An untrusted replacement
is **exposure-reducing only**: remaining quantity may decrease, a
BUY limit may only decrease, a SELL limit may only increase.
Event IDs must be unique, and all cash/share reservations are checked
again after *each* event. Once canceled or fully filled, an order
cannot be replaced; `REPLACE` with zero size is not a synonym for
`CANCEL`. [P52 challenger report](EPIC_2_PASS_52.md).

The pure simulator is **not** a native Nautilus `on_order_*` event
stream. Nautilus aggregated partial/cancelled order reports still
refuse entry into NAV because actual subfill/cancel clocks and broker
cash settlement are missing. Translating native receipts into the
paper state machine requires independently observed order-event
timestamps, exact executed quantities and original source custody.

## Python 3.12 verification

[P51 native cash-account/full engine CI 43440045706](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43440045706)
**SUCCESS**: 899 core passed/3 optional skipped, **39 pinned optional
VectorBT+Nautilus tests passed**. P52
[CI 43440783135](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43440783135)
**SUCCESS**: **912 core passed/3 skipped**, **39 pinned native
integration tests passed**, Ruff/scoped mypy/34 CLI audit green.
The first P51 native run failed three long-only legacy fixtures
because the old MARGIN account borrowed cash; this failure led to
a real CASH-account redesign and was *not* waived. A final
documentation-only squash is separately verified at its exact SHA.


## P53–P56 — acknowledged event lifecycle, CSV source consistency, and clocks

This research-only flow now has **two intentionally different semantics**:

- Legacy `PaperEvent(kind="CANCEL" / "REPLACE")` means an *atomic local simulator transition*, not a venue acknowledgment. It remains available only for old synthetic/offline test fixtures; never translate a mere exchange cancel request into this event.
- `CANCEL_REQUEST`/`CANCEL_ACK`/`CANCEL_REJECT` and `REPLACE_REQUEST`/`REPLACE_ACK`/`REPLACE_REJECT` use immutable unique event IDs and an explicit `request_id` correlation. Outstanding cash and inventory remain fully reserved **until the matching ACK**; fills may arrive while a cancel/replace is pending, and a rejected request preserves the original open order. A complete fill cannot be resurrected by a late acknowledgment. [P53 review](EPIC_2_PASS_53.md).
- `replay_events(..., clocked_ack_protocol=True)` requires each modeled event's explicit timezone-aware `source_event_at` and `first_received_at`. A source event later than its claimed receipt, duplicated/rewound local receipt clocks or legacy immediate cancel/replace are rejected. The protocol is *opt-in and offline*, and its `source_timestamp_attested` and `exchange_acknowledgements_attested` report fields **remain false**. [P56 review](EPIC_2_PASS_56.md).

The public `rfa-backtest` also has two more source protection layers.
Original CSV asset headers are checked **before Pandas can silently
rename duplicate ticker columns**; forged upstream broker/paper-risk-on
permissions and malformed numerical cost types are refused. [P54 review](EPIC_2_PASS_54.md).
The original header and numeric values are now read from ONE bounded
128 MiB local byte snapshot. Each parsed source's SHA-256 must match
the separately computed run manifest input digest; if either CSV
changes between research calculation and manifest capture, the report
fails closed. It marks `locally_analyzed_bytes_match_manifest=true`
but keeps `point_in_time_vendor_data_verified=false`. [P55 review](EPIC_2_PASS_55.md).

**Verified Python 3.12 exact-code sequence:** [P53 CI 43490916038](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43490916038) 926 core passed, 3 skipped;
[P54 CI 43491859157](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43491859157) 948 core passed, 3 skipped;
[P55 CI 43492762471](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43492762471) 953 core passed, 3 skipped;
[P56 CI 43493557358](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43493557358) **964 core passed, 3 skipped**. Each passed **39 pinned actual VectorBT 1.2.1/NautilusTrader 1.231.0 tests** as well as Ruff, scoped mypy and CLI safety wiring. A subsequent documentation-only squashed SHA must pass CI separately.

**Critical quantified limitation:** None of these controls authenticates issuer/venue
source timestamps, per-fill exchange ACKs, L2 queue priority, actual
broker cash/fees/settlement or 21-session net-after-cost alpha. Do not
label an optional clocked local replay “venue observed”. Only Python
3.12 remains supported; all live and approved risk-increasing paper
orders remain forbidden.

## P67 — native order causality and account-read integrity

The pinned Nautilus 1.231.0 v1 `Portfolio.net_position` API returns a
`Decimal('0')` for a genuinely flat/unknown instrument, so there is **no
legitimate reason** to treat arbitrary native API exceptions as zero shares.
The adapter now fails closed if a position snapshot raises, is missing,
untyped, nonfinite or corrupt; it no longer assumes a flat account.

Every native final order report row must also have an instrument-matched
prior executable EOD target. The adapter enforces a cumulative order-count
bound at every final-fill session, so a *future* signal cannot justify an
earlier fill and a single signal cannot authorize two simulated orders
for the same instrument. Native timestamps are checked as integral
nanoseconds rather than imprecise floats. This is only a **coarse native
source-consistency test**: the report is still an aggregate from the same
simulator, not exchange proof of original submission, ACK, individual
partial-fill chronology or custody. See [P67 adversarial review](EPIC_2_PASS_67.md).

No native model result grants paper risk-on or broker-write authority.

## P68 — strict modeled order initiation chronology

The pinned Nautilus v1 `ReportProvider.generate_order_fills_report()`
provides timezone-aware native `ts_init` separately from `ts_last`.
RFA now checks creation on **exactly** the first eligible next observed
source session after its instrument's prior EOD target, with at most
one modeled order per instrument/action bar and no final fill earlier
than initialization. Thus a delayed fill can no longer hide an order
created before the purported signal. This is *model-owned* order-clock
coverage, not original venue submission/ACK or broker custody evidence.
Detailed tests/limitations: [P68 challenger](EPIC_2_PASS_68.md).
