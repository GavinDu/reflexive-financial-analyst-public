# EPIC #2 P68 — modeled order initiation-clock falsification

Runtime: Python 3.12 only. Native backtests: pinned NautilusTrader 1.231.0.
Vectorized screening: pinned vectorbt 1.2.1, research-only.

## Previously unverified temporal causal link

P67 established that native *final order fill timestamps* must follow
eligible target instructions, but a created-too-early order can complete
after a later valid target and look temporally defensible. That is NOT a
valid next-bar event-driven model.

The actual pinned upstream `ReportProvider.generate_order_fills_report`
includes `ts_init` and `ts_last` as timezone-aware UTC timestamps.
This is *native modeled order initialization*, not an independently
authenticated exchange ACK or order submission receipt.

## Implemented

- Added `_validate_native_order_initiation_clock` using each modeled
  final-order row's instrument, initialization and last fill timestamps.
  The order must be initialized on the **exact next observed source
  session** after a dated EOD target for that instrument.
- Rejects early creation despite late fills, signals on the final bar,
  duplicate orders per instrument/action session, non-source dates,
  untyped or naive timestamps, and any final fill preceding initialization.
- P67 timestamp normalizer now enforces proper type-error semantics for
  bool/str/float versus naive/invalid aware clock data (Ruff TRY004).
- The model report explicitly distinguishes
  `native_simulator_initiation_vs_target_clock_checked=true` from
  `original_broker_initiation_clock_attested=false`.

## Principal quantitative challenger

This proves a better *internal simulation* time contract only; the
model owns both signals and order reports. Exact native target-to-model
order lineage is still not signed with a parent target ID, and
individual observed venue partial fills, queue priority, exchange
ACK/cancel/replacement, fees, funding/settlement and broker cash
remain unattested. No production-economic validation or trading
permission follows. Keep #7/#10/#12 PARTIAL and Epic OPEN.

## Verification

Do not claim verified until the **new exact squashed commit** passes
both core Python 3.12 and installed native-engine CI. Prior P67
commit `739d890` passed 1,104 core / 92 native integration tests, but
the core *job* was RED due Ruff TRY004; the current patch fixes those
violations and adds new challenge tests. Record exact new SHA and
Actions status in the corresponding issue comments.

## Adversarial test-fixture correction

The first P68 exact-SHA run `43538846199` had **92 native tests
passed**, but five *pure test fixtures* failed during Pandas assignment
before the validator could run. A tz-aware column disallowed assignment
of deliberately malformed tz-naive/float/string/bool/NaT inputs. The
fixtures now build each one-row DataFrame with its intended input type
from the start; no safety assertion is skipped or weakened. Require
both exact-SHA CI jobs to pass before recording P68 verified.

## P68 legacy exception-type test correction

Run `43539120480` passed all **92 pinned native tests**, and **1,117
core tests**; one legacy negative assertion still required only
`ValueError` after the new strict type contract correctly returned
`TypeError` for NaT. The test now accepts either explicit invalid-type
or invalid-value failure while continuing to reject every malformed
source clock; its NumPy NaT fixture specifies `ns` units to avoid
unrelated deprecation warnings. Full exact-SHA Python 3.12 CI remains
mandatory; neither earlier red commit is accepted as final.

## Complete P68 test suite and lint

Run `43539401824` reached **1,118 core passed / 4 skipped**
but Ruff C401 rejected a generator passed to `set()` in the
new next-bar allowed-action-index construction. Replaced it with an
equivalent set comprehension (no change in behavior) and preserved
the exact semantics under the same native integration tests.
Verification at the updated squashed SHA is still required.
