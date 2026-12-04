# Atomic #19 — read-only calendar CLI/Python parity

This is the first focused public-contract slice out of #8, not a claim that
the entire RFA CLI has been refactored.

- `rfa.calendar.apply` owns ALL business logic and validates the **rfa/1**
  input (only schema/asof permitted). It emits a deterministic
  `rfa/venue-calendar-report/1` report with source manifest SHA-256.
- `rfa-calendar` is a strictly thin argument/document wrapper over the
  identical Python API: no fallback close, fabricated quote or brokerage IO.
- Adversarial forged `approved`/`broker_execution_allowed` and unknown
  keys are rejected rather than copied to the report. Unsupported schema,
  missing/naive/early as-of, and unknown venue fail closed.
- Test through a real subprocess and direct API confirms exact canonical
  JSON data and hashes. The input manifest is a SYNTHETIC fixture; no real
  venue/calendar source authenticity or trading authorization is claimed.

**Challenger verdict** is engineering-level and conditional on Python 3.12
CI and squash merge into main. Existing `rfa/1` tools are not globally
restructured; future CLI work is tracked under parent workstream #8.

## CI collection review

Initial Python 3.12 run 43543334926 failed during **pytest collection**:
`request` is a reserved pytest fixture name and cannot label a
`@pytest.mark.parametrize` argument. The focused fixture is now named
`payload`; actual negative assertions remain unchanged. Do not treat the
original red CI as acceptance; rerun on the exact corrected SHA.
