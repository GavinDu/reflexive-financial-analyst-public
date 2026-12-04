# EPIC #2 — Principal Quant Architect Challenger Pass 47

Date: 2026-11-13. Python 3.12 ONLY. Scope #3/#5/#8/#12.

## Verified issue hypothesis: public calibration adapter has trust-boundary gaps

The `rfa.calibration.apply` wrapper for the canonical probability
calibration model used permissive `json.loads`. Duplicate JSON fields
(e.g. original `score`, `outcome`, `issued_at`) were replaced
silently by later keys; nonstandard JSON `NaN`/`Infinity` literals
also entered before typed core validation. It permitted falsy or
text-based `rolling`/sample configurations, and `deepcopy(doc)`
could propagate untrusted top-level or nested broker/paper-risk-on
permissions despite the nested research-only calibration report.

## P47 implemented and challenged

- Parse original forecast JSON with strict duplicate-property refusal
  at every nested level, plus nonstandard nonfinite literal refusal.
  Keep the original files in-place for later independent source custody.
- Require `rfa/1` document, explicit false or absence for broker/
  promotion/paper-risk-on flags (both top level and execution gate).
  Refuse malformed gate, non-boolean rolling or coerced / invalid
  calibration sample policy and invalid/ambiguous decision asof.
- Parse timezone-aware asof once and apply it to all input forecast
  issuance/label availability; the local ledger path continues
  requiring asof and verifying original recorded availability.
- Make the research-only output explicit: source_truth_attested=false,
  decision_eligible=false, promotion_authorized=false,
  paper_risk_on_allowed=false and broker_execution_allowed=false;
  internal numerical calibration_eligible is *not* source approval.
- Adversarial tests include duplicate forecast/label/timestamp keys,
  nonstandard NaN/Infinity, forged permissions at either document
  level, invalid asof, numeric/boolean policy coercion, CLI/Python
  same refusal, good synthetic descriptive report and future labels.

## Skeptical quant architect next designs / release criteria

This input contract cannot authenticate original release, provider
signatures, event families, data revision history, label outcome truth,
selection trials, independence of folds, proper deployment-time
coverage/drift or 21-session actual after-cost efficacy. Future
immutable original JSON envelopes should be signed by independent
data/vendor/issuer sources with pre-issue first-receipt timestamp and
event-family ID and bound to the original candidate's model/feature
artifacts. Permit controls must be held by a separate approved
production service with one-time signer and kill-switch revocation.
Keep numeric calibration and all synthetic statistics research-only
until external PIT and independent human model-risk/security validation.

**Verdict:** #3/#5/#8/#12 PARTIAL; #9 BLOCKED. Epic #2 OPEN,
PR draft/unmerged, no live broker writes or approved risk-on paper.
**Verified P47 code CI:** [Actions 43422466036](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43422466036) **SUCCESS** at SHA `303cc73`: **871 passed, 1 skipped**, Ruff/mypy and CLI safety wiring green. Later optional native-engine integration is verified separately.
