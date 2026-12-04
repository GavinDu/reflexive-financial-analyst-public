# Epic #2 atomic #95 — offline replay authority claims are never evidence

## Narrowly reproduced integrity boundary

The deterministic local replay engine supports only fixed, pure research stages and never submits orders. It historically denied only top-level `broker_execution_allowed=true` and nested `execution_gate.broker_execution_allowed=true`, dereferencing a truthy non-mapping `execution_gate` without shape checks. A direct brief-only replay could archive caller-asserted `gate.act=true`, `tool_execution_allowed=true`, or `order_plan.order_submission_authorized=true` within an otherwise hash-consistent document. The resulting archive would *reproduce those claims* as bytes, not establish an authorized decision. Even a later stage output could introduce forged permission flags without a stage-result validation check.

## Scoped change

Before any allowlisted stage and after every stage, `run_pipeline` now verifies all authority-bearing top-level, advisory gate, paper execution gate and order-plan mappings. An explicit permission field is accepted ONLY when it is the literal Python boolean `False`; true, numeric 1, strings, None or other ambiguous permission values are rejected. Non-mapping nested authority objects also produce deterministic `ValueError`. The non-authorizing `paper_plan_valid` remains a separate model-status field and is not treated as trading permission. A stage cannot mint an actionable record under the same immutable run SHA.

Direct `run_pipeline` and `record_bundle` adversarial fixtures verify zero archive writes on forged/malformed input; a mocked allowlisted stage attempting to inject `gate.act=true` fails. A positive control records/independently verifies the same deterministic local bundle with explicit false permissions. No new order, network or broker connection. Python 3.12 only.

## Principal quant/security caveats

This is a narrow **local replay integrity assertion**, not an independently signed policy or deployment capability token. An attacker can still lie about source first-availability, model weights, exchange clock or upstream feature bytes and produce a self-consistent local hash. Actual source-to-calculation attestation and mandatory CLI/job integration remain parent #18; code-path capability coverage remains #13/#3; original first-known vendor evidence #25, broker/custodian order/fill receipts #26 and independent human go/no-go #27 remain unfulfilled. Native NautilusTrader modeled event tests and vectorbt comparison are research checks only, not observed L2/L3 fills or after-cost OOS edge.
