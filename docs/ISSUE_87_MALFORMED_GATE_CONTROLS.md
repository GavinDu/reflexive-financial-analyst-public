# Epic #2 atomic #87 — nested document shape validation at the independent advisory gate

## Confirmed fail-closed defect

Shared rfa/1 ingress (#63) prevents ambiguous JSON but intentionally permits arbitrary research fields. The actual independent rfa.gate.apply previously dereferenced nested proposal, policy, allocation, gate and tax_costs.evaluation values using dict.get before checking that they were dictionaries. An attacker-supplied truthy string/list/bool could raise AttributeError and produce no explainable denial result. rfa.orders likewise dereferenced a malformed proposal before returning a blocked paper plan. This is a reproducibility/audit boundary, not a real broker order submission.

## Independent fix

The advisory gate normalizes each policy/proposal/control/tax nested object to an empty untrusted mapping *while adding an explicit malformed_* reason code*. It then runs the usual final-target screening and keeps all new-risk and broker authorization flags false. A missing control or malformed gate cannot be treated as an explicitly cleared halt_new_risk=false. The paper order generator recomputes the gate, validates proposal shape before dereference and returns not_ready with the independent gate's reason codes. The independent last-hop execution screen rejects the incomplete plan; it cannot claim a valid paper instruction.

Actual installed rfa-gate, rfa-orders and rfa-execution-gate CLI adversarial tests plus direct Python API tests cover malformed proposal/policy/allocation/gate/tax eval shapes, input immutability and existing finite valid controls. Python 3.12 only.

## Principal quant/security limits

Shape checking does not authenticate who controls the policy document, what its signed version was, whether source forecasts were first-known or whether quantities were broker-owned. Even a perfectly formatted self-supplied halt_new_risk=false is not an independent model/risk/security go/no-go. Runtime broker API inventory #13 and independently authorized order activation #27 remain separate; vendor PIT #25 and original broker/custody events #26 remain OPEN. Parent #12/#13/#17 and Epic #2 stay OPEN, no live or risk-increasing paper orders authorized.