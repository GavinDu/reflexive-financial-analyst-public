# Branch retirement — 2026-12-13

Authorization: the repository owner asked on 2026-12-13 to delete all resolved branches.

Rule (content only, no commit ancestry): a source branch is resolved when every file that differs from `main` is byte-identical (same path and blob) in one of
1. a governed destination tip,
2. the history of `main` or a governed destination (same blob content, at any path), or
3. a retained carrier source branch, whose exact SHA is pinned below.

Files absent from a source snapshot are not treated as deletion intent. Each deletion re-reads the live ref first and is skipped if its SHA has moved.

Baseline: `main` 4a53a2b764a85b9298b192bbaf26b8dd41dae52c. Candidates: 74; eligible: 74.

| Branch | SHA | Reason | Carrier (SHA) | Paths: dest tips / history / carrier |
|---|---|---|---|---|
| `epic-2/16-forecast-ledger-calibration` | 8896d9dc5166 | exact-subsumed | `epic-2/20-matched-fold-benchmarks` (a1f4b6eb4e09) | 2 / 97 / 40 |
| `epic-2/18-deterministic-manifest-archive-replay` | b9b36d3fe743 | exact-subsumed | `epic-2/20-matched-fold-benchmarks` (a1f4b6eb4e09) | 2 / 93 / 38 |
| `epic-2/34-artifact-inventory` | 85fe58d1e6c2 | exact-subsumed | `epic-2/20-matched-fold-benchmarks` (a1f4b6eb4e09) | 2 / 94 / 39 |
| `epic-2/36-risk-policy-advisory` | 739daa312638 | exact-subsumed | `epic-2/20-matched-fold-benchmarks` (a1f4b6eb4e09) | 2 / 102 / 41 |
| `epic-2/38-deterministic-replay` | 329b1282743c | exact-subsumed | `epic-2/20-matched-fold-benchmarks` (a1f4b6eb4e09) | 2 / 101 / 43 |
| `epic-2/41-final-target-scenario-risk` | a47ce87ce2ee | exact-subsumed | `epic-2/20-matched-fold-benchmarks` (a1f4b6eb4e09) | 2 / 107 / 43 |
| `epic-2/43-static-cli-safety` | 1bcb9e392dc1 | exact-subsumed | `epic-2/20-matched-fold-benchmarks` (a1f4b6eb4e09) | 2 / 107 / 43 |
| `feat/epic2-audited-frozen-basis-witness-313` | 3406e5f9bf0c | exact-subsumed | `feat/epic2-arithmetic-event-car-318` (5c947741b292) | 16 / 202 / 55 |
| `feat/epic2-canonical-eod-clock-365` | f2c18144319a | exact-subsumed | `feat/epic2-final-target-finite-overflow-362` (a356e40c6280) | 4 / 208 / 28 |
| `feat/epic2-final-target-scaled-cvar-subnormal-362` | 3eac302991aa | exact-subsumed | `feat/epic2-final-target-finite-overflow-362` (a356e40c6280) | 2 / 209 / 28 |
| `feat/epic2-fold-audit-source-seal-354` | 3448416dc0b9 | exact-subsumed | `feat/epic2-local-research-audit-chain-360` (ffc4b9ba3db5) | 20 / 203 / 73 |
| `feat/epic2-frozen-pca-covariance-challenger-315` | 46b06297774c | exact-subsumed | `feat/epic2-arithmetic-event-car-318` (5c947741b292) | 18 / 202 / 55 |
| `feat/epic2-immutable-car-snapshot-322` | 66e92d1ebaf3 | exact-subsumed | `feat/epic2-raw-price-h5-325` (90db92b847f7) | 18 / 202 / 59 |
| `feat/epic2-joint-car-raw-h5-source-339` | fe96c256c412 | exact-subsumed | `feat/epic2-typed-raw-h5-kde-cohort-341` (8d3c7526e332) | 18 / 202 / 67 |
| `feat/epic2-joint-paper-replay-settlement-345` | ce0ae0997932 | exact-subsumed | `feat/epic2-final-target-finite-overflow-362` (a356e40c6280) | 2 / 207 / 28 |
| `feat/epic2-latent-pca-identifiability-371` | fef9494179cc | exact-subsumed | `feat/epic2-offline-pr-stack-review-512` (6cfaa5997ad0) | 7 / 209 / 29 |
| `feat/epic2-model-order-atomic-replace-335` | 1d67a8c4a68f | exact-subsumed | `feat/epic2-final-target-finite-overflow-362` (a356e40c6280) | 2 / 207 / 23 |
| `feat/epic2-model-source-session-cash-settlement-337` | a5f130b4f8a7 | exact-subsumed | `feat/epic2-final-target-finite-overflow-362` (a356e40c6280) | 2 / 207 / 25 |
| `feat/epic2-modeled-fill-paper-ledger-bridge` | ecf5808609c6 | exact-subsumed | `fix/epic2-finite-paired-bootstrap` (662678b44b6d) | 2 / 192 / 20 |
| `feat/epic2-paper-bar-fill-model` | 1e97b4c46ec3 | exact-subsumed | `fix/epic2-finite-paired-bootstrap` (662678b44b6d) | 2 / 188 / 21 |
| `feat/epic2-regime-falsification-23` | 6fddf8b8e3f0 | exact-subsumed | `fix/epic2-bayes-observed-only-52` (c403c79bea66) | 2 / 115 / 46 |
| `feat/epic2-synthetic-confidence-ingress-355` | 55c37b011510 | exact-subsumed | `feat/epic2-local-research-audit-chain-360` (ffc4b9ba3db5) | 20 / 203 / 71 |
| `feat/epic2-typed-frozen-local-replay-358` | f1b7679bb0e7 | exact-subsumed | `feat/epic2-local-research-audit-chain-360` (ffc4b9ba3db5) | 20 / 203 / 75 |
| `feat/epic2-typed-synthetic-car-329` | cdbcea9fcac7 | exact-subsumed | `feat/epic2-typed-raw-h5-kde-cohort-341` (8d3c7526e332) | 18 / 202 / 63 |
| `feat/epic2-typed-walkforward-source-selection-331` | 90d507b87bd1 | exact-subsumed | `feat/epic2-typed-raw-h5-kde-cohort-341` (8d3c7526e332) | 18 / 202 / 65 |
| `feat/epic2-vectorbt-source-schedule-binding-369` | da3d9b815980 | exact-subsumed | `feat/epic2-offline-pr-stack-review-512` (6cfaa5997ad0) | 7 / 208 / 29 |
| `fix/epic2-anomaly-news-asof-55` | cf58b6468bc2 | exact-subsumed | `fix/epic2-bayes-observed-only-52` (c403c79bea66) | 2 / 115 / 45 |
| `fix/epic2-bar-plan-fill-handoff-486` | 78c748272162 | exact-subsumed | `feat/epic2-exact-head-local-e2e-gate-488` (d66449f5ec80) | 28 / 216 / 104 |
| `fix/epic2-bar-receipt-snapshot-484` | 8ff4e5aad3a3 | exact-subsumed | `feat/epic2-exact-head-local-e2e-gate-488` (d66449f5ec80) | 28 / 217 / 102 |
| `fix/epic2-bounded-artifact-fd-121` | 6e294c99a749 | exact-subsumed | `fix/epic2-static-entrypoint-registry-119` (153b5141cc8c) | 2 / 158 / 31 |
| `fix/epic2-bounded-governed-config-127` | 58e52accf2d8 | exact-subsumed | `fix/epic2-static-entrypoint-registry-119` (153b5141cc8c) | 2 / 162 / 28 |
| `fix/epic2-bounded-holdings-csv-fd` | e9fd7712242f | exact-subsumed | `fix/epic2-bounded-oos-bootstrap-125` (e509106e75a5) | 2 / 168 / 26 |
| `fix/epic2-bridge-event-id-399` | 120573153094 | exact-subsumed | `fix/epic2-prebar-clock-397` (dbda0a8fe1e6) | 23 / 205 / 89 |
| `fix/epic2-car-utc-session-375` | 59c7d6a3fe1f | exact-subsumed | `fix/epic2-paper-cash-source-377` (667591a02c41) | 20 / 204 / 79 |
| `fix/epic2-car-window-asof-393` | 096246ca9423 | exact-subsumed | `fix/epic2-paper-bar-identity-395` (67c0a51ca12d) | 21 / 204 / 88 |
| `fix/epic2-economic-factor-source-285` | 1e82146e8426 | exact-subsumed | `feat/epic2-frozen-label-asof-fold-287` (bc146c8a4b73) | 13 / 201 / 41 |
| `fix/epic2-fill-order-bar-snapshots-498` | 02400732f46a | exact-subsumed | `test/epic2-original-fill-ledger-parity-502` (56777167ddaf) | 29 / 216 / 105 |
| `fix/epic2-final-gate-46` | 3bcb66c1d4f6 | exact-subsumed | `feat/epic2-governed-run-identity-48` (14dcfd01de06) | 2 / 109 / 46 |
| `fix/epic2-fold-cohort-audit-307` | e8020a9b979c | exact-subsumed | `feat/epic2-oos-source-replay-309` (f89205f1b3bc) | 16 / 202 / 51 |
| `fix/epic2-hidden-beta-availability-219` | 3e949d5abf59 | exact-subsumed | `feat/epic2-frozen-asof-pca-259` (bcdcc2d5416d) | 5 / 206 / 21 |
| `fix/epic2-hidden-news-crossasset-pseudoreplication` | d2854d8a828b | exact-subsumed | `fix/epic2-finite-paired-bootstrap` (662678b44b6d) | 2 / 199 / 16 |
| `fix/epic2-hidden-walkforward-summary-sample-adequacy` | e0e0a8c00d4f | exact-subsumed | `feat/epic2-source-consumed-tri-engine` (7d83a31285d5) | 2 / 209 / 11 |
| `fix/epic2-hypothesis-json-source-fd` | 24b9323a6b35 | exact-subsumed | `fix/epic2-bounded-oos-bootstrap-125` (e509106e75a5) | 2 / 170 / 25 |
| `fix/epic2-joint-h5-integer-precision-417` | f3fc3ab93048 | exact-subsumed | `fix/epic2-price-shock-integer-419` (a047a94d9641) | 25 / 214 / 88 |
| `fix/epic2-nautilus-partial-unknown-fold-target` | 9b99ab5dbe4f | exact-subsumed | `feat/epic2-source-consumed-tri-engine` (7d83a31285d5) | 2 / 202 / 15 |
| `fix/epic2-news-direct-asof-observed-availability` | e22245b01ac6 | exact-subsumed | `epic-2/20-matched-fold-benchmarks` (a1f4b6eb4e09) | 2 / 217 / 6 |
| `fix/epic2-news-revision-first-known-441` | 3a3ebf666591 | exact-subsumed | `feat/epic2-causal-multibar-source-443` (e68599bdad3f) | 27 / 212 / 100 |
| `fix/epic2-oos-score-reconciliation-304` | 9a4abde76cf1 | exact-subsumed | `feat/epic2-local-content-replay-18` (1173761b53b1) | 16 / 201 / 49 |
| `fix/epic2-paper-cancel-request-449` | 47eae79fba2e | exact-subsumed | `feat/epic2-causal-multibar-source-443` (e68599bdad3f) | 27 / 215 / 101 |
| `fix/epic2-paper-fill-quote-end-age-451` | 6606442eb63e | exact-subsumed | `feat/epic2-causal-multibar-source-443` (e68599bdad3f) | 28 / 216 / 100 |
| `fix/epic2-paper-ledger-inventory-snapshot-500` | 0d8cf9d467f7 | exact-subsumed | `test/epic2-original-fill-ledger-parity-502` (56777167ddaf) | 29 / 215 / 107 |
| `fix/epic2-paper-order-inventory-canonical` | fa046a46654d | exact-subsumed | `fix/epic2-hidden-news-pit-fold-cutoff` (a692cfd9a6a9) | 2 / 209 / 11 |
| `fix/epic2-pin-static-route-source-descriptors` | 8abea916a56d | exact-subsumed | `feat/epic2-source-consumed-tri-engine` (7d83a31285d5) | 2 / 211 / 10 |
| `fix/epic2-purged-matched-fold-label-horizon` | 2cc80c865c48 | exact-subsumed | `fix/epic2-finite-paired-bootstrap` (662678b44b6d) | 2 / 192 / 18 |
| `fix/epic2-question-news-asof-50` | d2cddc7edad1 | exact-subsumed | `feat/epic2-governed-run-identity-48` (14dcfd01de06) | 2 / 111 / 47 |
| `fix/epic2-replay-source-descriptor-123` | 6789e637cf0a | exact-subsumed | `fix/epic2-static-entrypoint-registry-119` (153b5141cc8c) | 2 / 158 / 31 |
| `fix/epic2-research-brief-text-safety-103` | 46c7fb4ed913 | exact-subsumed | `fix/epic2-strict-paper-bidask-99` (ac2a67d60329) | 2 / 147 / 32 |
| `fix/epic2-rfa-json-source-fd` | 5381ef4758e8 | exact-subsumed | `fix/epic2-finite-paired-bootstrap` (662678b44b6d) | 2 / 185 / 21 |
| `fix/epic2-rounded-fee-reserve-413` | fc2ebde32d89 | exact-subsumed | `fix/epic2-cash-decimal-funding-403` (79b55554c84b) | 23 / 214 / 88 |
| `fix/epic2-runtime-namespace-effect-denial` | 772a48b3d20e | exact-subsumed | `fix/epic2-finite-paired-bootstrap` (662678b44b6d) | 2 / 196 / 17 |
| `fix/epic2-strict-baseline-source-clocks` | 81d32fa3b144 | exact-subsumed | `fix/epic2-finite-paired-bootstrap` (662678b44b6d) | 2 / 183 / 22 |
| `fix/epic2-strict-calendar-file-ingress` | 2382faa41cf7 | exact-subsumed | `fix/epic2-finite-paired-bootstrap` (662678b44b6d) | 2 / 183 / 22 |
| `fix/epic2-strict-explore-57` | fb7cecd8424d | exact-subsumed | `feat/epic2-paper-subfill-ledger-59` (0df96df50e20) | 2 / 118 / 46 |
| `fix/epic2-strict-forecast-outcome-ledger-types` | 583484742dd4 | exact-subsumed | `feat/epic2-source-consumed-tri-engine` (7d83a31285d5) | 2 / 214 / 8 |
| `fix/epic2-strict-news-revision-numeric-sources` | 857d6ad91fc8 | exact-subsumed | `feat/epic2-source-consumed-tri-engine` (7d83a31285d5) | 2 / 215 / 8 |
| `fix/epic2-strict-rebalance-events-83` | 0a44fc8a242d | exact-subsumed | `fix/epic2-strict-touch-history-79` (d55e6743496d) | 2 / 133 / 42 |
| `fix/epic2-strict-scenario-evidence-117` | ca503da1ca87 | exact-subsumed | `fix/epic2-separate-oos-statistics-113` (a1bbfc33df51) | 2 / 154 / 30 |
| `fix/epic2-untrusted-answer-news-91` | 032803bea304 | exact-subsumed | `fix/epic2-atomic-rfa-json-output-89` (40ab74bb47bb) | 2 / 139 / 37 |
| `fix/epic2-winloss-fold-label-cutoff` | 6b962a80aa61 | exact-subsumed | `fix/epic2-asof-regime-ontology` (7603bf4cc1da) | 2 / 174 / 24 |
| `fix/epic538-nautilus-direct-session-575` | 6d82eeb64632 | exact-subsumed | `fix/epic538-comparator-exact-clocks-577` (1e63adcb4b94) | 2 / 207 / 33 |
| `fix/epic538-vectorbt-nav-test-boundary-593` | bf68749057ce | exact-subsumed | `fix/epic538-port-native-record-gate-591` (4dcbb64360d0) | 2 / 210 / 39 |
| `fix/post-decision-observed-return-label-197` | 90a7b3c0b0de | exact-subsumed | `fix/epic2-h5-paired-source-445` (718bf5798593) | 2 / 207 / 23 |
| `reconcile/feature-snapshot-ports-20261209` | 7d0b473d2a6f | no-novel-content | — | 15 / 7 / 0 |
| `reconcile/qualification-767-core-20261209` | 14d0d2835acd | no-novel-content | — | 143 / 23 / 0 |
