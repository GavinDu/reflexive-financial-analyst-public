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

## Deletion status

Deletion was not performed from the automation session: its GitHub access refuses branch deletion (HTTP 403 on `DELETE git/refs`). The owner can run the commands below from a clone. Each command is leased to the exact manifest SHA, so git refuses to delete a branch that has moved.

```bash
git push origin --force-with-lease=refs/heads/epic-2/16-forecast-ledger-calibration:8896d9dc51668ac587cc6cb22a0d8f2d4999db6e :refs/heads/epic-2/16-forecast-ledger-calibration
git push origin --force-with-lease=refs/heads/epic-2/18-deterministic-manifest-archive-replay:b9b36d3fe74323e01b20f0e9158540a2bc6d5086 :refs/heads/epic-2/18-deterministic-manifest-archive-replay
git push origin --force-with-lease=refs/heads/epic-2/34-artifact-inventory:85fe58d1e6c2eda148bfe35783ee2fde6b752701 :refs/heads/epic-2/34-artifact-inventory
git push origin --force-with-lease=refs/heads/epic-2/36-risk-policy-advisory:739daa312638e9cb040415f931a0a6e508ef1326 :refs/heads/epic-2/36-risk-policy-advisory
git push origin --force-with-lease=refs/heads/epic-2/38-deterministic-replay:329b1282743cf57481a377ba73f2c5a763043f5b :refs/heads/epic-2/38-deterministic-replay
git push origin --force-with-lease=refs/heads/epic-2/41-final-target-scenario-risk:a47ce87ce2eeeec8b3a5e0bcd4d463f9087053f2 :refs/heads/epic-2/41-final-target-scenario-risk
git push origin --force-with-lease=refs/heads/epic-2/43-static-cli-safety:1bcb9e392dc1fbe6710d709459054a4f801aac2e :refs/heads/epic-2/43-static-cli-safety
git push origin --force-with-lease=refs/heads/feat/epic2-audited-frozen-basis-witness-313:3406e5f9bf0cb2f7d82e094de6bb4225b85dcbf6 :refs/heads/feat/epic2-audited-frozen-basis-witness-313
git push origin --force-with-lease=refs/heads/feat/epic2-canonical-eod-clock-365:f2c18144319a5be760e7ac4a259a498d8efa6b36 :refs/heads/feat/epic2-canonical-eod-clock-365
git push origin --force-with-lease=refs/heads/feat/epic2-final-target-scaled-cvar-subnormal-362:3eac302991aae5de575257fe321599695b57ab09 :refs/heads/feat/epic2-final-target-scaled-cvar-subnormal-362
git push origin --force-with-lease=refs/heads/feat/epic2-fold-audit-source-seal-354:3448416dc0b972840a01cc6347362e16d12b07b3 :refs/heads/feat/epic2-fold-audit-source-seal-354
git push origin --force-with-lease=refs/heads/feat/epic2-frozen-pca-covariance-challenger-315:46b06297774c1809426701be25d49a2661d5f1c9 :refs/heads/feat/epic2-frozen-pca-covariance-challenger-315
git push origin --force-with-lease=refs/heads/feat/epic2-immutable-car-snapshot-322:66e92d1ebaf37457d0e338d50b3089807f222d42 :refs/heads/feat/epic2-immutable-car-snapshot-322
git push origin --force-with-lease=refs/heads/feat/epic2-joint-car-raw-h5-source-339:fe96c256c412a5f7438d08c7bf798e32d9b90e69 :refs/heads/feat/epic2-joint-car-raw-h5-source-339
git push origin --force-with-lease=refs/heads/feat/epic2-joint-paper-replay-settlement-345:ce0ae0997932f6e8a7fd93a2ee5f64f914e4fcc6 :refs/heads/feat/epic2-joint-paper-replay-settlement-345
git push origin --force-with-lease=refs/heads/feat/epic2-latent-pca-identifiability-371:fef9494179cca13fb0d67427f075a0e9da1bcc1d :refs/heads/feat/epic2-latent-pca-identifiability-371
git push origin --force-with-lease=refs/heads/feat/epic2-model-order-atomic-replace-335:1d67a8c4a68fca6366c315c62b828d3fb9791182 :refs/heads/feat/epic2-model-order-atomic-replace-335
git push origin --force-with-lease=refs/heads/feat/epic2-model-source-session-cash-settlement-337:a5f130b4f8a7401567eebfa4f5e842eff6c0b568 :refs/heads/feat/epic2-model-source-session-cash-settlement-337
git push origin --force-with-lease=refs/heads/feat/epic2-modeled-fill-paper-ledger-bridge:ecf5808609c6b65bbd3876c957cb20202820e8a2 :refs/heads/feat/epic2-modeled-fill-paper-ledger-bridge
git push origin --force-with-lease=refs/heads/feat/epic2-paper-bar-fill-model:1e97b4c46ec3efd5e7925046d5b9aaf1c22e369c :refs/heads/feat/epic2-paper-bar-fill-model
git push origin --force-with-lease=refs/heads/feat/epic2-regime-falsification-23:6fddf8b8e3f099b069bc385a41b3b3a8b4c3f202 :refs/heads/feat/epic2-regime-falsification-23
git push origin --force-with-lease=refs/heads/feat/epic2-synthetic-confidence-ingress-355:55c37b0115100f560943609e89fb1a70b4993838 :refs/heads/feat/epic2-synthetic-confidence-ingress-355
git push origin --force-with-lease=refs/heads/feat/epic2-typed-frozen-local-replay-358:f1b7679bb0e7f500b9f87975eb45de3b1208f611 :refs/heads/feat/epic2-typed-frozen-local-replay-358
git push origin --force-with-lease=refs/heads/feat/epic2-typed-synthetic-car-329:cdbcea9fcac746938fcab5366f17c5d0a9000269 :refs/heads/feat/epic2-typed-synthetic-car-329
git push origin --force-with-lease=refs/heads/feat/epic2-typed-walkforward-source-selection-331:90d507b87bd12f4f33b3d818cb87b91246cd2300 :refs/heads/feat/epic2-typed-walkforward-source-selection-331
git push origin --force-with-lease=refs/heads/feat/epic2-vectorbt-source-schedule-binding-369:da3d9b815980b24f7c7868d2d672f93e993a7bb0 :refs/heads/feat/epic2-vectorbt-source-schedule-binding-369
git push origin --force-with-lease=refs/heads/fix/epic2-anomaly-news-asof-55:cf58b6468bc25539a7075ce75358a9df2f7cec6d :refs/heads/fix/epic2-anomaly-news-asof-55
git push origin --force-with-lease=refs/heads/fix/epic2-bar-plan-fill-handoff-486:78c748272162ecd195d7662f326ad289ec7887c6 :refs/heads/fix/epic2-bar-plan-fill-handoff-486
git push origin --force-with-lease=refs/heads/fix/epic2-bar-receipt-snapshot-484:8ff4e5aad3a3e72f653a3c4bb1e2e5df189edfa9 :refs/heads/fix/epic2-bar-receipt-snapshot-484
git push origin --force-with-lease=refs/heads/fix/epic2-bounded-artifact-fd-121:6e294c99a7491793bdd7787b99abdb95092899bc :refs/heads/fix/epic2-bounded-artifact-fd-121
git push origin --force-with-lease=refs/heads/fix/epic2-bounded-governed-config-127:58e52accf2d8fbc029180946ac04f10d03eb5351 :refs/heads/fix/epic2-bounded-governed-config-127
git push origin --force-with-lease=refs/heads/fix/epic2-bounded-holdings-csv-fd:e9fd7712242f0fe59f1a2b41800bc751a6e641e9 :refs/heads/fix/epic2-bounded-holdings-csv-fd
git push origin --force-with-lease=refs/heads/fix/epic2-bridge-event-id-399:120573153094c73674aefcb837910f2c56dae009 :refs/heads/fix/epic2-bridge-event-id-399
git push origin --force-with-lease=refs/heads/fix/epic2-car-utc-session-375:59c7d6a3fe1ff990aec515c2adc41f018440327f :refs/heads/fix/epic2-car-utc-session-375
git push origin --force-with-lease=refs/heads/fix/epic2-car-window-asof-393:096246ca9423fa6672d5150362275d5bdcc6cf82 :refs/heads/fix/epic2-car-window-asof-393
git push origin --force-with-lease=refs/heads/fix/epic2-economic-factor-source-285:1e82146e8426a98ad4b10d299b40c1a507c588e9 :refs/heads/fix/epic2-economic-factor-source-285
git push origin --force-with-lease=refs/heads/fix/epic2-fill-order-bar-snapshots-498:02400732f46a43d9f47cf7f5605afdb7ab33d9b9 :refs/heads/fix/epic2-fill-order-bar-snapshots-498
git push origin --force-with-lease=refs/heads/fix/epic2-final-gate-46:3bcb66c1d4f65e2ba7c3b18411c5b835376252c7 :refs/heads/fix/epic2-final-gate-46
git push origin --force-with-lease=refs/heads/fix/epic2-fold-cohort-audit-307:e8020a9b979c46b06cd9ac662d519be6133510a2 :refs/heads/fix/epic2-fold-cohort-audit-307
git push origin --force-with-lease=refs/heads/fix/epic2-hidden-beta-availability-219:3e949d5abf59b47f30fcec0dd86892a732da9d79 :refs/heads/fix/epic2-hidden-beta-availability-219
git push origin --force-with-lease=refs/heads/fix/epic2-hidden-news-crossasset-pseudoreplication:d2854d8a828b4d3618e507c8ec1a50f75b6e0edc :refs/heads/fix/epic2-hidden-news-crossasset-pseudoreplication
git push origin --force-with-lease=refs/heads/fix/epic2-hidden-walkforward-summary-sample-adequacy:e0e0a8c00d4f76b17739a8f4f30bb334b040f013 :refs/heads/fix/epic2-hidden-walkforward-summary-sample-adequacy
git push origin --force-with-lease=refs/heads/fix/epic2-hypothesis-json-source-fd:24b9323a6b35f9ff235ab1973adc7a9f92296a61 :refs/heads/fix/epic2-hypothesis-json-source-fd
git push origin --force-with-lease=refs/heads/fix/epic2-joint-h5-integer-precision-417:f3fc3ab930488274b233401c1fea3ba11d2c9da5 :refs/heads/fix/epic2-joint-h5-integer-precision-417
git push origin --force-with-lease=refs/heads/fix/epic2-nautilus-partial-unknown-fold-target:9b99ab5dbe4fe42fec505e1528669bf0fb8a4885 :refs/heads/fix/epic2-nautilus-partial-unknown-fold-target
git push origin --force-with-lease=refs/heads/fix/epic2-news-direct-asof-observed-availability:e22245b01ac666fea2985f0768cafe8c9c43c970 :refs/heads/fix/epic2-news-direct-asof-observed-availability
git push origin --force-with-lease=refs/heads/fix/epic2-news-revision-first-known-441:3a3ebf666591bdaa5c29f50293090c62f21fc146 :refs/heads/fix/epic2-news-revision-first-known-441
git push origin --force-with-lease=refs/heads/fix/epic2-oos-score-reconciliation-304:9a4abde76cf16d9c8c6e8896faa07237f5af4339 :refs/heads/fix/epic2-oos-score-reconciliation-304
git push origin --force-with-lease=refs/heads/fix/epic2-paper-cancel-request-449:47eae79fba2eb745c94ec36a6110f6482b421304 :refs/heads/fix/epic2-paper-cancel-request-449
git push origin --force-with-lease=refs/heads/fix/epic2-paper-fill-quote-end-age-451:6606442eb63e660e90d7cf54f1ad78c50839e6bf :refs/heads/fix/epic2-paper-fill-quote-end-age-451
git push origin --force-with-lease=refs/heads/fix/epic2-paper-ledger-inventory-snapshot-500:0d8cf9d467f7b097b9fa616d589f8ba9aa0652e3 :refs/heads/fix/epic2-paper-ledger-inventory-snapshot-500
git push origin --force-with-lease=refs/heads/fix/epic2-paper-order-inventory-canonical:fa046a46654dd72c935ccfea3cc88630ea4cba90 :refs/heads/fix/epic2-paper-order-inventory-canonical
git push origin --force-with-lease=refs/heads/fix/epic2-pin-static-route-source-descriptors:8abea916a56dcbf4273c2ff1eb355239d826269c :refs/heads/fix/epic2-pin-static-route-source-descriptors
git push origin --force-with-lease=refs/heads/fix/epic2-purged-matched-fold-label-horizon:2cc80c865c482ced5227ca950b01b1a4928d42e8 :refs/heads/fix/epic2-purged-matched-fold-label-horizon
git push origin --force-with-lease=refs/heads/fix/epic2-question-news-asof-50:d2cddc7edad1aec7027e6a10b884eee3d9fd9468 :refs/heads/fix/epic2-question-news-asof-50
git push origin --force-with-lease=refs/heads/fix/epic2-replay-source-descriptor-123:6789e637cf0a106de25e07a0620a24d755f5fda3 :refs/heads/fix/epic2-replay-source-descriptor-123
git push origin --force-with-lease=refs/heads/fix/epic2-research-brief-text-safety-103:46c7fb4ed91318f28884fe4cff02a77b991ba8a5 :refs/heads/fix/epic2-research-brief-text-safety-103
git push origin --force-with-lease=refs/heads/fix/epic2-rfa-json-source-fd:5381ef4758e8188f3955ad8da02cb3c5bf3caed5 :refs/heads/fix/epic2-rfa-json-source-fd
git push origin --force-with-lease=refs/heads/fix/epic2-rounded-fee-reserve-413:fc2ebde32d89eece91dadbe88e68104f96b84db2 :refs/heads/fix/epic2-rounded-fee-reserve-413
git push origin --force-with-lease=refs/heads/fix/epic2-runtime-namespace-effect-denial:772a48b3d20ed213265ec86d72a55efb6fa6e6b6 :refs/heads/fix/epic2-runtime-namespace-effect-denial
git push origin --force-with-lease=refs/heads/fix/epic2-strict-baseline-source-clocks:81d32fa3b144baf75e01ba176e658b01f45e0996 :refs/heads/fix/epic2-strict-baseline-source-clocks
git push origin --force-with-lease=refs/heads/fix/epic2-strict-calendar-file-ingress:2382faa41cf7fdf4b89d19beb3a1b77dcdbbfd8b :refs/heads/fix/epic2-strict-calendar-file-ingress
git push origin --force-with-lease=refs/heads/fix/epic2-strict-explore-57:fb7cecd8424d083104aa6a4b17f1f25366db0ccf :refs/heads/fix/epic2-strict-explore-57
git push origin --force-with-lease=refs/heads/fix/epic2-strict-forecast-outcome-ledger-types:583484742dd4bcbc4507b12acd6a518547736fdf :refs/heads/fix/epic2-strict-forecast-outcome-ledger-types
git push origin --force-with-lease=refs/heads/fix/epic2-strict-news-revision-numeric-sources:857d6ad91fc8f3bec29e899232f77c148e8ee8a8 :refs/heads/fix/epic2-strict-news-revision-numeric-sources
git push origin --force-with-lease=refs/heads/fix/epic2-strict-rebalance-events-83:0a44fc8a242de21bfcbb0cc3f56e04cd9bd8ac3b :refs/heads/fix/epic2-strict-rebalance-events-83
git push origin --force-with-lease=refs/heads/fix/epic2-strict-scenario-evidence-117:ca503da1ca871e72792ce97f3938a94a31d615ce :refs/heads/fix/epic2-strict-scenario-evidence-117
git push origin --force-with-lease=refs/heads/fix/epic2-untrusted-answer-news-91:032803bea3043983c2395350d67abf28f68d52ab :refs/heads/fix/epic2-untrusted-answer-news-91
git push origin --force-with-lease=refs/heads/fix/epic2-winloss-fold-label-cutoff:6b962a80aa61c911ac1da150abf45da375c9a04e :refs/heads/fix/epic2-winloss-fold-label-cutoff
git push origin --force-with-lease=refs/heads/fix/epic538-nautilus-direct-session-575:6d82eeb646328fdf79490cdc683219b29a4e1572 :refs/heads/fix/epic538-nautilus-direct-session-575
git push origin --force-with-lease=refs/heads/fix/epic538-vectorbt-nav-test-boundary-593:bf68749057ceb371c83d63ffd5609a5ac181634a :refs/heads/fix/epic538-vectorbt-nav-test-boundary-593
git push origin --force-with-lease=refs/heads/fix/post-decision-observed-return-label-197:90a7b3c0b0de1074e3fe27849c4e753e3b60955a :refs/heads/fix/post-decision-observed-return-label-197
git push origin --force-with-lease=refs/heads/reconcile/feature-snapshot-ports-20261209:7d0b473d2a6fbd868d33879bc41881e12603f2f1 :refs/heads/reconcile/feature-snapshot-ports-20261209
git push origin --force-with-lease=refs/heads/reconcile/qualification-767-core-20261209:14d0d2835acd819a2e76abdfe4470a88c2714f7f :refs/heads/reconcile/qualification-767-core-20261209
```
