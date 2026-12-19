# Revision evidence freeze

Status checked on 2026-12-17. This is an evidence inventory, not a
manuscript claim or an acceptance prediction. The manuscript was not edited
as part of this check.

## Completed source banks

| Bank | Imported audit | Role in revision |
| --- | --- | --- |
| Centered i2Nav doubly nested LOSO | 300/300 complete | Original source construction |
| Past-only i2Nav doubly nested LOSO | 300/300 complete | Causal source construction and task inputs |
| Environment-excluded i2Nav | 120/120 PASS: 30 outer tests, 90 qualification-training pipelines | Transfer to an unseen environment group |
| Earlier trained-correction EuRoC | 18/18 complete | Separate negative timing/source comparison |
| Causal OpenVINS EuRoC | Six full-flight exports audited | Second-platform receiver evaluation with measured release times |

The environment-excluded bank and evidence were completed on Falcon. The
local import contains `full_audit.json`, `merged_manifest.json`, and the
screening output, but not all 120 task directories. The audit reports every
pipeline PASS, unique tasks, and exclusion of the held environment from
training and validation. Individual Falcon training artifacts cannot be
rehashed or independently replayed from this local copy. A full source-bank
archive should be preserved before claiming local end-to-end reproduction.

## Reconciled results

- `results/environment_holdout_evidence/manifest.json` is complete. Its
  800 sequence-service-delivery cells come from ten recordings in four
  environment groups. At the requested 25% acceptance point, the
  service-empirical surface accepts 149 cells and falsely qualifies 37
  (24.8%). Building accounts for 34 of those false qualifications among
  51 accepted building cells. The service-specific tree accepts 183 with
  45 false, and service-specific logistic accepts 196 with 65 false.
  These are different held-out source pipelines and a harder split than
  ordinary leave-one-recording-out. Do not substitute these numbers for
  the original centered or causal LOSO results or imply that the surface
  dominates the closer alternatives.
- The declared work-area alert task, asynchronous timing, 100-ms source
  processing, and matched network analyses are complete. The verified
  application synthesis reports only one of ten recordings qualified
  under ideal delivery, and none under practical or degraded delivery.
  That is evidence about task failure, not a successful safety guarantee.
  The alert decisions themselves include on-time, late, and absent events.
- The matched 100-ms planner comparison has eight optimal qualifying
  block-rate cases and two infeasible cases in that restricted family.
  The asynchronous shared-link sweep shows that fixed 10-Hz traffic need
  not outperform fixed 5-Hz traffic under high contention. These results
  use different evaluation questions and should not be merged into one
  numerical performance claim.
- The earlier EuRoC trained-correction source has its own complete 18-task
  audit and a negative qualification result. It is not the OpenVINS source.
  The six-flight OpenVINS evaluation has 18 flight-service cases at its
  primary zero-shift, aligned-query point: ideal delivery qualifies eight
  aggregate and seven burst-constrained cases, practical qualifies two,
  and degraded qualifies none. All 18 meet the observability requirement.
  Asynchronous queries reduce ideal qualification to six aggregate and
  five burst cases. See `docs/euroc_openvins_result_audit.md` for flight
  details and reference-shift sensitivity.

## Integrity checks

- The i2Nav environment audit has 120 distinct PASS rows, with no held
  environment in any recorded training or validation set. Its screening
  manifest reports complete; the local evidence has 9,600 per-run rows
  and 22,400 method-prediction rows.
- All 30 past-only outer-test trajectory files referenced by the task
  validation manifest are present locally and match their recorded hashes.
  The task specification and source-bank manifest hashes match.
- The global-feasibility and matched-planner manifests point to the same
  frozen past-only source-bank manifest. The asynchronous network protocol
  hash and both screening comparator input hashes match their files.
- The verified synthesis input and output hashes, the UGV01 robustness
  input/output hashes, the OpenVINS contract hash, six capture counts and
  source hashes, and three OpenVINS output hashes match. The OpenVINS
  evaluator produced 324 repeated-analysis metric rows and 216 ledger
  rows; these are not independent flights.
- The 59 focused EuRoC, adapter, application, network, and revision tests
  pass in the project virtual environment. The general system Python lacks
  OpenCV, so the larger EuRoC suite must be run with `.venv` on this
  Windows checkout.

## Package boundary

The evidence is frozen analytically, but the current checkout is not yet a
clean submission release: revision code and documentation are uncommitted,
`results/` is ignored by Git, and the environment-held-out training-task
directories are absent locally. The generated
`results/revision_screening_comparisons/manifest.json` still describes
environment holdout as unperformed because it predates the new bank. Keep
that historical manifest immutable; cite the later environment-held-out
evidence separately. Before sharing a reproduction package, preserve the
missing Falcon artifacts or explicitly describe the local summary-only
boundary, then commit a reviewed set of code and documentation.
