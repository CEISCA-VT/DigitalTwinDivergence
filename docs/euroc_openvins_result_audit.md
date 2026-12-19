# EuRoC OpenVINS receiver-fidelity audit

The six complete Vicon-room flights were replayed at 1x through OpenVINS
`ov_msckf` (`69488123ed9362dd44b6f28e7f4680abbff1442b`) with the
`euroc_mav` configuration. The pose recorder subscribed to OpenVINS output,
not ground truth, and mapped ROS callback times to the dataset clock. The
exported CSV and JSON pairs are under `results/euroc_openvins_export/`.
The estimator and calibration-file hashes are recorded in that directory's
`provenance.json`. The prepared bank contains external full-pose reference,
which was used for one initial-frame alignment and retrospective evaluation.

The adapter selects the first estimator output in each prepared 100-ms
source interval, retaining its actual sensor and release timestamps. This
matters for `V2_03_difficult`, whose output phase shifts by about 50 ms.
A 5-ms grid snap incorrectly retained only 72.0% of its intervals. The
time-preserving adapter retains 96.0%. Across all flights, retained coverage
is 94.9%-97.7%. Each full capture passed the timestamp and metadata audit.

The frozen contracts in `configs/euroc_study.json` were evaluated without
retuning. At zero reference shift, aligned 10-Hz queries, and receiver hold,
the 18 independent flight-service cases have these outcomes:

| Condition | Aggregate qualified | Burst-qualified |
| --- | ---: | ---: |
| Degraded, 2 Hz / 200 ms | 0 | 0 |
| Practical, 5 Hz / 50 ms | 2 | 2 |
| Ideal, 10 Hz / 0 ms | 8 | 7 |

Thus, eight cases are delivery-remediable and ten persist under tested
ideal delivery for the aggregate contract. The 0.5-s maximum-failure-episode
requirement changes that split to seven and eleven. All 18 cases pass the
0.95 observability requirement. The practical condition qualifies the
global-pose and local-5s services on `V2_01_easy`; the other six
aggregate-remediable cases need the ideal setting in this test.

With asynchronous queries, the ideal condition qualifies six aggregate
and five burst cases. With aligned queries and reference shifts of -10,
0, and +10 ms, the aggregate remediable count remains eight; burst
remediability is eight, seven, and five, respectively. For `V1_01_easy`,
the global-pose case passes the aggregate ideal contract but fails the
burst-constrained ideal contract at the nominal reference alignment.

The evidence directory `results/euroc_openvins_evidence/` contains 324
per-flight metric rows, 216 ledger rows, a V1_01-excluded ledger, and a
manifest with source and output hashes. The rows include repeated query
and reference-shift analyses, not 324 independent flights. The physical
flight remains the independent unit. The numerical results show that the
same receiver-side fidelity procedure can distinguish delivery recovery,
persistent failure, and long failure episodes on a causal aerial-platform
source. They do not establish transfer of i2Nav estimator weights or
validate the ground-robot alert task on a MAV.
