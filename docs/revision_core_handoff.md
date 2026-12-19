# Core revision evidence and decision gates

This handoff began before the six-flight OpenVINS capture. The current
second-platform result and its scope are recorded in
`docs/euroc_openvins_result_audit.md`. This document describes revision
evidence, not a guarantee that every application contract qualifies.

## Application decision, not just pose error

`results/revision_alert_decisions_final/` replays the already locked work-area alert
task on the causal i2Nav source with OEM7 correction, asynchronous queries,
100-ms processing, and a held receiver. The numerical contract, boundary map,
and GNSS gate are read from `revision_task_validation_final/task_specification.json`.
Each reference boundary crossing is classified as warned before its 0.9-s
controller deadline, warned late while inside the zone, or never warned during
that entry. A warning active immediately before entry counts as timely.
The event unit is a boundary crossing, but inference must use the ten physical
recordings; the three seeds and multiple boundaries are repeated observations.

| Delivery | Direct: on time / late / absent | Buffered: on time / late / absent |
| --- | ---: | ---: |
| Degraded | 698 / 214 / 12 | 862 / 55 / 7 |
| Practical | 779 / 133 / 12 | 841 / 75 / 8 |
| Ideal | 795 / 117 / 12 | 836 / 80 / 8 |

There are 924 repeated crossing observations at each delivery point. The
late-plus-absent totals agree exactly with the previously saved
`missed_by_deadline` counts. At ideal delivery, the only recording satisfying
the strict state contract, `playground00`, has zero buffered-alert misses but
three direct-position late alerts among 102 repeated crossings. Several
unqualified recordings also have no missed buffered alerts. Thus state
qualification is neither a guarantee of alert success for an arbitrary policy
nor a necessary condition for every alert to arrive on time. The task evidence
is the contingency between the state contract and separately measured event
outcomes, not a new safety-certification claim. The work-area boundaries are
virtual map lines, not known physical restricted bays.

`results/revision_core_synthesis_verified/` joins alert outcomes to qualification
and the longest continuous state-contract failure by recording. Under ideal
delivery, only one of ten recordings qualifies. The median of the ten longest
failure episodes is 140.6 s. The previous `false_alert_fraction` is actually
the fraction of queries with an alert while the reference is outside the
restricted half-plane. For a buffered warning, many of these are intended
pre-entry warnings. The synthesis labels it an outside-zone alert fraction,
not a false-positive rate. The event replay also records alerts beyond the
3.5-m warning margin as a separate exploratory diagnostic.
Across the ten recordings, Spearman association between joint satisfaction
and direct-alert miss fraction is -0.82 under ideal delivery, -0.87 under
practical delivery, and -0.85 under degraded delivery. The corresponding
buffered-alert associations are -0.80, -0.80, and -0.69. These are descriptive
recording-level associations, not ten new independent tests at each delivery
point and not proof that the binary qualification label guarantees alerts.

**Framework implication.** A service contract should be able to declare
both receiver-state checks (physical error, age, observability, and continuous
failure duration) and an optional application-event check (entry event,
warning policy, deadline, and missed/late/absent decision). These are distinct
outcomes. Do not retrofit a new event-miss acceptance threshold after seeing
these data. Declare that threshold with the application owner before using it
for task-level qualification in a confirmatory experiment.

## One timing protocol and the network comparison

The defensible primary i2Nav replay is the causal past-only source,
asynchronous 100-ms query slots, declared 100-ms processing delay, and
held receiver. The original aligned, zero-processing replay remains a
controlled timing benchmark. In the saved 40 sequence-service cases, ideal
delivery qualifies 33 under aligned/zero processing and 31 under the primary
timing protocol. Practical delivery qualifies 31 versus 20; degraded qualifies
4 versus 1. The difference is not negligible and should appear in the main
results rather than only in supplementary analysis. Processing delay is a
declared sensitivity setting, not a measured end-to-end hardware latency.

`results/revision_matched_network_100ms_final/` applies the same causal source,
asynchronous queries, 100-ms processing, and held receiver to two-stream
shared-link simulation with burst loss and variable propagation. Fixed 5-Hz
and 10-Hz policies use the same link and exogenous channel draws. Five
recording pairs are the independent contention units. At 0.85 offered
background load, local-1-s mean joint satisfaction is 0.509 at 5 Hz versus
0.419 at 10 Hz. The paired difference is 0.089, with a five-pair bootstrap
interval of 0.075--0.103. All five pair differences favor 5 Hz. The number
of qualified local-1-s recordings is zero for either policy at every tested
load. These are **simulated** link results, not measured wireless evidence.
At zero load, the fixed-10-Hz simulation qualifies 17 of 40 cases across
services; at 0.85 load it qualifies eight. Do not equate those counts with
the deterministic ideal network's 31/40 because the simulated link includes
propagation, jitter, and loss even at zero background load.

## EuRoC source gate

The audited existing EuRoC source bank remains 0/18 under its locked serial
timing model. The exploratory timing diagnostic is not a replacement result.
`scripts/evaluate_euroc_vio.py` now accepts an independent causal VIO source
for the same six Vicon-room flights and evaluates the unchanged
`configs/euroc_study.json` contracts. It requires one CSV per flight with
`sensor_timestamp_ns,ready_timestamp_ns,px,py,pz,qx,qy,qz,qw`. The ready
timestamp must be mapped to the dataset clock during 1x causal replay.
Missing 10-Hz outputs remain unobservable across the full prepared flight;
future-dated availability, non-unit quaternions, and absent provenance are
rejected. Only one initial reference
pose is used to fix VIO's world gauge; no full-trajectory reference fit or
test-time reference-error input is permitted. `provenance.json` must record
`estimator`, `estimator_commit`, `config_sha256`, `timing_capture`,
`ground_truth_subscription` as `none`, and `replay_mode` as
`causal_realtime_1x`. The adapter reports each flight separately, along with
the existing V1_01 reference sensitivity decision.

[OpenVINS](https://docs.openvins.com/gs-tutorial.html) was run at 1x on
all six Vicon-room flights using raw stereo and IMU streams. The captured
pose and release-time exports, provenance, complete receiver evaluation,
and per-flight audit are in `results/euroc_openvins_export/`,
`results/euroc_openvins_evidence/`, and
`docs/euroc_openvins_result_audit.md`. The frozen evaluation can be rerun
from the six captured exports with:

```bash
python -m scripts.evaluate_euroc_vio \
  --input results/euroc_openvins_export \
  --prepared results/euroc_prepared_aligned \
  --output results/euroc_openvins_evidence
```

The run used a CPU ROS/Docker host, not Falcon's A30. Its OpenVINS commit,
configuration hashes, sensor-to-release clock mapping, and no-ground-truth
subscription setting are recorded with the exports. UGV01 remains a separate
position-only study. The earlier immediate-source EuRoC diagnostic and
trained-correction bank are not interchangeable with this measured-release
OpenVINS source.

## Verification

`python -m unittest tests.test_revision_core_synthesis
tests.test_revision_application_timing tests.test_revision_shared_link
tests.test_revision_task_validation tests.test_euroc_pipeline -q` passes 42
focused tests. The new alert decisions reconcile with the prior deadline-miss
counts for every recording, condition, and alert policy. All new completed
outputs carry SHA-256 manifests. No manuscript claims should be revised around
the external VIO source until its six-flight export and audit are complete.
