# Source and receiver audit for the IoT-J revision

Run `python -m scripts.audit_source_receiver_revision --output results/source_receiver_revision_audit_final`
from the repository root with the project virtual environment. The audit checks
the causal i2Nav trajectory hashes, the OpenVINS capture provenance, and the
recorded GNSS files. Machine-readable results and input hashes are in
`results/source_receiver_revision_audit_final/`. The manuscript is unchanged.

## Source and reference use

The i2Nav neural branches take wheel and IMU features, with reference-derived
targets during training. This does **not** mean the final source stream is
wheel/IMU-only. `i2nav_gru_dualhead.prepare_sequence` also loads GNSS, and
`i2nav_loso_ablation.evaluate_predictions` applies quality-gated GNSS updates
to the source EKF. The EKF starts at the first reference position and heading.
`i2nav_adaptive_q_baseline.load_gnss` registers the GNSS coordinate origin
using the reference position at the first quality-accepted GNSS fix. Thus the
saved source is GNSS-aided on eight recordings and GNSS-free on parking01 and
parking02. This is separate from the later additional GNSS correction used
for the work-area alert experiment.

The first quality-accepted GNSS fix precedes the saved trajectory start by
15.1 to 46.1 s on five recordings. It occurs 0.2 s after source start on
building02, 0.6 s after on playground00, and 0.7 s after on street01. Those
three streams therefore use one post-start reference position to register
GNSS. This registration occurs before the 30-s scoring warmup, but the
statement that reference is used only for training, initial pose, and
retrospective evaluation would be inaccurate. The audit finds no evidence
of repeated reference updates after this one-time registration. GNSS and
the provider's navigation reference should not be asserted statistically
independent without a separate sensor-provenance demonstration.

The work-area alert correction reads OEM7 observations with a fixed quality
rule, registers their local coordinates to the already-saved source pose at
the first usable fix, and applies a causal position-offset filter. Its code
does not read the evaluation reference during that correction. Its GNSS
measurements may still share upstream information with the reference, which
is a separate dependence question.

More importantly, the saved i2Nav source already fused the **same OEM7 file**
on eight recordings. The alert comparison therefore contrasts an OEM7-aided
source with that source after an additional OEM7 correction, not a GNSS-free
source with a newly globally corrected source. Parking01 and parking02 have
no OEM7 data and remain unchanged. It can illustrate a different correction
policy, but it cannot establish the incremental value of introducing GNSS or
separate source-model drift from GNSS availability. Do not describe this
comparison as independent-sensor corroboration.

## Matched-time comparison

Each stage is evaluated on **the same asynchronous query timestamps and the
intersection of observable samples** within its platform. i2Nav uses the
saved causal outer-test trajectories, three seeds averaged within each of
ten physical recordings, and a declared 100-ms source-processing assumption.
OpenVINS uses the six measured-release-time flight exports. The source-time
stage is an unavailable-at-that-time upper bound, not an operational result.
Both platforms use receiver hold. The table reports the mean of per-recording
or per-flight means. The local error is the one-second relative-displacement
error, which does not disguise delivery effects behind accumulated global
drift.

| Platform | Stage | Mean age (s) | Global position error (m) | Local 1-s error (m) |
| --- | --- | ---: | ---: | ---: |
| i2Nav | Sensor-time upper bound | 0.050 | 2.269 | 0.027 |
| i2Nav | Source ready, 100 ms assumed | 0.150 | 2.299 | 0.034 |
| i2Nav | Receiver, 5 Hz / 50 ms | 0.250 | 2.348 | 0.043 |
| i2Nav | Receiver, 2 Hz / 200 ms | 0.550 | 2.541 | 0.069 |
| EuRoC OpenVINS | Sensor-time upper bound | 0.050 | 7.003 | 0.459 |
| EuRoC OpenVINS | Source ready, measured | 0.096 | 6.992 | 0.477 |
| EuRoC OpenVINS | Receiver, 5 Hz / 50 ms | 0.196 | 6.973 | 0.526 |
| EuRoC OpenVINS | Receiver, 2 Hz / 200 ms | 0.495 | 6.967 | 0.671 |

The i2Nav local error increases on every recording as delivery is degraded.
The OpenVINS local error also increases on every flight. The OpenVINS global
mean is dominated by `V1_03_difficult`: its mean absolute position error
at source readiness is 38.286 m, compared with 0.148 m for `V2_01_easy`.
Holding an older pose can incidentally reduce instantaneous absolute error
on a drifting flight, so the slightly smaller degraded global mean is not
evidence that degraded delivery improves fidelity. The service contracts
must be evaluated on physical, age, and continuity requirements jointly.

These comparisons isolate the change from source readiness to receiver
delivery within each platform. They do not make i2Nav and OpenVINS source
accuracy directly comparable: their state estimators, units of evidence,
flight/route difficulty, and contracts differ. The i2Nav 100-ms processing
delay is a sensitivity setting, whereas the OpenVINS release times were
captured during real-time playback.

## Manuscript implications

- Describe Twin V2 as wheel/IMU learned corrections propagated through a
  GNSS-aided EKF where GNSS exists, and name the two GNSS-free sequences.
- Relabel the work-area alert source comparison as an additional OEM7
  correction policy on a mostly OEM7-aided baseline. A true GNSS-free versus
  GNSS-aided comparison would require re-evaluating the saved model outputs
  with the original EKF's GNSS updates disabled, then applying the declared
  GNSS correction once. This need not retrain the learned motion model.
- State the reference-based initial pose and one-time GNSS origin registration
  explicitly. If a strictly reference-free post-start source is required,
  rerun the three affected sources with origin registration fixed to an
  available initial calibration, then re-evaluate downstream results.
- Present source readiness, delivery, and physical discrepancy separately.
  Use recent-motion errors and service outcomes to explain the effect of
  delivery; do not infer it from pooled global-position error alone.
- Keep the OpenVINS flight-level distribution visible. In particular, do
  not average away the difficult-flight source failure.
