# EuRoC reference and preparation audit

The six EuRoC Vicon-room flights are fully downloaded, audited, and prepared on
a regular 10-Hz source timeline. The complete dataset audit is
`results/euroc_preparation/dataset_audit_aligned_full.json`; the prepared
inputs are under `results/euroc_prepared_aligned/`. These generated files are
ignored by Git. No model training, GPU allocation, or Slurm job was run.
`manuscript/main.tex` was not edited.

## Reference decision

Training targets, the one initial body pose, and evaluation use the provider's
`state_groundtruth_estimate0` full-pose trajectory. Its own metadata says this
is a Vicon/IMU batch estimate with time-offset estimation. It shares an IMU
input with the source estimator, which must be stated when reporting results.
The provider-aligned stream is the established EuRoC evaluation reference.
Basalt explicitly distinguishes its aligned CSV from raw mocap messages:
https://github.com/VladyslavUsenko/basalt/blob/master/doc/VioMapping.md.

Raw `vicon0` is retained as a diagnostic. Its marker-frame poses are converted
to the body frame with the published extrinsic, and 1-s body-relative motions
are compared without fitting a time offset to test errors. The raw and aligned
streams can differ because of timing and batch processing. The comparison is
not an independent accuracy bound on the aligned reference. The provider
notes that Vicon synchronization is limited by separate recording systems:
https://projects.asl.ethz.ch/datasets/euroc-mav/.

OpenVINS reports an orientation issue with the provider reference on
V1_01_easy: https://docs.openvins.com/gs-datasets.html. This flight's
raw-versus-aligned 1-s difference is below the fixed review threshold, so it
remains in the six-flight bank. Its evaluation row will be reported separately,
and the evaluator exports a ledger omitting that row as a sensitivity check.
That check does not remove the flight from other folds' training data or prove
the absolute orientation is correct.

## Flight-level audit

All six archives came from the official ETH Research Collection DOI
https://doi.org/10.3929/ethz-b-000690084. The provider rights statement is
"In Copyright - Non-Commercial Use Permitted." The extraction skips duplicate
ROS bags. The audit records SHA-256 for every extracted input file, exact
stereo timestamp matches, calibration, finite values, reference gaps, and
usable intervals. No Machine Hall flight is treated as a full-pose flight.

| Flight | Common seconds | Aligned reference support at stereo times | Exact stereo pairs | Unmatched camera timestamps | 10-Hz prepared states | IMU-only states |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V1_01_easy | 143.6 | 98.59% | 2,912 | 0 | 1,436 | 0 |
| V1_02_medium | 83.5 | 97.72% | 1,710 | 1 | 836 | 0 |
| V1_03_difficult | 104.7 | 97.44% | 2,149 | 0 | 1,047 | 0 |
| V2_01_easy | 112.0 | 98.25% | 2,280 | 0 | 1,120 | 0 |
| V2_02_medium | 115.4 | 98.34% | 2,348 | 0 | 1,155 | 0 |
| V2_03_difficult | 114.8 | 98.39% | 1,921 | 416 | 1,149 | 267 |

V2_03_difficult has 415 camera-1 timestamps without a camera-0 partner and one
camera-0 timestamp without a camera-1 partner. The nominal source clock is
retained. At 267 source ticks no stereo pair exists, so the source uses IMU
rotation and past velocity and records visual success as false. Its sensor
validity remains 1.0 because the IMU supports these fallback states. The
missing visual data is not filled with a reference pose. Across the six
flights, the aligned reference has no gap over the fixed 30-ms threshold in
its usable intervals. The 10-Hz prepared timestamps have 0.1-s spacing.

Raw-versus-aligned p95 1-s rotation differences by flight are 1.18, 1.40,
5.58, 8.10, 16.74, and 17.21 degrees in the table's order. These values
describe disagreement between two reference products, not estimator error or
measurement uncertainty. The same aligned reference policy applies to every
flight. Reference shifts of -10, 0, and +10 ms remain a predeclared evaluation
sensitivity, not fitted offsets.

## Preparation and next gate

The six-flight completion audit is
`results/euroc_preparation/complete_prepared_bank/preparation_audit.json`.
Each flight's `preparation.json` contains its audit, code hashes, artifact
hashes, runtime environment, frame count, visual success, and IMU fallback
count. `validate_prepared` accepted all six under the current code. The
motion features use only stereo and IMU samples after cropping to common
reference support; reference-derived increment targets are read by training
only on fitting/validation flights.
The single declared initial reference pose initializes a held-out rollout.

Twenty-two focused unit tests pass, including split exclusion, frame and gap
checks, no future IMU or GRU input, 10-Hz missing-pair handling, receiver
replay equivalence, and refusal of partial banks. The 18-task/36-fit design
dry run, six-flight preparation audit, and Slurm Bash syntax check pass. The
next step is one GPU task using
four fitting flights and one validation flight, followed by its task audit.
Only then should the complete 18-task bank be submitted. No qualification or
delivery-remediability result exists for EuRoC yet.

The eventual results can test whether the same fidelity framework evaluates
service contracts and delivery recovery on an aerial platform with a separately
trained source estimator. They cannot establish transfer of i2Nav weights,
flight safety, or generality to arbitrary MAVs and networks.
