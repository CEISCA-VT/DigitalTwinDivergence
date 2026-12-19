# Second-platform decision

## Recommendation

Retain UGV01 as the second-platform position-only delivery demonstration. Add
the synchronization-sensitivity evidence rather than replacing it with an
unvalidated TerraSentia estimator. This answers part of the reviewers' breadth
concern but does not establish the complete work-area alert protocol on another
robot. The remaining reference-accuracy question cannot be closed from the
existing exports alone.

The actual reviews ask for broader source/platform evidence and suggest a second
robot at comparable scale. They do not explicitly require TerraSentia, training
another GRU, or repeating the complete nested protocol on UGV01. The associate
editor's broader generality concern should not be described as fully answered by
the existence of three UGV01 recordings.

## Experiments completed

### UGV01

`python -m scripts.revision_ugv01_robustness`

Output: `results/revision_ugv01_robustness/`.

The experiment evaluates all four position-only services on all three recordings
at 1 Hz / 200 ms and 2 Hz / 0 ms. For each recording it tests 41 clock shifts
spanning the reported synchronization uncertainty: +/-0.225, +/-0.375, and
+/-0.525 s. The query interval is common across offsets. Relative displacement
uses the exact requested horizon rather than rounding it to a count of native
samples. Gaps above 0.75 s remain unobservable. Original UGV01 requirements are
retained: satisfaction 0.80 and observable fraction 0.80, not the primary
i2Nav observable requirement of 0.95.

With the recorded positions and no added reference-position error, **all 12
ledger categories remain unchanged** throughout the sampled clock-offset range:
five already qualified, three delivery-remediable, four persistent. This agrees
with the original ledger despite the exact-horizon and common-interval checks.
This is a sampled sensitivity result, not a continuous-offset proof.

Run 1 is the asset-calibration recording. Excluding it leaves eight cases on two
evaluation recordings: three already qualified, one delivery-remediable, and four
persistent. Those categories also remain unchanged over their sampled clock
uncertainties. The baseline estimator had previously been preferred after
examining transfer results, so these are not prospectively blinded model-selection
results.

The spatial sensitivity separately assumes per-position reference-error bounds
of 0, 0.02, 0.05, and 0.10 m. Triangle inequalities widen global discrepancy by
one bound and relative displacement discrepancy by twice the bound. The numbers
of categorically stable cases are respectively 12, 10, 6, and 4 out of 12.
These bounds are assumptions, not measured camera accuracy. At 0.02 m, run 2's
local-1-s and local-5-s categories become uncertain. This prevents treating tiny
stationary jitter or camera reprojection error as a demonstrated dynamic position
accuracy in metres.

The two evaluation recordings are sampled at approximately 2 Hz, and synchronization
uncertainty is several tenths of a second. This is appropriate for examining the
existing low-rate position ledger, not for demonstrating 100-ms alert timing.

### TerraSentia

`python -m scripts.revision_second_platform_resolution`

Output: `results/revision_second_platform_resolution/`.

Five local recordings were checked against the provider's calibration and list of
reliable RTK recordings. The motor-speed magnitude is consistent with metres per
second: median motor/GNSS speed ratios while moving range from 0.975 to 1.058.
No fitted unit conversion was introduced.

IMU header clocks have substantial offsets from bag receipt clocks, but their
elapsed durations agree closely. Gyro integration therefore uses native sensor
time differences and publishes accumulated angles only when packets have arrived.
It does not mix absolute sensor timestamps with the GNSS/bag clock.

The published IMU-to-camera rotation and optical-to-forward/left/up conversion
give the vertical angular-velocity projection
`[-0.044899, -0.045603, 0.997950]`. Thus raw z is an approximation. The camera-to-body
conversion assumes the documented forward-looking optical geometry. Because the
complete robot-frame convention is not independently confirmed, mounted and raw
variants are both reported rather than silently replacing one with the other.

Four fixed source variants were evaluated, with no test-result winner selection:

- Native-rate raw-z gyro integration with motor speed.
- Native-rate mounting-compensated gyro integration with motor speed.
- IMU attitude changes with motor speed.
- Differential-wheel yaw with the documented 0.26-m track width.

Every variant uses a proper rigid rotation and one position anchor calculated
from GNSS fixes received during the first 30 s. No scale adjustment is fitted.
GNSS after that prefix does not update the source. Scoring starts at 40 s plus
the service horizon and includes 100-ms processing with asynchronous queries.
These are deterministic source trials, not additional model-seed replicates or
an untouched-whole-recording transfer experiment.

None of the four variants provides strong performance across all five recordings.
Mounting-compensated gyro position RMSE ranges from 15.1 to 45.1 m. IMU-attitude
propagation ranges from 2.6 to 51.2 m and supports the local-1-s contract on only
one recording under ideal/practical delivery. No variant qualifies the global,
local-5-s, or local-10-s contracts on any recording. The mounted-gyro variant
qualifies no cases. Correcting clock usage and mounting rotation therefore does
not by itself solve source adequacy. Poor performance does not prove the dataset
is corrupt or that every remaining error is an adapter bug.

The provider describes the EKF pose as a fused estimate. Using it as the source
and comparing against GNSS that may already contribute to that EKF would not
establish independent source accuracy. It could test delivery effects, but would
answer a narrower question and should not be used to disguise this trial's
failure. Training a new GRU before resolving the measurement model is not the
recommended next step.

## How to close the remaining gap

For the current revision, use UGV01's position-only result and report both its
clock robustness and the calibration/evaluation split. Avoid describing it as
the same-scale reproduction of the full i2Nav study.

To make the second-platform evidence substantially stronger, independently
validate UGV01 reference position accuracy against surveyed positions at rover-tag
height, then use an untouched recording with an explicit camera/telemetry sync
event. Reprocessing existing videos may improve sampling density, but cannot
create an absent sync event or independent accuracy measurement.

For a TerraSentia expansion instead, the next missing information is the robot
driver's IMU frame/attitude convention and EKF frame/fusion configuration. The
provider's open coordinate-frame issue does not supply that answer. Published
message definitions and calibration alone do not justify an arbitrary sign,
axis, or scale correction selected by held-out position error.

## Sources and verification

- [Dataset provider README](https://github.com/jrcuaranv/terrasentia-dataset)
- [Published sensor calibration](https://github.com/jrcuaranv/terrasentia-dataset/blob/main/sensor_parameters.txt)
- [Provider's reliable RTK list](https://github.com/jrcuaranv/terrasentia-dataset/blob/main/RTK_data_sequences.txt)
- [Open coordinate-frame question](https://github.com/jrcuaranv/terrasentia-dataset/issues/3)

The combined focused suite passes 32 tests. New tests cover prefix-only frame
registration, mounting-rotation validity, native-clock integration, reference
gaps, and spatial-error envelopes. Both experiments preserve input hashes and
their protocols. No manuscript text or existing experiment outputs were changed.
