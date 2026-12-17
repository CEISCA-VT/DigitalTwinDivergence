# EuRoC MAV second-platform study

This study tests whether the service-relative fidelity framework applies to an
aerial platform. Its source estimator is trained separately from i2Nav. The
reference policy and six-flight audit are recorded below. The full GPU job has
not been launched.

## Dataset and reference

- Official project: https://projects.asl.ethz.ch/datasets/euroc-mav/
- Official archived release: https://doi.org/10.3929/ethz-b-000690084
- Paper: Burri et al., *The EuRoC micro aerial vehicle datasets*, IJRR 2016,
  https://doi.org/10.1177/0278364915620033.
- ETH states **In Copyright - Non-Commercial Use Permitted**. This repository
  supplies download tools and derived measurements, not a redistribution of
  the raw images or a new license for them. Check the provider's terms before
  redistribution or commercial use.

Use V1_01_easy, V1_02_medium, V1_03_difficult, V2_01_easy, V2_02_medium,
and V2_03_difficult. Machine Hall's external reference is position-only and is
not part of this full-pose protocol. The six flights are repeated indoor flights
in two Vicon rooms, not six independent environments.

Scoring and training targets use the provider's time-aligned full-pose
`mav0/state_groundtruth_estimate0` trajectory. Its metadata identifies it as a
batch solution over Vicon poses and IMU measurements, including time-offset
estimation. The reference and source estimator therefore share an IMU input;
the pose reference is not sensor-independent. This is the standard EuRoC
evaluation stream. The raw `vicon0` poses remain a diagnostic. They are
transformed from the tracked marker frame to the body frame by
`T_RB = T_RS inverse(T_BS)` and are not substituted for the aligned trajectory.
Basalt explains the alignment distinction:
https://github.com/VladyslavUsenko/basalt/blob/master/doc/VioMapping.md.
OpenVINS documents an orientation issue on V1_01_easy:
https://docs.openvins.com/gs-datasets.html#gs-data-euroc.
We retain that flight, report it separately, and export a predeclared ledger
sensitivity omitting its evaluation row. Its raw-relative-motion difference
is below the review threshold, but this does not certify absolute orientation.

The audit checks monotone integer-nanosecond timestamps, finite measurements,
quaternion norms, proper extrinsics, exact stereo overlap, missing images,
sampling intervals, common duration, reference gaps, and raw hashes. Reference
interpolation uses linear position and shortest-path quaternion interpolation
only within supported intervals. Gaps over 30 ms and gross motion
over 15 m/s or 25 rad/s are masked, never filled to improve an estimator score.
The raw-versus-aligned 1-s body-relative comparison records reference
differences; a constant world-frame rotation cancels. Because the raw stream
lacks the provider's time alignment and batch fitting, a large difference is
recorded as a diagnostic rather than a reason to switch reference. For
V1_01_easy, the published orientation warning and a p95 local-motion difference
above half the strictest tolerance (2.5 degrees or 0.10 m) together trigger
`reference_review_required`. Missing images keep a flight at `metadata_only`
until extraction and hash checks finish.

IMU gaps over 20 ms and source-frame gaps over 150 ms invalidate the affected
source state. Every flight needs at least 15 s of common support and 95% aligned
reference support at stereo timestamps. Missing images or a failed audit blocks
full training. The audit does not fit a sensor/reference clock offset using
test trajectory error. Evaluation includes fixed -10/0/+10-ms reference shifts
as sensitivity settings, not a claimed measured uncertainty bound.

## Source model and held-out design

This is a compact stereo/IMU estimator, not a replacement implementation of
OpenVINS or a state-of-the-art visual-inertial SLAM claim. OpenCV rectifies the
calibrated stereo images, estimates metric depth using SGBM, tracks corners by
optical flow, and estimates relative pose with RANSAC PnP and refinement. When
visual estimation fails, the source uses past velocity and integrated gyro.
No loop closure, future-frame smoothing, or reference-based drift reset is used.
Source updates are placed on a nominal 10-Hz grid. A missing stereo pair uses
gyro and the previous velocity, with visual success recorded as false. Thus a
camera omission does not compress the source clock or change the meaning of a
2-Hz or 5-Hz delivery schedule.

A one-layer GRU uses the trailing 20 source samples (2 s) to correct the six
relative-pose increment components. Inputs are dt, stereo translation/rotation
rates, gyro, acceleration, visual success, and inlier fraction. Translation
corrections are bounded to 1 m/s and rotation corrections to 0.5 rad/s per axis.
The correction is composed in the previous body frame. Targets are provider-aligned
relative increments minus the sensor estimate. Reference-derived targets are
read only for fitting and checkpoint validation.

For each outer test flight, the next flight in the fixed ordered list is the
validation flight; the remaining four flights supply training and normalization.
Choose hidden size 32 or 64 and the checkpoint using validation loss only. Fit
both candidates from scratch for each seed 42/1042/2042, with AdamW, 40-epoch
maximum, patience six, and the fixed configuration in `configs/euroc_study.json`.
There are **18 outer-flight/seed tasks and 36 candidate fits**. Each resulting
model uses four fitting flights and one validation flight. This is a source
model LOSO test, not a doubly nested historical-screening bank.

Test inference reads only sensor features and **one declared known initial
body pose** from the aligned reference. It never receives subsequent reference positions, reference errors,
reference-derived velocities, or full-trajectory alignment. An uncorrected
stereo/gyro rollout is exported alongside the learned model. Both are evaluated
with the same availability to isolate the correction's effect. A source may
perform poorly; retain its failures and all six flights rather than selecting
the best test recordings or changing thresholds to improve them.

## Availability, contracts, and replay

State timestamps stay at the image-pair measurement time. A 25-ms declared
capture allowance accounts for image exposure/acquisition availability. A
serial frontend worker takes the larger of its measured processing duration
and a declared 100-ms computation floor. A serial correction worker then adds
measured batch-one inference time. Backlog is retained when the frontend cannot
keep up. These are explicit replay assumptions with measured component costs,
not a measured sensor-to-network deployment. The file records per-state ready
times. An additional 100-ms availability sensitivity shifts the same states
without resetting their measurement age. CPU preprocessing should be run with
one OpenCV thread; training uses the specified CPU thread count. Runtime and
availability can therefore differ across hardware, which is recorded.

Contracts were fixed in the configuration before any held-out training result:

| Pose-monitoring service | Horizon | Position tolerance | Full rotation tolerance | Maximum age |
| --- | ---: | ---: | ---: | ---: |
| Recent motion | 1 s | 0.20 m | 5 degrees | 0.20 s |
| Completed motion segment | 5 s | 0.50 m | 10 degrees | 0.50 s |
| Current global pose | current | 0.50 m | 10 degrees | 0.50 s |

These specify declared spatial, rotational, and temporal monitoring resolution
for the MAV study. They are not derived flight-control safety thresholds.
The required joint satisfaction and observable fraction are both 0.95. Also
report a stricter continuity decision requiring no observable failure episode
longer than 0.5 s. This is an explicit MAV monitoring operating point; it does
not validate the original robot task's numerical requirements. Any later
requirement revision must be declared before the corresponding new test run.

Queries are aligned and seeded asynchronous at 10 Hz after a 3-s warmup plus
the service horizon. Full rotation discrepancy is the SO(3) geodesic angle, not
planar yaw. Local discrepancy compares body-relative 3D motions at two query
times; both endpoint states must meet the age limit. Pose references must be
available at both endpoints. The hold receiver uses the newest arrived source
timestamp. The prediction comparator uses only the latest two source poses to
extrapolate world velocity and body angular rate. Measurement age is unchanged.

Delivery points are full 10 Hz with no added delay, practical 5 Hz/50 ms, and
degraded 2 Hz/200 ms. The full-stream point retains the modeled source delay.
Relative to the older i2Nav protocol, the 3D reference geometry and MAV endpoint
age check require a dedicated evaluator. Unit tests compare sampled holding
against the existing deterministic receiver and verify matching failure-duration
conventions. Missing evidence remains unobservable. All four degraded/ideal pass
patterns are retained, including qualification only at the degraded point.

Seeds are averaged within flight for aggregate satisfaction/observability. The
continuity decision additionally requires every seed to meet the burst limit,
so averaging cannot hide a long seed-specific outage. Report seed-level tables
and per-flight outcomes. Six flights are the statistical units. Timestamps,
seeds, services, and delivery settings do not multiply the independent sample
size. The evaluator reports failure durations as well as aggregate pass fractions.

## Local commands and current smoke

Install `requirements-euroc.txt` in a suitable environment. Do not replace a
working CUDA PyTorch installation unnecessarily. The local preparation used
`.venv/Scripts/python.exe`, an isolated environment with the existing packages
plus OpenCV and PyYAML. The local run completed all six CPU preparations; no
GPU training was executed.

```bash
python -m unittest tests.test_euroc_pipeline -v
python -m scripts.fetch_euroc --catalog results/euroc_preparation/official_archive_catalog.json
python -m scripts.fetch_euroc --flights V2_01_easy --frames 80 --max-download-gb 1.3
python -m DigitalTwin.analysis.euroc_data
python -m DigitalTwin.analysis.euroc_frontend --flights V2_01_easy \
  --smoke-frames 20 --output results/euroc_smoke_prepared
# After full preparation of all six flights:
python -m DigitalTwin.analysis.euroc_train --audit-prepared \
  --output results/euroc_preparation/complete_prepared_bank
python -m DigitalTwin.analysis.euroc_train --dry-run --output results/euroc_design_audit
```

The official room ZIPs contain compressed per-flight ZIPs and duplicate bag
exports. Selective fetching downloads the chosen nested ZIP only and skips the
bags. Fetching even a short sample requires that flight ZIP first. A bounded
HTTP reader checks byte ranges and backs off on rate limits. Raw files use ZIP
CRC checks during extraction and SHA-256 in the dataset audit. Downloads already
cached are reused. Interrupted nested-archive downloads restart that member;
training resume is independently supported at audited task boundaries.

All six full image sets, reference streams, and preparations passed their
respective hashes and quality checks. V2_01_easy has 1,120 prepared 10-Hz
states. V2_03_difficult has 1,921 exact stereo pairs, with 415 unmatched
camera-1 timestamps; 267 of its 1,149 prepared source states use the IMU-only
fallback. Its nominal 10-Hz timeline is preserved. The full flight table and
reference diagnostics are in `docs/euroc_preflight_results.md`. A short smoke
preparation remains incomplete and is refused by the training runner.

## Falcon: stage data and prepare on CPU

The code must first be committed and available on the remote branch. No commit,
push, or Slurm submission is performed by the preparation task itself.

```bash
cd "$HOME/DigitalTwinDivergence"
git pull --ff-only origin main
module load Miniforge3/25.11.0-1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate digitaltwin-a30
python -m pip install 'opencv-python-headless>=4.10,<4.12' 'PyYAML>=6.0'
python -c "import cv2,yaml,numpy,pandas,scipy,torch; print(torch.__version__)"
python -m unittest tests.test_euroc_pipeline -v

# First reproduce the one-flight reference check on a node with network access.
python -m scripts.fetch_euroc --flights V2_01_easy --frames 80 --max-download-gb 1.3
python -m DigitalTwin.analysis.euroc_data --output results/euroc_pilot_audit.json
# Inspect aligned-reference support and raw-versus-aligned diagnostics.

# Download and audit all six flights before training.
python -m scripts.fetch_euroc --catalog results/euroc_archive_catalog.json
python -m scripts.fetch_euroc --full --max-download-gb 1.3 --flights \
  V1_01_easy V1_02_medium V1_03_difficult V2_01_easy V2_02_medium V2_03_difficult
python -m DigitalTwin.analysis.euroc_data --output results/euroc_dataset_audit.json
python -c "import json; a=json.load(open('results/euroc_dataset_audit.json')); assert a['complete'], a"

# Use a CPU allocation for full image preparation, rather than a login node.
srun --account=ceisca-allocation --partition=a30_normal_q \
  --qos=fal_a30_normal_base --nodes=1 --ntasks=1 --cpus-per-task=4 \
  --mem=16G --time=02:00:00 --cpu-bind=none \
  "$HOME/.conda/envs/digitaltwin-a30/bin/python" -m DigitalTwin.analysis.euroc_frontend \
  --flights V1_01_easy V1_02_medium V1_03_difficult V2_01_easy V2_02_medium V2_03_difficult
python -m DigitalTwin.analysis.euroc_train --audit-prepared \
  --output results/euroc_preparation/complete_prepared_bank
python -m DigitalTwin.analysis.euroc_train --dry-run --output results/euroc_design_audit
```

Alternatively transfer `public_datasets/euroc/` with `rsync -avP` from the local
machine after full download, then audit and prepare on Falcon. Do not transfer
the local `.venv`. Default paths are repository-relative and can be overridden.
If a specific allocation does not allow CPU-only work on that partition, use
your available CPU partition for preparation. A failed audit stops before GPU
training; inspect it instead of dropping that flight after seeing test errors.

The six complete preparations can also be transferred directly. This avoids
repeating the image download and CPU frontend on Falcon. Transfer
`results/euroc_prepared_aligned/` together with
`results/euroc_preparation/dataset_audit_aligned_full.json` and
`results/euroc_preparation/complete_prepared_bank/preparation_audit.json`.
These generated inputs are not committed. The preparation manifests retain
the raw-input hashes, and `--audit-prepared` rechecks the prepared artifacts
against the pulled source code before training. Keep the original raw dataset
and archive audit locally for provenance; this transfer does not independently
re-audit the raw images on Falcon.

## Falcon: GPU smoke, full run, monitor, and verify

The remote GPU smoke trains one flight/seed task with its actual four training
flights and one validation flight. It still requires all six prepared flights.
It can be resumed by the full job under the same configuration and source hash.

```bash
SMOKE=1 PYTHON_BIN="$HOME/.conda/envs/digitaltwin-a30/bin/python" \
sbatch --account=ceisca-allocation --partition=a30_normal_q \
  --qos=fal_a30_normal_base --time=01:00:00 scripts/slurm/euroc_loso.sbatch

# After inspecting the smoke outputs, submit the full design.
PYTHON_BIN="$HOME/.conda/envs/digitaltwin-a30/bin/python" \
sbatch --account=ceisca-allocation --partition=a30_normal_q \
  --qos=fal_a30_normal_base scripts/slurm/euroc_loso.sbatch

squeue -j JOBID
tail -f slurm-dt-euroc-loso-JOBID.out
tail -n 80 slurm-dt-euroc-loso-JOBID.err
sacct -j JOBID --format=JobID,State,ExitCode,Elapsed
python -c "import json; a=json.load(open('results/euroc_loso_slurm/full_audit.json')); print(a['verified_tasks'], '/', a['expected_tasks'], a['complete'])"
python -c "import json; print(json.load(open('results/euroc_evidence_slurm/manifest.json'))['status'])"
```

Expected completion: `18 / 18 True`, then `complete`. A successful Slurm exit
after a smoke task does not mean the bank is complete. Resubmitting skips
audited completed tasks and refits interrupted tasks from scratch. Code, study
configuration, prepared-input hashes, device, and software signatures must match
to resume. Freeze these for a bank. Changed preparation or settings require a
new output directory. The full evaluator rechecks every task and refuses partial
banks, altered checkpoints, altered trajectories, and altered prepared inputs.

If only evaluation needs to be rerun, choose a fresh evidence output directory:

```bash
python -m DigitalTwin.analysis.euroc_evaluate \
  --bank results/euroc_loso_slurm --prepared results/euroc_prepared_aligned \
  --output results/euroc_evidence_repeat
```

## Cost and interpretation

The official index totals about 5.22 GB of compressed flight ZIP data for all
six sequences, rather than downloading both full room bundles and their bags.
Allow approximately 16 GB for cached ZIPs, extracted images, preparations,
and results, with additional temporary headroom. The pilot archive is 0.883 GB.
The full six-flight CPU preparation completed locally in roughly 12 minutes,
depending on hardware and file-system speed. Per-flight p95 frontend execution
was approximately 88-102 ms on the local Windows CPU with OpenCV 4.11. Falcon
timings will differ and are recorded in each preparation manifest.

No training runtime has been measured. For budgeting allow roughly 0.5-3 GPU
hours for the compact 36-fit design, with an eight-hour Slurm limit. Re-estimate
from the first GPU smoke task, including early stopping and inference, before
promising a completion time. This is much smaller than training the 120-pipeline
i2Nav environment-exclusion bank, but a precise comparison is not measured.

The eventual results can support a second-platform test of 3D service contracts,
receiver reconstruction, timing, prediction, and paired delivery recovery, with
a separately trained source. They cannot establish unseen-platform transfer of
i2Nav weights, flight safety, success of the robot work-area task, six independent
environments, arbitrary wireless-network generality, or historical-screening
transfer: no EuRoC screening bank is fitted here. The full-flight audits and GPU
smoke must establish source usability before promising a positive result.
