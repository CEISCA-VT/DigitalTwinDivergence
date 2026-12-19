# Revision execution results

Status update: the 120-pipeline environment-excluded Falcon bank and its
screening evidence are now complete. See `docs/revision_evidence_freeze.md`
for verified counts and the harder environment-transfer result. The pilot
and submission instructions below document the earlier execution stage.

The manuscript has not been changed. These experiments extend the agreed
application, timing, source-model, network, and evaluation revision direction.
The numerical task settings remain declared working requirements, not values
derived from an external safety standard.

## Completed analyses

### Online policies versus a matched offline planner

`results/revision_matched_planner_policies_v2/` contains a new comparison at
100-ms source-processing delay using the original three local-motion contracts.
Age-triggered and source-displacement-triggered policy parameters are selected
on the nine development recordings and frozen for the outer test recording.
Neither online policy reads physical-reference errors. One schedule is shared
across the three source seeds. The displacement trigger observes the maximum
source displacement across that ensemble, so this is an ensemble-control
comparison rather than three independent deployed controllers.

Both online families qualify on eight of ten recordings. The offline block-rate
planner is optimal and qualifies on those same eight. Its median transmission
reduction is 43.7% relative to the age policy and 70.4% relative to the
displacement policy, calculated only on the eight common qualifying recordings.
The remaining two recordings are infeasible within the tested block-rate family.
This does not establish infeasibility for arbitrary schedules. Optimality applies
to the block-rate family, and the offline planner uses reference-informed pass
counts. This comparison is not an evaluation of the stricter work-area task.

### Shared-link load sweep

`results/revision_network_load_sweep_async/` evaluates nine fixed policy variants
at five background-load levels, using five fixed recording pairs and three
source/network seeds. Policies share an exogenous burst-loss channel and common
random-number streams. Packet arrivals are evaluated at both aligned and
asynchronous query times. This is a stochastic link simulation, not a new
physical wireless measurement.

At asynchronous queries, local-1-s qualification under fixed 10-Hz transmission
is 2/10 at zero background load, 1/10 at 0.6 load, and 0/10 at 0.85 load.
Fixed 5-Hz transmission gives 2/10, 2/10, and 0/10 respectively. At 0.85 load,
mean joint satisfaction is 0.444 for fixed 10 Hz versus 0.542 for fixed 5 Hz.
The result shows that sending more frequently need not improve delivered
information under contention. Low-load aligned-clock results are much stronger
than asynchronous-clock results, so those two query models must not be pooled
or presented as interchangeable. The figure in this directory uses asynchronous
queries. The earlier aligned-only sweep is retained, not the final timing result.

### Source-model and reference audit

`results/revision_source_platform_audit/` confirms that the saved Twin V2
evaluation already includes robust GNSS updates where measurements are available.
It should not be described as purely dead reckoning. The comparison with a
sensor-only rollout retains the learned velocity corrections and initial pose
but removes subsequent position updates. Mean recording-level position RMSE is
2.76 m for the saved source versus 12.28 m for that rollout. Under asynchronous
queries and 100-ms processing, five saved-source recordings satisfy the original
global contract under ideal delivery, compared with none for the sensor-only
rollout. This is a rollout comparison, not a separately retrained estimator.

The UGV01 audit does not support treating its synchronization uncertainty as
negligible for a one-second alert deadline. Its existing position-only study
should remain distinct from a fully validated alert-timing experiment.

### Feasibility with missing evidence and explicit timing

`results/revision_global_feasibility/` recomputes optimistic global bounds using
all source states available under the stated processing, network, and age limits.
It allows each seed to omit up to 5% of queries and relaxes consistency between
source choices at different queries. Thus the bound remains optimistic despite
the observability requirement. See `revision_feasibility_scope.md` for the proof.

At asynchronous queries with 100-ms processing and 50-ms added network delay,
the bound rules out the original global contract for five recordings and the
strict work-area position-and-age contract for all ten. This applies to the
saved sources and held-state receiver. Receiver prediction or a different source
model is outside this bound. The task therefore exposes a real source/timing
challenge rather than providing an automatically successful application demo.

### Second-platform investigation

`results/revision_terrasentia_reference_audit/` identifies separate GNSS exports
for five TerraSentia recordings and verifies stream hashes. Reported horizontal
precision is approximately 1.4--2.8 cm, with maximum retained gaps below 0.24 s.
These are provider-reported precision values, not an independent accuracy audit.
IMU header times disagree substantially with bag times, requiring explicit clock
handling.

`results/revision_terrasentia_position_trial_final/` runs a causal position-only
trial with last-arrived motor/IMU packets and four-to-one recording calibration.
Neither nominal nor calibrated propagation supports the requested services.
Position RMSE is approximately 44--82 m nominally and 64--85 m after calibration.
The motor-speed and yaw conventions need verification before this can be used
as positive second-platform evidence. The failed trial is retained rather than
selecting favorable recordings or silently replacing its results.

## Environment-excluded training

`DigitalTwin.analysis.run_environment_holdout` prepares 120 two-stage training
pipelines: four held-out environment groups, ten target recordings, three seeds.
For every pipeline, the entire outer environment is excluded from training,
normalization, validation, and checkpoint selection. Development trajectories
also exclude their own target recording. The evaluator refuses partial banks.

A single local GPU pilot has passed its split, trajectory-hash, no-lookahead,
and independent replay audits: 1/120 pipelines is verified. All three building
recordings were excluded from fitting and validation for the building00 test.
The resulting V2 trajectory has position ATE 1.96 m and heading MAE 1.08 degrees.
This single pilot is not an environment-transfer performance estimate. Both
training subprocesses returned nonzero after writing complete outputs on Windows.
Resuming verified those outputs and completed the audit without retraining.
The shutdown failure remains undiagnosed and must be monitored on the full run.
The full bank was subsequently completed on Falcon and imported as
`results/environment_holdout_causal_slurm/full_audit.json` and
`results/environment_holdout_evidence/`. The original submission command was:

```bash
PYTHON_BIN="$HOME/.conda/envs/digitaltwin-a30/bin/python" \
sbatch --account=ceisca-allocation --partition=a30_normal_q \
  --qos=fal_a30_normal_base scripts/slurm/environment_holdout.sbatch
```

The Slurm script uses a separate output root and runs the held-out evaluator only
after all 120 pipelines pass their audits. Local and remote configurations have
different absolute paths and should not share a partially completed output root.

## Verification and next decisions

The focused unit suite passes 27 tests covering exclusion splits, causal inputs,
receiver timing, shared-link replay, policy transmission counts, optimistic
bounds, and TerraSentia sample holding. Complete outputs have manifests and
per-recording tables. Prototype outputs are retained but superseded by the paths
listed above.

The environment-excluded bank is complete, and a separate six-flight OpenVINS
source now supplies causal second-platform evidence. The work-area task still
shows substantial failures under its declared requirements. Those requirements
should not be loosened after seeing failures merely to obtain a positive
result. None of these findings requires changing the GRU architecture.
