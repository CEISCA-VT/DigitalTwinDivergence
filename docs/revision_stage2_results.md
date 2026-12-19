# Revision experiments: task, estimator, platform, screening and network

This file records the initial stage-two analyses. Later Falcon environment
holdout and six-flight OpenVINS runs are complete. Their current status and
results are in `docs/revision_evidence_freeze.md`; the remaining-work list
below is historical, not the current execution checklist.

## Completed work

The manuscript has not been edited. The new experiments operate on the saved
past-only outer-test trajectories, actual GNSS files and the existing UGV01
reference package. Source trajectories are hash-checked before evaluation.
Three model seeds are combined within a recording. Stream-pair network results
must be treated as five paired workloads, not ten independent network trials.

### Work-area alert contract

`results/revision_task_validation_final/task_specification.json` records the task
settings. The use case reports entry into restricted work-area half-planes.
Map boundaries are fixed offsets from the initial pose, rather than locations
chosen to make the estimator perform well.

The declared operating envelope is a maximum speed of 3 m/s, a 3.5-m spatial
buffer and a one-second alert deadline. Reserving one second of travel leaves a
0.5-m position-error budget. Reserving 0.1 s for actuation and 0.1 s for queries
leaves a 0.8-s measurement-age budget. The asynchronous clock can have gaps up to
0.2 s, so its age budget is reduced to 0.7 s. The recorded reference motions do
not exceed the declared speed envelope in this evaluation.

This is a conservative budget allocation, not a claim that these are the unique
or largest permissible thresholds. The monitoring study requires 95% joint
satisfaction and no failure episode longer than one second. Those are declared
task requirements rather than a safety standard. Aggregate satisfaction and a
burst limit do not establish continuous safety.

The task compares direct boundary alerts with buffered alerts. Buffered alerts
trigger when a position compatible with the declared error and movement budgets
could have entered the restricted half-plane. They can alert early. Reports
include missed entry deadlines and false-alert fractions, so early alerts are
not counted as an unqualified improvement. Crossing times are interpolated
between reference samples. Events without a complete deadline window are censored.

For asynchronous queries, 100-ms processing delay and practical delivery, the
gated OEM7 source produces descriptive pooled missed-entry fractions of about
15.7% with direct alerts and 9.0% with buffered alerts. These are replay outcomes
across virtual boundaries, not independent field trials. Results retain their
per-recording, seed and boundary identities in `alert_events_per_run.csv`.

Only one of ten recordings qualifies under the full task contract at ideal
delivery with asynchronous queries and 100-ms processing delay; none qualify at
the practical point. This strict task is therefore not supported reliably by
the present sources. It must not be presented as successful safety validation.

### Actual GNSS correction

The position-offset filter uses actual GNSS measurements, with no post-initial
reference positions as correction inputs. Coordinates are registered to the
source estimate at the first usable fix, or to the initial pose when an initial
fix is available. GNSS updates remain causal. Heading is not corrected.

Three result sets preserve the investigation:

- `results/revision_task_validation`: F9P, without innovation gating.
- `results/revision_task_validation_oem7`: OEM7, without innovation gating.
- `results/revision_task_validation_final`: OEM7 with a fixed 99% two-dimensional
  chi-square innovation gate (9.21034), plus the final event-censoring correction.

An intermediate gated run is under `results/revision_task_validation_oem7_gated`.
Use the final directory for application event results. The ungated and F9P runs
are preserved to avoid hiding failed correction attempts.

Quality-qualified GNSS updates are available for eight recordings. Parking01
and parking02 have no GNSS files and retain their original source trajectories.
They are controls, not independent corrected-estimator evidence.

The gated correction reduces mean seed-level position RMSE on building00 from
1.97 to 1.61 m and parking00 from 2.06 to 0.95 m. It worsens building01 from
3.19 to 4.43 m. Other changes are mixed or small. This filter is an additional
source variant, not an established uniformly stronger estimator. Measurement
files are distinct, but statistical independence from the navigation reference
has not been established.

### UGV01 audit

All three aligned exports have monotone timestamps. The reported synchronization
uncertainties are 0.225, 0.375 and 0.525 s. The two holdout exports have median
sample intervals close to 0.495 s. They cannot independently establish precise
100-ms alert timing.

The camera calibration reports 0.647 pixels RMS reprojection error. Stationary
reference jitter is available, but neither value establishes absolute dynamic
position accuracy in metres. The documentation also says that the deterministic
baseline was preferred after observing worse fitted-model transfer on the holdouts.
These exports should not be described as a blindly selected estimator comparison.

Reference-shift sensitivity has been computed at zero and plus/minus each run's
reported synchronization uncertainty. For example, run 1's 0.10-m physical pass
fraction varies from about 0.439 to 0.561. The package remains useful for bounded
position sensitivity, with calibration and evaluation roles stated explicitly.
It does not currently settle the second-platform alert-validation request.

### Missing evidence and infeasibility

For N queries, m seeds and minimum observable fraction gamma, at least
ceil(gamma N) observations per seed must remain. If the saved optimistic per-query
pass counts sum to B, a conservative satisfaction upper bound allowing missing
queries is min(1, B / (m ceil(gamma N))). This remains valid when seeds have
different missing-query masks. It can be loose because it permits all removed
queries to be failures.

For the global service, the old 1.5-s state-age cap does not remove any passing
candidates because freshness already limits passing states to one second. Under
the saved query clock, latency and held-state assumptions, allowing 5% missing
evidence reduces the buffered-centered infeasibility count from six to five.
The past-only count remains five. The old six-case count must not be claimed for
the more permissive contract.

This audit does not remove the previous-endpoint age cap from local-service
bounds or extend the result to receiver prediction. Those claims still require
their explicit schedule-class assumptions.

### Screening comparisons and solver runtimes

`results/revision_screening_comparisons/risk_acceptance.png` shows achieved
acceptance against risk for buffered and past-only predictions. Every plotted
cutoff is selected from development scores, with tied scores retained. The
evaluation scans development acceptance targets from 2% to 90%, then displays
achieved test acceptance. These remain distinct quantities.

Paired comparisons choose the comparator point nearest in attained acceptance,
without selecting by observed risk. Exact matching is reported when possible;
otherwise the gap is retained. At the surface's past-only 25%-request point,
both the surface and logistic comparator accept 21%. The surface-minus-logistic
risk difference is +3.57 percentage points, with a paired 95% interval of
-2.44 to +11.69 points. For buffered estimates, acceptance is 19.5% versus
20.125%, and the difference is +6.25 points with interval -0.56 to +11.72.
These comparisons do not establish surface superiority.

Saved solver runtimes are summarized in `existing_solver_runtimes.csv`; no timing
is invented for cases rejected by the bound before solving. For past-only joint
local-service cases, timed solves have a median of about 0.261 s, with a maximum
of about 60 s under the recorded refinement limit.

Strict environment holdout is not computed from existing predictions: the
upstream banks exclude at most two recordings, whereas building, parking and
street each contain three. Relabeling the existing folds would leave training
exposure to the test environment. A valid version requires new upstream training.

### Shared-link online policies

Use `results/revision_shared_link_hold_matched`. The earlier
`results/revision_shared_link` directory is a preliminary run whose trigger
assumed prediction while evaluation held the state; it is superseded.

The final simulation places two twin streams on one 1-Mbit/s FIFO link, with
256-byte twin packets, a 32-KiB queue and 1200-byte background packets. Background
load alternates between 70% and 110% of capacity. Twin packets also encounter
jitter and Gilbert-Elliott burst loss. This is an event-based simulation, not a
measured wireless experiment.

Fixed 1/5/10-Hz policies, a 0.3-s age trigger and a held-state error trigger use the
same payload and network configuration. The error trigger compares the current
source estimate with the acknowledged held receiver state, without reference
access. Acknowledgements are assumed instantaneous. The original fixed trigger
parameters are not tuned to held-out qualification labels.

For local-1-s motion without background traffic, fixed 5 Hz, fixed 10 Hz and the
error-triggered policy qualify all ten recordings. Under the selected bursty
contention load, none qualify. Mean joint satisfaction is about 0.485 at fixed
5 Hz, 0.429 at fixed 10 Hz and 0.426 with the error trigger. More transmissions
can therefore worsen outcomes through queueing in this simulation.

This load is useful as a stress case, but a load sweep is needed before presenting
it as the main networking result. The old MILP has a fixed-latency model, so its
costs must not be directly compared with these contended-network policies as if
they solved the same problem.

## Reproduction and remaining work

```powershell
python -m unittest tests.test_revision_task_validation tests.test_revision_shared_link tests.test_revision_application_timing -v
python -m DigitalTwin.analysis.revision_task_validation --gnss-device OEM7 --innovation-gate 9.21034037197618 --output results/revision_task_validation_repeat
python -m scripts.revision_screening_comparisons
python -m DigitalTwin.analysis.revision_shared_link --output results/revision_shared_link_repeat
```

Sixteen focused tests pass. They cover task derivation, GNSS causality and outlier
rejection, observation-relaxed bounds, deadline censoring, receiver causality,
baseline replay, query phase and network policy consistency.

Before revising the manuscript's claims, the remaining substantive work is:

1. Confirm the intended application's actual operating requirements. The present
   monitoring envelope is explicit and mathematically consistent, but declared.
2. Decide how to obtain a dependable global source where GNSS is absent or poor.
3. Establish UGV01's usable accuracy and synchronization envelope, or select a
   different second platform for the alert task.
4. Train genuinely environment-excluded source banks for environment holdout.
5. Sweep shared-link loads and trigger parameters selected on development data,
   and compare online policies with an offline benchmark under a common model.

The first experiments expose real changes needed in the paper. They should not
be described as having resolved every reviewer concern already.
