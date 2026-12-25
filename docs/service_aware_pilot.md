# Exploratory online service-aware update pilot

## Decision

**No-go for adding an online policy contribution to the main paper.** None of
the declared adaptive candidates passed development selection. Both methods
fell back to periodic transmission in all ten folds at both budgets. Their
selected outer-test results are identical by construction, not evidence of
equivalence of unrestricted service-aware and error-aware scheduling.

No manuscript was edited. Do not claim a new policy advantage or general
impossibility from this result. The stopping rule prohibits test-driven
retuning to find a favorable trigger.

## Fixed protocol

`configs/service_aware_pilot.json` was written before replay. It specifies
the unchanged event criteria, complete evidence, buffered held receiver,
100-ms assumed source availability, fixed lossless 50/200-ms network delay,
2/5 sends per one-second frame and one candidate grid. Final partial frames
use common periodic slots. The scheduled session duration is a declared
input. The common 300-packet initialization prefix is excluded from cost.
Every packet serves all ten declared half-plane boundaries together.

Periodic sends uniformly; error triggering uses first-order source divergence
and a heartbeat; service triggering compares predicted boundary-warning
decisions with a shadow held receiver using own sent states and known delay.
Constant-velocity predictions use only the latest released source state.
There is no calibrated uncertainty estimate, oracle arrival feedback,
physical-reference input or future sample input to the scheduler. Boundaries
are declared from the same known initial pose used in the original task.
The existing source initialization and GNSS registration assumptions remain.

The audited 300-trajectory nested bank supplies nine development recordings
and one test recording for each fold, with three seeds. Training, validation,
normalization and checkpoint selection exclude the test recording; the
scored development target is also excluded from its source pipeline. Policy
selection uses only development labels at 50-ms network delay, and parameters
are frozen before loading the outer-test trajectories. The same selections
are used at 200 ms. All adaptive candidates that increase any development
recording's unnecessary-warning rate are rejected. Otherwise selection
minimizes the recording-mean late/absent fraction, then unnecessary-warning
rate, then fixed candidate order. Failure selects the periodic fallback.

The prospective research-value criterion was a >=5 percentage-point mean
late/absent reduction against both baselines at 2 Hz under both delays,
without increasing mean unnecessary warnings, introducing warnings on
periodic-clean recordings, or losing strict passes. This is a pilot decision
threshold, not an industry standard. It was not reached.

## Outer-test results

All three selected policies give the same following results because all
adaptive selections fall back to periodic:

| Budget | Added delay | Pass / 10 | Mean late/absent fraction | Late | Absent | Unnecessary queries | Mean post-prefix sends |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 Hz | 50 ms | 4 | 6.12% | 62 | 7 | 11400 | 2585.7 |
| 2 Hz | 200 ms | 1 | 5.41% | 53 | 7 | 12754 | 2585.7 |
| 5 Hz | 50 ms | 5 | 9.25% | 105 | 8 | 10411 | 6464.0 |
| 5 Hz | 200 ms | 4 | 6.74% | 69 | 7 | 11365 | 6464.0 |

Fractions average seeds within each recording, then recordings equally.
Passes require all three seeds. Counts sum repeated seed/boundary
observations and are not independent trials. Actual sends match exactly per
recording/seed/network, not only on average. Paired differences and bootstrap
intervals for selected policies are zero due to fallback, not a precise
population-wide inference about alternative adaptive methods.

## Why selection failed

Saved development-only diagnostics show that every service candidate worsens
unnecessary-warning rate on at least four development recordings in every
fold/budget. At 2 Hz, the 0.9-s lookahead reduces mean late/absent fraction
by 0.74-1.81 percentage points across folds, but increases mean unnecessary
rate by 0.11-0.16 points. At 5 Hz, the corresponding ranges are 1.50-3.71
points improved and 0.03-0.06 points worse. These are overlapping development
fold descriptions, not held-out candidate performance or confidence intervals.
Even the mean warning rate increases, so failure is not solely due to the
stricter per-recording guardrail. Improvements also fall short of the 5-point
pilot target. Adaptive error-trigger candidates fail the guardrail too.

The required exact quotas also cause substantial forced sending. Across
development service candidates, about 70% of sends at 2 Hz and 78% at 5 Hz
are budget-completion sends. This is a limitation of this particular compact
pilot, not evidence against all causal service-aware policies. Moving updates
changes the age-expanded warning reach, trading deadline misses against
unnecessary warnings; source bias remains unobserved by the sender.

## Verification and reproduction

```
.venv/Scripts/python.exe -m pip install -r requirements-service-pilot.txt
.venv/Scripts/python.exe -m unittest tests.test_service_aware_pilot -v
.venv/Scripts/python.exe -m scripts.service_aware_pilot --output results/service_aware_pilot_repeat
.venv/Scripts/python.exe -m scripts.audit_service_aware_pilot --output results/service_aware_pilot_repeat
.venv/Scripts/python.exe -m scripts.freeze_service_aware_pilot --verify-only
```

The fresh-output runner needs all saved nested trajectories. The audit verifies
input hashes, split exclusions, all 40 development selections, exact counts,
seed aggregation, and 40 matched periodic recording/network/budget controls
against the separately frozen experiment. The original run is at
`results/service_aware_pilot_final/`: 7380 per-seed rows, 2460 aggregate rows.
Four unit tests cover causality/reference exclusion, quota equality,
periodic replay equivalence and selection input/guardrail checks.
The compact `evidence/service_aware_pilot_snapshot/` is saved in Git and can
be verified without the raw trajectories. Re-freezing a fresh run requires
the raw banks:

```
python -m scripts.freeze_service_aware_pilot --source results/service_aware_pilot_repeat --output evidence/service_aware_pilot_repeat
```

## Literature and scope

The comparator adapts the dead-reckoning trigger described by Kenny et al.
(ISSC 2006): https://mural.maynoothuniversity.ie/id/eprint/1348/ .
Spatial-urgency prediction scheduling already exists (Kim et al., TII 2026,
doi:10.1109/TII.2026.3698880), as do budgeted fidelity-aware synchronization
(Li et al., TMC 2025, doi:10.1109/TMC.2024.3455357) and AoII-aware task/data
scheduling (Li et al., IoTJ 2024, doi:10.1109/JIOT.2023.3295183).
This pilot neither reproduces those full methods nor establishes novelty
over them. Keep it as exploratory supporting evidence rather than expanding
the current fidelity-assessment paper around an unproven scheduler.
