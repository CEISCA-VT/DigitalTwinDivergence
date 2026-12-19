# First experiments for the journal resubmission

## Reproduction

From the repository root:

```powershell
python -m unittest tests.test_revision_application_timing -v
python -m scripts.benchmark_revision_inference
python -m DigitalTwin.analysis.revision_application_timing
python -m scripts.summarize_revision_first_experiments
```

The replay uses the 30 outer-test trajectories from
`results/doubly_nested_causal_loso_slurm/merged_manifest.json`. Each input is
checked against its recorded SHA-256 hash before use. No training occurs.
The three seeds are averaged within each physical recording before reporting
sequence-level qualification. This run does not refit the held-out screening
methods or their acceptance cutoffs.

The output directory is `results/revision_application_timing`. Completed output
directories are preserved. Use `--output` to select a fresh directory for a repeat
run. The manifest records input identities, hashes, settings and the analysis
code hash. A partial run can be requested with `--max-entries 1` and a separate
output directory.

## Timing experiment

The primary conditions are 10 Hz/0 ms, 5 Hz/50 ms and 2 Hz/200 ms. Additional
processing latencies are 0, 25, 100 and 200 ms. Processing latency changes when a
packet becomes available without changing its measurement timestamp.

Queries use the original aligned 10-Hz clock, 25/50/75-ms phase shifts, seeded
asynchronous queries, and a dense 20-ms grid. Each asynchronous query falls at a
random offset within a successive 100-ms slot. Reference position is linearly
interpolated between recorded samples, and reference heading is unwrapped before
interpolation. The dense clock approximates time-based evaluation at 20-ms
resolution. It does not provide an exact continuous-time integral.

Both receivers use the same arrival histories. The held receiver retains the
newest received pose. The predictive receiver extrapolates position with the
source-time forward speed and heading, and extrapolates heading with source-time
yaw rate. Corrected speed and yaw rate are available in the saved causal
trajectories and are treated as packet payload. Prediction never accesses future
packets or the reference. Its freshness check still uses measurement age.

The four original service contracts are scored, including relative motion at both
ends of each local-service horizon. Outputs include physical, freshness and joint
satisfaction, observability, failure episode count, longest episode, episode p95,
and time in episodes longer than one second. Failure durations run from a failed
query to the next query and do not bridge missing observations.

The local benchmark loads an actual saved checkpoint and times batch-one forward
passes on one CPU thread after warmup. Inputs have the exact saved feature shapes.
It measures model inference with synthetic standardized inputs, not complete
sensor-to-packet processing. Hardware, PyTorch version, raw timings and checkpoint
hash are saved under `results/revision_inference_benchmark`.

## Application experiment

The initial application is virtual zone monitoring. An operator would use these
reports to identify which work-area cell contains the robot and when the robot
changes cells. This can be evaluated with existing position references.

Square cells are 2, 5 or 10 m wide. The grid is anchored at the initial physical
pose, which is already used for source initialization. No cell is selected to
improve the test result. The task compares reference-derived zones with the zones
reported from received states. It records correct zone reports and missed,
matched or unmatched directed transitions. Matching uses identical directed zone
pairs within one second and never reuses a reported transition. Signed timing
errors distinguish early and late matched reports.

A position-only version of the original global contract is also scored: 1-m
position error, 1-s measurement age, 80% joint satisfaction and 95% observability.
Heading is excluded because zone identification uses position. These are declared
exploratory settings. This analysis does not establish that the original numeric
thresholds satisfy a deployed application's requirements.

The additional boundary check has a direct geometric interpretation. If the
reported position is more than 1 m from every cell boundary and its position error
is at most 1 m, the reported cell must be correct. The output checks this property
against the reference. It is a retrospective certificate, since the true error is
not available online. Near boundaries, a position check alone cannot guarantee a
correct cell label.

## What this first stage can establish

The timing sweep tests whether the original qualification decisions survive
processing delay, changed query timing and receiver prediction. The application
replay tests how the measured contract relates to a downstream decision and
identifies where task geometry requires an additional condition.

Before treating the application as full validation, select a defensible task
requirement for zone-report accuracy, event detection and permitted delay. That
requirement should come from the intended use rather than from thresholds chosen
after inspecting these results. UGV01 can provide the next platform check once
its reference and timing audit is completed.

## Results of the completed first run

The full run produced 17,280 service-level seed measurements and 10,800
application-level seed measurements. These become 5,760 and 3,600 cells,
respectively, after averaging the three seeds within each recording. The many
settings remain repeated measurements of ten physical recordings.

All 120 original aligned-query, zero-processing-delay qualification labels match
the saved causal ledger. Seven unit checks cover exact arrivals, processing delay,
causal prediction, preservation of measurement age, original-evaluator agreement,
heading interpolation, irregular failure durations and unique event matching.

With a held receiver state, qualification counts across the 40 original
sequence-service pairs are:

| Query process and processing latency | 10 Hz / 0 ms | 5 Hz / 50 ms | 2 Hz / 200 ms |
| --- | ---: | ---: | ---: |
| Aligned, 0 ms | 33 | 31 | 4 |
| Asynchronous, 0 ms | 33 | 30 | 3 |
| Asynchronous, 100 ms | 31 | 20 | 1 |

Receiver prediction at 100-ms processing latency raises the asynchronous counts
to 32, 20 and 6, respectively. It helps in some settings but does not remove the
timing dependence. For practical delivery at 200-ms processing latency, prediction
qualifies 13 cases versus seven for holding the received state.

Across all four services under practical delivery and asynchronous queries,
adding 100 ms of processing delay reduces mean joint satisfaction by 6.64
percentage points. A paired bootstrap of whole recordings gives a 95% interval
of -7.33 to -5.91 percentage points. Prediction at that latency increases mean
joint satisfaction by 2.36 points, with a 95% interval of 1.05 to 3.70 points.

For 5-m virtual zones, asynchronous queries and 100-ms processing latency, mean
zone accuracy under held practical delivery is 64.49%. With prediction it is
66.67%. This all-recording average includes source trajectories with substantial
global drift. Among all tested 5-m-zone settings that pass the exploratory
position-and-age contract, mean zone accuracy is 89.61%. Passing the original
numeric position contract therefore does not guarantee 95% zone accuracy.
The boundary certificate has zero observed violations, as expected geometrically.

These results support adding timing and receiver-policy analysis. They also show
that the application contract must incorporate the intended decision and its
geometry before claiming application adequacy. The virtual-zone test should not
be described as completed validation of the paper's original thresholds.

The local batch-one CPU forward benchmark measured a median of 0.786 ms and a
99th percentile of 2.262 ms over 1,000 calls. This is model forward time only.
The 25/100/200-ms replay settings are declared processing-delay stress values,
not measurements of the complete pipeline.
