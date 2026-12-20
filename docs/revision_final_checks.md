# Targeted final revision checks

Audited Git-tracked results: `evidence/revision_final_checks_snapshot/`.
Verify without raw datasets: `python -m scripts.freeze_final_revision_checks --verify-only`.
Rebuild with a fresh output path:
`python -m scripts.freeze_final_revision_checks --output results/final_check_snapshot_repeat`.
The rebuild reruns the warning experiment and HTTP trace summaries. Forward
timing is preserved as a host-specific measurement with checkpoint provenance,
not a bitwise-reproducible measurement or an end-to-end pipeline audit.

Manuscript and frozen primary criteria unchanged. New local outputs are in
`results/revision_final_checks`. Warning tests use all 60 GNSS-aided/free saved
source trajectories, asynchronous queries and 100-ms assumed processing.
All three seeds must pass the original task. Fixed margins are sensitivities,
not recalibrated primary policies. No successful variant was selected post hoc.

## Warning margin isolation

| Aided warning margin | Degraded passes | Practical passes | Ideal passes |
| --- | ---: | ---: | ---: |
| Age-expanded, .5+3*age | 1/10 | 5/10 | 4/10 |
| Fixed .5 m | 3/10 | 4/10 | 4/10 |
| Fixed 2.6 m | 1/10 | 5/10 | 5/10 |
| Fixed 3.5 m | 0/10 | 0/10 | 1/10 |

The .5-m margin is the declared position allowance. The 2.6-m margin is
.5+3*.7, using the diagnostic age budget. The 3.5-m margin matches the
permitted physical warning region, but an estimated-position expansion of
3.5m is not guaranteed to respect that region when the source is biased.
On building00 the .5-m rule has six late warnings at both ideal and practical.
The 2.6-m rule has no late warnings but 442/439 outside-buffer warning queries.
Thus the original practical-only pass depends on the time-varying warning rule,
not a universal benefit of increasing delay. Different failures trade off, so
do not replace the original margin solely to improve qualification counts.
The rerun reproduces all 60 frozen buffered outcomes across both source modes.

## Application-linked state checks

The existing final matched cross-tabs already evaluate .5-m physical error and
.7-s age with both 80% and 95% satisfaction, plus 95% observability.
At practical held delivery all ten pass freshness but none passes physical or
joint qualification under either fraction. Five pass the event-based alert task.
Those five have mean-seed physical fractions ranging from .0071 to .7521.
This supports reporting state diagnostics separately from decision outcomes.
It does not validate a state-threshold predictor of task success, nor establish
that its allowed errors form a certified worst-case guarantee.

## Local checkpoint inference timing

`python -m scripts.benchmark_i2nav_forward` loads the saved V2 checkpoint,
checks its state dictionary strictly, warms up 50 times and times 300 batch-one
CPU forward passes on zero standardized inputs. Windows 11, Intel Family 6
Model 170, PyTorch 2.11.0. One-thread median/p95: .882/2.661ms. Four-thread
median/p95: .826/2.064ms. Results vary with host load.

This measures model forward execution, not sensor acquisition, feature
preparation, normalization, EKF processing, integration, publishing or transport.
It does NOT convert the primary assumed 100ms into a measured pipeline latency,
and is not an edge-hardware deployment benchmark. A deployed end-to-end timing
capture remains external work. Keep this measurement as supporting context.

## UGV01 transport logs

Twenty paired live trials contain 2580 successful telemetry responses. All have
monotone source and arrival timestamps. Per-trial HTTP median latencies range
607.4-706.4ms and p95 latencies range 716.4-991.1ms. Delivered rates range
1.32-1.53Hz. These are real request-response transport observations under the
documented Wi-Fi baseline, not measured one-way UDP packet delays.

Code review of `DigitalTwin/dashboard/server.py` establishes:
- `latency_ms` includes the complete HTTP request/response transaction.
- AoI subtracts a running minimum observed source/receiver clock offset.
- Sequence gaps (seven total) do not identify packet losses, since polling
  may skip source updates and HTTP rides over a reliable stream.
- Successful responses do not enumerate failed/timed-out requests.
- Requested rate policies did not yield the intended separation of delivered rates.

Use these as a supplementary measured Wi-Fi/HTTP workload check, with provenance
and polling architecture explained. Do not halve HTTP latency to manufacture
one-way delay, interpret sequence gaps as packet loss, or claim a controlled
multi-device wireless contention experiment. The logs alone cannot supply that
stronger test. No derived delay/loss replay was fabricated from them.

## Published requirements

ISO 3691-4:2023 addresses driverless industrial-truck safety and verification:
https://www.iso.org/standard/83545.html . ISO 13855:2024 concerns safeguards
positioned with respect to human approach: https://www.iso.org/standard/80590.html .
Their official scope descriptions do not justify our exact 3m/s, 3.5m or 1s
monitoring choices. The full normative clauses and risk assessment were not
available/validated here. Do not attach a safety-standard compliance claim to
the replay, or borrow human approach speeds as robot speeds. Keep the work-area
scenario declared and its budget arithmetic transparent.

## Reproduction

The service-diagnostics freeze was rebuilt into
`results/service_diagnostics_independent_repeat`, rerunning 60 raw trajectories,
checking every result CSV and reproducing 120 frozen task labels. The task
comparison audit independently replayed 18 schedule witnesses over three seeds
and reproduced all nine previous optima. These are same-workspace automated
reproduction checks, not independent-person, independent-code or Falcon results.
Human/second-host reproduction cannot be claimed without someone running it.

Overall: include the warning-policy interaction and state/task disagreement.
Use the HTTP trace audit and forward timing as accurately scoped supporting
evidence. Neither third-dataset expansion nor a safety-standard claim is needed
to interpret these results, but actual one-way wireless loss and deployed
sensor-to-release timing remain unmeasured by these local checks.

## Optional live UGV demonstration

A GPS-equipped UGV can demonstrate live source-to-receiver operation and
measured wireless transaction behavior without independent full-pose reference.
Log every send/response/timeout, monotonic request timestamps, sequence IDs,
payload sizes, policy actions and GPS quality. Do not count source-sample gaps
as packet loss. Use one clock for request-response timing, or validate clock
synchronization before reporting one-way delay. Separate application/HTTP time
from network-only time. Predeclare route, trials and load conditions.

Without independent reference, do not claim measured position accuracy,
false/missed entry rates or successful fidelity qualification from agreement
with the same GPS used by the source. Independent video or boundary-crossing
annotations could supply task-level reference without full AprilTag tracking.
This is an optional deployment demonstration, not a replacement for the
reference-backed application evaluation or a required new training study.
