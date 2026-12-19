# Error-aware synchronization and application requirements

## Method and experiment

Implemented first-order dead-reckoning spatial-threshold synchronization,
following the update rule described by Kenny, McLoone, Ward and Delaney,
"Using User Perception to Determine Suitable Error Thresholds for Dead
Reckoning in Distributed Interactive Applications", ISSC 2006:
https://mural.maynoothuniversity.ie/id/eprint/1348/

This is a task-specific adaptation of that established rule, not a reproduction
of the multi-object AoI/spatial-urgency scheduler. At each 10-Hz source tick,
the sender predicts position from the last transmitted position and source
speed/heading. It transmits when divergence reaches 0.5 m or the last sent
state reaches 0.7 s old. The heartbeat is our application-specific addition.
Thresholds 0.25 and 1 m are reported as sensitivity settings, not selected on
test performance. No reference position or future sample enters the trigger.

All policies use the SAME first-order receiver predictor, saved causal source,
100-ms assumed processing delay, asynchronous queries, and added delays of
0, 50, or 200 ms. Fixed 2/5/10-Hz methods are controls. Source states already
include GNSS where available; no second OEM7 correction is applied. Therefore
these numbers must not be substituted for the earlier extra-correction/hold
experiment. The link is deterministic with no packet loss or feedback. A
sender mirror of the last sent state is valid for this protocol, but would
need extension under losses. These results complement, not replace, the
repository's burst-loss/shared-link studies.

The same virtual boundaries, alert deadlines, and event-classification routine
are used. Boundary events and seeds are repeated measurements; the independent
unit is the physical recording. Files include seed-level and recording-level
results plus a hash manifest. Run:

```bash
python -m scripts.compare_error_aware_alerts
python -m unittest tests.test_error_aware_alerts -v
```

## Results

At 50-ms added delay, with buffered alerts and the primary 0.5-m trigger:

| Synchronization | Mean updates/s | On time | Late | Absent | Mean joint satisfaction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Error-triggered dead reckoning | 1.431 | 755 | 160 | 9 | 0.327 |
| Fixed 2 Hz | 2.000 | 759 | 156 | 9 | 0.416 |
| Fixed 5 Hz | 5.001 | 756 | 159 | 9 | 0.416 |
| Fixed 10 Hz | 10.001 | 757 | 158 | 9 | 0.416 |

Counts total 924 repeated boundary events per method, not 924 independent
trials. The trigger saves about 71% of updates relative to 5 Hz and 86%
relative to 10 Hz, with similar pooled on-time alert counts. Its joint
satisfaction is lower, partly because its heartbeat does not reserve budget
for processing and network delay before the 0.7-s age limit. A sender-side
divergence threshold is NOT a bound on physical-reference error, and neither
the fixed nor triggered policy removes source-estimator error. This result
does not establish superiority of the fidelity framework as a scheduler.
It shows why evaluating communication savings and actual task outcomes
together is more informative than reporting update traffic alone.

## Recommended application requirements

Use **non-certified restricted-work-area entry monitoring**, not autonomous
emergency braking or a validated safety controller. Keep the existing declared
maximum speed of 3 m/s, spatial buffer of 3.5 m, alert deadline of 1 s,
actuation allowance of 0.1 s, and position tolerance of 0.5 m. These are
engineering scenario inputs, not measurements derived from these recordings
or values mandated by an industry standard.

For asynchronous queries the worst query gap approaches 0.2 s. Reserving
0.5 m for position error and 0.2+0.1 s for querying and actuation leaves a
maximum state age of (3.5-0.5)/3-0.2-0.1 = **0.7 s**. For aligned 0.1-s
queries it is 0.8 s. Processing and communication both count toward this
age budget. This geometric budget motivates the spatial and age limits
jointly, conditional on the speed envelope and actual physical-error bound.

Keep **95% joint sample satisfaction** and **95% observability** as explicit
study acceptance requirements and a **1-s maximum observed failure episode**.
The 95% joint threshold means allowing failure on at most one in twenty
observable queries. It is a declared monitoring-quality choice, not a
mathematical consequence of the spatial budget. The 95% observability limit
similarly caps missing evaluation evidence and must not be sold as evidence
that the receiver knows its physical error online. Retain sensitivity curves
for other satisfaction thresholds. Do not lower the threshold to 60% because
that accepted more favorable cases in an exploratory diagnostic.

For the application result, separately report the actual fraction of entries
alerted by the deadline, late and absent entries, false-alert query fraction,
and longest unalerted episode. Sample qualification cannot replace these
task measures. If an operator requires a numerical missed-alert probability,
that requirement must be supplied independently; the present data do not
justify declaring 5% misses acceptable for a real safety function. A 95%
sample-pass result must not be interpreted as a 95% alert-success guarantee.

## Revision placement

Use one compact task-level comparison table in the application results and
one paragraph defining the error-triggered comparator in the setup. Keep
the full threshold sweep and per-recording results in supporting material.
The manuscript has not been edited by this experiment.
