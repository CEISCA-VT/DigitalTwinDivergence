# Measured-arrival task replay and warning-rule diagnosis

The manuscript is unchanged. Authoritative new outputs are in
`results/supplement_netem_task_diagnosis_v2/`. The earlier unversioned output
directory is superseded (the v2 exposure column excludes the final 0.1 s).
These analyses use the frozen task, not the earlier aggregate 95% task label.

## Reproduction and audit

```powershell
.venv/Scripts/python.exe -m scripts.supplement_netem_task_diagnosis --output results/supplement_netem_task_diagnosis_repeat
.venv/Scripts/python.exe -m scripts.audit_supplement_netem_task --output results/supplement_netem_task_diagnosis_repeat
.venv/Scripts/python.exe -m unittest tests.test_supplement_netem_task -v
```

Use a fresh output directory. The audit verifies source hashes against the
frozen task snapshot, all output/input hashes, all 180 original per-seed
fixed-delay task count rows, and 603 independently reconstructed measured
buffered replays (all 67 windows, nine captures, seed 42). It additionally
checks receiver selection against a simple packet-list scan. Diagnostic event
classifications reconcile with the factorial count tables. Four focused tests
cover arrival ties, reordering, source readiness/loss/pacing, and constant-trace
equivalence. This is a same-workspace audit, not independent-host reproduction.

## 1. Trace support and mapping

Nine captures cover the three paired conditions with three transport replicates
each. All are 180 s, with 1800/900/360 sent packets for ideal/practical/degraded.
Packet IDs are unique and consecutive; source elapsed time matches the nominal
rate; same-host monotonic send/receive timestamps reproduce the measured delay;
loss flags and manifest counts agree. The extra 1-Hz stress captures are excluded.

The existing captures are too short to be a continuous measured history for
the roughly 1060--1871-s robot recordings. We therefore use **supported windows**:

- All complete, nonoverlapping 180-s windows starting at 0, 180, 360, ...
- Each capture is applied separately to each window, never cycled inside it.
- The first 30 s initializes receiver state; scoring is from window+30 to
  window+179.9, retaining the frozen full-recording asynchronous query times.
- Incomplete recording tails are excluded. Boundaries retain the original
  recording's origin, not a newly selected window origin.
- There are 67 windows across ten recordings (5--10 windows per recording),
  and 201 window/capture combinations per condition. Seeds must all pass.
- Source availability is timestamp+100 ms. Capture send pacing relative to
  the first send is retained but clamped so a state cannot transmit before it
  is ready. Measured per-packet delays/losses determine arrivals. Newest source
  timestamps win, including under reordering.
- Paired fixed controls use nominal send spacing, configured constant delay,
  and no loss on exactly the same windows and queries.

Sender pacing is not perfectly periodic. The largest positive send slip in
the captures ranges from 0.635 to 2.657 s. Negative relative slip (down to
-25.9 ms because the clock is anchored to the first actual send) is clamped
by availability. Thus the replay tests captured **sender pacing plus transport
delay/loss**, not an isolated netem-delay treatment. Payloads in these captures
are about 1127 bytes, not the shared-link simulator's 256-byte updates.
The zero-added-delay capture is not an instantaneous-delivery upper bound.

## 2. Supported-window task results

Each percentage below is the mean within-recording passing fraction, after
aggregating the capture/window repeats. A passing window must satisfy every
frozen criterion for all three seeds. No-entry, no-negative-exposure, or
right-censored windows are not counted as passes. Status counts and exposure
are provided separately. These are **not full-recording pass rates**.

| Buffered replay condition | Fixed window passing fraction | Measured window passing fraction | Paired difference, percentage points (95% descriptive interval) |
| --- | ---: | ---: | ---: |
| 10 Hz / zero added delay | 54.2% | 42.2% | -12.1 (-16.2, -7.8) |
| 5 Hz / 50 ms | 55.9% | 47.0% | -8.9 (-14.5, -4.3) |
| 2 Hz / 200 ms | 38.3% | 24.7% | -13.6 (-25.7, -4.2) |

Intervals resample the ten recordings, not windows/captures/seeds, using 10000
percentile bootstrap draws with seed 20261226. The corresponding pooled
descriptive passing counts are 111->86, 114->95, and 75->49 out of 201 repeated
window/capture combinations. They must not be described as 201 independent
trials. Fixed repeats are identical across captures by design.

For buffered warnings, outside-buffer fractions increase from 0.395% to 0.424%
(ideal), 0.423% to 0.443% (practical), and 0.536% to 0.604% (degraded), pooling
negative query exposure only for description. Late-entry counts decrease
slightly (201->188, 183->176, 99->92), while absent counts remain 21 in each
condition. These counts sum seeds, boundaries, windows and captures. Extra
state age can make buffered warnings earlier while increasing unnecessary
warnings, so fewer late entries does not imply higher task acceptance.

Direct-position warning results are also saved. Their mean window passing
fractions change from 41.3% to 39.0%, 39.6% to 38.2%, and 32.0% to 21.3%.
The practical direct-rule interval includes zero.

## 3. Why parking00 and building00 are nonmonotonic

On the full frozen recording clock, cross each condition's selected position
vector with each condition's age vector in the buffered rule. The diagonal
is the operational replay; off-diagonal combinations are explanatory
interventions, not deployable policies or replacement results. Reference
events are identical in every cell. All changed entries are exported, not
only the illustrated examples: four changed entry/seed instances for
building00 and 41 for parking00.

| Recording | Held positions | Age margins | Late entries | Unnecessary warning queries |
| --- | --- | --- | ---: | ---: |
| building00 | ideal | ideal | 4 | 0 |
| building00 | ideal | practical | 0 | 0 |
| building00 | practical | ideal | 6 | 0 |
| building00 | practical | practical | 0 | 0 |
| building00 | degraded | degraded | 0 | 254 |
| parking00 | ideal | ideal | 41 | 0 |
| parking00 | ideal | practical | 15 | 0 |
| parking00 | ideal | degraded | 0 | 0 |
| parking00 | degraded | ideal | 75 | 0 |
| parking00 | degraded | degraded | 0 | 0 |

Counts sum the three seed realizations and declared boundaries, not independent
entries. In building00, replacing only the ideal age margins with practical
age margins removes all four late entries without causing unnecessary warnings.
Using ideal margins with practical selected positions instead causes six late
entries. The practical pass is therefore not evidence of a more accurate
practical source: its larger warning reach matters. Degraded delivery removes
late entries but fails because of 254 outside-buffer warning queries.

In parking00, applying degraded age margins to *any* of the three selected-pose
streams removes all late entries with no outside-buffer warnings. Conversely,
degraded selected positions with ideal age margins produce 75 late entries.
The degraded pass is driven by the age-expanded reach overcoming warning
shortfalls, not by older positions being intrinsically more accurate.
Selected pose also matters (41 versus 75 late entries under ideal margins).
The factorial analysis does not identify an underlying sensor-error cause or
validate the 3 m/s envelope as a calibrated bound on estimator error.

## Recommended supplement content

Include (1) the supported-window protocol and first three-row results table,
(2) a compact factorial table for these two recordings, and optionally
`changed_entry_examples.png`. Examples are selected by the first changed entry
in seed/time/axis/offset order, not by visual appearance. Full event
decompositions are in `changed_event_details.csv`.

The new trace replay strengthens the evidence that fixed-delay results do not
capture sender/arrival variability. It does not replace the main paper's
full-recording 1/5/4 outcome counts, establish a new full-recording recovery
count, or constitute wireless/task deployment validation. The diagnosis is
particularly useful: it explains both the nonmonotonic warnings and why late
warnings alone are an inadequate task metric. No AoII baseline is added.
