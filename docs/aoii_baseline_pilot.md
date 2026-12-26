# Source-semantic AoII scheduling pilot

## Verdict

**NO-GO for a task-improvement claim.** The tested AoII adaptation does not
meet its declared benefit and unnecessary-warning criteria. It is not a
faithful end-to-end reproduction of a binary Markov-source paper, and the
equal-attempt-count wrapper dominates its sending decisions. Do not call it
an AoII-optimal baseline or claim that AoII scheduling generally fails.
The manuscript is unchanged.

## Published rule and explicit adaptations

Source: Y. Chen and A. Ephremides, *Analysis of Age of Incorrect Information
under Generic Transmission Delay*, IEEE INFOCOM Workshops 2023,
DOI 10.1109/INFOCOMWKSHPS57453.2023.10225853. The author manuscript is
https://arxiv.org/pdf/2212.14381. Definition 1 transmits when the current AoII
is at least a threshold and the channel is idle. Its source is two-state
symmetric Markov, the receiver holds the last update, and reliable instantaneous
ACK/NACK reveals reception status. The paper does not establish optimality
for this robot replay, buffered warning, FIFO/burst-loss model, or exact quotas.

Our native-request function implements that threshold/idle rule. An exhaustive
check over all length-eight binary paths and thresholds 0/1/3 compares its
decisions against an independent last-agreement-time state machine with
two-slot service. This is a rule sanity check, not reproduction of published
performance figures, steady-state formulae, or a Markov-model optimality result.

For the robot replay, each of the ten declared half-plane boundaries supplies
a source-estimated inside/outside bit. Per-boundary mismatch age increments
only while the newest **released source estimate** disagrees with the last
acknowledged held receiver position's bit; it resets on agreement. The maximum
of the ten ages controls the request. Physical reference is never a runtime
input after the known initial pose establishes the declared boundaries.
This is source-semantic AoII, not physical-reference AoII or calibrated risk.
Both source and receiver can agree and still be wrong about the physical task.

Immediate reliable reception feedback is explicitly assumed. A most-recent
outstanding send blocks native requests until ACK or a 0.5-s timeout. The
channel is a FIFO queue, so this busy condition is per-stream bookkeeping,
not a claim that the published non-overlapping channel model applies unchanged.

## Fixed protocol

The protocol is `configs/aoii_baseline_pilot.json`, created before evaluation.

- Original 300-pipeline past-only nested source bank, with both target and
  outer test recording excluded from source fitting where required.
- All ten outer recordings, seeds 42/1042/2042, with nine outer-excluded
  development recordings per fold. Training, validation, normalization and
  checkpoint provenance are checked by the existing complete-bank audit.
- Unchanged frozen buffered warning and 0.9-s entry deadline, 3.5-m permitted
  buffer, zero late/absent/outside-buffer warnings, complete evidence and both
  entry/negative exposure. All three seeds must pass a recording.
- 100-ms processing, original asynchronous queries, held receiver, known
  boundary offsets. No test-reference event or future sample informs sending.
- Native AoII threshold candidates 1/3/5 source slots; error-trigger distance
  candidates 0.25/0.5/1 m with 0.7-s heartbeat; periodic control.
- One stream and exogenous competing traffic use the existing FIFO mechanism:
  1 Mbit/s, 32 KiB, 256-byte updates, 1200-byte background packets, alternating
  4-s load bands mean +/-0.2, 20-ms propagation plus uniform 0--40-ms jitter,
  exogenous 100-ms Gilbert-Elliott states (0.02/0.25 transitions, .01/.35 loss).
  Zero mean load disables competing packets, not channel loss or jitter.
- Development load is 60%; held-out test loads are 0% and 85%, without retuning.
  Network draws are paired across policies and tied to each seed. The periodic
  receiver traces agree with the existing simulator in focused regression tests.
- Common 30-s, 10-Hz initialization prefix. Exactly 2 or 5 attempted updates
  in each full second afterward, with common periodic slots in the final partial
  second. Drops count as attempts. A causal quota wrapper suppresses requests
  over budget and forces remaining sends at the final available slots. Forced
  sends may override the native idle/request condition, an explicit adaptation.
- Tuning minimizes development mean late+absent fraction among candidates that
  do not increase unnecessary-warning rate on any development recording. If
  none meets the guardrail, the least worst-warning-increase candidate is kept
  for diagnosis and flagged unsafe, rather than replaced with periodic.
- Selections are written before outer test sources are loaded. All outcomes
  are retained; no test-dependent threshold or task adjustment is performed.
- Useful benefit is >=5 percentage points versus both comparators at primary
  2-Hz budget under both loads, without more mean unnecessary warnings, new
  outside-buffer violations on previously clean recordings, or lost strict
  passes. This is a declared usefulness target, not a statistical standard.

## Held-out results

Rates below average the three seeds within each physical recording, then
average ten recordings. Event counts in the CSVs sum seeds/boundaries and are
not independent trials. Averages of fractions need not equal pooled counts.

| Budget | Load | Method | Strict passes / 10 | Late+absent fraction | Unnecessary-warning fraction |
| --- | --- | --- | ---: | ---: | ---: |
| 2/s | 0% | Periodic | 0 | 6.36% | 0.539% |
| 2/s | 0% | Error trigger | 0 | 6.09% | 0.566% |
| 2/s | 0% | Source-semantic AoII | 0 | 4.71% | 0.679% |
| 2/s | 85% | Periodic | 0 | 6.09% | 0.582% |
| 2/s | 85% | Error trigger | 0 | 5.82% | 0.615% |
| 2/s | 85% | Source-semantic AoII | 0 | 4.57% | 0.742% |
| 5/s | 0% | Periodic | 4 | 9.69% | 0.471% |
| 5/s | 0% | Error trigger | 0 | 6.87% | 0.512% |
| 5/s | 0% | Source-semantic AoII | 0 | 6.87% | 0.512% |
| 5/s | 85% | Periodic | 3 | 8.19% | 0.502% |
| 5/s | 85% | Error trigger | 0 | 6.40% | 0.553% |
| 5/s | 85% | Source-semantic AoII | 0 | 6.40% | 0.553% |

Actual attempts match exactly within every recording/seed/load: mean 2585.7
at 2/s and 6464 at 5/s, excluding the common prefix. These simulator results
do not replace the main fixed-delay pass counts or measured-netem window results.

At 2/s, AoII reduces mean entry failures versus periodic by 1.65 pp at zero
load (95% recording-bootstrap interval 0.00--3.52) and 1.51 pp at 85% load
(0.00--3.15). Against the error trigger, benefits are 1.38 and 1.24 pp.
Its unnecessary-warning fraction increases by 0.140 and 0.161 pp versus
periodic. No comparison meets the declared go rule. At 5/s, mean entry
failures improve versus periodic, but AoII loses all four/three periodic
strict passes and produces new unnecessary-warning violations on four
previously clean recordings under both loads.

None of the 20 AoII fold/budget selections meets its development guardrail.
The disclosed least-violation selections therefore cannot be recommended as
approved deployment settings. Native requests account for only about 2.1%
of AoII sends at 2/s and 0.7--0.8% at 5/s; the remainder is quota forced.
This makes exact-count enforcement a major design factor, not a minor detail.

## Audit and saved artifacts

`results/aoii_baseline_pilot_final/` contains the protocol, 4140 per-seed rows,
1380 seed-aggregated rows, 40 development selections, 12 summary rows, eight
paired comparisons, and input/output hashes. The audit reconstructs all
selections and paired intervals and repeats all 360 outer policy replays from
authenticated source files. It reports PASS with a NO-GO scientific verdict.
Five tests cover the native binary state machine, exact attempted counts,
future-sample exclusion, development-only selector, and FIFO equivalence.
This remains a same-workspace audit, not an independent-host replication.
The compact, versioned copy is `evidence/aoii_baseline_pilot_snapshot/`.
Its manifest hashes the protocol, tables, audit and analysis dependencies.
The compact verifier reconstructs seed aggregation, development selections,
paired contrasts and matched counts without needing the raw trajectory bank.

```powershell
.venv/Scripts/python.exe -m unittest tests.test_aoii_baseline_pilot -v
.venv/Scripts/python.exe -m scripts.aoii_baseline_pilot --output results/aoii_baseline_pilot_repeat
.venv/Scripts/python.exe -m scripts.audit_aoii_baseline_pilot --output results/aoii_baseline_pilot_repeat
.venv/Scripts/python.exe -m scripts.freeze_aoii_baseline_pilot --verify-only
```

## What belongs in the supplement

Do not use this as a principal published-method benchmark or a successful
online extension. A short exploratory note can document the smaller entry
failure fraction versus increased unnecessary warnings, provided it names
the source-semantic and quota adaptations and their limitations. Otherwise
retain it as an auditable exploratory result in the repository. Exclusion
from the main benchmark should be justified by the information/model/budget
mismatch and wrapper dominance, **not simply by negative performance**.

The manuscript already contains fixed-rate, error-triggered, greedy and
optimized comparisons. It is inaccurate to justify having "no baselines."
Related work can explain why a full physical-AoII optimal-policy reproduction
requires a different observation/channel model, while the supplement or
response may acknowledge this negative adaptation without claiming that it
settles comparisons against all AoII or semantic scheduling methods.
