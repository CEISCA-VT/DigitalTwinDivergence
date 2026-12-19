# Zero-missed-entry application criteria

The saved exact GNSS-ablation trajectories were evaluated without changing
the estimator, warning policy, map, or manuscript. This is the historical
deadline-only analysis. The current evaluator adds the warning-region
criterion; see [the two-sided task results](entry_task_warning_region_results.md).

A recording passes this entry-detection criterion only when all observed
entries across all three seeds are warned on time: zero late alerts, zero
absent alerts, no censored entries, and no missing query/reference evidence.
No-entry recordings would be labelled separately. None of the evaluated
cases has missing evidence, censoring, or zero total entries.

The deadline is 0.9 s after crossing, reserving 0.1 s for actuation within
the declared one-second response deadline. Processing is 100 ms, queries
are asynchronous, and the receiver holds the latest arrived state.

| Source | Warning policy | Ideal pass/fail | Practical pass/fail | Degraded pass/fail |
| --- | --- | --- | --- | --- |
| Original GNSS-aided | Direct position | 4/6 | 3/7 | 1/9 |
| Original GNSS-aided | Buffered | 5/5 | 6/4 | 8/2 |
| GNSS-free | Direct position | 0/10 | 0/10 | 0/10 |
| GNSS-free | Buffered | 0/10 | 0/10 | 0/10 |

Under practical delivery with GNSS-aided buffered alerts, building00,
building02, playground00, street00, street01, and street02 pass.
Building01 fails with six late alerts; parking00 with 27 late alerts;
parking01 with 54 late alerts; parking02 with 18 late and eight absent
alerts. These counts combine seeds and boundaries, not independent trials.

The buffered reach remains 0.5 m + 3 m/s times state age. Thus older states
create earlier, wider warnings, explaining why degraded delivery can improve
entry-detection counts while worsening fidelity. This result is not a
monotonic delivery-recovery ledger. A detector that always warns could also
pass the zero-miss test. Therefore the result is explicitly **entry-detection
success**, not complete application utility or safety validation. Early and
outside-zone warning behavior must accompany it; no new acceptable false-alarm
budget is inferred here. The previous sample-satisfaction qualification and
this event-based criterion answer different questions and must not be merged.

The six practical passes are not proof of future zero failure probability.
The physical recording remains the independent unit. Saved outputs include
seed-level counts, recording-level outcomes, and a hash manifest under
`results/entry_task_criteria/`.
