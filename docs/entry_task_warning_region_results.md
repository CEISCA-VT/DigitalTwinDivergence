# Entry deadlines and permitted warning region

This follow-up applies a two-sided task criterion to the saved exact GNSS
ablation trajectories. It does not change model outputs, warning policies,
the manuscript, or the preceding result directories. Run:

```bash
python -m scripts.evaluate_entry_task_criteria --output results/entry_task_warning_region_repeat
```

## Requirement

Every observed entry must be warned by 0.9 s after crossing, retaining the
0.1-s actuation reserve from the declared one-second response deadline.
A warning is permitted inside the restricted half-plane or outside it by
no more than the already-declared 3.5-m approach buffer. A warning farther
away is an outside-buffer violation. Early warnings WITHIN the buffer are
intentional and do not fail. There is no new percentage allowance: a pass
requires zero deadline misses and zero outside-buffer warning queries across
all three seeds. Missing evidence or censored entries prevent a pass.
Both entry and outside-buffer exposure are required, so an always-on warning
cannot pass by avoiding negative examples.

This is a strict sampled task-correctness specification, adopted after the
earlier analyses. It is not a calibrated nuisance tolerance, prospective
validation, or guarantee about unsampled instants. The 3.5-m boundary is a
scenario input, not a universal industrial requirement. Making warnings
outside this region unacceptable is the explicit application design choice.

## Recording-level results

| Source/policy | Ideal pass/fail | Practical pass/fail | Degraded pass/fail |
| --- | --- | --- | --- |
| GNSS-aided / direct | 3/7 | 2/8 | 1/9 |
| GNSS-aided / buffered | 4/6 | 5/5 | 1/9 |
| GNSS-free / direct | 0/10 | 0/10 | 0/10 |
| GNSS-free / buffered | 0/10 | 0/10 | 0/10 |

No cases are indeterminate or lack task exposure. Every recording has all
three model seeds. Counts below combine repeated virtual boundaries and
seeds; they are not independent physical trials.

| Practical GNSS-aided buffered | Late entries | Absent alerts | Outside-buffer warning queries | Result |
| --- | ---: | ---: | ---: | --- |
| building00 | 0 | 0 | 0 | Pass |
| building01 | 6 | 0 | 620 | Fail |
| building02 | 0 | 0 | 147 | Fail |
| parking00 | 27 | 0 | 0 | Fail |
| parking01 | 54 | 0 | 1384 | Fail |
| parking02 | 18 | 8 | 8260 | Fail |
| playground00 | 0 | 0 | 0 | Pass |
| street00 | 0 | 0 | 0 | Pass |
| street01 | 0 | 0 | 0 | Pass |
| street02 | 0 | 0 | 0 | Pass |

Under ideal delivery, buffered passes are playground00 and all three street
recordings. Under degraded delivery, only parking00 passes. The buffered
policy expands its warning reach with state age, so worse delivery can
trade fewer late warnings for more outside-buffer warnings. It is therefore
incorrect to infer monotonic application improvement from transmission rate
alone. The strict event result also does not replace physical/freshness
measurements or prove a future zero-error probability.

Saved counts and hashes are in `results/entry_task_criteria_warning_region/`.
The earlier entry-only results are retained, but this two-sided criterion
supersedes entry-only success for judging the monitoring policy.
