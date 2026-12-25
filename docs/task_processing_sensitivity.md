# Source-processing allowance sensitivity

Run: `.venv/Scripts/python.exe -m scripts.check_task_processing_sensitivity --output results/task_processing_sensitivity_final`

The saved GNSS-aided trajectories, frozen task boundaries and acceptance
criteria, held receiver, and paired network conditions are unchanged.
The assumed source-processing allowance is varied over 0, 100, and 200 ms.
Identical asynchronous query clocks are verified by hash within each
recording/seed. These allowances are assumptions, not measured processing.

## Primary buffered warning results

| Processing ms | Delivery | Pass / 10 | Late entries | Absent warnings | Unnecessary warning queries |
|---:|---|---:|---:|---:|---:|
| 0 | Degraded | 2 | 59 | 7 | 11787 |
| 0 | Practical | 4 | 132 | 8 | 9802 |
| 0 | Ideal-available | 4 | 146 | 9 | 9249 |
| 100 | Degraded | 1 | 53 | 7 | 12754 |
| 100 | Practical | 5 | 105 | 8 | 10411 |
| 100 | Ideal-available | 4 | 128 | 8 | 9801 |
| 200 | Degraded | 0 | 48 | 7 | 14093 |
| 200 | Practical | 4 | 83 | 8 | 11000 |
| 200 | Ideal-available | 4 | 117 | 8 | 10358 |

Entry/warning counts sum repeated observations over three model seeds and
virtual boundaries. Unnecessary warnings are query counts, not distinct
episodes. Pass counts use physical recordings and require all seeds to pass.

| Processing ms | Fails degraded, passes practical | Fails degraded, passes ideal |
|---:|---:|---:|
| 0 | 3 | 3 |
| 100 | 5 | 4 |
| 200 | 4 | 4 |

At every allowance, playground00, street01 and street02 fail degraded
delivery and pass practical and ideal delivery. Street00 passes all three
conditions at 0 ms, but fails degraded at 100 and 200 ms. Building00 passes
practical only at 100 ms. Parking00 passes degraded at 0 and 100 ms, but
fails it at 200 ms and fails practical and ideal at every allowance.

Thus, the exact 5/10 practical and four-recovered primary counts depend on
the declared allowance. Delivery recovery remains observable at every
allowance, and the four ideal-qualified recordings are unchanged. More age
expands the buffered warning reach: late counts can decrease while
unnecessary warnings increase. This is not evidence that processing delay
is generally beneficial. The direct-position control has practical passes
3/2/1 and ideal passes 3/3/3 at 0/100/200 ms, respectively.

## Checks and outputs

- 540 per-seed replay rows, 180 recording-setting-policy outcomes.
- All 60 recording outcomes at 100 ms match the frozen primary snapshot.
- Baseline on-time, late, absent, censored, and outside-buffer counts match.
- All comparisons retain three seeds and identical asynchronous queries.
- Manifest records input/code hashes and CSV hashes. This is automated local
  consistency verification, not independent reproduction.
- Eight existing task-method/planner unit tests pass.
- Manuscript unchanged. Detailed rows and summary are in
  `results/task_processing_sensitivity_final/`.
