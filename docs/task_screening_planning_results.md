# Event-based screening, planning and delivery recovery

## Scope and reproduction

The manuscript is unchanged. The experiment reuses the complete 300-task
causal i2Nav bank. Every task label requires all entries warned within 0.9 s,
zero warning queries beyond the declared 3.5-m approach buffer, and success
across all three model seeds. The two policies are direct position and the
existing age-expanded buffered warning. Processing is a declared 100 ms,
queries are asynchronous, and receiver reconstruction uses hold.

Run `python -m scripts.task_screening_planning --output results/task_screening_planning_repeat`.
Outputs of the completed run are in `results/task_screening_planning_final/`.
The program resumes only within the same bank/code signature. Use a fresh
directory after changing either. Unit tests are
`python -m unittest tests.test_task_screening_planning -v`.

## Task-based screening

The grid is 1/2/5/10 Hz crossed with 0/50/200-ms added delay, for each warning
policy. This is 120 outer-test cases per policy, not the earlier 800-cell
four-service grid. The 2,400 nested task labels include development repeats.
All three seeds must pass before a recording-setting label is positive.

The outer test recording is absent from the nine development source
pipelines. Inner scoring fits the screening predictor on eight development
recordings, excluding the recording it scores. Fixed predictors are the
historical cell pass fraction, standardized logistic regression, and a
depth-three decision tree. Scores are not claimed calibrated probabilities.

The primary cutoff maximizes acceptance among cross-fitted development
scores subject to zero observed false approvals there. It is frozen before
the outer test is scored. This is not a probabilistic risk guarantee.
All three methods select no outer-test cases, for both warning policies.
Risk is undefined at zero acceptance, not zero. There are 35 genuinely
qualified buffered cases and 17 direct cases among the respective 120 tests.

Exploratory fixed-score thresholds expose the failed trade-off:

| Buffered method | Score cutoff | Accepted | False approvals |
| --- | ---: | ---: | ---: |
| Historical surface | 0.25 | 80 | 46 |
| Logistic | 0.25 | 64 | 43 |
| Tree | 0.25 | 80 | 46 |
| Historical surface | 0.50 | 10 | 10 |
| Logistic | 0.50 | 12 | 12 |
| Tree | 0.50 | 10 | 10 |

These threshold summaries are descriptive, not a rule selected using test
labels. The strict application label does not transfer reliably from rate
and delay alone in these data. Do not relabel the earlier state-contract
screening result as task-screening success or tune requirements to hide this.

## Offline task-constrained planning

The MILP chooses one rate from 1/2/5/10 Hz per 10-s source block at 50-ms
added delay and 100-ms processing. The source prefix before 30 s is fixed
at 10 Hz and excluded from transmission cost. Each block starts with a
transmission. A query's state selection and warning can therefore be
precomputed for each block action. Constraints forbid outside-buffer warnings
and require at least one permissible timely warning for every entry on every
seed. One shared rate schedule is chosen for the three seeds. Reference
information is used by this offline benchmark, not by an online controller.

Every returned schedule was independently reconstructed from packet send
times and re-evaluated using the event classifier. Solver optimality proves
minimum cost only in this block-rate family, not arbitrary schedules.
Infeasibility also applies only to that family and fixed warning policy.

| Buffered recording | Best qualifying fixed Hz | Fixed transmissions | Optimized transmissions | Savings |
| --- | ---: | ---: | ---: | ---: |
| building00 | 5 | 5855 | 1711 | 70.8% |
| parking00 | 2 | 2222 | 1251 | 43.7% |
| playground00 | 2 | 2593 | 1557 | 40.0% |
| street00 | 2 | 2688 | 1534 | 42.9% |
| street01 | 2 | 2437 | 1359 | 44.2% |
| street02 | 5 | 6750 | 1660 | 75.4% |

Buffered planning is optimal and replay-qualified on six recordings; four
are infeasible in the declared family. Median savings on the six feasible
recordings are 44.0%. Direct-policy planning qualifies the three street
recordings and is infeasible on the other seven. Every feasible recording
also has a qualifying fixed-rate option: these results establish savings,
not recovery beyond all fixed rates. Fixed controls share the same prefix,
processing, queries and delay as optimization. Solver calls take a few
milliseconds, excluding factor construction and replay; see `planning.csv`.

## Recomputed paired recovery

These counts concern ten recordings per warning policy, not the earlier
forty sequence-service cases. Degraded is 2 Hz/200 ms and ideal is
10 Hz/0 ms; practical is 5 Hz/50 ms, with 100-ms processing throughout.

| Outcome degraded versus ideal | Buffered | Direct |
| --- | ---: | ---: |
| Fails degraded, passes ideal | 4 | 2 |
| Fails both | 5 | 7 |
| Passes both | 0 | 1 |
| Passes degraded, fails ideal | 1 | 0 |

The buffered recovered cases are playground00 and street00/01/02, all of
which also pass practical delivery. Parking00 is degraded-only. Building00
fails both endpoint conditions but passes practical delivery. The task rule
therefore needs the full paired classification rather than an assumption
that faster delivery always improves application outcomes. Age-dependent
warning behavior changes both early-warning reach and deadline detection.

## Checks and manuscript implications

The primary grid slice reproduces all 60 previous GNSS-aided task outcomes.
Five tests cover always-on rejection, source-driven impossibility, model
scoring, independent planner witnesses, and agreement between MILP cost and
exhaustive enumeration on a short synthetic schedule family.

The results support offline task-constrained transmission minimization and
explicit task-specific recovery diagnosis. They do not support useful
held-out task screening using these predictors. A coherent rewrite can
present task screening as a measured limitation or leave its detailed
negative result in supporting material, while retaining state-contract
screening as a separate question. No thresholds or warning rules were
changed to improve these outputs.
