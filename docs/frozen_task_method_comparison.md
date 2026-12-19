# Final task criteria: three matched follow-up experiments

## Protocol and reproduction

No manuscript edits or model training. The criteria in
`configs/revision_task_acceptance.json` are unchanged: every observed entry
warned within 0.9 s, no warnings beyond the 3.5-m approach region, complete
evidence and entry/negative exposure, all three seeds passing per recording.
Ten physical recordings are the independent units. Query timing is asynchronous,
processing is 100 ms, and the principal comparison adds 50 ms network delay.
All scheduling arms share a 10-Hz prefix before 30 s, excluded from cost.

```powershell
.venv/Scripts/python.exe -m scripts.compare_frozen_task_methods --output results/frozen_task_method_comparison_v2
.venv/Scripts/python.exe -m scripts.compare_legacy_state_task
.venv/Scripts/python.exe -m scripts.audit_frozen_task_comparison
.venv/Scripts/python.exe -m unittest tests.test_frozen_task_methods tests.test_task_screening_planning -v
```

The first command requires a fresh directory. Use a different output path for
an independent repeat and pass that path to the legacy comparison. The audit
currently targets the final v2 directory. The earlier v1 directory is an
exploratory run without matched warm-up and is not the reporting source.

## A. Offline optimization versus greedy

Greedy starts at the cheapest qualifying fixed rate, then lowers each block
to its cheapest feasible action in chronological order, repeating until stable.
It uses the same reference-informed constraints as optimization. Both use one
shared schedule across three seeds, held receiver states, 1/2/5/10-Hz choices
and 10-s blocks. This is a newly defined task greedy, not the earlier
state-contract greedy. Construction, solver and greedy-search costs are saved
separately. Greedy-search timing excludes construction and replay.

| Buffered recording | Best fixed transmissions | Greedy | Optimal |
| --- | ---: | ---: | ---: |
| building00 | 5855 | 1711 | 1711 |
| parking00 | 2222 | 1251 | 1251 |
| playground00 | 2593 | 1557 | 1557 |
| street00 | 2688 | 1534 | 1534 |
| street01 | 2437 | 1359 | 1359 |
| street02 | 6750 | 1660 | 1660 |

Buffered schedules qualify six recordings and save median 44.0% versus best
qualifying fixed rates. Direct schedules qualify three recordings. Greedy
matches optimal cost on all nine feasible recording-policy combinations.
All eighteen schedule witnesses were separately replayed across three seeds.
The optimizer adds a restricted-family optimality certificate, not an observed
cost advantage over this greedy. It does not add qualifying recordings beyond
the available fixed-rate choices.

## B. State checks versus actual task outcome

The original four state contracts were recomputed on the same causal source,
100-ms processing and asynchronous queries. Their original position, heading,
horizon and age requirements are retained. Historical 80% satisfaction and
95% observability are diagnostic comparisons, not the final task criteria.
An additional 95% satisfaction sensitivity is saved. All seeds must pass each
state decision. No pooled timestamp sample is treated as independent evidence.

At practical delivery with buffered warnings, five recordings pass the task:

| State rule at 80% | State passes / 10 | State passes that fail task | Task passes rejected by state rule |
| --- | ---: | ---: | ---: |
| Freshness, any original service | 10 | 5 | 0 |
| Local 1-s joint | 6 | 3 | 2 |
| Local 5-s joint | 3 | 1 | 3 |
| Local 10-s joint | 6 | 2 | 1 |
| Global-pose joint | 4 | 0 | 1 |

These services measure different quantities, so their disagreement with a
zone-entry task is not proof those contracts are invalid for their own purpose.
It shows that they cannot be substituted for application validation. Freshness
does not detect source error, local motion does not establish absolute zone
membership, and global pose satisfaction does not directly specify alert
deadlines or unnecessary-warning behavior. Position-only 0.5-m/0.7-s diagnostic
cross-tabs are also saved and clearly separated from the original contracts.

## C. Established error-triggered synchronization under final criteria

The comparator is a first-order dead-reckoning divergence trigger: send when
source position differs by at least 0.5 m from its last sent position/velocity
prediction, or after a 0.7-s heartbeat. Transmission decisions use no reference.
This is an established-rule adaptation, not a full reproduction of PBS.
Both held and extrapolating receivers are evaluated with matched fixed-rate
controls. For extrapolation, buffered warnings add only the 0.5-m margin,
because the predicted position already refers to query time. This receiver
variant must not be conflated with the hold policy's age-expanded warning.

At 50-ms added delay with buffered warnings:

| Update method | Receiver | Task passes / 10 | Mean scored transmissions |
| --- | --- | ---: | ---: |
| Fixed 5 Hz | Hold | 5 | 6464.0 |
| Error trigger | Hold | 0 | 1850.1 |
| Fixed 5 Hz | Extrapolation | 4 | 6464.0 |
| Error trigger | Extrapolation | 4 | 1850.1 |
| Fixed 1 Hz | Extrapolation | 4 | 1293.0 |

The trigger reduces mean transmissions by about 71.4% versus fixed 5 Hz.
With extrapolation it passes the same four recordings: playground00 and the
three street recordings. This is observed agreement, not an equivalence proof.
Fixed 1 Hz also passes those four with fewer updates, so these results do not
establish trigger superiority. Under hold, every recording has at least one
outside-buffer warning; parking01/02 also have late or absent warnings.
Source divergence control therefore does not by itself enforce the alert task.

## Revision value

These experiments directly answer the questions about optimization versus
greedy, aggregate state checks versus application outcomes, and online
error-aware comparison. They support task-specific evaluation and useful
offline benchmarks, not a claim that our scheduler dominates alternatives.
The final audit reproduces all 60 frozen primary task labels and all nine
previous planning optima. Outputs are in `results/frozen_task_method_comparison_v2`.
