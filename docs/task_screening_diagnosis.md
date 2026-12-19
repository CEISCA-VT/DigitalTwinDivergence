# Diagnosis of task-based screening

The manuscript and task criteria are unchanged. This is an exploratory
follow-up to an observed screening failure, not an untouched confirmatory
test. Fixed candidate models and development-only selection are evaluated
within the existing outer-excluded source folds. No evaluation reference,
post-prefix behavior or outer-test labels enter fitting or cutoff selection.

## Why the original screening abstains

The strict label means every entry must be timely and every warning query
must stay within the allowed region. Rate and delay cannot identify which
recording has sufficient source accuracy to satisfy those obligations.
Among the 120 buffered outer-test cases there are 35 passes, 44 failures
only from outside-buffer warnings, nine only from missed deadlines, and 32
from both. Direct-position outcomes are 17 passes, eight outside-only,
55 deadline-only, and 40 both.

At a given rate and delay the historical surface assigns the same score
to recordings with different outcomes. In EVERY outer fold there are failed
cross-fitted development cases at the maximum surface score. Keeping ties
together and requiring zero observed development false approvals therefore
places the cutoff above the maximum score. This is an expected consequence
of overlapping scores, not a plotting or numerical defect. Cross-fitted
surface scores use eight recordings; the final surface uses nine. Their
discrete grids also differ. That calibration-size issue is worth noting,
but it does not explain away the failure: low fixed test cutoffs already
produce many false approvals.

The label also asks for no errors over complete recordings of different
durations and numbers of entries. Longer exposure gives more opportunities
to fail. None of these are independent timestamp-level trials. A prefix
predictor must anticipate the whole subsequent path and its source errors,
not merely the average effect of a delivery setting.

## Improvements tested without changing the criteria

`scripts/diagnose_task_screening.py` adds first-prefix motion and GNSS
measurement-quality features to rate, delay and their interaction. Only
samples through elapsed 29.9 s are read, reserving the declared 100-ms
processing interval before screening begins at 30 s. Features include speed,
turning, acceleration, model-correction magnitudes, source displacement,
GNSS observation rate, reported uncertainty, and time since the last prefix
GNSS observation. Reference columns are explicitly excluded.

Models are standardized logistic regression with C=0.1 or C=1, and shallow
trees with depth two or three. Scaling is fitted on development data only.
For each outer recording, inner cross-fitting excludes the scored recording
from predictor fitting. The nine development source pipelines exclude the
outer test recording. Seeds are aggregated within each physical recording.
The unchanged development rule maximizes accepted cases with zero observed
false approvals. Candidate method selection also uses development results,
not which model looks best on the outer tests.

| Buffered method | Accepted held-out cases | Incorrect approvals |
| --- | ---: | ---: |
| Prefix logistic C=0.1 | 5 | 5 |
| Prefix logistic C=1 | 3 | 3 |
| Prefix tree depth two | 0 | 0 |
| Prefix tree depth three | 0 | 0 |
| Development-selected candidate | 0 | 0 |

Direct-position candidates also accept no held-out cases. Undefined risk at
zero acceptance must not be reported as zero risk. All logistic false
approvals occur on building02. Its nearly stationary initial prefix and
small reported GNSS uncertainty look favorable, but do not establish its
later physical error or warning correctness. Reported measurement uncertainty
is not a verified bound on the source estimator's error.

## Conclusion

No useful, reliable screening improvement was established by these additions.
The safe selected behavior remains abstention, while aggressive candidates
fail on an unseen recording. This does not prove task prediction impossible;
it shows that the tested early motion/GNSS features and ten-recording study
do not demonstrate it. Do not weaken the task criteria, accept a chosen
amount of test failure, or tune a cutoff on building02 to obtain a nicer
screening result.

For the rewrite, keep offline task planning distinct from prospective task
screening. The former has reference-informed replay-verified schedules;
the latter cannot see future reference error. State-contract screening can
remain a separate experiment but must not be relabeled as task screening.
An online task monitor or longer diagnostic prefix would be a different
protocol requiring a new, later evaluation window, not a retrospective fix
to these labels.

Outputs: `results/task_screening_prefix_diagnosis_final/`. Reproduce with
`python -m scripts.diagnose_task_screening --output results/task_screening_prefix_repeat`.
Tests: `python -m unittest tests.test_task_screening_diagnosis tests.test_task_screening_planning -v`.
Seven tests pass, including future/reference perturbation invariance, changed
input-hash rejection, planner replay and exhaustive short-schedule comparison.
All 9,600 prediction rows pass outer/held-recording exclusion checks and all
saved output hashes match their manifest.
