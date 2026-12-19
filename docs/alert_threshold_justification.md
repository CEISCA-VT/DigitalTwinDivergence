# What the alert data can justify about pass fractions

`python -m scripts.analyze_alert_thresholds` analyzes the saved work-area alert outputs without retraining. It compares the task's mean-across-seed joint pass fraction with actual boundary-entry decisions for ten physical recordings under three paired delivery conditions. The primary diagnostic here uses the causal GNSS-corrected source, asynchronous queries, 100-ms processing, a held receiver state, and direct-position alerts. The three conditions on each recording are repeated measurements, not 30 independent trials. A separate buffered-alert sweep is also saved.

For illustration, define an alert outcome as acceptable when at most 5% of its replayed entries miss the deadline and the mean false-alert fraction across its boundary/seed tests is at most 5%. These numbers are **illustrative diagnostic targets**, not requirements supplied by an operator or an industry standard. False-alert fractions are not counts of independent alarms. Results are in `results/revision_alert_thresholds/`.

| Joint pass requirement | Accepted of 30 sequence-delivery cells | Accepted meeting illustrative alert target | Accepted missing target | Rejected despite meeting target |
| ---: | ---: | ---: | ---: | ---: |
| 0.50 | 11 | 10 | 1 | 4 |
| 0.60 | 9 | 9 | 0 | 5 |
| 0.70 | 5 | 5 | 0 | 9 |
| 0.80 | 3 | 3 | 0 | 11 |
| 0.90 | 2 | 2 | 0 | 12 |
| 0.95 | 1 | 1 | 0 | 13 |

In the ten ideal-delivery recording cases alone, all six recordings with joint satisfaction of at least 0.50 meet this illustrative target. The 0.80 cutoff accepts only two, and 0.95 accepts one. Thus the observed alert results do not single out 0.80 or 0.95 as the correct fraction. Higher cutoffs are more selective, but they discard cases with acceptable observed alert outcomes. The comparison is not a safety validation: virtual boundaries and multiple model seeds on one recording do not create independent physical trials.

As a selection diagnostic, each physical recording was held out in turn. On the other nine recordings, the lowest candidate pass fraction from 0.50 to 0.95 with zero observed false approvals was selected, then applied unchanged to the held recording's three delivery conditions. This selected 0.60 in nine folds and 0.50 in one, accepting ten held-out cells overall with one false approval relative to the illustrative alert target. The result illustrates how even a development-only cutoff can fail on a new recording; it does not endorse 0.60 as a deployment requirement.

Observability is 1.0 in all 30 matched cells, so this dataset cannot distinguish a 0.95 evidence-availability requirement from looser alternatives. The task's one-second maximum failure episode is a separate declared continuity requirement; changing only the average pass fraction cannot replace it.

**Manuscript implication:** The original 0.80 joint and 0.95 observability fractions should remain clearly identified as common study operating requirements, with their sensitivity shown. The alert-task position and age budgets have an explicit declared task derivation. Its 0.95 joint fraction and one-second burst rule still require an application-level risk tolerance to become operational specifications. Do not claim that the current alert replay empirically proves any one of these fractions is uniquely correct.
