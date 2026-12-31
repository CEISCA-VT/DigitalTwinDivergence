# Sensitivity checks on saved results

These checks show how the pass counts change when the limits, warning margins and receiver change. They read the tables already saved in `evidence/`. No estimator or delivery replay is rerun, and no existing file in the repository is changed.

All four checks are exploratory. They were designed after the main results were known.

## Run it

From the repository root, with Python and pandas installed:

```
python scripts/recompute_saved_results.py . evidence/revision_sensitivity_checks
```

There is no random step. The input tables are from commit `bb6e524`.

## Setup

- Ten i2Nav recordings, GNSS-aided source.
- A recording passes only if all three seeds (42, 1042, 2042) pass.
- Degraded is 2 Hz with 200 ms delay, practical is 5 Hz with 50 ms, ideal is 10 Hz with 0 ms.
- "Recovered" means a recording fails at degraded delivery and passes at ideal delivery.

## E02: Limit on unnecessary warnings

The limit is the share of queries outside the buffer, per seed, that may give a warning. Late and missed warnings are never allowed.

| Limit | Degraded | Practical | Ideal | Recovered |
| --- | --- | --- | --- | --- |
| 0% (current rule) | 1 | 5 | 4 | 4 |
| 0.01% | 1 | 5 | 4 | 4 |
| 0.02% | 4 | 5 | 4 | 1 |
| 0.03% | 5 | 5 | 4 | 0 |
| 0.1% | 6 | 6 | 5 | 0 |
| Late and missed warnings only | 8 | 6 | 5 | 0 |

The four recovered recordings had no late or missed warnings at degraded delivery. They failed on 18 to 36 unnecessary warning queries each, summed over three seeds. The nonzero limits are examples and do not come from an application.

## E03: Receiver and warning margin

Zero limit on unnecessary warnings.

| Setup | Degraded | Practical | Ideal | Recovered |
| --- | --- | --- | --- | --- |
| Hold, margin grows with age (current rule) | 1 | 5 | 4 | 4 |
| Hold, fixed 2.6 m | 1 | 5 | 5 | 4 |
| Hold, fixed 0.5 m | 3 | 4 | 4 | 1 |
| Hold, fixed 3.5 m | 0 | 0 | 1 | 1 |
| Predict, fixed 0.5 m | 4 | 4 | 4 | 0 |

The predicting receiver also uses a smaller margin, so compare it with hold at a fixed 0.5 m. The counts for every saved rate and delay are in `E03_rate_delay_grid.csv`.

## E04: Joint satisfaction threshold

Recording and service pairs that qualify, out of 40. The observability limit stays at 0.95.

| Threshold | Practical | Recovered |
| --- | --- | --- |
| 0.70 | 30 | 29 |
| 0.80 (current rule) | 19 | 29 |
| 0.85 | 13 | 25 |
| 0.90 | 4 | 18 |
| 0.95 | 2 | 8 |

Counts for each service, and for thresholds 0.50, 0.60 and 0.75, are in `E04_threshold.csv`.

## E05: Longest continuous failures

A recording can pass at 0.80 and still fail for a long stretch. At practical delivery, global pose on street02 is within limits 84% of the time but fails for up to 30.2 s in a row. On street01 it is 91% and up to 21.8 s. These are the largest values over three seeds. All recordings and services are in `E05_longest_failure_all.csv`.

## Limits

- Ten recordings from one ground robot. The recordings are the independent units, not the seeds, queries or delivery settings.
- Only delivery settings already saved in the repository are covered.
