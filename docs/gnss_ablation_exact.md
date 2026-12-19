# Genuine GNSS measurement ablation

## Protocol

`scripts/compare_gnss_ablation.py` reuses all 30 saved causal outer-test
motion correction streams and covariance multipliers. It calls the original
`i2nav_loso_ablation.evaluate_predictions` EKF evaluator twice, once with the
original GNSS input and once with `sequence.gnss=None`. Neither model weights
nor filter settings are fitted again. Both filters share the known initial
reference pose. This tests ongoing GNSS aiding, not unknown-pose startup.

GNSS-enabled replay reproduces all saved source trajectories with maximum
absolute coordinate/heading discrepancy below 1e-7 (largest 7.65e-8).
The GNSS-free and aided runs coincide on parking01/parking02, where GNSS is
absent. The aided mode retains the original reference-based GNSS origin
registration, including the three post-start anchors described in
`docs/source_receiver_revision_audit.md`. This ablation does not remove that
reference dependence from the aided arm or establish independent reference
and GNSS measurement noise.

The receiver protocol is identical in both arms: asynchronous queries,
100-ms assumed processing, receiver hold, frozen work-area task, and a
0.7-s age limit. No additional OEM7 offset filter is applied. Saved trajectories,
per-seed source and task metrics, alert events, replay checks, and output
hashes are under `results/gnss_ablation_exact/`.

## Results

Mean recording-level source position RMSE after the initial 30-s warmup:

| Source | RMSE (m) |
| --- | ---: |
| GNSS-free | 12.289 |
| GNSS-aided | 2.762 |

All eight GNSS-equipped recordings improve; the two without GNSS are unchanged.
This is a 77.5% reduction in the mean recording-level RMSE, not a pooled
timestamp RMSE. Seeds are averaged within each physical recording.

Under practical 5-Hz/50-ms delivery, the repeated boundary-event outcomes are:

| Alert rule | GNSS-free misses | GNSS-aided misses |
| --- | ---: | ---: |
| Direct position | 334/924 | 290/924 |
| Buffered warning | 235/924 | 113/924 |

For buffered warnings the mean false-alert query fraction also falls from
2.65% to 1.12%. The counts combine seeds and virtual boundaries, so they
are not 924 independent trials. GNSS materially improves the application
outcome, but does not make this strict task broadly qualified.

With seeds averaged within recordings and the worst seed's failure episode
used for the burst check, the full 95% joint / 95% observable / 1-s burst
contract qualifies zero GNSS-free recordings under every delivery condition.
GNSS-aided sources qualify one of ten under ideal delivery and none under
practical or degraded delivery. Mean joint satisfaction under practical
delivery rises from 0.051 to 0.308.

Buffered alert misses decrease under degraded delivery in both arms because
the warning reach expands with state age. This is a more conservative alert
rule, NOT evidence that old states improve fidelity. In the aided arm the
mean false-alert query fraction rises from 0.95% under ideal delivery to
1.63% under degraded delivery. Physical/joint satisfaction deteriorates.

## Interpretation

The controlled ablation establishes that ongoing GNSS aiding, not a change
to the learned motion corrections, accounts for a substantial part of the
saved source's global accuracy. Better source accuracy reduces task misses,
while the receiver contract still exposes failures under delivery impairment.
Use this comparison in place of describing the second OEM7 correction as
the introduction of GNSS to an otherwise GNSS-free source. The conclusion
is about separating source quality, communication, and service decisions,
not a new state-estimation accuracy claim.

Run from the repository root:

```bash
python -m scripts.compare_gnss_ablation --output results/gnss_ablation_exact_repeat
```

The original source bank and manuscript were not changed.
