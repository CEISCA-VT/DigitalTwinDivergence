# Three exploratory follow-ups on saved source trajectories

No manuscript changes. These analyses do not replace the frozen task outputs.
Audited local outputs: `results/exploratory_service_diagnostics_audited/`.
Versioned evidence: `evidence/revision_service_diagnostics_snapshot/`.
The initial `results/exploratory_service_diagnostics/` run is retained but is
not the versioned reporting source.

```powershell
python -m scripts.explore_service_diagnostics --output results/service_diagnostics_repeat
python -m scripts.freeze_service_diagnostics --source results/service_diagnostics_repeat --output results/service_diagnostics_snapshot_repeat
python -m scripts.freeze_service_diagnostics --verify-only
python -m unittest tests.test_service_diagnostics -v
```

Use fresh output directories for reruns. Freezing replays all 60 source
trajectories and compares every CSV to the repeat, then checks seed grids,
recording aggregates, metric choices and all 120 frozen held-task outcomes.
Verification alone needs the Git-tracked snapshots, not raw trajectories.
The specification is written before evaluation; this is exploratory analysis,
not prospective preregistration or independent application validation.

## 1. Exact source/age error decomposition: include a compact explanation

For held planar positions, receiver error is the vector sum of source error
at the selected timestamp and physical movement since that timestamp.
Squared error is source squared error plus movement squared error plus twice
their dot product. Negative dot products indicate cancellation, not necessarily
that an older state is better than every fresher candidate.

All 60 saved GNSS-aided/free source trajectories and three delivery conditions
were evaluated with asynchronous queries and 100-ms processing. Numerical
identity residuals are checked against 1e-10. Metrics are averaged within seed
and then equally across recordings.

| Source / condition | Source MSE | Movement MSE | Cross term | Receiver MSE |
| --- | ---: | ---: | ---: | ---: |
| GNSS aided, ideal | 23.5175 | 0.0410 | -0.0178 | 23.5406 |
| GNSS aided, degraded | 23.4940 | 0.5669 | -0.0650 | 23.9960 |
| GNSS free, ideal | 226.6853 | 0.0410 | -0.2473 | 226.4790 |
| GNSS free, degraded | 226.5577 | 0.5669 | -0.9097 | 226.2150 |

Units are m^2. Opposing components occur on about 48.7% of nonzero-component
queries in aided runs and 54.7% in GNSS-free runs, using recording averages.
Source selection changes the source term slightly across delivery conditions.
In the GNSS-free aggregate, cancellation is enough for degraded delivery to
have slightly lower receiver MSE despite greater age. In the aided aggregate,
degraded delivery is worse. This explains nonmonotonic accuracy without
claiming staleness is generally beneficial. These aggregate values do not
reproduce the original centered-feature building00 case.

Recommendation: one short methodological identity and a concise result,
with the per-recording decomposition in supporting material. It explains a
reviewer concern but the identity itself is not novel.

## 2. Second service: sampled movement monitoring

The service decides whether displacement over the completed previous second
exceeds 0.2 m, comparing receiver-based decisions with reference-based decisions.
This is a declared monitoring resolution, not an industry standard or a
threshold derived from the zone-alert task. Sensitivities use 0.1 and 0.5 m.
No post-hoc task-pass fraction is introduced. Both missed movement and false
movement are measured, along with longest wrong-decision episodes.

| Aided source condition | Hold balanced accuracy | Prediction balanced accuracy |
| --- | ---: | ---: |
| Ideal | 99.11% | 99.70% |
| Practical | 97.66% | 99.60% |
| Degraded | 95.74% | 96.25% |

All ten recordings contain both classes at the primary threshold, but several
have only 34-56 stopped queries compared with over 10,000 moving queries.
Use balanced accuracy, not the over-99.9% raw query accuracy. Values are
recording means after averaging seeds, not independent timestamp trials.
Practical held balanced accuracy is 97.01%, 97.66%, and 97.61% at the three
resolution thresholds. Thus the conclusion is not confined to 0.2 m.

This gives a second real decision using the same twin. Relative movement can
be represented well while absolute boundary alerts fail. Do not compare its
balanced-accuracy percentage directly with the alert task's zero-failure
recording-pass percentage; they measure different requirements.

Recommendation: include a compact service contrast, not another full section
or a new safety claim. Keep confusion counts and threshold sweeps in the supplement.

## 3. AoII diagnostic: useful context, not superiority evidence

Following the incorrect-information-age idea in Maatouk et al., IEEE TWC 2023
(DOI 10.1109/TWC.2022.3213227), we use binary incorrectness and linear elapsed
time since the last correct query. Two definitions are evaluated: position
error exceeding 0.5 m, and binary zone-membership mismatch. These are sampled
query diagnostics with possible left censoring at the initial query, not a
reproduction of the paper's optimal policy or continuous-time error history.

Mean age, mean position error, position AoII and zone AoII are each minimized
retrospectively across ideal/practical/degraded choices per recording. This
uses reference outcomes and is explicitly an offline diagnostic, not a
deployable selector or held-out learned model. All ties are retained.

For aided-source hold and buffered warnings, at least one of the three settings
passes the task on six recordings. Choosing minimum mean age, position error
or zone AoII yields four passing recordings. Position AoII yields five, rescuing
parking00 by choosing degraded delivery but still missing practical-only building00.
On parking00, position AoII is 215.52 s degraded versus 461.22 s ideal; the former
passes the task and the latter fails. AoII therefore reveals useful behavior
that mean age misses; it should not be characterized as an inherently weak metric.

This is evidence that objective choice changes delivery rankings, not that our
framework outperforms AoII. AoII can itself be defined with application-specific
incorrectness, so its distinction from task evaluation requires careful writing.
Recommendation: one related-work/results paragraph or a supplementary table.
Do not add a headline claim or a large baseline figure based on this diagnostic.
