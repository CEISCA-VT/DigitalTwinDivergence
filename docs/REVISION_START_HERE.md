# Revision workspace: start here

This is the entry point for writing the revised paper from the audited
evidence. `manuscript/main.tex` is the working manuscript, not a complete
description of the newly consolidated revision evidence yet.

## Frozen decisions

The machine-readable protocol is `configs/revision_primary_protocol.json`.
This is a post-analysis freeze for the rewrite, not retrospective
preregistration. It preserves the existing application scenario rather
than choosing requirements to maximize passes.

- Primary i2Nav source: saved past-only learned corrections with the original
  GNSS-aided EKF where GNSS is available. The genuine source ablation disables
  only GNSS measurements, keeping motion outputs and initialization fixed.
- Primary receiver replay: hold, asynchronous queries, 100-ms assumed source
  processing, paired 10-Hz/0-ms, 5-Hz/50-ms, and 2-Hz/200-ms delivery.
- Declared application inputs: non-certified monitoring, 3-m/s speed envelope,
  3.5-m buffer, 1-s deadline, 0.1-s actuation allowance, 0.5-m position tolerance.
- Derived asynchronous age limit: 0.7 s after reserving the worst 0.2-s query
  gap. Processing and network delay count toward age, not as extra allowances.
- Study acceptance: 95% joint satisfaction, 95% observability, 1-s maximum
  failure episode. These are declared quality choices, not industry standards
  or guaranteed alert probabilities. No operator-approved event miss limit is
  established. Report actual events separately.
- EuRoC: measured OpenVINS release times, asynchronous queries and zero
  reference shift as the primary slice; aligned-query and reference-shift
  results are sensitivity analyses. MAV contracts remain platform-specific.

## Evidence map

| Question | Current evidence directory | Explanation |
| --- | --- | --- |
| Does GNSS improve the same source model? | `results/gnss_ablation_exact` | `docs/gnss_ablation_exact.md` |
| Where do source/reference/timing effects enter? | `results/source_receiver_revision_audit_final` | `docs/source_receiver_revision_audit.md` |
| How does an established error-aware update rule behave? | `results/error_aware_alert_comparison` | `docs/error_aware_alert_comparison.md` |
| Does the framework apply to an aerial platform? | `results/euroc_openvins_evidence` | `docs/euroc_openvins_result_audit.md` |
| Does screening transfer across environments? | `results/environment_holdout_evidence` | `docs/environment_building_holdout_diagnosis.md` |
| What changes under shared-link contention? | `results/revision_matched_network_100ms_final` | `docs/revision_stage2_results.md` |
| How do planning and online policies compare? | `results/revision_matched_planner_policies_v2` | `docs/revision_stage2_results.md` |
| What do alternative acceptance thresholds show? | `results/revision_alert_thresholds` | `docs/alert_threshold_justification.md` |

`evidence/revision_snapshot/` is the compact Git-tracked copy of selected
tables, manifests, and paired recording-bootstrap intervals. It can be read
without raw data or training banks. Its manifest hashes every included file.
Full raw datasets, model checkpoints, and most `results/` artifacts are not
shipped in Git. This snapshot is analysis evidence, not an end-to-end archive.
The environment-held-out task directories still require the preserved Falcon
bank for independent retraining/replay auditing.

## How to interpret the consolidated results

Paired intervals resample physical recordings, not seeds, queries, or virtual
boundaries. There are ten i2Nav recordings. Seeds are aggregated within
recording, conditions remain paired, and intervals are descriptive percentile
bootstrap intervals with no multiple-comparison adjustment.

- GNSS lowers mean recording-level source RMSE by 9.53 m (95% interval
  5.20 to 14.11 m reduction). Practical-delivery buffered miss fraction falls
  by 15.44 percentage points (8.58 to 22.18 points reduction).
- The dead-reckoning comparator saves 3.57 updates/s against fixed 5 Hz.
  At 50-ms delay, its buffered miss-fraction difference is +0.014 percentage
  points (interval -0.292 to +0.269). That does not establish equivalence or
  superiority. Joint satisfaction falls by 8.89 percentage points (3.56 to
  14.29 points reduction). The comparator has first-order prediction in ALL
  arms, so do not merge its values with the primary held-receiver experiment.
- Previously named false-alert query fractions count warnings while outside
  the zone, including intended early warnings. Call them **outside-zone alert
  fractions**, not false-alarm rates. Event counts and query fractions use
  different denominators.
- GNSS aiding uses the original reference-based origin registration. Three
  recordings use a post-start reference anchor before scoring warmup. Explain
  this rather than claiming a wholly reference-free source.
- Keep the building screening failures, strict task qualification failures,
  and difficult OpenVINS flight visible. These identify what the framework
  diagnoses, not defects to hide by changing thresholds.

## Reproduction and navigation

Run in the project Python environment from the repository root:

```bash
python -m unittest tests.test_revision_consolidation tests.test_error_aware_alerts tests.test_alert_thresholds
python -m scripts.consolidate_revision_evidence --output results/revision_snapshot_repeat
```

The consolidation requires the local result inputs above. To rebuild the
source experiments, use the commands in their individual audit reports.
Do not overwrite frozen evidence directories. Use a new output directory and
compare manifests before replacing any snapshot.

Historical results remain under their original paths. `docs/paper_submission.md`
describes the earlier submission package. `docs/revision_core_handoff.md` and
`docs/revision_evidence_freeze.md` are earlier evidence inventories. They are
not the authority for the latest source comparison. Presentation generators
and `output/` are separate communication artifacts, not scientific inputs.

## Rewrite checklist

1. Lead with service-specific receiver qualification and delivery recovery.
2. Describe GNSS, source availability, and reference registration accurately.
3. Separate the application scenario, derived budgets, and declared acceptance.
4. Present paired source/task evidence, realistic networking, environment
   holdout, and EuRoC as distinct tests of the framework.
5. Describe dead reckoning as an established-rule adaptation, not a complete
   reproduction of multi-object prediction-based scheduling.
6. Put detailed sweeps and training settings in supporting material, then
   map every reviewer response to a method, table, figure, or audit.
