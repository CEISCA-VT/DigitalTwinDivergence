# Revision workspace: start here

This is the entry point for writing the revised paper from the audited
evidence. The earlier `manuscript/` source directory has been removed for the
rewrite. Its figures are preserved in `figures/manuscript_archive/`.

For a section-by-section writing map and reviewer-response checklist, open
[REWRITE_MAP.md](REWRITE_MAP.md). For the three final matched comparisons,
read [the results report](frozen_task_method_comparison.md).

## Frozen decisions

The base replay protocol is `configs/revision_primary_protocol.json`.
For the work-area task, the current [task configuration](../configs/revision_task_acceptance.json)
supersedes its sample-level acceptance rule. Both are post-analysis
freezes for the rewrite, not prospective preregistration.

- Primary i2Nav source: saved past-only learned corrections with the original
  GNSS-aided EKF where GNSS is available. The genuine source ablation disables
  only GNSS measurements, keeping motion outputs and initialization fixed.
- Primary receiver replay: hold, asynchronous queries, 100-ms assumed source
  processing, paired 10-Hz/0-ms, 5-Hz/50-ms, and 2-Hz/200-ms delivery.
- Declared application inputs: non-certified monitoring, 3-m/s speed envelope,
  3.5-m buffer, 1-s deadline, 0.1-s actuation allowance, 0.5-m position tolerance.
- Derived asynchronous age limit: 0.7 s after reserving the worst 0.2-s query
  gap. Processing and network delay count toward age, not as extra allowances.
- Work-area task acceptance: every observed entry warned within 0.9 s,
  no warning query more than 3.5 m outside the zone, complete evidence,
  and both entry and outside-buffer exposure. All three seeds must succeed.
  Sample-level state metrics remain diagnostics for this application. The
  previous 95% joint/observability and 1-s burst rule belongs to the historical
  state-contract analysis; do not reuse it as task acceptance.
- EuRoC: measured OpenVINS release times, asynchronous queries and zero
  reference shift as the primary slice; aligned-query and reference-shift
  results are sensitivity analyses. MAV contracts remain platform-specific.

## Evidence map

| Question | Current evidence directory | Explanation |
| --- | --- | --- |
| Which recordings satisfy the two-sided alert task? | [Task outcomes](../evidence/revision_task_snapshot/entry_task_criteria_warning_region/per_recording.csv) | [Warning-region report](entry_task_warning_region_results.md) |
| Does changing delivery restore task success? | [Paired recovery ledger](../evidence/revision_task_snapshot/task_screening_planning_final/recovery.csv) | [Task experiments](task_screening_planning_results.md) |
| Can an offline schedule meet the task with fewer updates? | [Planner results and fixed controls](../evidence/revision_task_snapshot/task_screening_planning_final) | [Task experiments](task_screening_planning_results.md) |
| Can strict task success be predicted on new recordings? | [Nested screening](../evidence/revision_task_snapshot/task_screening_planning_final/screening_summary.csv) and [prefix results](../evidence/revision_task_snapshot/task_screening_prefix_diagnosis_final/summary.csv) | [Screening diagnosis](task_screening_diagnosis.md) |
| Does GNSS improve the same source model? | `results/gnss_ablation_exact` | `docs/gnss_ablation_exact.md` |
| Where do source/reference/timing effects enter? | `results/source_receiver_revision_audit_final` | `docs/source_receiver_revision_audit.md` |
| How does an established error-aware update rule behave? | `results/error_aware_alert_comparison` | `docs/error_aware_alert_comparison.md` |
| How do scheduling methods compare under the final task criteria? | [Final comparison snapshot](../evidence/revision_task_comparison_snapshot) | [Matched comparison report](frozen_task_method_comparison.md) |
| Do the original state checks predict the final task outcome? | [Original-contract cross-tabs](../evidence/revision_task_comparison_snapshot/legacy_state_task_summary.csv) | [Matched comparison report](frozen_task_method_comparison.md) |
| Why can older states have smaller error? | [Source/movement decomposition](../evidence/revision_service_diagnostics_snapshot/decomposition_per_recording.csv) | [Exploratory diagnostics](exploratory_service_diagnostics.md) |
| Can the same twin support a second monitoring decision? | [Movement classification](../evidence/revision_service_diagnostics_snapshot/motion_per_recording.csv) | [Exploratory diagnostics](exploratory_service_diagnostics.md) |
| How do age, error and AoII rank delivery choices? | [Retrospective metric choices](../evidence/revision_service_diagnostics_snapshot/retrospective_metric_choices.csv) | [Exploratory diagnostics](exploratory_service_diagnostics.md) |
| Does an adapted AoII threshold rule improve the frozen warning task at matched attempts? | [AoII pilot snapshot](../evidence/aoii_baseline_pilot_snapshot) | [Pilot protocol, results and no-go audit](aoii_baseline_pilot.md) |
| Does the age-expanded warning policy change delivery outcomes? | [Margin sensitivity](../evidence/revision_final_checks_snapshot/warning_per_recording.csv) | [Final checks](revision_final_checks.md) |
| What can existing UGV transport logs and local timing establish? | [HTTP audit](../evidence/revision_final_checks_snapshot/ugv_http_trace_audit.csv) and [forward timing](../evidence/revision_final_checks_snapshot/local_forward_timing.json) | [Final checks](revision_final_checks.md) |
| Does the framework apply to an aerial platform? | `results/euroc_openvins_evidence` | `docs/euroc_openvins_result_audit.md` |
| Does screening transfer across environments? | `results/environment_holdout_evidence` | `docs/environment_building_holdout_diagnosis.md` |
| Can GNSS quality flag unsupported state recommendations? | [Summary](../evidence/revision_support_snapshot/summary.csv), [per recording](../evidence/revision_support_snapshot/per_recording.csv), [motion controls](../evidence/revision_support_snapshot/motion.csv) | [Exploratory support audit](environment_support.md) |
| What changes under shared-link contention? | `results/revision_matched_network_100ms_final` | `docs/revision_stage2_results.md` |
| What happens to the frozen alert task under captured packet arrivals? | [Supported-window snapshot](../evidence/supplement_netem_task_snapshot) | [Netem task and nonmonotonicity audit](supplement_netem_task_diagnosis.md) |
| How do planning and online policies compare? | `results/revision_matched_planner_policies_v2` | `docs/revision_stage2_results.md` |
| What do alternative acceptance thresholds show? | `results/revision_alert_thresholds` | `docs/alert_threshold_justification.md` |

`evidence/revision_snapshot/` is the compact Git-tracked copy of selected
tables, manifests, and paired recording-bootstrap intervals. It can be read
without raw data or training banks. Its manifest hashes every included file.
Full raw datasets, model checkpoints, and most `results/` artifacts are not
shipped in Git. This snapshot is analysis evidence, not an end-to-end archive.
The environment-held-out task directories still require the preserved Falcon
bank for independent retraining/replay auditing.

The [supplement netem task snapshot](../evidence/supplement_netem_task_snapshot)
contains nine 180-s capture audits, supported-window task summaries, paired
recording-level differences, and a full-recording factorial explanation of
`building00` and `parking00`. Verify it with
`python -m scripts.freeze_supplement_netem_task --verify-only`. The 67 windows
and nine captures are repeated observations within ten recordings, not new
independent trials or continuous full-recording network traces.

The separate [source-semantic AoII pilot snapshot](../evidence/aoii_baseline_pilot_snapshot)
preserves the predeclared protocol, outer-fold selections, matched-attempt
outcomes, and a 360-replay audit. Verify the compact tables and hashes with
`python -m scripts.freeze_aoii_baseline_pilot --verify-only`. Its task-improvement
verdict is **no-go**: no AoII development selection meets the warning guardrail
and none of the ten recordings strictly passes under the tested AoII policies.
This is an adapted threshold rule, not a reproduction or refutation of a
published AoII-optimal policy. See [the pilot report](aoii_baseline_pilot.md).

The separate [task snapshot](../evidence/revision_task_snapshot) contains the
latest checked tables, per-fold predictions, nine planner action files, and
their hashes. On a checkout without the raw banks, run
`python -m scripts.freeze_task_evidence --verify-only` to verify it.
To rebuild from local experiment outputs and replay the saved schedules
against source trajectories, run
`python -m scripts.freeze_task_evidence --output results/task_snapshot_repeat`.

Use the task snapshot for rewrite figures: buffered GNSS-aided task passes
are 4/10 ideal, 5/10 practical, and 1/10 degraded. Four recover from degraded
to ideal, five fail both, and one passes degraded only. Buffered planning
qualifies six recordings with median 44.0% savings versus the best qualifying
fixed rate on those six. Task screening selects no settings at the development
criterion; adding prefix features did not establish a reliable improvement.

The [final comparison snapshot](../evidence/revision_task_comparison_snapshot)
adds matched task greedy/optimal schedules, error-triggered controls under hold
and extrapolation, and original-state-contract versus task cross-tabs. Verify
it without raw data with `python -m scripts.freeze_task_comparison --verify-only`.
It reproduces all 60 frozen primary task labels and nine planning optima.
Task greedy equals optimal cost in all nine feasible recording-policy cases.
With extrapolation, the error trigger and fixed 1/5 Hz pass the same four
recordings; fixed 1 Hz uses fewer transmissions than the trigger. Use these
final task comparisons rather than historical comparator miss fractions when
reporting final task qualification. Older comparisons remain supporting evidence.

The [service-diagnostics snapshot](../evidence/revision_service_diagnostics_snapshot)
adds the exact source/age error decomposition, a one-second movement decision
with three resolution thresholds, and retrospective AoII metric rankings.
Verify it with `python -m scripts.freeze_service_diagnostics --verify-only`.
These are exploratory additions, not new frozen alert criteria. Include the
movement contrast and decomposition compactly; keep AoII supporting, without
claiming an AoII-optimal online policy reproduction or superiority.

The [final-check snapshot](../evidence/revision_final_checks_snapshot) isolates
warning-policy sensitivity, audits 20 measured UGV HTTP trials, and preserves
a local checkpoint-forward benchmark. Run
`python -m scripts.freeze_final_revision_checks --verify-only`.
Fixed margins are sensitivity variants, not replacements selected to improve
pass counts. HTTP round-trip times are not one-way delay or packet loss.
The forward benchmark does not measure the deployed sensor-to-release pipeline;
100ms remains an assumed primary processing allowance. Reproduction is local
automated replay, not an independent-person or second-host verification.

## How to interpret the consolidated results

The separate [online service-aware pilot](service_aware_pilot.md) is complete
and audited. Its [compact snapshot](../evidence/service_aware_pilot_snapshot/)
preserves the protocol, development candidates, selections and held-out
outcomes. All adaptive selections fell back to periodic transmission because
no candidate met the development unnecessary-warning guardrail. This is a
**no-go for adding an online policy advantage to the paper**, not evidence
that all service-aware scheduling is ineffective. Verify it without raw banks
using `python -m scripts.freeze_service_aware_pilot --verify-only`.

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
