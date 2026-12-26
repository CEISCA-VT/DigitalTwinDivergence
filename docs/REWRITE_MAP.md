# Manuscript rewrite map

Start with [the frozen protocol and evidence index](REVISION_START_HERE.md).
This is an organizational guide, not revised manuscript text. The working
manuscript and its figures have not been changed by this packaging step.

## Where to look

| Directory | Role |
| --- | --- |
| `configs/` | Declared base protocol and final event-based task criteria |
| `evidence/revision_snapshot/` | Selected source, network, platform and historical comparison tables |
| `evidence/revision_task_snapshot/` | Final task outcomes, recovery, nested screening and original planner witnesses |
| `evidence/revision_task_comparison_snapshot/` | Final matched scheduling, online controls and state/task cross-tabs |
| `evidence/revision_service_diagnostics_snapshot/` | Exploratory decomposition, movement decisions and retrospective AoII rankings |
| `evidence/supplement_netem_task_snapshot/` | Captured-arrival supported-window task replay and `building00`/`parking00` warning-factor diagnosis |
| `evidence/aoii_baseline_pilot_snapshot/` | Exploratory matched-attempt source-semantic AoII pilot; audited no-go, not a published-policy reproduction |
| `evidence/revision_final_checks_snapshot/` | Warning-margin sensitivities, UGV HTTP trace audit and local forward timing |
| `evidence/revision_support_snapshot/` | Exploratory state screening with GNSS and motion controls, not alert screening |
| `docs/` | Interpretation, assumptions and reproduction instructions |
| `scripts/` | Analysis, audit and packaging entry points |
| `tests/` | Functional and regression tests |
| `results/` | Full local generated outputs; mostly not shipped in Git |
| `public_datasets/` | Local provider data; not shipped in Git |
| `figures/manuscript_archive/` | Preserved figure assets from the removed manuscript |

Do not use presentation artifacts in `output/` as numerical sources. Do not
merge historical state-contract screening labels with final task labels.
Keep original paths intact so manifests and reproduction commands remain valid.

## Suggested ten-page narrative

Related Work is one continuous section, with approximately one page reserved
for substantive comparisons. The following are writing targets, not a guarantee
of final pagination. References count toward the ten-page target.

| Section / subsection | Evidence and intended takeaway |
| --- | --- |
| I. Introduction | Service decisions concern received states, not just source accuracy. Introduce qualification, paired recovery and offline planning. |
| II. Related Work | Compare fidelity validation, query freshness/error-aware information metrics, and synchronization/planning. Avoid claiming these ideas are individually new. |
| III-A. Source Availability and Receiver Reconstruction | `configs/revision_primary_protocol.json`; source/reference audit; actual versus assumed release delays. |
| III-B. State Diagnostics and Task Qualification | `configs/revision_task_acceptance.json`; distinguish declared scenario inputs, derived age budget and final event criteria. |
| III-C. Paired Delivery Recovery and Offline Planning | Final task snapshot; describe schedule family, reference access and certificate scope. |
| IV-A. Sources and References | `docs/gnss_ablation_exact.md`, `docs/source_receiver_revision_audit.md`, `docs/euroc_openvins_result_audit.md`. |
| IV-B. Monitoring Task and Timing | Frozen task configuration; asynchronous queries; complete evidence; early versus unnecessary warnings. |
| IV-C. Network Conditions and Comparators | `docs/revision_stage2_results.md`, final comparison report; identify held versus predicted receivers and shared-prefix controls. |
| V-A. Task Outcomes, Source Quality and Delivery Recovery | Task snapshot `entry_task_criteria_warning_region/per_recording.csv`, `task_screening_planning_final/recovery.csv`; GNSS ablation. |
| V-B. Timing and Shared-Link Contention | `results/revision_matched_network_100ms_final`; use paired per-recording differences and reported uncertainty. |
| V-C. Scheduling Under the Final Task Criteria | Comparison snapshot `planning.csv`, `policy_per_recording.csv`, `policy_summary.csv`. |
| V-D. Held-Out Screening and Environment Transfer | Task screening summary; `docs/environment_building_holdout_diagnosis.md`; state-screening matched-acceptance results separately. |
| V-E. Aerial-Platform Evaluation | OpenVINS audit and primary asynchronous, measured-release-time EuRoC outputs; platform-specific contracts. |
| VI. Discussion and Conclusion | Explain what decisions the framework supports, what the offline certificate establishes and where screening fails. |

Add the source/age vector identity as a short explanation in III-A, and use
its measured cancellation result in V-A to explain nonmonotonic behavior.
The identity is not a novelty claim. Add a compact movement-monitoring contrast
in V-A or its table: at 0.2-m one-second displacement resolution, held balanced
accuracy is 99.11% ideal, 97.66% practical and 95.74% degraded. Report class
exposure and distinguish these accuracies from strict alert-task pass counts.
Detailed thresholds and episodes belong in the supplement. Use
`docs/exploratory_service_diagnostics.md` and its versioned snapshot as sources.
AoII is a supporting metric-ranking diagnostic, not a new scheduling result;
include at most a short related-work/results observation in the main text.

Explain the warning-policy interaction in V-A using the final-check snapshot:
the primary age-expanded margin gives practical/ideal passes of 5/4, while
fixed .5m gives 4/4. Report all variants in the supplement, not a selected
replacement. In IV-C/V-B, distinguish actual HTTP transaction measurements
from simulated one-way network conditions. Use forward timing only as local
implementation context; it does not justify relabeling the assumed 100ms
as measured. Independent human/second-host reproduction remains unperformed.

In V-D, keep the zero-approval alert result separate. In the state-screening
table, pair the original 37/149 false recommendations with 9/115 after the
OEM7 prefix check (original rule when GNSS missing). This removed 28 false
and six correct recommendations, all on building00 and building01. Describe
the development maximum in IV and the post-hoc design in V-D. Keep missing-data
alternatives, motion, receiver disagreement and equivalent-delay checks in the
supplement. See [support audit](environment_support.md).

## Compact main-paper displays

- Retain the framework overview image, updating caption/context as needed.
- Task/source display: paired source ablation and per-recording task outcomes.
- Network display: matched rate comparison under shared-link loads.
- Planning table: best qualifying fixed, task greedy and optimized cost on six
  buffered feasible recordings. Greedy and optimal are equal here.
- Comparator table: fixed and error-triggered policies, matched by receiver,
  with task-pass counts and transmissions. Include the fixed 1-Hz result.
- EuRoC display: per-flight service outcomes under the primary timing protocol.
- Keep full screening curves, state/task cross-tabs, sensitivity sweeps,
  training details, UGV01 and MAGNET in supporting material as appropriate.
- Put full source/age decompositions and AoII ranking tables in supporting
  material. Avoid another large figure for these exploratory additions.

## Supplement placement for measured arrivals and warning diagnosis

Under **Delivery and Network Experiments**, report the supported-window
protocol and the three buffered rows from
`evidence/supplement_netem_task_snapshot/netem_paired_recording_differences.csv`.
The captures last 180 s and include sender pacing; this is neither a
continuous full-recording task replay nor a wireless field measurement.
Under **Work-Area Alert Task** or its sensitivity discussion, include the
compact factorial comparison in `factorial_summary.csv`. The optional
`changed_entry_examples.png` illustrates the first changed event per recording;
`changed_event_details.csv` holds all changed events. The operational diagonal
reproduces the frozen full-recording task counts. Do not substitute the
supported-window pass fractions for the main paper's 1/5/4 recording counts.
See [the full audit and interpretation](supplement_netem_task_diagnosis.md).

## Supplement placement for the AoII pilot

Under **Delivery and Network Experiments**, add a short exploratory-baseline
subsection only if the supplement has room. State the threshold/idle rule's
published source, then distinguish the source-estimated boundary bits, immediate
ACK assumption, FIFO channel, and causal exact-attempt quota wrapper from that
source model. Show the 2-Hz and 5-Hz recording-level comparisons from
`evidence/aoii_baseline_pilot_snapshot/summary.csv` and the paired intervals in
`paired_comparisons.csv`. Report both entry failures and unnecessary warnings,
the zero AoII strict passes, and the failed development guardrail. The quota
wrapper forces about 98--99% of sends, so this is not a strong test of native
AoII scheduling or an AoII-optimal benchmark. Do not replace main-paper policy
comparisons or primary delivery results with these simulated-link values.
The [pilot report](aoii_baseline_pilot.md) provides the methods and boundaries.

Build new figures from tracked CSVs, not from values read off older plots.
Display selection may need tightening after typesetting to meet ten pages.

## Reviewer-response evidence checklist

| Concern | Evidence / response anchor |
| --- | --- |
| Application meaning and aggregate thresholds | Final event criteria; `legacy_state_task_summary.csv`; failure counts by recording. |
| Future samples, processing and query alignment | Causal/ buffered controls; asynchronous timing; measured OpenVINS release times. |
| Held receiver versus prediction | `policy_summary.csv`, separated by receiver. |
| Thin networking | Shared-link, burst/jitter and measured-trace studies; distinguish simulation from capture. |
| Source drift and reference usage | Genuine GNSS ablation; explicit initialization/anchor description. |
| Second-platform evidence | Six-flight OpenVINS evaluation, including difficult flights and reference sensitivity. |
| Infeasibility assumptions | Observation-relaxed analysis; family-specific task planner feasibility; do not relabel both-condition failures as proven impossible. |
| Matched screening and service coverage | Achieved-acceptance and environment holdout studies; strict task screening accepts zero. |
| Optimization versus greedy and runtimes | `planning.csv`; nine equal feasible optima, not optimization superiority. |
| Established error-aware comparator | Final task policy tables; established-rule adaptation, not full PBS reproduction. |
| Source-error cancellation and service dependence | Service-diagnostics decomposition and balanced movement-classification results. |
| AoII relationship | Retrospective position/zone AoII rankings and a separate source-semantic matched-attempt no-go pilot; no optimality or general superiority claim. |
| Practical versus ideal reversal | Fixed warning-margin sensitivity; late-versus-unnecessary warning tradeoff. |
| Measured wireless context | Existing 20-trial HTTP audit, not one-way wireless loss characterization. |
| Distributed edge/cloud and novelty positioning | Writing/literature task; explain relationship rather than promising an untested deployment. |
| Readability and reproducibility | One primary protocol; separate supporting studies; exact denominators and compact evidence snapshots. |

## Facts to keep consistent

- The exploratory service-aware online pilot is a no-go: all development
  selections fall back to periodic. Keep it outside the main contribution;
  do not claim it demonstrates an online policy advantage. Protocol and
  tables: `evidence/service_aware_pilot_snapshot/`, interpretation:
  `docs/service_aware_pilot.md`.

- The source-semantic AoII threshold pilot is also a no-go under the frozen
  warning task: its modest entry-failure reductions come with unnecessary
  warnings, no strict passes, and no guardrail-safe development selection.
  Treat it as a labeled exploratory supplement result, not a successful
  online method or a faithful published-policy comparison.

- Primary buffered task passes: ideal 4/10, practical 5/10, degraded 1/10.
- Buffered planning: six feasible recordings, median 44.0% savings versus best
  qualifying fixed rates. Task greedy matches every optimized cost.
- At 50-ms delay, error-triggered hold passes 0/10; extrapolation passes 4/10.
  Fixed 1 Hz with extrapolation passes the same four with fewer transmissions.
- The original local-motion state checks are not zone-entry requirements.
  Their disagreement motivates explicit task evaluation, not a claim that
  their own service definitions are invalid.
- Three seeds and virtual boundaries are repeated observations, not independent
  platforms or recordings. Keep counts and uncertainty at recording level.
- Freezing followed analysis. Do not describe the criteria as preregistered.

## Verify the package

```powershell
python -m scripts.freeze_task_evidence --verify-only
python -m scripts.freeze_task_comparison --verify-only
python -m scripts.freeze_service_diagnostics --verify-only
python -m scripts.freeze_final_revision_checks --verify-only
python -m scripts.freeze_environment_support --verify-only
python -m scripts.freeze_aoii_baseline_pilot --verify-only
python -m unittest tests.test_environment_support -v
python -m unittest tests.test_frozen_task_methods tests.test_task_screening_planning -v
python -m unittest tests.test_service_diagnostics -v
python -m unittest tests.test_final_revision_checks -v
```

The snapshot checks need no raw banks. Independent schedule replay needs local
saved trajectories and `python -m scripts.audit_frozen_task_comparison`.
The detailed commands are in [the comparison report](frozen_task_method_comparison.md).
