# Digital Twin Fidelity for Networked IoT Services

This repository contains analysis code, saved evidence, and figure assets for
the study of service-relative digital-twin fidelity at a network receiver.
The paper evaluates whether receiver-held states satisfy physical-error,
freshness, and evidence requirements, whether delivery changes restore
qualification, and what transmission rates can meet those requirements in an
offline planning study.

## Paper package

**For the current journal revision, start with [the revision evidence guide](docs/REVISION_START_HERE.md).**
It defines the frozen protocol, maps the experiments to result directories,
and explains the compact, versioned tables in `evidence/revision_snapshot/`.
The latest event-based task results and audited schedule witnesses are in
[`evidence/revision_task_snapshot/`](evidence/revision_task_snapshot/).
The previous manuscript source has been removed while the revision is being
written. Its figure assets remain in `figures/manuscript_archive/`.

**Writing the revision:** follow the [section-to-evidence rewrite map](docs/REWRITE_MAP.md).
The [supplement netem task snapshot](evidence/supplement_netem_task_snapshot/)
adds audited supported-window measured-arrival replays and a diagnosis of
nonmonotonic warnings; it does not change the main-paper full-recording results.
The separate [AoII pilot snapshot](evidence/aoii_baseline_pilot_snapshot/)
preserves an exploratory, audited no-go comparison under matched attempts.
The [final matched task comparisons](docs/frozen_task_method_comparison.md)
and their [versioned tables and schedules](evidence/revision_task_comparison_snapshot/)
complete the current experimental package. Check these without raw datasets:

```powershell
python -m scripts.freeze_task_evidence --verify-only
python -m scripts.freeze_task_comparison --verify-only
python -m scripts.freeze_service_diagnostics --verify-only
python -m scripts.freeze_final_revision_checks --verify-only
python -m scripts.freeze_aoii_baseline_pilot --verify-only
```

The [exploratory service diagnostics](docs/exploratory_service_diagnostics.md)
add source/age error decomposition, a second movement-monitoring decision,
and a supporting AoII ranking comparison. Their [audited snapshot](evidence/revision_service_diagnostics_snapshot/)
is separate from the frozen alert-task criteria and scheduling results.

[Final targeted checks](docs/revision_final_checks.md) cover warning-policy
sensitivity, the existing UGV HTTP transport logs and local inference-forward
timing. Their [versioned snapshot](evidence/revision_final_checks_snapshot/)
records what was measured and what remains an assumed deployment condition.

- Preserved manuscript figure assets: `figures/manuscript_archive/`
- Editable framework and timing diagrams: `figures/`
- Processing-allowance sensitivity: `docs/task_processing_sensitivity.md`
- Exploratory online policy pilot (no-go): `docs/service_aware_pilot.md` and
  `evidence/service_aware_pilot_snapshot/`
- Earlier submission workflow (historical): `docs/paper_submission.md`

## Earlier submission evidence and code

- Centered doubly nested LOSO bank and evidence: `results/doubly_nested_loso_slurm/`
- Causal backward-difference bank and evidence: `results/doubly_nested_causal_loso_slurm/`
- Buffered-centered screening study: `results/buffered_centered_heldout_100ms/`
- Delivery planning and solver audit: `results/delivery_feasibility/`
- Measured Linux network replay: `results/netem_delivery/`
- Main analysis modules: `DigitalTwin/analysis/`

The analysis scripts operate on saved trajectory banks, so reproducing the
paper analyses does not require retraining the twin. Generated result tables
and raw trajectory banks are not all included in this repository. Full
training reruns require prepared i2Nav data and the CUDA environment described
in `docs/slurm_doubly_nested_loso.md` and
`docs/slurm_doubly_nested_causal_loso.md`.

## Checks

From the repository root, verify the revision evidence:

```powershell
python -m scripts.freeze_task_evidence --verify-only
python -m scripts.freeze_task_comparison --verify-only
```

Manuscript-specific audits are historical and cannot run until a new
manuscript source is added.

Security/attack experiments, exploratory analyses, and presentation materials
remain in the repository as separate project work. They are not part of the
claims in a future manuscript unless explicitly cited there.
