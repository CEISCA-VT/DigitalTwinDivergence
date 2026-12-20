# Digital Twin Fidelity for Networked IoT Services

This repository contains the manuscript, analysis code, and saved evidence for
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
The manuscript and older submission notes have not yet been rewritten to
incorporate all of this evidence.

**Writing the revision:** follow the [section-to-evidence rewrite map](docs/REWRITE_MAP.md).
The [final matched task comparisons](docs/frozen_task_method_comparison.md)
and their [versioned tables and schedules](evidence/revision_task_comparison_snapshot/)
complete the current experimental package. Check these without raw datasets:

```powershell
python -m scripts.freeze_task_evidence --verify-only
python -m scripts.freeze_task_comparison --verify-only
python -m scripts.freeze_service_diagnostics --verify-only
python -m scripts.freeze_final_revision_checks --verify-only
```

The [exploratory service diagnostics](docs/exploratory_service_diagnostics.md)
add source/age error decomposition, a second movement-monitoring decision,
and a supporting AoII ranking comparison. Their [audited snapshot](evidence/revision_service_diagnostics_snapshot/)
is separate from the frozen alert-task criteria and scheduling results.

[Final targeted checks](docs/revision_final_checks.md) cover warning-policy
sensitivity, the existing UGV HTTP transport logs and local inference-forward
timing. Their [versioned snapshot](evidence/revision_final_checks_snapshot/)
records what was measured and what remains an assumed deployment condition.

- Manuscript source: `manuscript/main.tex`
- Bibliography: `manuscript/ref.bib`
- Figures used by the manuscript: `manuscript/figures/`
- Additional reproducibility details: `manuscript/reproducibility_notes.tex`
- Paper workflow and manuscript-to-code-to-evidence map: `docs/paper_submission.md`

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

From the repository root:

```powershell
python scripts/audit_paper_package.py
python scripts/audit_manuscript_syntax.py
```

Compile the manuscript from `manuscript/` with the local LaTeX toolchain.
The package audit checks the manuscript and its figure assets; add
`--require-evidence` when the local generated results are available and should
also be checked. The syntax audit checks labels, citations, and figure
references.

Security/attack experiments, exploratory analyses, and presentation materials
remain in the repository as separate project work. They are not part of the
claims in `manuscript/main.tex` unless explicitly cited there.
