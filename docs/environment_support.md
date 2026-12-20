# Can a GNSS quality check identify unsupported recommendations?

Follow-up to the [building diagnosis](environment_building_holdout_diagnosis.md),
designed after seeing the failures. This is the historical state study, not
the work-area alert task. Four environments, ten recordings and 800 correlated
cells are evaluated. The source trajectories and service labels do not change.

## Decision

Keep the original surface's development-selected cutoff (25% request).
For each recording use OEM7 observations from the first source timestamp
through 29.9 s, reserving 100 ms before screening at 30 s. Use the median
horizontal uncertainty proxy, the Euclidean norm of columns 5 and 6 (one-based)
of each GNSS position row. Compare it with the largest such median among
development recordings with data outside the held environment. Above this
limit, withhold the whole recording's recommendations. With no GNSS file
(parking01 and parking02), either retain the original decision or abstain.
The prefix uses the saved observation timestamps, not measured GNSS arrival
times. This is a GNSS quality proxy, not calibrated model uncertainty.
The ordinary LOSO files supply only the first timestamp. The environment
bank supplies the qualification labels and screening decisions.

## Results

| Check | Accepted | Correct | False | False / accepted |
|---|---:|---:|---:|---:|
| Original | 149 | 112 | 37 | 24.8% |
| Motion nearest-distance maximum | 110 | 79 | 31 | 28.2% |
| GNSS present only | 127 | 90 | 37 | 29.1% |
| F9P maximum, retain missing | 132 | 108 | 24 | 18.2% |
| OEM7 maximum, retain missing | 115 | 106 | 9 | 7.8% |
| OEM7 maximum, abstain missing | 93 | 84 | 9 | 9.7% |
| Original at 15% request | 93 | 74 | 19 | 20.4% |

The building fold's development maximum was 0.01309 m. Only building00
(0.01840 m) and building01 (0.02627 m) exceeded their fold limits. These
two recordings account for the entire improvement. Six false approvals remain
on building02 and three on street02. Do not infer that GNSS caused the
physical errors or that the observed risk applies to unseen environments.

## Checks and reproduction

- The 75th percentile OEM7 rule gave the same decisions. Removing any one
  available development recording from the maximum calculation changed no
  OEM7 flags. This sensitivity does not refit the model or historical surface.
- The second proxy was median disagreement in successive horizontal GNSS
  displacements at shared epochs (local planar approximation). It yielded
  the same maximum-rule flags, not independent replication.
- Keeping one of 25/50/100 ms after checking equal labels and decisions
  gives 21/93 versus 5/71 false approvals with fallback. This is a recount,
  not a recalibration. Motion controls use the original motion prefix through
  30 s and development-standardized nearest distances across environments.
- [Snapshot](../evidence/revision_support_snapshot): `labels.csv` includes
  development and test labels per fold. `prefix.csv` has one row per recording.
  `summary.csv` gives all variants, `per_recording.csv` gives counts,
  `motion.csv` includes original cutoff controls, and `leave_one_out.csv`
  records the reduced-development maximum checks.

From the repository root, verify hashes and reconstruct decisions from compact
inputs without raw data, or regenerate from local environment evidence, clock
trajectories and GNSS files into a new folder:

```powershell
python -m scripts.freeze_environment_support --verify-only
python -m scripts.freeze_environment_support --output results/support_repeat
```

Regeneration also refreshes the two exploratory result directories. It checks
seed-aggregated labels against saved predictions and the OEM7 prefix against
the earlier task snapshot. The manifest records local input hashes. Compact
verification does not authenticate raw data or rerun source training.
