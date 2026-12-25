"""Check the saved pilot's hashes, exclusions, selections and matched controls."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.service_aware_pilot import aggregate, candidates, digest, replay, select


def audit(out, verify_inputs=True, write_report=True):
    manifest = json.loads((out/'manifest.json').read_text())
    assert manifest['status'] == 'complete'
    if verify_inputs:
        for name, expected in manifest['inputs'].items():
            assert digest(replay.ROOT/name) == expected, name
    for name, expected in manifest['outputs'].items():
        assert digest(out/name) == expected, name
    spec = json.loads((out/'protocol.json').read_text())
    assert spec == json.loads((replay.ROOT/'configs/service_aware_pilot.json').read_text())
    seeds = pd.read_csv(out/'per_seed.csv')
    recording = pd.read_csv(out/'per_recording.csv')
    keys = ['outer', 'sequence', 'role', 'budget', 'delay_ms', 'candidate', 'method']
    pd.testing.assert_frame_equal(aggregate(seeds).sort_values(keys).reset_index(drop=True),
        recording.sort_values(keys).reset_index(drop=True), check_dtype=False, atol=1e-10)
    assert len(seeds) == 7380 and len(recording) == 2460
    assert seeds.groupby(['outer', 'sequence', 'seed', 'budget', 'delay_ms']).transmissions.nunique().eq(1).all()
    assert (recording[recording.role == 'qualification_train'].sequence !=
            recording[recording.role == 'qualification_train'].outer).all()
    selections = pd.read_csv(out/'selection.csv')
    assert len(selections) == 40
    assert not selections.duplicated(['outer', 'budget', 'method']).any()
    for row in selections.itertuples():
        dev = recording[(recording.outer == row.outer) & (recording.role == 'qualification_train') &
                        (recording.budget == row.budget)]
        listed = row.development_recordings.split(';')
        assert set(listed) == set(dev.sequence) and row.outer not in listed
        chosen = select(dev, row.method, [c['id'] for c in candidates(spec)])
        assert row.candidate == (chosen or 'periodic')
        assert row.selection_failed == (chosen is None)
    dev = recording[recording.role == 'qualification_train']
    baseline = dev[dev.method == 'periodic'][['outer', 'sequence', 'budget',
        'entry_failure_fraction', 'unnecessary_rate']]
    diagnosis = dev[dev.method != 'periodic'].merge(baseline,
        on=['outer', 'sequence', 'budget'], suffixes=('', '_periodic'))
    diagnosis['benefit_pp'] = 100*(diagnosis.entry_failure_fraction_periodic-diagnosis.entry_failure_fraction)
    diagnosis['warning_change_pp'] = 100*(diagnosis.unnecessary_rate-diagnosis.unnecessary_rate_periodic)
    diagnosis['guardrail_violation'] = diagnosis.warning_change_pp > 1e-10
    diagnosis = diagnosis.groupby(['outer', 'budget', 'candidate', 'method'], as_index=False).agg(
        benefit_pp=('benefit_pp', 'mean'), warning_change_pp=('warning_change_pp', 'mean'),
        warning_worse_recordings=('guardrail_violation', 'sum'), forced=('forced', 'mean'),
        transmissions=('transmissions', 'mean'))
    if write_report:
        diagnosis.to_csv(out/'development_diagnosis.csv', index=False)
    else:
        pd.testing.assert_frame_equal(diagnosis, pd.read_csv(out/'development_diagnosis.csv'), check_dtype=False)
    outer = recording[recording.role == 'outer_test']
    expected_summary = outer.groupby(['budget', 'delay_ms', 'method'], as_index=False).agg(
        recordings=('sequence', 'nunique'), passes=('qualified', 'sum'),
        entry_failure_fraction=('entry_failure_fraction', 'mean'), unnecessary_rate=('unnecessary_rate', 'mean'),
        late=('late', 'sum'), absent=('absent', 'sum'), unnecessary=('outside_buffer', 'sum'),
        transmissions=('transmissions', 'mean'), forced=('forced', 'mean'), scheduler_s=('scheduler_s', 'mean'))
    pd.testing.assert_frame_equal(expected_summary, pd.read_csv(out/'summary.csv'), check_dtype=False)
    for row in selections.itertuples():
        actual = outer[(outer.outer == row.outer) & (outer.budget == row.budget) & (outer.method == row.method)]
        assert len(actual) == 2 and actual.candidate.eq(row.candidate).all()
        if row.selection_failed:
            base = outer[(outer.outer == row.outer) & (outer.budget == row.budget) &
                         (outer.method == 'periodic')].set_index('delay_ms')
            for key in ('entry_failure_fraction', 'unnecessary_rate', 'qualified', 'late', 'absent', 'transmissions'):
                assert np.allclose(actual.set_index('delay_ms')[key], base[key]), key
    comparisons = pd.read_csv(out/'paired_comparisons.csv')
    assert len(comparisons) == 8
    for row in comparisons.itertuples():
        part = outer[(outer.budget == row.budget) & (outer.delay_ms == row.delay_ms)]
        service = part[part.method == 'service'].set_index('sequence').sort_index()
        base = part[part.method == row.baseline].set_index('sequence').reindex(service.index)
        periodic = part[part.method == 'periodic'].set_index('sequence').reindex(service.index)
        difference = 100*(base.entry_failure_fraction-service.entry_failure_fraction).to_numpy()
        rng = np.random.default_rng(spec['bootstrap_seed'])
        means = difference[rng.integers(0, 10, (spec['bootstrap_repeats'], 10))].mean(axis=1)
        assert np.allclose([row.benefit_pp, row.ci_low_pp, row.ci_high_pp],
            [difference.mean(), *np.percentile(means, [2.5, 97.5])])
        warning_change = service.unnecessary_rate.mean()-base.unnecessary_rate.mean()
        new = int(((periodic.outside_buffer == 0) & (service.outside_buffer > 0)).sum())
        lost = int(((base.qualified == 1) & (service.qualified == 0)).sum())
        assert np.isclose(row.unnecessary_rate_change, warning_change)
        assert row.new_unnecessary_recordings == new and row.lost_passes == lost
        assert row.passes_go == bool(difference.mean() >= 5 and warning_change <= 1e-12 and new == 0 and lost == 0)
    # Reproduce matched periodic outcomes from the separately frozen study.
    test = recording[(recording.role == 'outer_test') & (recording.method == 'periodic')].copy()
    test['update_method'] = 'fixed_'+test.budget.astype(str)
    frozen = pd.read_csv(replay.ROOT/'evidence/revision_task_comparison_snapshot/policy_per_recording.csv')
    frozen = frozen[(frozen.receiver == 'hold') & (frozen.policy == 'buffered_alert')].rename(columns={'method': 'update_method'})
    joined = test.merge(frozen, on=['sequence', 'delay_ms', 'update_method'], suffixes=('_new', '_old'), validate='one_to_one')
    assert len(joined) == 40
    for key in ('qualified', 'late', 'absent', 'outside_buffer', 'transmissions'):
        assert np.allclose(joined[key+'_new'], joined[key+'_old'], rtol=0, atol=1e-9), key
    report = dict(status='PASS', seed_rows=len(seeds), recording_rows=len(recording),
        development_selections=len(selections), periodic_controls_reproduced=len(joined),
        exact_matched_send_counts=True, output_hashes_verified=True,
        raw_input_hashes_verified=verify_inputs, summaries_and_comparisons_recomputed=True,
        scope='Automated local consistency audit; source training not rerun')
    if write_report:
        (out/'audit.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    audit(parser.parse_args().output)
