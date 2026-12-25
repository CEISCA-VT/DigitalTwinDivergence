"""Replay frozen alert criteria at assumed 0/100/200-ms source delays."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.compare_frozen_task_methods import evaluate, replay


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(output):
    if output.exists():
        raise ValueError('Use a fresh output directory')
    paths = sorted((replay.ROOT/'results/gnss_ablation_exact/trajectories').glob('*_gnss_aided.csv'))
    if len(paths) != 30:
        raise ValueError('Expected ten recordings and three seeds')
    spec = replay.ROOT/'configs/revision_task_acceptance.json'
    cfg = json.loads(spec.read_text())
    assert cfg['warning_deadline_s_after_entry'] == .9
    assert cfg['permitted_approach_buffer_m'] == 3.5
    assert all(cfg[k] == 0 for k in ('maximum_late_entries',
        'maximum_absent_entry_warnings', 'maximum_outside_buffer_warning_queries'))
    assert cfg['require_complete_evidence'] and cfg['require_entry_and_outside_buffer_exposure']
    rows = []
    inputs = {str(spec.relative_to(replay.ROOT)): digest(spec)}
    for path in paths:
        sequence, seed, *_ = path.stem.split('_')
        inputs[str(path.relative_to(replay.ROOT))] = digest(path)
        a = replay.load_entry(dict(trajectory=str(path.relative_to(replay.ROOT)), sha256=digest(path)))
        q = replay.query_clock(a['time_s'], 'asynchronous')
        query_hash = hashlib.sha256(q.tobytes()).hexdigest()
        for processing in (0, 100, 200):
            for condition, (rate, delay) in zip(('ideal', 'practical', 'degraded'), replay.CONDITIONS):
                pose, age, valid = replay.receiver_pose(a, q, rate, delay, processing, 'hold')
                assert np.all(age[valid] >= (processing+delay)/1000-1e-8)
                for policy in ('buffered_alert', 'direct_position'):
                    rows.append(dict(sequence=sequence, seed=int(seed), processing_ms=processing,
                        condition=condition, policy=policy, query_sha256=query_hash,
                        **evaluate(a, q, pose, age, valid, policy)))
        print(sequence, seed, flush=True)
    per_seed = pd.DataFrame(rows)
    assert len(per_seed) == 540
    assert per_seed.groupby(['sequence', 'seed']).query_sha256.nunique().eq(1).all()
    keys = ['sequence', 'processing_ms', 'condition', 'policy']
    counts = ['on_time', 'late', 'absent', 'right_censored', 'outside_buffer', 'negative_exposure']
    agg = {k: 'sum' for k in counts}
    agg.update(qualified='min', seed='nunique')
    per_recording = per_seed.groupby(keys, as_index=False).agg(agg).rename(columns={'seed': 'seeds'})
    assert per_recording.seeds.eq(3).all()
    baseline = pd.read_csv(replay.ROOT/'evidence/revision_task_snapshot/entry_task_criteria_warning_region/per_recording.csv')
    baseline = baseline[baseline.source == 'gnss_aided']
    check = per_recording[per_recording.processing_ms == 100].merge(baseline,
        on=['sequence', 'condition', 'policy'], suffixes=('_new', '_frozen'), validate='one_to_one')
    assert len(check) == 60
    assert check.qualified.eq(check.outcome.eq('pass').astype(int)).all()
    for k in ('on_time', 'late', 'absent', 'right_censored'):
        assert check[k+'_new'].eq(check[k+'_frozen']).all(), k
    assert check.outside_buffer.eq(check.outside_buffer_warning_queries).all()
    summary = per_recording.groupby(['processing_ms', 'policy', 'condition'], as_index=False).agg(
        passes=('qualified', 'sum'), recordings=('sequence', 'nunique'),
        late=('late', 'sum'), absent=('absent', 'sum'), unnecessary=('outside_buffer', 'sum'))
    recovery = []
    for (processing, policy), part in per_recording.groupby(['processing_ms', 'policy']):
        pivot = part.pivot(index='sequence', columns='condition', values='qualified')
        for sequence, row in pivot.iterrows():
            recovery.append(dict(processing_ms=processing, policy=policy, sequence=sequence,
                degraded=int(row.degraded), practical=int(row.practical), ideal=int(row.ideal),
                restored_practical=int(not row.degraded and row.practical),
                restored_ideal=int(not row.degraded and row.ideal),
                degraded_only=int(row.degraded and not row.ideal)))
    output.mkdir(parents=True)
    for name, frame in [('per_seed', per_seed), ('per_recording', per_recording),
                        ('summary', summary), ('recovery', pd.DataFrame(recovery))]:
        frame.to_csv(output/(name+'.csv'), index=False)
    for name in ('scripts/check_task_processing_sensitivity.py', 'scripts/compare_frozen_task_methods.py',
                 'scripts/revision_alert_decisions.py', 'DigitalTwin/analysis/revision_application_timing.py'):
        inputs[name] = digest(replay.ROOT/name)
    manifest = dict(status='complete', processing_ms=[0, 100, 200],
        interpretation='Assumed source-processing allowances, not measured runtimes',
        protocol='Frozen GNSS-aided sources, hold receiver, identical asynchronous queries and boundaries',
        independent_unit='Recording; all three seeds must pass', baseline_rows_reproduced=60,
        count_unit='Event and warning-query counts summed over three seeds and virtual boundaries',
        inputs=inputs, outputs={p.name: digest(p) for p in output.glob('*.csv')})
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(summary.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
