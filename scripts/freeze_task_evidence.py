"""Freeze task result files after checking labels, splits and schedule witnesses."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from DigitalTwin.analysis import revision_application_timing as replay
from scripts.task_screening_planning import RATES, task_counts

ENTRY = 'entry_task_criteria_warning_region'
PLANNING = 'task_screening_planning_final'
PREFIX = 'task_screening_prefix_diagnosis_final'
KEY = ['outer', 'sequence', 'policy', 'rate_hz', 'delay_ms']
ROOT = replay.ROOT
SNAPSHOT = ROOT / 'evidence/revision_task_snapshot'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit_tree(root):
    manifests = {}
    for name in (ENTRY, PLANNING, PREFIX):
        folder = root / name
        manifest = json.loads((folder / 'manifest.json').read_text())
        require(manifest['status'] == 'complete', f'Incomplete run: {name}')
        for file, expected in manifest['outputs'].items():
            require(digest(folder / file) == expected, f'Hash mismatch: {folder / file}')
        manifests[name] = manifest

    def read(run, name):
        return pd.read_csv(root / run / f'{name}.csv')

    entry = read(ENTRY, 'per_recording')
    counts = entry[['late', 'absent', 'outside_buffer_warning_queries']].sum(axis=1)
    expected = np.where(counts > 0, 'fail',
        np.where(entry.right_censored + entry.missing_query_evidence > 0, 'indeterminate',
            np.where((entry.on_time > 0) & (entry.outside_buffer_queries > 0),
                'pass', 'insufficient_task_exposure')))
    require(len(entry) == 120 and entry.seeds.eq(3).all() and
        np.array_equal(entry.outcome, expected), 'Entry outcome mismatch')

    labels = read(PLANNING, 'nested_task_labels')
    seed = read(PLANNING, 'labels_per_seed')
    rebuilt = seed.groupby(KEY, as_index=False).agg(
        qualified=('qualified', 'min'), seeds=('seed', 'nunique'))
    require(len(seed) == 7200 and not seed.duplicated(KEY + ['seed']).any()
        and len(labels) == 2400 and labels.seeds.eq(3).all(), 'Incomplete task label grid')
    pd.testing.assert_frame_equal(labels[rebuilt.columns].sort_values(KEY).reset_index(drop=True), rebuilt)

    recovery = read(PLANNING, 'recovery')
    require(len(recovery) == 20 and not recovery.duplicated(['sequence', 'policy']).any(),
        'Incomplete recovery ledger')
    for condition, (rate, delay) in zip(('ideal', 'practical', 'degraded'), replay.CONDITIONS):
        subset = labels[(labels.outer == labels.sequence) &
            (labels.rate_hz == rate) & (labels.delay_ms == delay)]
        comparison = subset.merge(entry[(entry.source == 'gnss_aided') &
            (entry.condition == condition)], on=['sequence', 'policy'], validate='one_to_one')
        comparison = comparison.merge(recovery, on=['sequence', 'policy'], validate='one_to_one')
        require(len(comparison) == 20 and comparison.qualified.eq(comparison.outcome.eq('pass')).all()
            and comparison.qualified.eq(comparison[condition]).all(), 'Recovery label mismatch')
    category = {(1, 1): 'passes_both', (0, 1): 'delivery_recovered',
                (0, 0): 'fails_both', (1, 0): 'degraded_only'}
    require(all(r.category == category[r.degraded, r.ideal] for r in recovery.itertuples()),
        'Recovery category mismatch')

    for run, pred_file, result_file, rows in (
        (PLANNING, 'screening_predictions', 'screening_per_recording', 7200),
        (PREFIX, 'predictions', 'per_recording', 9600),
    ):
        pred = read(run, pred_file)
        results = read(run, result_file)
        joined = pred.merge(labels, on=KEY, validate='many_to_one')
        require(len(joined) == len(pred) == rows and joined.actual.eq(joined.qualified).all(),
            'Prediction labels do not match the frozen grid')
        require(not pred.duplicated(KEY + ['method']).any(), 'Duplicate prediction')
        for r in pred.itertuples():
            fit = set(r.fit_sequences.split(';'))
            expected_fit = set(labels.sequence) - {r.outer, r.sequence}
            require(fit == expected_fit and r.role == ('test' if r.outer == r.sequence else 'calibration'),
                'Screening split mismatch')
        for (outer, policy, method), fold in pred.groupby(['outer', 'policy', 'method']):
            row = results[(results.sequence == outer) & (results.policy == policy) &
                          (results.method == method)].iloc[0]
            dev, test = fold[fold.role == 'calibration'], fold[fold.role == 'test']
            candidates = np.r_[np.inf, np.unique(dev.score)]
            cutoff = min(t for t in candidates if not ((dev.score >= t) & dev.actual.eq(0)).any())
            require(np.isclose(cutoff, row.threshold), 'Development cutoff mismatch')
            accepted = test.score >= row.threshold
            require(accepted.sum() == row.accepted and (accepted & test.actual.eq(0)).sum() == row['false'],
                'Held-out approval count mismatch')
    return manifests


def freeze(out):
    require(not out.exists(), 'Use a fresh snapshot directory')
    root = ROOT / 'results'
    manifests = audit_tree(root)
    source = root / 'gnss_ablation_exact/trajectories'
    inputs = manifests[ENTRY]['input_sha256']
    require(len(inputs) == 60 and all(digest(source / n) == h for n, h in inputs.items()),
        'Entry replay input hash mismatch')
    bank_hash = digest(replay.DEFAULT_BANK)
    require(bank_hash == manifests[PLANNING]['bank'] == manifests[PREFIX]['source_bank_sha256']
        and manifests[PLANNING]['code'] == digest(ROOT / 'scripts/task_screening_planning.py')
        and manifests[PREFIX]['labels_sha256'] == digest(root / PLANNING / 'nested_task_labels.csv'),
        'Experiment provenance mismatch')
    bank = json.loads(replay.DEFAULT_BANK.read_text())
    require(bank['status'] == 'complete' and bank['feature_derivative_mode'] == 'causal_backward'
        and len(bank['trajectories']) == 300, 'Unexpected source bank')
    plans = pd.read_csv(root / PLANNING / 'planning.csv')
    fixed = pd.read_csv(root / PLANNING / 'planning_fixed_controls.csv')
    require(len(plans) == 20 and len(fixed) == 80, 'Incomplete planning results')
    witnesses = []
    for r in plans.itertuples():
        controls = fixed[(fixed.sequence == r.sequence) & (fixed.policy == r.policy)]
        best = controls[controls.qualified].transmissions.min()
        require(np.isclose(best, r.best_fixed_transmissions, equal_nan=True), 'Fixed control mismatch')
        if r.status != 'optimal':
            require(r.status == 'infeasible' and np.isnan(best), 'Unexpected planner status')
            continue
        path = root / PLANNING / f'actions_{r.sequence}_{r.policy}.npy'
        actions = np.load(path, allow_pickle=False)
        entries = [e for e in bank['trajectories'] if e['outer'] == e['target'] == r.sequence]
        require(len(entries) == 3 and len({e['seed'] for e in entries}) == 3, 'Missing witness seeds')
        for entry in entries:
            a = replay.load_entry(entry)
            t = a['time_s']
            q = replay.query_clock(t, 'asynchronous')
            require(len(actions) == int(np.ceil((t[-1] - 30) / 10))
                and np.issubdtype(actions.dtype, np.integer)
                and ((0 <= actions) & (actions < len(RATES))).all(), 'Invalid action list')
            sent = np.r_[np.arange(300), np.concatenate([
                np.arange(300 + b*100, min(400 + b*100, len(t)), 10//RATES[j])
                for b, j in enumerate(actions)])]
            arrival = replay.ns(t[sent]) + 150_000_000
            cursor = np.searchsorted(arrival, replay.ns(q), side='right') - 1
            ids = sent[np.maximum(cursor, 0)]
            pose = np.column_stack([a[k][ids] for k in
                ('estimate_east_m', 'estimate_north_m', 'estimate_heading_rad')])
            require(task_counts(a, q, pose, q - t[ids], cursor >= 0, r.policy)['qualified']
                and len(sent) - 300 == r.transmissions and r.transmissions <= best,
                f'Failed schedule witness: {path.name} seed {entry["seed"]}')
        witnesses.append(path)
    require(len(witnesses) == 9, 'Unexpected number of qualifying schedules')
    for name, manifest in manifests.items():
        (out / name).mkdir(parents=True)
        for file in ['manifest.json', *manifest['outputs']]:
            shutil.copyfile(root / name / file, out / name / file)
    for path in witnesses:
        shutil.copyfile(path, out / PLANNING / path.name)
    files = {p.relative_to(out).as_posix(): digest(p) for p in sorted(out.rglob('*')) if p.is_file()}
    (out / 'snapshot_manifest.json').write_bytes((json.dumps(dict(
        status='complete', schema='revision_task_snapshot_v1', files=files,
        schedule_witnesses_replayed=len(witnesses), source_bank_sha256=bank_hash), indent=2) + '\n').encode())
    verify(out)


def verify(out):
    manifest = json.loads((out / 'snapshot_manifest.json').read_text())
    actual = {p.relative_to(out).as_posix(): digest(p) for p in out.rglob('*')
              if p.is_file() and p != out / 'snapshot_manifest.json'}
    require(actual == manifest['files'], 'Snapshot file inventory or hash mismatch')
    audit_tree(out)
    print(f'PASS: {len(actual)} frozen files; labels, cutoffs, recording exclusions and recovery agree')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=SNAPSHOT)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    (verify if args.verify_only else freeze)(args.output)
