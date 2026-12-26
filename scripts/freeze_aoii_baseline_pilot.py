"""Freeze or verify the compact source-semantic AoII pilot evidence."""
import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

from scripts.aoii_baseline_pilot import aggregate, candidates, comparison, digest, replay, select
from scripts.audit_aoii_baseline_pilot import audit


ROOT = replay.ROOT
SNAPSHOT = ROOT / 'evidence/aoii_baseline_pilot_snapshot'
FILES = ('protocol.json', 'manifest.json', 'audit.json', 'selection.csv',
         'per_seed.csv', 'per_recording.csv', 'summary.csv', 'paired_comparisons.csv')
DEPENDENCIES = ('configs/aoii_baseline_pilot.json',
                'configs/revision_task_acceptance.json',
                'scripts/aoii_baseline_pilot.py',
                'scripts/audit_aoii_baseline_pilot.py',
                'scripts/freeze_aoii_baseline_pilot.py',
                'scripts/service_aware_pilot.py',
                'scripts/compare_frozen_task_methods.py',
                'scripts/supplement_netem_task_diagnosis.py',
                'scripts/revision_alert_decisions.py',
                'DigitalTwin/analysis/revision_application_timing.py',
                'tests/test_aoii_baseline_pilot.py')


def verify(folder):
    record = json.loads((folder / 'snapshot_manifest.json').read_text())
    if record['status'] != 'complete':
        raise ValueError('Incomplete snapshot')
    for name, expected in record['files'].items():
        if Path(name).name != name or digest(folder / name) != expected:
            raise ValueError(f'Snapshot hash mismatch: {name}')
    for name, expected in record['dependencies'].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f'Analysis dependency changed: {name}')
    manifest = json.loads((folder / 'manifest.json').read_text())
    report = json.loads((folder / 'audit.json').read_text())
    if (report['status'] != 'PASS' or report['verdict'] != 'NO-GO'
            or report['source_pipelines_verified'] != 300
            or report['outer_replays_reproduced'] != 360
            or report['aoii_development_guardrail_passes'] != 0
            or report['analysis_manifest_sha256'] != digest(folder / 'manifest.json')):
        raise ValueError('Incomplete source audit')
    if digest(folder / 'protocol.json') != manifest['protocol_sha256']:
        raise ValueError('Protocol mismatch')
    if json.loads((folder / 'protocol.json').read_text()) != json.loads(
            (ROOT / 'configs/aoii_baseline_pilot.json').read_text()):
        raise ValueError('Protocol differs from frozen configuration')
    for name, expected in manifest['outputs'].items():
        if digest(folder / name) != expected:
            raise ValueError(f'Analysis manifest mismatch: {name}')
    rows = pd.read_csv(folder / 'per_seed.csv')
    rec = pd.read_csv(folder / 'per_recording.csv')
    selections = pd.read_csv(folder / 'selection.csv')
    if (len(rows), len(rec), len(selections)) != (4140, 1380, 40):
        raise ValueError('Incomplete pilot tables')
    keys = ['outer', 'sequence', 'role', 'budget', 'load', 'candidate', 'method']
    pd.testing.assert_frame_equal(
        aggregate(rows).sort_values(keys).reset_index(drop=True),
        rec.sort_values(keys).reset_index(drop=True), check_dtype=False, atol=1e-10)
    if not rows.groupby(['outer', 'sequence', 'seed', 'budget', 'load']).transmissions.nunique().eq(1).all():
        raise ValueError('Transmission budgets differ within a paired comparison')
    spec = json.loads((folder / 'protocol.json').read_text())
    for row in selections.itertuples():
        dev = rec[(rec.outer == row.outer) & (rec.role == 'qualification_train')
                  & (rec.budget == row.budget)]
        identity, guard = select(dev, row.method, candidates(spec))
        if identity != row.candidate or guard != row.development_guardrail_passed:
            raise ValueError('Development selection mismatch')
        if set(row.development_recordings.split(';')) != set(dev.sequence):
            raise ValueError('Development recording mismatch')
        test = rec[(rec.outer == row.outer) & (rec.role == 'outer_test')
                   & (rec.budget == row.budget) & (rec.method == row.method)]
        if len(test) != 2 or not test.candidate.eq(identity).all():
            raise ValueError('Held-out selection mismatch')
    pd.testing.assert_frame_equal(comparison(rec, spec),
        pd.read_csv(folder / 'paired_comparisons.csv'), check_dtype=False, atol=1e-9)
    summary = pd.read_csv(folder / 'summary.csv')
    if len(summary) != 12 or not summary[summary.method == 'aoii'].passes.eq(0).all():
        raise ValueError('Unexpected task-pass summary')
    print('PASS: compact AoII no-go pilot verified without raw trajectories')


def freeze(source, target):
    if target.exists():
        raise ValueError('Use a fresh snapshot directory')
    audit(source)
    target.mkdir(parents=True)
    for name in FILES:
        shutil.copy2(source / name, target / name)
    record = dict(status='complete', verdict='NO-GO for task improvement',
        source=str(source.relative_to(ROOT)),
        scope='Exploratory source-semantic AoII adaptation; not published-policy reproduction',
        files={name: digest(target / name) for name in FILES},
        dependencies={name: digest(ROOT / name) for name in DEPENDENCIES},
        verification='Full 360-replay audit at freeze; compact tables and hashes at verification')
    (target / 'snapshot_manifest.json').write_text(json.dumps(record, indent=2) + '\n')
    verify(target)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path,
                        default=ROOT / 'results/aoii_baseline_pilot_final')
    parser.add_argument('--output', type=Path, default=SNAPSHOT)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    verify(args.output) if args.verify_only else freeze(args.source, args.output)
