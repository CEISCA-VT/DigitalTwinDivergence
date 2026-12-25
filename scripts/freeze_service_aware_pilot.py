"""Save or verify the exploratory no-go pilot without requiring raw banks to read it."""
import argparse
import json
import shutil
from pathlib import Path

from scripts.audit_service_aware_pilot import audit
from scripts.service_aware_pilot import digest, replay


SNAPSHOT = replay.ROOT/'evidence/service_aware_pilot_snapshot'
FILES = ('protocol.json', 'manifest.json', 'audit.json', 'selection.csv', 'per_seed.csv',
         'per_recording.csv', 'summary.csv', 'paired_comparisons.csv', 'development_diagnosis.csv')


def verify(folder):
    manifest = json.loads((folder/'snapshot_manifest.json').read_text())
    if manifest['status'] != 'complete':
        raise ValueError('Incomplete snapshot')
    for name, expected in manifest['outputs'].items():
        if Path(name).name != name or digest(folder/name) != expected:
            raise ValueError(f'Snapshot hash mismatch: {name}')
    for name, expected in manifest['dependencies'].items():
        if digest(replay.ROOT/name) != expected:
            raise ValueError(f'Analysis dependency changed: {name}')
    audit(folder, verify_inputs=False, write_report=False)
    print('PASS: compact pilot snapshot verified without raw trajectories')


def freeze(source, target):
    if target.exists():
        raise ValueError('Use a fresh snapshot directory')
    audit(source)
    target.mkdir(parents=True)
    for name in FILES:
        shutil.copy2(source/name, target/name)
    dependencies = ('configs/service_aware_pilot.json', 'configs/revision_task_acceptance.json',
        'scripts/service_aware_pilot.py', 'scripts/audit_service_aware_pilot.py',
        'scripts/freeze_service_aware_pilot.py', 'scripts/compare_frozen_task_methods.py',
        'scripts/revision_alert_decisions.py', 'DigitalTwin/analysis/revision_application_timing.py')
    manifest = dict(status='complete', verdict='NO-GO: all adaptive selections use periodic fallback',
        source=str(source.relative_to(replay.ROOT)), scope='Exploratory fixed-delay policy pilot, not manuscript result',
        outputs={name: digest(target/name) for name in FILES},
        dependencies={name: digest(replay.ROOT/name) for name in dependencies},
        verification='Saved-table reconstruction and hashes; raw source hashes checked during freeze, not compact verification')
    (target/'snapshot_manifest.json').write_text(json.dumps(manifest, indent=2))
    verify(target)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=replay.ROOT/'results/service_aware_pilot_final')
    parser.add_argument('--output', type=Path, default=SNAPSHOT)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    if args.verify_only:
        verify(args.output)
    else:
        freeze(args.source, args.output)
