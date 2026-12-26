"""Freeze or verify the compact supported-window netem task evidence."""
import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

from scripts.supplement_netem_task_diagnosis import sha
from scripts.compare_frozen_task_methods import replay


ROOT = replay.ROOT
SNAPSHOT = ROOT/'evidence/supplement_netem_task_snapshot'
FILES = ('manifest.json','audit.json','capture_audit.csv','window_exposure.csv',
    'netem_summary.csv','netem_window_status.csv','netem_recording_summaries.csv',
    'netem_paired_recording_differences.csv','factorial_summary.csv',
    'changed_events.csv','changed_event_details.csv','changed_entry_examples.png')
DEPENDENCIES = ('scripts/supplement_netem_task_diagnosis.py',
    'scripts/audit_supplement_netem_task.py','scripts/freeze_supplement_netem_task.py',
    'tests/test_supplement_netem_task.py','scripts/compare_frozen_task_methods.py',
    'scripts/revision_alert_decisions.py','DigitalTwin/analysis/revision_application_timing.py',
    'configs/revision_task_acceptance.json')


def verify(folder):
    record=json.loads((folder/'snapshot_manifest.json').read_text())
    if record['status']!='complete': raise ValueError('Incomplete snapshot')
    for name,digest in record['files'].items():
        if name != Path(name).name or sha(folder/name)!=digest: raise ValueError(name)
    for name,digest in record['dependencies'].items():
        if sha(ROOT/name)!=digest: raise ValueError(name)
    audit=json.loads((folder/'audit.json').read_text())
    if audit['status']!='PASS' or audit['source_rows_reproduced']!=180 or audit['independent_measured_replays']!=603:
        raise ValueError('Audit completeness')
    if audit['manifest_sha256']!=sha(folder/'manifest.json'):
        raise ValueError('Analysis manifest mismatch')
    for name,digest in audit['outputs'].items():
        if sha(folder/name)!=digest: raise ValueError(name)
    table=pd.read_csv(folder/'netem_summary.csv')
    if len(table)!=12 or not table.recording_windows.eq(201).all():
        raise ValueError('Unexpected window summary')
    factorial=pd.read_csv(folder/'factorial_summary.csv')
    if len(factorial)!=18: raise ValueError('Incomplete factorial diagnosis')
    changed=pd.read_csv(folder/'changed_events.csv')
    if changed.groupby('sequence').size().to_dict()!={'building00':4,'parking00':41}:
        raise ValueError('Changed-event mismatch')
    print('PASS: compact measured-window and diagnostic snapshot')


def freeze(source, target):
    if target.exists(): raise ValueError('Use a fresh target')
    audit=json.loads((source/'audit.json').read_text())
    if audit['status']!='PASS' or audit['manifest_sha256']!=sha(source/'manifest.json'):
        raise ValueError('Source was not audited')
    for name,digest in audit['outputs'].items():
        if sha(source/name)!=digest: raise ValueError(name)
    target.mkdir(parents=True)
    for name in FILES: shutil.copy2(source/name,target/name)
    record=dict(status='complete',source=str(source.relative_to(ROOT)),
        scope='Supported 180-s windows with 30-s initialization; not continuous full-recording captures',
        files={name:sha(target/name) for name in FILES},
        dependencies={name:sha(ROOT/name) for name in DEPENDENCIES})
    (target/'snapshot_manifest.json').write_text(json.dumps(record,indent=2)+'\n')
    verify(target)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=ROOT/'results/supplement_netem_task_diagnosis_v2')
    p.add_argument('--output',type=Path,default=SNAPSHOT)
    p.add_argument('--verify-only',action='store_true')
    a=p.parse_args()
    verify(a.output) if a.verify_only else freeze(a.source,a.output)
