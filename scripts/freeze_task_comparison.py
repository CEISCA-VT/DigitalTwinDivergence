"""Package or verify the final task comparison tables and schedule witnesses."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SNAPSHOT=ROOT/'evidence/revision_task_comparison_snapshot'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(folder):
    manifest=json.loads((folder/'manifest.json').read_text())
    if manifest['status']!='complete':
        raise ValueError('Incomplete experiment')
    for name,expected in manifest['outputs'].items():
        path=folder/name
        if path.parent!=folder or digest(path)!=expected:
            raise ValueError(f'Artifact mismatch: {name}')
    audit=json.loads((folder/'audit.json').read_text())
    if audit!=dict(status='PASS',schedule_witnesses=18,seed_replays=54,
                   frozen_task_labels_reproduced=60,original_optima_reproduced=9,
                   policy_seed_rows=1800):
        raise ValueError('Unexpected completion audit')
    print(f'Verified {len(manifest["outputs"])} artifacts: {folder}')
    return manifest


def freeze(source,output):
    if output.exists():
        raise ValueError('Use a fresh snapshot directory')
    manifest=verify(source)
    for name,expected in manifest['inputs'].items():
        if digest(ROOT/name)!=expected:
            raise ValueError(f'Input changed since audit: {name}')
    output.mkdir(parents=True)
    for name in [*manifest['outputs'],'manifest.json']:
        shutil.copy2(source/name,output/name)
    verify(output)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--verify-only',action='store_true')
    p.add_argument('--source',type=Path,default=ROOT/'results/frozen_task_method_comparison_v2')
    p.add_argument('--output',type=Path,default=SNAPSHOT)
    args=p.parse_args()
    if args.verify_only: verify(args.output)
    else: freeze(args.source,args.output)
