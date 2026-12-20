"""Audit, replay, and freeze exploratory service diagnostics without manuscript edits."""
import argparse
import contextlib
import hashlib
import io
import json
import shutil
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.explore_service_diagnostics import replay, run

ROOT=replay.ROOT
SNAPSHOT=ROOT/'evidence/revision_service_diagnostics_snapshot'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(value,message):
    if not value: raise ValueError(message)


def verify(folder):
    manifest=json.loads((folder/'manifest.json').read_text())
    require(manifest['status']=='complete','Incomplete analysis')
    for name,expected in manifest['outputs'].items():
        require(Path(name).name==name and digest(folder/name)==expected,f'Hash mismatch: {name}')
    d=pd.read_csv(folder/'decomposition_per_seed.csv')
    m=pd.read_csv(folder/'motion_per_seed.csv')
    info=pd.read_csv(folder/'information_per_seed.csv')
    base=['sequence','source','condition']
    for frame,keys,count in ((d,base,180),(m,base+['receiver','threshold_m'],1080),
                             (info,base+['receiver','policy'],720)):
        require(len(frame)==count and not frame.duplicated(keys+['seed']).any(),'Incomplete/duplicate seed grid')
        require(frame.groupby(keys).seed.nunique().eq(3).all(),'Missing seeds')
        require(set(frame.seed)=={42,1042,2042},'Unexpected seed identities')
        require(frame.sequence.nunique()==10 and set(frame.source)=={'gnss_aided','gnss_free'},'Unexpected source coverage')
    require(np.allclose(d.receiver_mse,d.source_mse+d.evolution_mse+d.cross_term,atol=1e-10,rtol=1e-12),
            'Squared decomposition mismatch')
    require(d.identity_residual.max()<1e-10,'Vector decomposition mismatch')
    require(np.allclose(m.sensitivity,1-m.missed_movement/m.moving_queries,equal_nan=True),'Sensitivity mismatch')
    require(np.allclose(m.specificity,1-m.false_movement/m.stopped_queries,equal_nan=True),'Specificity mismatch')
    require(np.allclose(m.balanced_accuracy,(m.sensitivity+m.specificity)/2,equal_nan=True),'Balanced accuracy mismatch')
    for name,seed,keys in [('decomposition',d,base),('motion',m,base+['receiver','threshold_m'])]:
        expected=seed.groupby(keys,as_index=False).mean(numeric_only=True)
        actual=pd.read_csv(folder/f'{name}_per_recording.csv')
        pd.testing.assert_frame_equal(expected,actual,check_exact=False,rtol=1e-12,atol=1e-12)
    motion_recording=pd.read_csv(folder/'motion_per_recording.csv')
    summary=motion_recording.groupby(['source','condition','receiver','threshold_m'],as_index=False).mean(numeric_only=True)
    pd.testing.assert_frame_equal(summary,pd.read_csv(folder/'motion_summary.csv'),
        check_exact=False,rtol=1e-12,atol=1e-12)
    keys=base+['receiver','policy']
    agg={k:('min' if k=='qualified' else 'mean') for k in info.columns if k not in keys+['seed']}
    expected=info.groupby(keys,as_index=False).agg(agg)
    actual=pd.read_csv(folder/'information_per_recording.csv')
    pd.testing.assert_frame_equal(expected,actual,check_exact=False,rtol=1e-12,atol=1e-12)
    frozen=pd.read_csv(ROOT/'evidence/revision_task_snapshot/entry_task_criteria_warning_region/per_recording.csv')
    joined=actual[actual.receiver=='hold'].merge(frozen,on=base+['policy'],validate='one_to_one')
    require(len(joined)==120 and joined.qualified.eq(joined.outcome.eq('pass')).all(),'Frozen task labels changed')
    choices=pd.read_csv(folder/'retrospective_metric_choices.csv')
    require(len(choices)==320,'Incomplete metric choices')
    for row in choices.itertuples():
        part=actual[(actual.sequence==row.sequence)&(actual.source==row.source)&
                    (actual.receiver==row.receiver)&(actual.policy==row.policy)]
        best=part[part[row.metric]<=part[row.metric].min()+1e-12]
        require(row.chosen_conditions==';'.join(best.condition),'Metric selection mismatch')
        require(row.all_tied_choices_pass==best.qualified.min() and
                row.any_tied_choice_passes==best.qualified.max() and
                row.any_setting_passes==part.qualified.max(),'Metric outcome mismatch')
    return manifest


def freeze(source,output):
    require(not output.exists(),'Use a fresh output directory')
    manifest=verify(source)
    for name,expected in {**manifest['inputs'],**manifest['dependencies']}.items():
        require(digest(ROOT/name)==expected,f'Input changed: {name}')
    with tempfile.TemporaryDirectory(prefix='service_diagnostic_replay_') as directory:
        repeat=Path(directory)/'repeat'
        with contextlib.redirect_stdout(io.StringIO()): run(repeat)
        for path in source.glob('*.csv'):
            pd.testing.assert_frame_equal(pd.read_csv(path),pd.read_csv(repeat/path.name),
                check_exact=False,rtol=1e-12,atol=1e-12)
    output.mkdir(parents=True)
    for name in [*manifest['outputs'],'manifest.json']: shutil.copy2(source/name,output/name)
    audit=dict(status='PASS',raw_trajectories_replayed=60,frozen_task_labels_reproduced=120,
               decomposition_seed_rows=180,motion_seed_rows=1080,information_seed_rows=720,
               retrospective_choices_checked=320,max_identity_residual=float(manifest['max_identity_residual']),
               auditor_sha256=digest(Path(__file__)))
    (output/'audit.json').write_text(json.dumps(audit,indent=2))
    manifest['outputs']['audit.json']=digest(output/'audit.json')
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    verify(output)
    print(json.dumps(audit,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--verify-only',action='store_true')
    p.add_argument('--source',type=Path,default=ROOT/'results/exploratory_service_diagnostics_audited')
    p.add_argument('--output',type=Path,default=SNAPSHOT)
    args=p.parse_args()
    if args.verify_only:
        verify(args.output); print('PASS: hashes, seed grids, aggregates, choices and frozen task agreement')
    else: freeze(args.source,args.output)
