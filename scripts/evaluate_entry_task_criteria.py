"""Apply zero-late/zero-absent task criteria to frozen source trajectories."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from DigitalTwin.analysis import revision_application_timing as replay
from scripts.revision_alert_decisions import classify_entries, SHIFTS


def run(out):
    if out.exists():
        raise ValueError('Use a fresh output directory')
    source = replay.ROOT/'results/gnss_ablation_exact/trajectories'
    rows=[]
    hashes={}
    for path in sorted(source.glob('*.csv')):
        identity=path.stem.split('_')
        sequence=identity[0]; seed=int(identity[1]); mode='_'.join(identity[2:])
        h=hashlib.sha256(path.read_bytes()).hexdigest()
        hashes[path.name]=h
        a=replay.load_entry(dict(trajectory=str(path.relative_to(replay.ROOT)),sha256=h))
        q=replay.query_clock(a['time_s'],'asynchronous')
        reference=replay.reference_pose(a,q)
        for condition,(rate,delay) in zip(('ideal','practical','degraded'),replay.CONDITIONS):
            pose,age,valid=replay.receiver_pose(a,q,rate,delay,100,'hold')
            # Require evidence throughout the scored window, not just at hits.
            missing=int((~valid | ~np.isfinite(reference).all(axis=1)).sum())
            for policy in ('direct_position','buffered_alert'):
                counts=dict(on_time=0,late=0,absent=0,right_censored=0)
                outside_buffer=0
                allowed_early=0
                negative_queries=0
                for axis in (0,1):
                    for shift in SHIFTS:
                        boundary=a[('gt_east_m','gt_north_m')[axis]][0]+shift
                        truth=reference[:,axis]>=boundary
                        reach=.5+3*age if policy=='buffered_alert' else 0
                        alert=pose[:,axis]+reach>=boundary
                        outside=reference[:,axis]<boundary-3.5
                        outside_buffer+=int((alert & valid & outside).sum())
                        allowed_early+=int((alert & valid & ~truth & ~outside).sum())
                        negative_queries+=int((valid & outside).sum())
                        for event in classify_entries(q,truth,alert,valid,boundary,reference[:,axis],.9):
                            counts[event['outcome']]+=1
                rows.append(dict(sequence=sequence,seed=seed,source=mode,condition=condition,
                                 policy=policy,missing_query_evidence=missing,
                                 outside_buffer_warning_queries=outside_buffer,
                                 permitted_early_warning_queries=allowed_early,
                                 outside_buffer_queries=negative_queries,**counts))
        print(path.stem,flush=True)
    table=pd.DataFrame(rows)
    if len(hashes)!=60 or len(table)!=360:
        raise ValueError('Expected 60 source trajectories and 360 task evaluations')
    group=table.groupby(['sequence','source','condition','policy'],as_index=False).agg(
        seeds=('seed','nunique'),on_time=('on_time','sum'),late=('late','sum'),absent=('absent','sum'),
        right_censored=('right_censored','sum'),missing_query_evidence=('missing_query_evidence','sum'))
    extra=table.groupby(['sequence','source','condition','policy'],as_index=False)[
        ['outside_buffer_warning_queries','permitted_early_warning_queries','outside_buffer_queries']].sum()
    group=group.merge(extra,on=['sequence','source','condition','policy'],validate='one_to_one')
    if not group.seeds.eq(3).all():
        raise ValueError('Incomplete seed coverage')
    group['outcome']=np.where((group.late+group.absent+group.outside_buffer_warning_queries)>0,'fail',
        np.where((group.right_censored+group.missing_query_evidence)>0,'indeterminate',
        np.where((group.on_time>0)&(group.outside_buffer_queries>0),'pass','insufficient_task_exposure')))
    out.mkdir(parents=True)
    table.to_csv(out/'per_seed.csv',index=False)
    group.to_csv(out/'per_recording.csv',index=False)
    summary=group.groupby(['source','condition','policy','outcome']).size().unstack(fill_value=0).reset_index()
    summary.to_csv(out/'summary.csv',index=False)
    (out/'manifest.json').write_text(json.dumps(dict(status='complete',
        criteria='Every entry on time under every seed; zero late/absent; zero warnings beyond declared 3.5m approach buffer; no missing evidence or censored entries; require both entry and outside-buffer exposure',
        deadline_s=.9,query='asynchronous',processing_ms=100,receiver='hold',
        buffered_warning='original .5m+3m/s*state_age reach retained; early warnings reported separately in original analyses',
        independent_unit='physical recording; all three seeds must succeed',
        input_sha256=hashes,outputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*.csv')}),indent=2))
    print(summary.to_string(index=False))
    print(group[(group.source=='gnss_aided')&(group.policy=='buffered_alert')].to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=replay.ROOT/'results/entry_task_criteria')
    run(p.parse_args().output)
