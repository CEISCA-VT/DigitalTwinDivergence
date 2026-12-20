"""Warning-policy isolation, state/task diagnosis and measured UGV trace audit."""
import hashlib
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from DigitalTwin.analysis import revision_application_timing as replay
from scripts.compare_frozen_task_methods import evaluate


def run(out=None):
    out=out or replay.ROOT/'results/revision_final_checks'
    if out.exists(): raise ValueError('Use a fresh output directory')
    out.mkdir(parents=True)
    rows=[]; hashes={}
    for path in sorted((replay.ROOT/'results/gnss_ablation_exact/trajectories').glob('*.csv')):
        sequence,seed,*source=path.stem.split('_')
        digest=hashlib.sha256(path.read_bytes()).hexdigest(); hashes[str(path.relative_to(replay.ROOT))]=digest
        a=replay.load_entry(dict(trajectory=str(path.relative_to(replay.ROOT)),sha256=digest))
        q=replay.query_clock(a['time_s'],'asynchronous')
        for condition,(rate,delay) in zip(('ideal','practical','degraded'),replay.CONDITIONS):
            pose,age,valid=replay.receiver_pose(a,q,rate,delay,100,'hold')
            for policy,margin in [('age_expanded',.5+3*age),('fixed_0p5',.5),
                                  ('fixed_2p6',2.6),('fixed_3p5',3.5)]:
                # evaluate adds .5 for a predicted-time pose. Shifting both
                # coordinates implements a constant boundary warning margin.
                adjusted=pose.copy(); adjusted[:,:2]+=np.asarray(margin)[...,None]-.5
                counts=evaluate(a,q,adjusted,age,valid,'buffered_alert',predicted=True)
                rows.append(dict(sequence=sequence,seed=int(seed),source='_'.join(source),
                    condition=condition,warning_policy=policy,**{k:counts[k] for k in
                    ('qualified','on_time','late','absent','right_censored','outside_buffer','negative_exposure')}))
        print(sequence,seed,'_'.join(source),flush=True)
    table=pd.DataFrame(rows); table.to_csv(out/'warning_per_seed.csv',index=False)
    keys=['sequence','source','condition','warning_policy']
    per=table.groupby(keys,as_index=False).agg(qualified=('qualified','min'),late=('late','sum'),
        absent=('absent','sum'),outside_buffer=('outside_buffer','sum'))
    per.to_csv(out/'warning_per_recording.csv',index=False)
    per.groupby(keys[1:],as_index=False).agg(passes=('qualified','sum'),recordings=('sequence','nunique')).to_csv(out/'warning_summary.csv',index=False)
    frozen=pd.read_csv(replay.ROOT/'evidence/revision_task_snapshot/entry_task_criteria_warning_region/per_recording.csv')
    frozen=frozen[frozen.policy=='buffered_alert']
    check=per[per.warning_policy=='age_expanded'].merge(frozen,on=['sequence','source','condition'],validate='one_to_one')
    if len(check)!=60 or not check.qualified.eq(check.outcome.eq('pass')).all(): raise AssertionError('Frozen mismatch')
    wireless=[]
    for path in sorted((replay.ROOT/'public_datasets/ugv01_live_contract/trials').glob('*/*/telemetry.csv')):
        frame=pd.read_csv(path); latency=pd.to_numeric(frame.latency_ms,errors='coerce')
        times=pd.to_numeric(frame.edge_arrival_time_s,errors='coerce'); source=pd.to_numeric(frame.source_time_s,errors='coerce')
        wireless.append(dict(policy=path.parent.parent.name,trial=path.parent.name,rows=len(frame),
            source_span_s=float(source.iloc[-1]-source.iloc[0]),arrival_span_s=float(times.iloc[-1]-times.iloc[0]),
            monotonic_source=bool((source.diff().dropna()>0).all()),monotonic_arrival=bool((times.diff().dropna()>0).all()),
            http_median_ms=float(latency.median()),http_p95_ms=float(latency.quantile(.95)),
            http_max_ms=float(latency.max()),sequence_gaps=int(pd.to_numeric(frame.packet_gap,errors='coerce').sum()),
            delivered_hz=(len(frame)-1)/(source.iloc[-1]-source.iloc[0])))
        hashes[str(path.relative_to(replay.ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    pd.DataFrame(wireless).to_csv(out/'ugv_http_trace_audit.csv',index=False)
    manifest=dict(status='complete',inputs=hashes,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        criteria='Original event task unchanged; only warning margin varied; .5,2.6,3.5m all reported',
        margin_rationale='.5m positional allowance; 2.6=.5+3*.7 diagnostic-age reach; 3.5m permitted warning region; sensitivities not calibrated policies',
        wireless='HTTP request-response only; source/receiver clocks not independently synchronized; sequence gaps not packet loss',
        outputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*.csv')})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=replay.ROOT/'results/revision_final_checks')
    run(parser.parse_args().output)
