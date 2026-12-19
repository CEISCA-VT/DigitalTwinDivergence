"""Cross-tabulate the original four state contracts against final task success."""
import hashlib
import argparse
import json
from pathlib import Path
import pandas as pd
from DigitalTwin.analysis import revision_application_timing as replay


def run(out):
    bank=json.loads(replay.DEFAULT_BANK.read_text())
    rows=[]
    for e in bank['trajectories']:
        if e['role']!='outer_test': continue
        a=replay.load_entry(e); q=replay.query_clock(a['time_s'],'asynchronous')
        for name,(rate,delay) in zip(('ideal','practical','degraded'),replay.CONDITIONS):
            pose,age,valid=replay.receiver_pose(a,q,rate,delay,100,'hold')
            for service in replay.base.SERVICES:
                m=replay.service_metrics(a,q,pose,age,valid,service,rate,delay,100,'hold')
                rows.append(dict(sequence=e['target'],seed=e['seed'],condition=name,
                    service=service['service'],**m))
    seed=pd.DataFrame(rows); seed.to_csv(out/'legacy_state_per_seed.csv',index=False)
    result=[]
    task=pd.read_csv(replay.ROOT/'evidence/revision_task_snapshot/entry_task_criteria_warning_region/per_recording.csv')
    task=task[task.source=='gnss_aided']
    for eta in (.8,.95):
        for rule in ('physical','freshness','joint'):
            seed['state_pass']=(seed[rule+'_satisfaction']>=eta)&(seed.observable_fraction>=.95)
            state=seed.groupby(['sequence','condition','service'],as_index=False).state_pass.min()
            merged=state.merge(task[['sequence','condition','policy','outcome']],on=['sequence','condition'],validate='many_to_many')
            merged['eta']=eta; merged['rule']=rule
            result.append(merged)
    table=pd.concat(result,ignore_index=True)
    table.to_csv(out/'legacy_state_task_per_recording.csv',index=False)
    table.groupby(['condition','policy','service','eta','rule','state_pass','outcome']).size().rename('recordings').reset_index().to_csv(out/'legacy_state_task_summary.csv',index=False)
    # Confirm the new primary task evaluation reproduces the frozen labels.
    policies=pd.read_csv(out/'policy_per_recording.csv')
    conditions={'ideal':('fixed_10',0),'practical':('fixed_5',50),'degraded':('fixed_2',200)}
    for row in task.itertuples():
        method,delay=conditions[row.condition]
        match=policies[(policies.sequence==row.sequence)&(policies.method==method)&
            (policies.delay_ms==delay)&(policies.receiver=='hold')&(policies.policy==row.policy)]
        if len(match)!=1 or bool(match.iloc[0].qualified)!=(row.outcome=='pass'):
            raise AssertionError('Frozen task mismatch')
    manifest_path=out/'manifest.json'; manifest=json.loads(manifest_path.read_text())
    manifest['frozen_task_labels_reproduced']=len(task)
    manifest['legacy_state_contracts']='Original four services, original physical and age limits; 80% historical and 95% sensitivity; asynchronous 100ms causal GNSS-aided replay; all seeds'
    manifest['inputs']['scripts/compare_legacy_state_task.py']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    manifest['outputs']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file() and p.name!='manifest.json'}
    manifest_path.write_text(json.dumps(manifest,indent=2))
    print('Reproduced',len(task),'frozen task labels; evaluated',len(seed),'state cases')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=replay.ROOT/'results/frozen_task_method_comparison_v2')
    run(parser.parse_args().output)
