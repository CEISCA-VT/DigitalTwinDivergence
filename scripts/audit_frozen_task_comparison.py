"""Verify final task comparison artifacts and replay every schedule witness."""
import hashlib
import json
import numpy as np
import pandas as pd
from scripts.compare_frozen_task_methods import replay, replay_actions


def run():
    out=replay.ROOT/'results/frozen_task_method_comparison_v2'
    spec=json.loads((replay.ROOT/'configs/revision_task_acceptance.json').read_text())
    assert spec['warning_deadline_s_after_entry']==.9
    assert spec['permitted_approach_buffer_m']==3.5
    assert all(spec[k]==0 for k in ('maximum_late_entries','maximum_absent_entry_warnings',
                                  'maximum_outside_buffer_warning_queries'))
    assert spec['require_complete_evidence'] and spec['require_entry_and_outside_buffer_exposure']
    manifest=json.loads((out/'manifest.json').read_text())
    for name,digest in manifest['outputs'].items():
        assert hashlib.sha256((out/name).read_bytes()).hexdigest()==digest,name
    policies=pd.read_csv(out/'policy_per_seed.csv')
    assert len(policies)==1800
    assert policies.groupby(['sequence','method','receiver','delay_ms','policy']).seed.nunique().eq(3).all()
    bank=json.loads(replay.DEFAULT_BANK.read_text()); groups={}
    for e in bank['trajectories']:
        if e['role']=='outer_test': groups.setdefault(e['target'],[]).append(replay.load_entry(e))
    plans=pd.read_csv(out/'planning.csv'); checked=0
    for row in plans.itertuples():
        if row.status!='optimal': continue
        for method,column in [('optimal','optimized_transmissions'),('greedy','greedy_transmissions')]:
            actions=np.load(out/f'{method}_{row.sequence}_{row.policy}.npy',allow_pickle=False)
            cost,passed=replay_actions(groups[row.sequence],actions,row.policy)
            assert passed and cost==getattr(row,column)
            checked+=1
    frozen=pd.read_csv(replay.ROOT/'evidence/revision_task_snapshot/task_screening_planning_final/planning.csv')
    joined=plans.merge(frozen,on=['sequence','policy'],suffixes=('_new','_frozen'),validate='one_to_one')
    feasible=joined[joined.status_new=='optimal']
    assert feasible.optimized_transmissions.eq(feasible.transmissions).all()
    report=dict(status='PASS',schedule_witnesses=checked,seed_replays=checked*3,
                frozen_task_labels_reproduced=manifest['frozen_task_labels_reproduced'],
                original_optima_reproduced=len(feasible),policy_seed_rows=len(policies))
    (out/'audit.json').write_text(json.dumps(report,indent=2))
    for file in ('scripts/compare_error_aware_alerts.py','scripts/task_screening_planning.py',
                 'scripts/revision_alert_decisions.py','scripts/audit_frozen_task_comparison.py',
                 'DigitalTwin/analysis/revision_application_timing.py'):
        manifest['inputs'][file]=hashlib.sha256((replay.ROOT/file).read_bytes()).hexdigest()
    manifest['outputs']['audit.json']=hashlib.sha256((out/'audit.json').read_bytes()).hexdigest()
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__': run()
