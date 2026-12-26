"""Check hashes, recompute summaries, and independently replay measured windows."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.supplement_netem_task_diagnosis import audit_capture, captured_receiver, sha
from scripts.compare_frozen_task_methods import evaluate, replay


def run(out):
    root=replay.ROOT
    manifest=json.loads((out/'manifest.json').read_text())
    for name,digest in manifest['inputs'].items():
        assert sha(root/name)==digest, name
    for name,digest in manifest['outputs'].items():
        assert sha(out/name)==digest, name
    frozen=json.loads((root/'evidence/revision_task_snapshot/entry_task_criteria_warning_region/manifest.json').read_text())
    for path in (root/'results/gnss_ablation_exact/trajectories').glob('*_gnss_aided.csv'):
        assert sha(path)==frozen['input_sha256'][path.name]
    data=pd.read_csv(out/'netem_per_seed_window.csv')
    exposure=pd.read_csv(out/'window_exposure.csv')
    assert len(data)==int(exposure.full_windows.sum())*9*2*2
    assert data.groupby(['sequence','seed','condition','capture','window','policy']).size().eq(2).all()
    assert data.observable.eq(1).all()
    # A simple arrival-list scan independently verifies the optimized selector.
    checks=0
    for seq,part in data[(data.seed==42)&(data.replay=='measured')&
                         (data.policy=='buffered_alert')].groupby('sequence'):
        path=root/f'results/gnss_ablation_exact/trajectories/{seq}_42_gnss_aided.csv'
        a=replay.load_entry(dict(trajectory=str(path.relative_to(root)),sha256=sha(path)))
        full_q=replay.query_clock(a['time_s'],'asynchronous')
        for row in part.itertuples():
            m,f,_=audit_capture(root/f'results/netem_delivery/captures/{row.condition}/replicate_{row.capture:02d}/capture_manifest.json')
            q=full_q[(full_q>=row.start_s+30)&(full_q<row.start_s+179.9)]
            pose,age,valid=captured_receiver(a,q,row.start_s,m,f,True)
            tau=row.start_s+f.source_elapsed_s.to_numpy(float)
            elapsed=(f.send_monotonic_ns.to_numpy(np.int64)-int(f.send_monotonic_ns.iloc[0]))/1e9
            arrivals=np.maximum(tau+.1,row.start_s+.1+elapsed)+f.measured_delay_ms.to_numpy(float)/1000
            keep=f.received.to_numpy(bool)
            for qi in range(0,len(q),97):
                candidates=tau[keep&(arrivals<=q[qi])]
                assert len(candidates)>0
                assert abs(age[qi]-(q[qi]-max(candidates)))<1e-8
            metrics=evaluate(a,q,pose,age,valid,'buffered_alert')
            for k in ('on_time','late','absent','right_censored','outside_buffer','negative_exposure','qualified'):
                assert metrics[k]==getattr(row,k),(seq,k)
            checks+=1
    win=pd.read_csv(out/'netem_per_window.csv')
    rows=[]
    for (seq,condition,policy,mode),part in win.groupby(['sequence','condition','policy','replay']):
        rows.append(dict(sequence=seq,condition=condition,policy=policy,replay=mode,
            window_capture_count=len(part),passing_fraction=part.qualified.mean(),
            unnecessary_fraction=part.outside_buffer.sum()/part.negative_exposure.sum(),
            late=int(part.late.sum()),absent=int(part.absent.sum())))
    per=pd.DataFrame(rows)
    paired=[]
    for (condition,policy),part in per.groupby(['condition','policy']):
        p=part.pivot(index='sequence',columns='replay',values='passing_fraction')
        diff=(p.measured-p.fixed).to_numpy()
        boot=np.random.default_rng(20261226).choice(diff,(10000,len(diff)),replace=True).mean(axis=1)
        paired.append(dict(condition=condition,policy=policy,recordings=len(diff),
            fixed_mean=p.fixed.mean(),measured_mean=p.measured.mean(),
            mean_difference=diff.mean(),ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975)))
    per.to_csv(out/'netem_recording_summaries.csv',index=False)
    paired=pd.DataFrame(paired)
    paired.to_csv(out/'netem_paired_recording_differences.csv',index=False)
    status=win.groupby(['condition','replay','policy','status']).size().rename('count').reset_index()
    status.to_csv(out/'netem_window_status.csv',index=False)
    audit=dict(status='PASS',source_trajectories_matched_to_frozen_hashes=30,
        independent_measured_replays=checks,source_rows_reproduced=manifest['frozen_per_seed_rows_reproduced'],
        complete_windows=int(exposure[exposure.seed==42].full_windows.sum()),
        paired_bootstrap='10000 recording-level resamples, seed 20261226; within-recording windows/captures aggregated first',
        manifest_sha256=sha(out/'manifest.json'),audit_code_sha256=sha(Path(__file__)),
        outputs={n:sha(out/n) for n in ('netem_recording_summaries.csv','netem_paired_recording_differences.csv','netem_window_status.csv')})
    (out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps(audit,indent=2)); print(paired.to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=replay.ROOT/'results/supplement_netem_task_diagnosis')
    run(p.parse_args().output)
