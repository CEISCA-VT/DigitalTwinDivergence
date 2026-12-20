"""Exploratory source/age decomposition, motion decisions, and AoII diagnostics."""
import hashlib
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from DigitalTwin.analysis import revision_application_timing as replay
from scripts.compare_frozen_task_methods import evaluate
from scripts.revision_alert_decisions import SHIFTS


def incorrect_age(q, incorrect):
    """Sampled time since last correct query; initial age is left-censored."""
    last=q[0]; result=np.zeros(len(q))
    for i in range(len(q)):
        if not incorrect[i]: last=q[i]
        else: result[i]=q[i]-last
    return result


def motion_metrics(q, truth_distance, received_distance, threshold, valid, stop):
    truth=truth_distance>threshold; predicted=received_distance>threshold
    moving=valid&truth; stopped=valid&~truth
    missed=int((moving&~predicted).sum()); false=int((stopped&predicted).sum())
    sensitivity=1-missed/moving.sum() if moving.any() else np.nan
    specificity=1-false/stopped.sum() if stopped.any() else np.nan
    episodes=replay.failure_metrics(q,truth!=predicted,valid,stop)
    return dict(moving_queries=int(moving.sum()),stopped_queries=int(stopped.sum()),
        missed_movement=missed,false_movement=false,sensitivity=sensitivity,
        specificity=specificity,balanced_accuracy=(sensitivity+specificity)/2,
        decision_accuracy=float((truth[valid]==predicted[valid]).mean()),
        longest_wrong_episode_s=episodes['max_failure_episode_s'])


def run(out=None):
    out=out or replay.ROOT/'results/exploratory_service_diagnostics'
    if out.exists(): raise ValueError('Use a fresh output directory')
    out.mkdir(parents=True)
    spec=dict(motion='One-second planar displacement >0.2m means movement; 0.1/0.5m sensitivity, no qualification threshold',
        timing='asynchronous queries; 100ms processing; fixed ideal/practical/degraded conditions',
        aoii='Binary position error >0.5m, linear time since last correct query; mean at queries; left-censored at first query',
        zone_aoii='Binary zone-membership mismatch; averaged across ten virtual boundaries; not warning-policy error',
        selection='Retrospective within-recording metric minimization across three conditions; no online policy or held-out predictive claim',
        primary_motion_threshold_m=.2,independent_unit='physical recording; average seeds within recording',
        literature='https://doi.org/10.1109/TWC.2022.3213227')
    (out/'specification.json').write_text(json.dumps(spec,indent=2))
    decomposition=[]; motion=[]; information=[]; inputs={}
    paths=sorted((replay.ROOT/'results/gnss_ablation_exact/trajectories').glob('*.csv'))
    if len(paths)!=60: raise ValueError('Expected 60 saved source ablations')
    for path in paths:
        sequence,seed,*mode=path.stem.split('_'); source='_'.join(mode)
        digest=hashlib.sha256(path.read_bytes()).hexdigest(); inputs[str(path.relative_to(replay.ROOT))]=digest
        a=replay.load_entry(dict(trajectory=str(path.relative_to(replay.ROOT)),sha256=digest))
        t=a['time_s']; q=replay.query_clock(t,'asynchronous'); ref=replay.reference_pose(a,q)
        past_ref=replay.reference_pose(a,q-1)
        for condition,(rate,delay) in zip(('ideal','practical','degraded'),replay.CONDITIONS):
            selected=np.arange(0,len(t),10//rate)
            cursor=np.searchsorted(replay.ns(t[selected])+int((100+delay)*1e6),replay.ns(q),side='right')-1
            index=selected[np.maximum(cursor,0)]
            old_ref=np.column_stack([a['gt_east_m'][index],a['gt_north_m'][index]])
            old_est=np.column_stack([a['estimate_east_m'][index],a['estimate_north_m'][index]])
            source_error=old_ref-old_est; evolution=ref[:,:2]-old_ref
            total=ref[:,:2]-old_est
            residual=float(np.max(np.abs(total-source_error-evolution)))
            if residual>1e-10: raise AssertionError('Decomposition identity failed')
            dot=np.sum(source_error*evolution,axis=1)
            relevant=(np.linalg.norm(source_error,axis=1)>1e-9)&(np.linalg.norm(evolution,axis=1)>1e-9)
            decomposition.append(dict(sequence=sequence,seed=int(seed),source=source,condition=condition,
                source_mse=float(np.mean(np.sum(source_error**2,axis=1))),
                evolution_mse=float(np.mean(np.sum(evolution**2,axis=1))),
                cross_term=float(2*dot.mean()),receiver_mse=float(np.mean(np.sum(total**2,axis=1))),
                cancellation_fraction=float((dot[relevant]<0).mean()),identity_residual=residual))
            for receiver in ('hold','constant_velocity'):
                pose,age,valid=replay.receiver_pose(a,q,rate,delay,100,receiver)
                old_pose,_,old_valid=replay.receiver_pose(a,q-1,rate,delay,100,receiver)
                distance=np.linalg.norm(pose[:,:2]-old_pose[:,:2],axis=1)
                truth_distance=np.linalg.norm(ref[:,:2]-past_ref[:,:2],axis=1)
                for threshold in (.1,.2,.5):
                    motion.append(dict(sequence=sequence,seed=int(seed),source=source,condition=condition,
                        receiver=receiver,threshold_m=threshold,**motion_metrics(q,truth_distance,distance,
                            threshold,valid&old_valid,float(t[-1])-.1)))
                error=np.linalg.norm(pose[:,:2]-ref[:,:2],axis=1)
                aoii=incorrect_age(q,error>.5)
                zone=[]
                for axis in (0,1):
                    for shift in SHIFTS:
                        boundary=a[('gt_east_m','gt_north_m')[axis]][0]+shift
                        zone.append(incorrect_age(q,(pose[:,axis]>=boundary)!=(ref[:,axis]>=boundary)).mean())
                for policy in ('direct_position','buffered_alert'):
                    # evaluate accepts a planar pose and applies the frozen task.
                    metrics=evaluate(a,q,pose,age,valid,policy,receiver=='constant_velocity')
                    information.append(dict(sequence=sequence,seed=int(seed),source=source,condition=condition,
                        receiver=receiver,policy=policy,mean_age_s=float(age.mean()),
                        mean_position_aoii_s=float(aoii.mean()),mean_zone_aoii_s=float(np.mean(zone)),
                        mean_position_error_m=float(error.mean()),**metrics))
        print(path.stem,flush=True)
    d=pd.DataFrame(decomposition); m=pd.DataFrame(motion); info=pd.DataFrame(information)
    for name,frame in [('decomposition',d),('motion',m),('information',info)]:
        frame.to_csv(out/f'{name}_per_seed.csv',index=False)
    d.groupby(['sequence','source','condition'],as_index=False).mean(numeric_only=True).to_csv(out/'decomposition_per_recording.csv',index=False)
    mr=m.groupby(['sequence','source','condition','receiver','threshold_m'],as_index=False).mean(numeric_only=True)
    mr.to_csv(out/'motion_per_recording.csv',index=False)
    mr.groupby(['source','condition','receiver','threshold_m'],as_index=False).mean(numeric_only=True).to_csv(out/'motion_summary.csv',index=False)
    keys=['sequence','source','condition','receiver','policy']
    agg={k:('min' if k=='qualified' else 'mean') for k in info.columns if k not in keys+['seed']}
    ir=info.groupby(keys,as_index=False).agg(agg); ir.to_csv(out/'information_per_recording.csv',index=False)
    choices=[]
    for key,part in ir.groupby(['sequence','source','receiver','policy']):
        for metric in ('mean_age_s','mean_position_error_m','mean_position_aoii_s','mean_zone_aoii_s'):
            best=part[part[metric]<=part[metric].min()+1e-12]
            choices.append(dict(zip(['sequence','source','receiver','policy'],key),metric=metric,
                chosen_conditions=';'.join(best.condition),any_setting_passes=int(part.qualified.max()),
                all_tied_choices_pass=int(best.qualified.min()),any_tied_choice_passes=int(best.qualified.max()),
                chosen_value=float(part[metric].min())))
    pd.DataFrame(choices).to_csv(out/'retrospective_metric_choices.csv',index=False)
    manifest=dict(status='complete',inputs=inputs,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        dependencies={str(p.relative_to(replay.ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__),replay.ROOT/'scripts/compare_frozen_task_methods.py',
                replay.ROOT/'scripts/revision_alert_decisions.py',
                replay.ROOT/'DigitalTwin/analysis/revision_application_timing.py',
                replay.ROOT/'configs/revision_task_acceptance.json')},
        max_identity_residual=float(d.identity_residual.max()),outputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=replay.ROOT/'results/exploratory_service_diagnostics')
    run(parser.parse_args().output)
