"""Matched task scheduling and state/task disagreement on frozen trajectories."""
from __future__ import annotations
import argparse
import hashlib
import json
import time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from scripts import task_screening_planning as planner
from scripts.compare_error_aware_alerts import schedule, receive
from scripts.revision_alert_decisions import SHIFTS, classify_entries
from DigitalTwin.analysis import revision_application_timing as replay


def evaluate(a, q, pose, age, valid, policy, predicted=False):
    ref = replay.reference_pose(a, q)
    valid = valid & np.isfinite(pose).all(axis=1) & np.isfinite(ref).all(axis=1)
    counts = dict(on_time=0, late=0, absent=0, right_censored=0,
                  outside_buffer=0, negative_exposure=0)
    for axis in (0, 1):
        for shift in SHIFTS:
            boundary = a[('gt_east_m', 'gt_north_m')[axis]][0] + shift
            reach = (0.5 + (0 if predicted else 3 * age)) if policy == 'buffered_alert' else 0
            alert = pose[:, axis] + reach >= boundary
            outside = ref[:, axis] < boundary - 3.5
            counts['outside_buffer'] += int((alert & outside & valid).sum())
            counts['negative_exposure'] += int((outside & valid).sum())
            for e in classify_entries(q, ref[:, axis] >= boundary, alert, valid,
                                      boundary, ref[:, axis], .9):
                counts[e['outcome']] += 1
    counts['qualified'] = int(valid.all() and counts['on_time'] > 0 and
        counts['negative_exposure'] > 0 and not any(counts[k] for k in
        ('late', 'absent', 'right_censored', 'outside_buffer')))
    physical = np.linalg.norm(pose[:, :2] - ref[:, :2], axis=1) <= .5
    fresh = age <= .7 + 1e-12
    counts.update(physical=float(physical[valid].mean()),
                  freshness=float(fresh[valid].mean()),
                  joint=float((physical & fresh)[valid].mean()),
                  observable=float(valid.mean()))
    return counts


def greedy_actions(cost, matrix, lower, upper, allowed, initial):
    """Coordinate descent, cheapest feasible block action first, fixed order."""
    actions = np.full(len(cost), initial, dtype=int)
    x = np.eye(4)[actions].ravel()
    value = np.asarray(matrix @ x).ravel()
    if np.any(value < lower - 1e-9) or np.any(value > upper + 1e-9):
        raise ValueError('Greedy start must qualify')
    dense = matrix.toarray()
    changed = True
    while changed:
        changed = False
        for b in range(len(cost)):
            old = actions[b]
            for j in range(old):
                if not allowed[b, j]:
                    continue
                candidate = value + dense[:, b*4+j] - dense[:, b*4+old]
                if np.all(candidate >= lower-1e-9) and np.all(candidate <= upper+1e-9):
                    actions[b] = j
                    value = candidate
                    changed = True
                    break
    return actions


def replay_actions(arrays, actions, policy):
    metrics = []
    for a in arrays:
        t = a['time_s']; q = replay.query_clock(t, 'asynchronous')
        sent = np.r_[np.arange(300), np.concatenate([
            np.arange(300+b*100, min(400+b*100, len(t)), 10//planner.RATES[j])
            for b, j in enumerate(actions)])]
        cursor = np.searchsorted(t[sent]+.15, q, side='right')-1
        index = sent[np.maximum(cursor, 0)]
        pose = np.column_stack([a[k][index] for k in
            ('estimate_east_m', 'estimate_north_m', 'estimate_heading_rad')])
        metrics.append(evaluate(a, q, pose, q-t[index], cursor>=0, policy))
    return int((sent>=300).sum()), all(m['qualified'] for m in metrics)


def run(out):
    if out.exists():
        raise ValueError('Use a fresh output directory')
    out.mkdir(parents=True)
    bank = json.loads(replay.DEFAULT_BANK.read_text())
    entries = [e for e in bank['trajectories'] if e['role']=='outer_test']
    if bank['status'] != 'complete' or len(entries)!=30:
        raise ValueError('Incomplete bank')
    rows=[]; groups={}
    for e in entries:
        a=replay.load_entry(e); groups.setdefault(e['target'], []).append(a)
        q=replay.query_clock(a['time_s'], 'asynchronous')
        for name, threshold in [('fixed_1', .5), ('fixed_2', .5), ('fixed_5', .5),
                                ('fixed_10', .5), ('dead_reckoning', .5)]:
            tail={k:v[300:] for k,v in a.items()}
            selected, _, _=schedule(tail,name,threshold)
            sent=np.r_[np.arange(300),selected+300]
            xy=np.column_stack([a['estimate_east_m'],a['estimate_north_m']])
            velocity=np.column_stack([a['corrected_v_mps']*np.cos(a['estimate_heading_rad']),
                                      a['corrected_v_mps']*np.sin(a['estimate_heading_rad'])])
            for delay in (0,50,200):
                for receiver in ('hold','extrapolation'):
                    if receiver=='extrapolation':
                        pose,age,valid=receive(a,q,sent,xy,velocity,delay)
                    else:
                        cursor=np.searchsorted(a['time_s'][sent]+.1+delay/1000,q,side='right')-1
                        index=sent[np.maximum(cursor,0)]; valid=cursor>=0
                        pose=xy[index]; age=q-a['time_s'][index]
                    for policy in planner.POLICIES:
                        rows.append(dict(sequence=e['target'],seed=e['seed'],method=name,
                            receiver=receiver,delay_ms=delay,policy=policy,
                            transmissions=int((a['time_s'][sent]>=30).sum()),
                            **evaluate(a,q,pose,age,valid,policy,receiver=='extrapolation')))
        print('Policies',e['target'],e['seed'],flush=True)
    seed=pd.DataFrame(rows); seed.to_csv(out/'policy_per_seed.csv',index=False)
    keys=['sequence','method','receiver','delay_ms','policy']
    agg={k:'sum' for k in ('on_time','late','absent','right_censored','outside_buffer','negative_exposure')}
    agg.update({k:'mean' for k in ('transmissions','physical','freshness','joint','observable')})
    agg['qualified']='min'
    recording=seed.groupby(keys,as_index=False).agg(agg)
    recording.to_csv(out/'policy_per_recording.csv',index=False)
    recording.groupby(keys[1:],as_index=False).agg(passes=('qualified','sum'),
        recordings=('sequence','nunique'),transmissions=('transmissions','mean'),
        late=('late','sum'),absent=('absent','sum'),outside_buffer=('outside_buffer','sum')).to_csv(out/'policy_summary.csv',index=False)
    # Position-only diagnostic thresholds: original 80% and later 95%, not
    # the original four local/global pose contracts with heading and horizons.
    disagreements=[]
    for eta in (.8,.95):
        for rule in ('physical','freshness','joint'):
            copy=seed.copy(); copy['state_pass']=(copy[rule]>=eta)&(copy.observable>=.95)
            state=copy.groupby(keys,as_index=False).state_pass.min()
            merged=recording.merge(state,on=keys,validate='one_to_one')
            merged['eta']=eta; merged['rule']=rule
            disagreements.append(merged)
    comparisons=pd.concat(disagreements,ignore_index=True)
    comparisons.to_csv(out/'state_task_per_recording.csv',index=False)
    comparisons.groupby(['method','receiver','delay_ms','policy','eta','rule','state_pass','qualified']).size().rename('recordings').reset_index().to_csv(out/'state_task_summary.csv',index=False)
    plans=[]
    for sequence, arrays in sorted(groups.items()):
        for policy in planner.POLICIES:
            captured={}; original=planner.milp
            def capture(c, **kwargs):
                captured.update(cost=c.reshape(-1,4), **kwargs)
                return original(c, **kwargs)
            start=time.perf_counter()
            with patch.object(planner,'milp',capture):
                optimized,info=planner.planning(arrays,policy)
            total=time.perf_counter()-start
            fixed=[]
            if captured:
                for j in range(4):
                    tx,passed=replay_actions(arrays,np.full(len(captured['cost']),j),policy)
                    if passed: fixed.append((j,tx))
            row=dict(sequence=sequence,policy=policy,status=info['status'],solver_s=info.get('runtime_s'),
                     optimization_total_s=total,best_fixed_transmissions=fixed[0][1] if fixed else None)
            if optimized is not None:
                tx,passed=replay_actions(arrays,optimized,policy)
                if not passed: raise AssertionError('Optimal schedule failed final criteria')
                row['optimized_transmissions']=tx
                np.save(out/f'optimal_{sequence}_{policy}.npy',optimized)
            if fixed:
                c=captured['constraints']; allowed=captured['bounds'].ub.reshape(-1,4).astype(bool)
                start=time.perf_counter()
                actions=greedy_actions(captured['cost'],c.A,np.asarray(c.lb),np.asarray(c.ub),allowed,fixed[0][0])
                row['greedy_search_s']=time.perf_counter()-start
                tx,passed=replay_actions(arrays,actions,policy)
                if not passed: raise AssertionError('Greedy failed final criteria')
                row['greedy_transmissions']=tx
                np.save(out/f'greedy_{sequence}_{policy}.npy',actions)
            plans.append(row)
            print('Plan',row,flush=True)
    pd.DataFrame(plans).to_csv(out/'planning.csv',index=False)
    inputs={str(p.relative_to(replay.ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [replay.DEFAULT_BANK,replay.ROOT/'configs/revision_task_acceptance.json',Path(__file__)]}
    manifest=dict(status='complete',inputs=inputs,independent_unit='physical recording; all three seeds pass',
        greedy='Offline reference-informed cheapest feasible coordinate descent, ascending blocks, initialized at best qualifying fixed; not historical state-contract greedy',
        online='0.5m first-order source divergence trigger with 0.7s heartbeat; no reference inputs; common 10Hz prefix before 30s, reset at 30s',
        diagnostics='Position-only 0.5m and 0.7s; 80/95% joint and 95% observability; not original four-service contract reproduction',
        outputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=replay.ROOT/'results/frozen_task_method_comparison')
    run(parser.parse_args().output)
