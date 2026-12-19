"""Nested task screening, event-constrained offline planning and paired recovery."""
from __future__ import annotations
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from DigitalTwin.analysis import revision_application_timing as replay
from scripts.revision_alert_decisions import SHIFTS, classify_entries

RATES=(1,2,5,10)
DELAYS=(0,50,200)
POLICIES=('direct_position','buffered_alert')


def task_counts(a,q,pose,age,valid,policy):
    ref=replay.reference_pose(a,q)
    counts=dict(on_time=0,late=0,absent=0,right_censored=0,outside_buffer=0)
    for axis in (0,1):
        for shift in SHIFTS:
            boundary=a[('gt_east_m','gt_north_m')[axis]][0]+shift
            truth=ref[:,axis]>=boundary
            alert=pose[:,axis]+(.5+3*age if policy=='buffered_alert' else 0)>=boundary
            counts['outside_buffer']+=int((alert&valid&(ref[:,axis]<boundary-3.5)).sum())
            for e in classify_entries(q,truth,alert,valid,boundary,ref[:,axis],.9):
                counts[e['outcome']]+=1
    counts['qualified']=int(counts['on_time']>0 and not any(counts[k] for k in
        ('late','absent','right_censored','outside_buffer')) and valid.all())
    return counts


def labels(out,bank):
    groups={}
    for e in bank['trajectories']:
        groups.setdefault((e['outer'],e['target']),[]).append(e)
    blocks=[]
    cache=out/'label_cache'; cache.mkdir(exist_ok=True)
    for (outer,target),entries in sorted(groups.items()):
        path=cache/f'{outer}__{target}.csv'
        if path.exists():
            blocks.append(pd.read_csv(path)); continue
        if len(entries)!=3:
            raise ValueError('Missing model seeds')
        rows=[]
        for e in entries:
            a=replay.load_entry(e); q=replay.query_clock(a['time_s'],'asynchronous')
            for rate in RATES:
                for delay in DELAYS:
                    pose,age,valid=replay.receiver_pose(a,q,rate,delay,100,'hold')
                    for policy in POLICIES:
                        rows.append(dict(outer=outer,sequence=target,seed=e['seed'],rate_hz=rate,
                            delay_ms=delay,policy=policy,**task_counts(a,q,pose,age,valid,policy)))
        frame=pd.DataFrame(rows)
        frame.to_csv(path,index=False); blocks.append(frame)
        print('Task labels',outer,target,flush=True)
    per_seed=pd.concat(blocks,ignore_index=True)
    per_seed.to_csv(out/'labels_per_seed.csv',index=False)
    group=per_seed.groupby(['outer','sequence','rate_hz','delay_ms','policy'],as_index=False)
    table=group.agg(qualified=('qualified','min'),seeds=('seed','nunique'))
    if len(table)!=2400 or not table.seeds.eq(3).all():
        raise ValueError('Expected complete 100-group task grid')
    table.to_csv(out/'nested_task_labels.csv',index=False)
    return table,groups


def predict(fit,test,method):
    features=['rate_hz','delay_ms']
    if method=='surface':
        mean=fit.groupby(features).qualified.mean()
        return mean.reindex(pd.MultiIndex.from_frame(test[features])).to_numpy()
    if fit.qualified.nunique()==1:
        return np.full(len(test),fit.qualified.iloc[0])
    model=(make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000,random_state=42))
           if method=='logistic' else DecisionTreeClassifier(max_depth=3,min_samples_leaf=8,random_state=42))
    model.fit(fit[features],fit.qualified)
    return model.predict_proba(test[features])[:,1]


def screening(table,out):
    rows=[]
    for (outer,policy),fold in table.groupby(['outer','policy']):
        development=fold[fold.sequence!=outer]
        for method in ('surface','logistic','tree'):
            for held in sorted(fold.sequence.unique()):
                fit=development[development.sequence!=held]
                test=fold[fold.sequence==held]
                if {outer,held}&set(fit.sequence): raise AssertionError('Split leakage')
                scores=predict(fit,test,method)
                for (_,r),score in zip(test.iterrows(),scores):
                    rows.append(dict(outer=outer,sequence=held,policy=policy,method=method,
                        role='test' if held==outer else 'calibration',rate_hz=r.rate_hz,delay_ms=r.delay_ms,
                        actual=r.qualified,score=score,fit_sequences=';'.join(sorted(fit.sequence.unique()))))
    pred=pd.DataFrame(rows); pred.to_csv(out/'screening_predictions.csv',index=False)
    selected=[]
    # Choose only using cross-fitted development labels: maximize accepted
    # development cases subject to zero observed false approvals. Not a risk guarantee.
    for (outer,policy,method),fold in pred.groupby(['outer','policy','method']):
        dev=fold[fold.role=='calibration']; test=fold[fold.role=='test']
        thresholds=np.r_[np.inf,np.unique(dev.score)[::-1]]
        feasible=[t for t in thresholds if not ((dev.score>=t)&(dev.actual==0)).any()]
        threshold=min(feasible)
        accept=test.score>=threshold
        selected.append(dict(sequence=outer,policy=policy,method=method,threshold=threshold,
            accepted=int(accept.sum()),false=int((accept&(test.actual==0)).sum()),
            qualified=int(test.actual.sum()),cases=len(test)))
    selected=pd.DataFrame(selected); selected.to_csv(out/'screening_per_recording.csv',index=False)
    summary=selected.groupby(['policy','method'],as_index=False)[['accepted','false','qualified','cases']].sum()
    summary['risk']=summary['false']/summary.accepted.replace(0,np.nan)
    summary.to_csv(out/'screening_summary.csv',index=False)
    buckets=[]
    test_predictions=pred[pred.role=='test']
    for (policy,method),part in test_predictions.groupby(['policy','method']):
        for threshold in (.25,.5,.75,1.):
            accepted=part.score>=threshold
            buckets.append(dict(policy=policy,method=method,score_threshold=threshold,
                accepted=int(accepted.sum()),false=int((accepted&(part.actual==0)).sum()),
                cases=len(part),qualified=int(part.actual.sum())))
    pd.DataFrame(buckets).to_csv(out/'screening_score_thresholds.csv',index=False)
    print(summary.to_string(index=False))


def planning(arrays,policy,delay=50):
    n=len(arrays[0]['time_s']); t=arrays[0]['time_s']; q=replay.query_clock(t,'asynchronous')
    blocks=int(np.ceil((t[-1]-30)/10)); nv=blocks*4; lag=.1+delay/1000
    # Source blocks begin at 30s; all actions transmit at each block start.
    effective=q-lag
    which=np.floor((effective-30)/10).astype(int)
    active=which>=0; which=np.clip(which,0,blocks-1)
    indices=[]
    for rate in RATES:
        start=30+10*which
        stamp=start+np.floor((effective-start)*rate+1e-8)/rate
        stamp[~active]=np.floor(effective[~active]*10+1e-8)/10
        indices.append(np.clip(np.rint(stamp*10).astype(int),0,n-1))
    ids=np.stack(indices,axis=1); ages=q[:,None]-t[ids]
    costs=np.array([[np.sum((t>=30+b*10)&(t<min(30+(b+1)*10,t[-1]+.01))&
                    ((np.arange(n)-int((30+b*10)*10))%(10//rate)==0)) for rate in RATES] for b in range(blocks)])
    allowed=np.ones((blocks,4),bool); rows=[]; cols=[]; vals=[]; lower=[]; upper=[]
    def constraint(coeff,lo,hi):
        row=len(lower)
        for col,value in coeff.items():
            if value: rows.append(row); cols.append(col); vals.append(value)
        lower.append(lo); upper.append(hi)
    for b in range(blocks): constraint({b*4+j:1 for j in range(4)},1,1)
    for a in arrays:
        ref=replay.reference_pose(a,q)
        for axis in (0,1):
            for shift in SHIFTS:
                boundary=a[('gt_east_m','gt_north_m')[axis]][0]+shift
                alert=a[('estimate_east_m','estimate_north_m')[axis]][ids]+(.5+3*ages if policy=='buffered_alert' else 0)>=boundary
                forbidden=(ref[:,axis]<boundary-3.5)[:,None]&alert
                if forbidden[~active].any(): return None,dict(status='infeasible_fixed_prefix')
                for j in range(4):
                    allowed[np.unique(which[active&forbidden[:,j]]),j]=False
                truth=ref[:,axis]>=boundary
                for onset in np.flatnonzero(~truth[:-1]&truth[1:])+1:
                    fraction=(boundary-ref[onset-1,axis])/(ref[onset,axis]-ref[onset-1,axis])
                    crossing=q[onset-1]+fraction*(q[onset]-q[onset-1]); deadline=crossing+.9
                    if deadline>q[-1]: return None,dict(status='indeterminate_censored')
                    exits=np.flatnonzero(~truth[onset:]); end=onset+int(exits[0]) if len(exits) else len(q)
                    eligible=np.r_[onset-1,np.arange(onset,min(end,np.searchsorted(q,deadline,side='right')))]
                    if alert[eligible[~active[eligible]]].any(): continue
                    coeff={}
                    for qi in eligible[active[eligible]]:
                        for j in range(4):
                            if alert[qi,j]: coeff[which[qi]*4+j]=coeff.get(which[qi]*4+j,0)+1
                    constraint(coeff,1,np.inf)
    matrix=coo_matrix((vals,(rows,cols)),shape=(len(lower),nv)).tocsc()
    start=time.perf_counter()
    result=milp(costs.ravel().astype(float),integrality=np.ones(nv),
        bounds=Bounds(np.zeros(nv),allowed.ravel().astype(float)),
        constraints=LinearConstraint(matrix,np.array(lower),np.array(upper)),
        options=dict(time_limit=30,mip_rel_gap=0))
    info=dict(status={0:'optimal',1:'time_limit',2:'infeasible'}.get(result.status,'unresolved'),
              runtime_s=time.perf_counter()-start,gap=getattr(result,'mip_gap',None))
    if result.x is None: return None,info
    actions=result.x.reshape(blocks,4).argmax(axis=1)
    sent=np.r_[np.arange(300),np.concatenate([np.arange(300+b*100,min(300+(b+1)*100,n),10//RATES[j]) for b,j in enumerate(actions)])]
    chosen=np.searchsorted(t[sent]+lag,q,side='right')-1
    selected=sent[np.maximum(chosen,0)]; age=q-t[selected]
    for a in arrays:
        pose=np.column_stack([a[k][selected] for k in ('estimate_east_m','estimate_north_m','estimate_heading_rad')])
        metrics=task_counts(a,q,pose,age,chosen>=0,policy)
        if not metrics['qualified']: raise AssertionError('Optimized task failed independent replay')
    info.update(transmissions=int((sent>=300).sum()),replay_pass=True)
    return actions,info


def run(out):
    out.mkdir(parents=True,exist_ok=True)
    signature=dict(bank=hashlib.sha256(replay.DEFAULT_BANK.read_bytes()).hexdigest(),code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    signature_path=out/'signature.json'
    if signature_path.exists() and json.loads(signature_path.read_text())!=signature:
        raise ValueError('Resume signature mismatch')
    signature_path.write_text(json.dumps(signature))
    bank=json.loads(replay.DEFAULT_BANK.read_text())
    if bank['status']!='complete' or len(bank['trajectories'])!=300: raise ValueError('Incomplete bank')
    table,groups=labels(out,bank); screening(table,out)
    recovery=[]; plans=[]; fixed_rows=[]
    for outer in sorted(table.outer.unique()):
        test=table[(table.outer==outer)&(table.sequence==outer)]
        for policy in POLICIES:
            part=test[test.policy==policy]
            get=lambda rate,delay:int(part[(part.rate_hz==rate)&(part.delay_ms==delay)].qualified.iloc[0])
            degraded,ideal,practical=get(2,200),get(10,0),get(5,50)
            category={(1,1):'passes_both',(0,1):'delivery_recovered',(0,0):'fails_both',(1,0):'degraded_only'}[degraded,ideal]
            recovery.append(dict(sequence=outer,policy=policy,degraded=degraded,ideal=ideal,practical=practical,category=category))
            arrays=[replay.load_entry(e) for e in sorted(groups[outer,outer],key=lambda e:e['seed'])]
            actions,info=planning(arrays,policy)
            fixed=[]
            for rate in RATES:
                t=arrays[0]['time_s']; q=replay.query_clock(t,'asynchronous')
                sent=np.r_[np.arange(300),np.arange(300,len(t),10//rate)]
                cursor=np.searchsorted(t[sent]+.15,q,side='right')-1
                selected=sent[np.maximum(cursor,0)]; age=q-t[selected]
                passed=True
                for a in arrays:
                    pose=np.column_stack([a[k][selected] for k in ('estimate_east_m','estimate_north_m','estimate_heading_rad')])
                    passed &= bool(task_counts(a,q,pose,age,cursor>=0,policy)['qualified'])
                fixed_rows.append(dict(sequence=outer,policy=policy,rate_hz=rate,
                    transmissions=int((sent>=300).sum()),qualified=passed))
                if passed: fixed.append((rate,int((sent>=300).sum())))
            best_rate=fixed[0][0] if fixed else None
            if actions is not None: np.save(out/f'actions_{outer}_{policy}.npy',actions)
            plans.append(dict(sequence=outer,policy=policy,best_fixed_rate_hz=best_rate,
                best_fixed_transmissions=fixed[0][1] if fixed else None,**info))
            print('Planner',outer,policy,info,flush=True)
    pd.DataFrame(recovery).to_csv(out/'recovery.csv',index=False)
    pd.DataFrame(plans).to_csv(out/'planning.csv',index=False)
    pd.DataFrame(fixed_rows).to_csv(out/'planning_fixed_controls.csv',index=False)
    manifest=dict(status='complete',**signature,protocol='causal source; 100ms processing; asynchronous query; held receiver; task event and 3.5m warning region',
        screening='outer-excluded sources; nine-sequence cross-fit cutoff maximizing development acceptance with zero observed false approvals; no risk guarantee',
        planning='offline reference-informed one shared schedule across three seeds; rates 1/2/5/10Hz in 10s source blocks; fixed 50ms added delay; 10Hz prefix before 30s excluded from costs',
        independent_unit='physical recording',outputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*.csv')})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=replay.ROOT/'results/task_screening_planning')
    run(p.parse_args().output)
