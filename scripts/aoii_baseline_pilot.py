"""Published-threshold source-semantic adaptation, not an AoII optimality claim."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from scripts.service_aware_pilot import check_bank, digest, runtime_inputs
from scripts.compare_frozen_task_methods import evaluate, replay
from scripts.revision_alert_decisions import SHIFTS


@njit(cache=True)
def native_request(age, threshold, busy):
    return not busy and age >= threshold


@njit(cache=True)
def simulate(t, xy, velocity, boundaries, budget, kind, threshold, load,
             channel, uniforms, jitters):
    n=len(t)
    arrivals=np.full(n,np.inf)
    sends=np.empty(n,np.int64)
    nsend=0; forced=0; requested=0; last_ack=-1; last_sent=-1; used=0
    finish=0.; bg_next=0. if load>0 else np.inf
    pending=np.empty(64,np.int64); pending_count=0
    mismatch=np.zeros((2,5),np.int64)
    tail=300+((n-300)//10)*10
    for i in range(n):
        now=t[i]+.1
        kept=0
        for j in range(pending_count):
            k=pending[j]
            if arrivals[k]<=now+1e-12:
                last_ack=max(last_ack,k)
            else:
                pending[kept]=k; kept+=1
        pending_count=kept
        while bg_next<=now:
            if max(0.,finish-bg_next)*125000+1200<=32768:
                finish=max(finish,bg_next)+1200/125000
            intensity=max(1e-6,load+(-.2 if int(bg_next/4)%2==0 else .2))
            bg_next+=1200/(125000*intensity)
        for axis in range(2):
            for b in range(5):
                different=last_ack<0 or ((xy[i,axis]>=boundaries[axis,b]) !=
                    (xy[max(last_ack,0),axis]>=boundaries[axis,b]))
                mismatch[axis,b]=mismatch[axis,b]+1 if different else 0
        if i<300:
            send=True
        elif i>=tail or kind==0:
            send=(i-300)%(10//budget)==0
        else:
            slot=(i-300)%10
            if slot==0: used=0
            send=False
            if used<budget:
                if kind==1:
                    dt=t[i]-t[last_sent]
                    d=xy[i]-xy[last_sent]-velocity[last_sent]*dt
                    request=np.sqrt((d*d).sum())>=threshold or dt>=.7-1e-9
                else:
                    busy=last_sent>last_ack and now-(t[last_sent]+.1)<.5-1e-9
                    request=native_request(mismatch.max(),threshold,busy)
                force=10-slot==budget-used
                send=request or force
                if send:
                    forced+=int(force and not request); requested+=int(request); used+=1
        if send:
            sends[nsend]=i; nsend+=1; last_sent=i
            if max(0.,finish-now)*125000+256<=32768:
                finish=max(finish,now)+256/125000
                tick=min(len(channel)-1,int(finish*10))
                if uniforms[i]>=(.35 if channel[tick] else .01):
                    arrivals[i]=finish+.02+jitters[i]
                    assert pending_count<64
                    pending[pending_count]=i; pending_count+=1
    return sends[:nsend],arrivals,forced,requested


def network_draw(n,seed):
    rng=np.random.default_rng(seed+91001)
    change=rng.random(n+100)
    state=np.zeros(n+100,dtype=np.bool_)
    for j in range(1,len(state)):
        state[j]=change[j]>=.25 if state[j-1] else change[j]<.02
    return state,rng.random(n),rng.uniform(0.,.04,n)


def candidates(spec):
    return [dict(id='periodic',method='periodic',kind=0,threshold=0.)]+[
        dict(id=f'error_{v}',method='error',kind=1,threshold=v) for v in spec['error_threshold_m']]+[
        dict(id=f'aoii_{v}',method='aoii',kind=2,threshold=float(v)) for v in spec['threshold_slots']]


def schedule(a,bounds,budget,candidate,load,draw):
    return simulate(*runtime_inputs(a),bounds,budget,candidate['kind'],candidate['threshold'],load,*draw)


def score(a,sent,arrivals):
    from scripts.supplement_netem_task_diagnosis import select_updates
    q=replay.query_clock(a['time_s'],'asynchronous')
    good=sent[np.isfinite(arrivals[sent])]
    times,valid=select_updates(a['time_s'][good],arrivals[good],q)
    ids=np.rint(times*10).astype(int)
    pose=np.column_stack([a[k][ids] for k in ('estimate_east_m','estimate_north_m','estimate_heading_rad')])
    result=evaluate(a,q,pose,q-times,valid,'buffered_alert')
    entries=result['on_time']+result['late']+result['absent']
    result['entry_failure_fraction']=(result['late']+result['absent'])/entries if entries else np.nan
    result['unnecessary_rate']=result['outside_buffer']/result['negative_exposure'] if result['negative_exposure'] else np.nan
    return result


def aggregate(frame):
    keys=['outer','sequence','role','budget','load','candidate','method']
    agg={k:'mean' for k in ('entry_failure_fraction','unnecessary_rate','transmissions','forced','requested')}
    agg.update({k:'sum' for k in ('on_time','late','absent','right_censored','outside_buffer','negative_exposure')})
    agg.update(qualified='min',seed='nunique')
    result=frame.groupby(keys,as_index=False).agg(agg)
    assert result.seed.eq(3).all()
    return result


def select(dev,method,choices):
    assert dev.role.eq('qualification_train').all() and dev.sequence.ne(dev.outer).all()
    base=dev[dev.method=='periodic'].set_index('sequence')
    good=[]; bad=[]
    for order,c in enumerate(choices):
        if c['method']!=method: continue
        part=dev[dev.candidate==c['id']].set_index('sequence').reindex(base.index)
        assert len(part)==9 and np.isfinite(part.entry_failure_fraction).all()
        delta=part.unnecessary_rate-base.unnecessary_rate
        values=(part.entry_failure_fraction.mean(),part.unnecessary_rate.mean(),order,c['id'])
        if (delta<=1e-12).all(): good.append(values)
        bad.append((max(0.,delta.max()),*values))
    return (min(good)[-1],True) if good else (min(bad)[-1],False)


def comparison(recording,spec):
    rows=[]
    for (budget,load),part in recording[recording.role=='outer_test'].groupby(['budget','load']):
        ao=part[part.method=='aoii'].set_index('sequence').sort_index()
        for method in ('periodic','error'):
            baseline=part[part.method==method].set_index('sequence').reindex(ao.index)
            delta=100*(baseline.entry_failure_fraction-ao.entry_failure_fraction).to_numpy()
            boot=np.random.default_rng(spec['bootstrap_seed']).choice(delta,(spec['bootstrap_repeats'],len(delta)),replace=True).mean(axis=1)
            warnings=float((ao.unnecessary_rate-baseline.unnecessary_rate).mean())
            new=int(((baseline.outside_buffer==0)&(ao.outside_buffer>0)).sum())
            lost=int(((baseline.qualified==1)&(ao.qualified==0)).sum())
            rows.append(dict(budget=budget,load=load,baseline=method,benefit_pp=delta.mean(),
                ci_low_pp=np.quantile(boot,.025),ci_high_pp=np.quantile(boot,.975),
                unnecessary_change_pp=warnings*100,new_warning_recordings=new,lost_passes=lost,
                meets_go=bool(delta.mean()>=spec['useful_benefit_pp'] and warnings<=1e-12 and new==0 and lost==0)))
    return pd.DataFrame(rows)


def run(out):
    if out.exists(): raise ValueError('Use fresh output')
    root=replay.ROOT
    specpath=root/'configs/aoii_baseline_pilot.json'; spec=json.loads(specpath.read_text())
    taskpath=root/spec['task']; task=json.loads(taskpath.read_text())
    assert task['warning_deadline_s_after_entry']==.9 and task['permitted_approach_buffer_m']==3.5
    assert all(task[k]==0 for k in ('maximum_late_entries','maximum_absent_entry_warnings','maximum_outside_buffer_warning_queries'))
    assert task['require_complete_evidence'] and task['require_entry_and_outside_buffer_exposure']
    bank=json.loads(replay.DEFAULT_BANK.read_text()); auditpath=replay.DEFAULT_BANK.parent/'full_audit.json'
    check_bank(bank,json.loads(auditpath.read_text()))
    out.mkdir(parents=True); (out/'protocol.json').write_text(json.dumps(spec,indent=2))
    choices=candidates(spec); rows=[]; selections=[]; hashes={}
    for outer in sorted({e['outer'] for e in bank['trajectories']}):
        for e in [x for x in bank['trajectories'] if x['outer']==outer and x['role']=='qualification_train']:
            a=replay.load_entry(e); hashes[e['trajectory']]=e['sha256']
            bounds=np.array([[a[k][0]+s for s in SHIFTS] for k in ('gt_east_m','gt_north_m')])
            draw=network_draw(len(a['time_s']),int(e['seed']))
            for budget in spec['budgets_per_second']:
                for c in choices:
                    sent,arrivals,forced,requested=schedule(a,bounds,budget,c,spec['development_background_load'],draw)
                    assert len(sent)-300==len(np.arange(300,len(a['time_s']),10//budget))
                    rows.append(dict(outer=outer,sequence=e['target'],seed=e['seed'],role=e['role'],
                        budget=budget,load=spec['development_background_load'],candidate=c['id'],method=c['method'],
                        transmissions=len(sent)-300,forced=forced,requested=requested,**score(a,sent,arrivals)))
        dev=aggregate(pd.DataFrame([r for r in rows if r['outer']==outer]))
        for budget in spec['budgets_per_second']:
            selected=[choices[0]]
            for method in ('error','aoii'):
                identity,guard=select(dev[dev.budget==budget],method,choices)
                selected.append(next(c for c in choices if c['id']==identity))
                selections.append(dict(outer=outer,budget=budget,method=method,candidate=identity,
                    development_guardrail_passed=guard,development_recordings=';'.join(sorted(set(dev.sequence)))))
            pd.DataFrame(selections).to_csv(out/'selection.csv',index=False)
            for e in [x for x in bank['trajectories'] if x['outer']==outer and x['role']=='outer_test']:
                a=replay.load_entry(e); hashes[e['trajectory']]=e['sha256']
                bounds=np.array([[a[k][0]+s for s in SHIFTS] for k in ('gt_east_m','gt_north_m')])
                draw=network_draw(len(a['time_s']),int(e['seed']))
                for load in spec['test_background_loads']:
                    for c in selected:
                        sent,arrivals,forced,requested=schedule(a,bounds,budget,c,load,draw)
                        assert len(sent)-300==len(np.arange(300,len(a['time_s']),10//budget))
                        rows.append(dict(outer=outer,sequence=e['target'],seed=e['seed'],role=e['role'],budget=budget,
                            load=load,candidate=c['id'],method=c['method'],transmissions=len(sent)-300,
                            forced=forced,requested=requested,**score(a,sent,arrivals)))
        pd.DataFrame(rows).to_csv(out/'per_seed.csv',index=False)
        print('Completed outer',outer,flush=True)
    seeds=pd.DataFrame(rows); recording=aggregate(seeds)
    assert seeds.groupby(['outer','sequence','seed','budget','load']).transmissions.nunique().eq(1).all()
    recording.to_csv(out/'per_recording.csv',index=False)
    test=recording[recording.role=='outer_test']
    test.groupby(['budget','load','method'],as_index=False).agg(recordings=('sequence','nunique'),
        passes=('qualified','sum'),entry_failure_fraction=('entry_failure_fraction','mean'),
        unnecessary_rate=('unnecessary_rate','mean'),late=('late','sum'),absent=('absent','sum'),
        unnecessary=('outside_buffer','sum'),transmissions=('transmissions','mean'),forced=('forced','mean')).to_csv(out/'summary.csv',index=False)
    comparisons=comparison(recording,spec); comparisons.to_csv(out/'paired_comparisons.csv',index=False)
    for p in [specpath,taskpath,replay.DEFAULT_BANK,auditpath,Path(__file__),
        root/'scripts/service_aware_pilot.py',root/'scripts/compare_frozen_task_methods.py',
        root/'scripts/supplement_netem_task_diagnosis.py',root/'scripts/revision_alert_decisions.py',
        root/'DigitalTwin/analysis/revision_application_timing.py']:
        hashes[str(p.relative_to(root))]=digest(p)
    (out/'manifest.json').write_text(json.dumps(dict(status='complete',inputs=hashes,
        protocol_sha256=digest(out/'protocol.json'),independent_unit='physical recording, seed-aggregated',
        outputs={p.name:digest(p) for p in out.glob('*.csv')}),indent=2))
    print(pd.read_csv(out/'summary.csv').to_string(index=False)); print(comparisons.to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=replay.ROOT/'results/aoii_baseline_pilot_final')
    run(p.parse_args().output)
