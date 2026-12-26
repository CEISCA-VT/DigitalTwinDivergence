"""Supported-window measured-arrival task replay and warning-factor diagnosis."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.compare_frozen_task_methods import evaluate, replay
from scripts.revision_alert_decisions import SHIFTS, classify_entries


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit_capture(path):
    manifest = json.loads(path.read_text())
    ledger_path = path.with_name('packet_delivery_ledger.csv')
    frame = pd.read_csv(ledger_path).sort_values('packet_id').reset_index(drop=True)
    n = len(frame)
    rate = float(manifest['requested_rate_hz'])
    received = frame.received.to_numpy(bool)
    assert np.array_equal(frame.packet_id, np.arange(n))
    assert np.allclose(frame.source_elapsed_s, np.arange(n)/rate, atol=1e-9)
    assert np.all(np.diff(frame.send_monotonic_ns.to_numpy(np.int64)) > 0)
    assert received.sum() == manifest['received_packets']
    assert n == manifest['sent_packets']
    delays = (frame.receive_monotonic_ns.to_numpy(float)-frame.send_monotonic_ns.to_numpy(float))/1e6
    assert np.allclose(delays[received], frame.measured_delay_ms[received], atol=1e-7)
    assert np.all(delays[received] >= 0)
    assert frame.receive_monotonic_ns[~received].isna().all()
    assert frame.measured_delay_ms[~received].isna().all()
    send = (frame.send_monotonic_ns.to_numpy(np.int64)-int(frame.send_monotonic_ns.iloc[0]))/1e9
    return manifest, frame, dict(condition=manifest['condition'],
        capture=int(manifest['transport_replicate']), duration_s=n/rate,
        packets=n, received=int(received.sum()), lost=int((~received).sum()),
        p95_delay_ms=float(np.quantile(delays[received], .95)),
        min_send_slip_ms=float(np.min(send-frame.source_elapsed_s)*1000),
        max_send_slip_ms=float(np.max(send-frame.source_elapsed_s)*1000))


def select_updates(source_time, arrival_time, queries):
    """Out-of-order arrivals never replace a newer source timestamp."""
    order = np.argsort(arrival_time, kind='stable')
    newest = np.maximum.accumulate(np.asarray(source_time)[order])
    arrived = np.searchsorted(np.asarray(arrival_time)[order], queries, side='right')-1
    valid = arrived >= 0
    chosen = newest[np.maximum(arrived, 0)]
    return chosen, valid


def captured_receiver(a, q, start, manifest, frame, measured):
    tau = start + frame.source_elapsed_s.to_numpy(float)
    if measured:
        elapsed = (frame.send_monotonic_ns.to_numpy(np.int64)-int(frame.send_monotonic_ns.iloc[0]))/1e9
        # Preserve observed pacing, but never release an unavailable source state.
        send = np.maximum(tau+.1, start+.1+elapsed)
        keep = frame.received.to_numpy(bool)
        arrivals = send[keep]+frame.measured_delay_ms.to_numpy(float)[keep]/1000
        source = tau[keep]
    else:
        source = tau
        arrivals = tau+.1+float(manifest['configured_delay_ms'])/1000
    chosen, valid = select_updates(source, arrivals, q)
    idx = np.rint(chosen*10).astype(int)
    assert np.allclose(a['time_s'][idx], chosen, atol=1e-6)
    pose = np.column_stack([a[k][idx] for k in ('estimate_east_m','estimate_north_m','estimate_heading_rad')])
    age = q-chosen
    assert np.all(age[valid] >= .1-1e-9)
    pose[~valid] = np.nan
    return pose, age, valid


def event_records(a, q, pose, age, valid):
    reference = replay.reference_pose(a, q)
    rows = []
    for axis in (0, 1):
        for shift in SHIFTS:
            boundary = a[('gt_east_m','gt_north_m')[axis]][0]+shift
            truth = reference[:, axis] >= boundary
            alert = pose[:, axis]+.5+3*age >= boundary
            records = classify_entries(q, truth, alert, valid, boundary, reference[:, axis], .9)
            starts = np.flatnonzero(~truth[:-1]&truth[1:])+1
            for event_id, (i, event) in enumerate(zip(starts, records)):
                fraction = (boundary-reference[i-1, axis])/(reference[i, axis]-reference[i-1, axis])
                crossing = q[i-1]+fraction*(q[i]-q[i-1])
                rows.append(dict(axis=axis, shift=shift, event_id=event_id,
                    crossing_s=crossing, pre_query_s=q[i-1], held_distance_m=pose[i-1,axis]-boundary,
                    reference_distance_m=reference[i-1,axis]-boundary,
                    age_s=age[i-1], age_extension_m=3*age[i-1],
                    warning_score_m=pose[i-1,axis]-boundary+.5+3*age[i-1], **event))
    return rows


def aggregate(frame, keys):
    counts = ['on_time','late','absent','right_censored','outside_buffer','negative_exposure']
    agg = {k:'sum' for k in counts}
    agg.update(qualified='min', seed='nunique')
    out = frame.groupby(keys, as_index=False).agg(agg).rename(columns={'seed':'seeds'})
    assert out.seeds.eq(3).all()
    return out


def run(out):
    if out.exists():
        raise ValueError('Use a fresh output directory')
    root = replay.ROOT
    inputs = {}
    def track(p):
        inputs[str(p.relative_to(root))] = sha(p)
    spec = root/'configs/revision_task_acceptance.json'
    cfg = json.loads(spec.read_text())
    assert cfg['warning_deadline_s_after_entry']==.9 and cfg['permitted_approach_buffer_m']==3.5
    assert cfg['require_complete_evidence'] and cfg['require_entry_and_outside_buffer_exposure']
    assert all(cfg[k]==0 for k in ('maximum_late_entries','maximum_absent_entry_warnings','maximum_outside_buffer_warning_queries'))
    track(spec)
    captures, audit_rows = [], []
    for path in sorted((root/'results/netem_delivery/captures').glob('*/replicate_*/capture_manifest.json')):
        if path.parent.parent.name not in ('ideal','practical','degraded'):
            continue
        m, f, audit = audit_capture(path)
        assert audit['duration_s']==180
        captures.append((m,f)); audit_rows.append(audit)
        track(path); track(path.with_name('packet_delivery_ledger.csv'))
    assert len(captures)==9
    paths = sorted((root/'results/gnss_ablation_exact/trajectories').glob('*_gnss_aided.csv'))
    assert len(paths)==30
    windows, factors, events, baselines, exposure = [], [], [], [], []
    for path in paths:
        sequence, seed, *_ = path.stem.split('_'); seed=int(seed)
        track(path)
        a = replay.load_entry(dict(trajectory=str(path.relative_to(root)),sha256=sha(path)))
        q = replay.query_clock(a['time_s'],'asynchronous')
        end=float(a['time_s'][-1])+.1
        nwin=int(np.floor(end/180))
        exposure.append(dict(sequence=sequence,seed=seed,recording_duration_s=end,
            full_windows=nwin,scored_s=nwin*149.9,discarded_tail_s=end-nwin*180))
        receivers={}
        for condition,(rate,delay) in zip(('ideal','practical','degraded'),replay.CONDITIONS):
            pose,age,valid=replay.receiver_pose(a,q,rate,delay,100,'hold')
            receivers[condition]=(pose,age,valid)
            for policy in ('buffered_alert','direct_position'):
                baselines.append(dict(sequence=sequence,seed=seed,condition=condition,policy=policy,
                    **evaluate(a,q,pose,age,valid,policy)))
        if sequence in ('parking00','building00'):
            for pc,(pose,_,valid) in receivers.items():
                for ac,(_,age,_) in receivers.items():
                    factors.append(dict(sequence=sequence,seed=seed,pose_condition=pc,age_condition=ac,
                        **evaluate(a,q,pose,age,valid,'buffered_alert')))
                    for e in event_records(a,q,pose,age,valid):
                        events.append(dict(sequence=sequence,seed=seed,pose_condition=pc,age_condition=ac,**e))
        for m,f in captures:
            for w in range(nwin):
                start=w*180
                use=(q>=start+30)&(q<start+179.9)
                qw=q[use]
                for measured in (False,True):
                    pose,age,valid=captured_receiver(a,qw,start,m,f,measured)
                    for policy in ('buffered_alert','direct_position'):
                        windows.append(dict(sequence=sequence,seed=seed,condition=m['condition'],
                            capture=int(m['transport_replicate']),window=w,start_s=start,
                            replay='measured' if measured else 'fixed',policy=policy,
                            queries=len(qw),**evaluate(a,qw,pose,age,valid,policy)))
        print(sequence,seed,flush=True)
    base=pd.DataFrame(baselines)
    frozen_path=root/'evidence/revision_task_snapshot/entry_task_criteria_warning_region/per_seed.csv'
    track(frozen_path)
    frozen=pd.read_csv(frozen_path).query("source == 'gnss_aided'")
    checked=base.merge(frozen,on=['sequence','seed','condition','policy'],suffixes=('_new','_old'),validate='one_to_one')
    assert len(checked)==180
    for c in ('on_time','late','absent','right_censored'):
        assert checked[c+'_new'].eq(checked[c+'_old']).all(), c
    assert checked.outside_buffer.eq(checked.outside_buffer_warning_queries).all()
    data=pd.DataFrame(windows)
    bywindow=aggregate(data,['sequence','condition','capture','window','replay','policy'])
    bywindow['pass_window']=bywindow.qualified
    bywindow['status']=np.select([bywindow.qualified.eq(1),
        bywindow[['late','absent','outside_buffer']].sum(axis=1).gt(0),
        bywindow.right_censored.gt(0)],['pass','fail','censored'],default='insufficient_exposure_or_evidence')
    summary=bywindow.groupby(['condition','replay','policy'],as_index=False).agg(
        recording_windows=('window','size'),passes=('qualified','sum'),
        late=('late','sum'),absent=('absent','sum'),right_censored=('right_censored','sum'),
        outside_buffer=('outside_buffer','sum'),negative_exposure=('negative_exposure','sum'))
    summary['outside_fraction']=summary.outside_buffer/summary.negative_exposure
    fac=pd.DataFrame(factors)
    fac_summary=fac.groupby(['sequence','pose_condition','age_condition'],as_index=False)[
        ['on_time','late','absent','right_censored','outside_buffer']].sum()
    ev=pd.DataFrame(events)
    diag=ev[ev.pose_condition==ev.age_condition]
    ids=['sequence','seed','axis','shift','event_id','crossing_s']
    changed=diag.pivot(index=ids,columns='pose_condition',values='outcome').reset_index()
    changed=changed[changed[['degraded','practical','ideal']].nunique(axis=1)>1]
    ev_changed=ev.merge(changed[ids],on=ids,validate='many_to_one')
    for (seq,sd,pc,ac), part in ev.groupby(['sequence','seed','pose_condition','age_condition']):
        expected=fac[(fac.sequence==seq)&(fac.seed==sd)&(fac.pose_condition==pc)&(fac.age_condition==ac)].iloc[0]
        for cat in ('on_time','late','absent','right_censored'):
            assert (part.outcome==cat).sum()==expected[cat]
    out.mkdir(parents=True)
    tables={'capture_audit':pd.DataFrame(audit_rows),'window_exposure':pd.DataFrame(exposure),
        'netem_per_seed_window':data,'netem_per_window':bywindow,'netem_summary':summary,
        'fixed_full_recording_check':base,'factorial_per_seed':fac,'factorial_summary':fac_summary,
        'all_diagnostic_events':ev,'changed_events':changed,'changed_event_details':ev_changed}
    for name,frame in tables.items(): frame.to_csv(out/(name+'.csv'),index=False)
    plot_examples(out,paths,changed)
    for name in ('scripts/supplement_netem_task_diagnosis.py','scripts/compare_frozen_task_methods.py',
                 'scripts/revision_alert_decisions.py','DigitalTwin/analysis/revision_application_timing.py'):
        track(root/name)
    manifest=dict(status='complete',frozen_per_seed_rows_reproduced=180,inputs=inputs,
        trace_policy='Nine 180s captures; no cycling. Each capture reused on complete nonoverlapping 180s recording windows. First 30s of each window initializes receiver; final 0.1s excluded. Original full-recording query clock and boundary origin retained.',
        timing='Actual capture pacing relative to first send, clamped to source timestamp + 100ms readiness; measured per-packet delay and loss retained. Fixed controls retain all packets at nominal pacing and configured constant delay.',
        scope='Supported-window replay, not full-recording task acceptance or newly collected network measurements; captures/windows/seeds are repeated observations within recording.',
        stress_capture='Excluded: 1Hz stress setting is not one of the three paired conditions.',
        diagnosis='Cross selected pose and age vectors across conditions; nonoperational diagnostic only.',
        outputs={p.name:sha(p) for p in out.iterdir() if p.is_file()})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(summary.to_string(index=False)); print(fac_summary.to_string(index=False))


def plot_examples(out,paths,changed):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(8,6),layout='constrained')
    for ax,seq in zip(axes,('building00','parking00')):
        choices=changed[changed.sequence==seq].sort_values(['seed','crossing_s','axis','shift'])
        e=choices.iloc[0]
        path=next(p for p in paths if p.stem.startswith(f'{seq}_{int(e.seed)}_'))
        a=replay.load_entry(dict(trajectory=str(path.relative_to(replay.ROOT)),sha256=sha(path)))
        q=replay.query_clock(a['time_s'],'asynchronous')
        use=(q>=e.crossing_s-2)&(q<=e.crossing_s+2)
        boundary=a[('gt_east_m','gt_north_m')[int(e.axis)]][0]+e['shift']
        for name,(rate,delay) in zip(('ideal','practical','degraded'),replay.CONDITIONS):
            pose,age,_=replay.receiver_pose(a,q,rate,delay,100,'hold')
            ax.plot(q[use]-e.crossing_s,(pose[:,int(e.axis)]-boundary+.5+3*age)[use],label=name)
        ax.axhline(0,color='black',linewidth=.7)
        ax.axvline(0,color='gray',linestyle=':'); ax.axvline(.9,color='black',linestyle='--')
        ax.set_title(f'{seq}: first changed entry, seed {int(e.seed)}, axis {int(e.axis)}, offset {e["shift"]:g} m')
        ax.set_ylabel('Buffered warning score (m)'); ax.legend(ncol=3,fontsize=8)
    axes[-1].set_xlabel('Time relative to reference crossing (s); dashed line = deadline')
    fig.savefig(out/'changed_entry_examples.png',dpi=200); plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=replay.ROOT/'results/supplement_netem_task_diagnosis')
    run(p.parse_args().output)
