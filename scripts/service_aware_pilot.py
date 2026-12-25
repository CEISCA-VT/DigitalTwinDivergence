"""Budget-matched causal warning-policy pilot on nested held-out sources."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from scripts.compare_frozen_task_methods import evaluate, replay
from scripts.revision_alert_decisions import SHIFTS


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@njit(cache=True)
def _schedule(t, xy, velocity, boundaries, budget, kind, horizon, threshold, heartbeat,
              processing, delay):
    n = len(t)
    sent = np.empty(n, dtype=np.int64)
    count = 0
    forced = 0
    trigger_count = 0
    cursor = 0
    used = 0
    tail = 300 + ((n-300)//10)*10
    for i in range(n):
        if i < 300:
            send = True
        elif i >= tail or kind == 0:
            send = (i-300) % (10//budget) == 0
        else:
            slot = (i-300) % 10
            if slot == 0:
                used = 0
            request = False
            if used < budget:
                last = sent[count-1]
                if kind == 1:
                    dt = t[i]-t[last]
                    dx = xy[i, 0]-xy[last, 0]-velocity[last, 0]*dt
                    dy = xy[i, 1]-xy[last, 1]-velocity[last, 1]*dt
                    request = np.hypot(dx, dy) >= threshold or dt >= heartbeat-1e-9
                else:
                    # Simulate only known own sends under lossless fixed delay.
                    release = t[i]+processing
                    while cursor+1 < count and t[sent[cursor+1]]+processing+delay <= release+1e-9:
                        cursor += 1
                    k = cursor
                    for step in range(int(round(horizon*10))+1):
                        offset = step/10.
                        if offset+1e-9 < delay:
                            continue
                        query = release+offset
                        while k+1 < count and t[sent[k+1]]+processing+delay <= query+1e-9:
                            k += 1
                        old = sent[k]
                        age = query-t[old]
                        for axis in range(2):
                            projected = xy[i, axis]+velocity[i, axis]*(processing+offset)+.5
                            held = xy[old, axis]+.5+3*age
                            for j in range(boundaries.shape[1]):
                                boundary = boundaries[axis, j]
                                if (projected >= boundary) != (held >= boundary):
                                    request = True
                force = 10-slot == budget-used
                send = request or force
                if send:
                    forced += int(force and not request)
                    trigger_count += int(request)
            else:
                send = False
            if send:
                used += 1
        if send:
            sent[count] = i
            count += 1
    return sent[:count], forced, trigger_count


def runtime_inputs(a):
    """Deliberately exclude reference and evaluation queries from scheduler input."""
    t = a['time_s']
    xy = np.column_stack([a['estimate_east_m'], a['estimate_north_m']])
    v = a['corrected_v_mps']
    heading = a['estimate_heading_rad']
    velocity = np.column_stack([v*np.cos(heading), v*np.sin(heading)])
    return t, xy, velocity


def schedule(a, boundaries, budget, candidate, delay_ms):
    t, xy, velocity = runtime_inputs(a)
    if budget not in (2, 5) or len(t) <= 300 or not np.allclose(t, np.arange(len(t))/10, atol=1e-5):
        raise ValueError('Expected original complete 10Hz source and 2/5Hz quota')
    kind = {'periodic': 0, 'error': 1, 'service': 2}[candidate['method']]
    return _schedule(t, xy, velocity, boundaries, budget, kind,
        candidate.get('horizon', 0.), candidate.get('threshold', 0.),
        candidate.get('heartbeat', 0.), .1, delay_ms/1000.)


def candidates(spec):
    return [dict(id='periodic', method='periodic')] + [
        dict(id=f'error_{d}_{h}', method='error', threshold=d, heartbeat=h)
        for d in spec['error_threshold_m'] for h in spec['heartbeat_s']] + [
        dict(id=f'service_{h}', method='service', horizon=h) for h in spec['lookahead_s']]


def check_bank(bank, audit):
    if bank['status'] != 'complete' or len(bank['trajectories']) != 300 or not audit['complete']:
        raise ValueError('Complete nested bank and audit required')
    lookup = {r['trajectory']: r for r in audit['rows']}
    for e in bank['trajectories']:
        r = lookup[e['trajectory']]
        if r['status'] != 'PASS' or r['v2_trajectory_sha256'] != e['sha256']:
            raise ValueError('Audit does not authenticate trajectory')
        for field in ('training', 'validation', 'normalization_fit_sequences', 'checkpoint_selection_sequences'):
            if {e['outer'], e['target']} & set(r[field]):
                raise ValueError('Held recording exposed during source fitting')
    groups = pd.DataFrame(bank['trajectories']).groupby(['outer', 'target'])
    if len(groups) != 100 or any(set(g.seed) != {42, 1042, 2042} for _, g in groups):
        raise ValueError('Incomplete nested seed groups')


def score(a, sent, delay_ms):
    q = replay.query_clock(a['time_s'], 'asynchronous')
    cursor = np.searchsorted(replay.ns(a['time_s'][sent]) + int((100+delay_ms)*1e6),
                             replay.ns(q), side='right')-1
    ids = sent[np.maximum(cursor, 0)]
    xy = np.column_stack([a['estimate_east_m'][ids], a['estimate_north_m'][ids]])
    age = (replay.ns(q)-replay.ns(a['time_s'][ids]))/1e9
    result = evaluate(a, q, xy, age, cursor >= 0, 'buffered_alert')
    entries = result['on_time']+result['late']+result['absent']
    result['entry_failure_fraction'] = (result['late']+result['absent'])/entries if entries else np.nan
    result['unnecessary_rate'] = result['outside_buffer']/result['negative_exposure'] if result['negative_exposure'] else np.nan
    # Same frozen event classifier, retaining longest unalerted duration.
    from scripts.revision_alert_decisions import classify_entries
    ref = replay.reference_pose(a, q)
    longest = 0.
    for axis in (0, 1):
        for shift in SHIFTS:
            boundary = a[('gt_east_m', 'gt_north_m')[axis]][0]+shift
            alert = xy[:, axis]+.5+3*age >= boundary
            events = classify_entries(q, ref[:, axis] >= boundary, alert, cursor >= 0,
                                      boundary, ref[:, axis], .9)
            longest = max(longest, max((e['unalerted_zone_s'] for e in events if np.isfinite(e['unalerted_zone_s'])), default=0.))
    result['longest_unalerted_s'] = longest
    return result


def aggregate(frame):
    keys = ['outer', 'sequence', 'role', 'budget', 'delay_ms', 'candidate', 'method']
    agg = {k: 'mean' for k in ('entry_failure_fraction', 'unnecessary_rate', 'transmissions', 'forced', 'triggered', 'scheduler_s')}
    agg.update({k: 'sum' for k in ('on_time', 'late', 'absent', 'right_censored', 'outside_buffer', 'negative_exposure')})
    agg.update(qualified='min', longest_unalerted_s='max', seed='nunique')
    out = frame.groupby(keys, as_index=False).agg(agg)
    if not out.seed.eq(3).all():
        raise ValueError('Incomplete seed aggregation')
    return out


def select(dev, method, order):
    """Only development rows are accepted. Return None for failed selection."""
    if not dev.role.eq('qualification_train').all():
        raise ValueError('Policy selection must only see development recordings')
    baseline = dev[dev.method == 'periodic'].set_index('sequence')
    feasible = []
    for identity in order:
        part = dev[(dev.method == method) & (dev.candidate == identity)].set_index('sequence')
        if len(part) != 9:
            continue
        if not np.isfinite(part[['entry_failure_fraction', 'unnecessary_rate']]).all().all():
            continue
        if (part.unnecessary_rate > baseline.unnecessary_rate.reindex(part.index)+1e-12).any():
            continue
        feasible.append((part.entry_failure_fraction.mean(), part.unnecessary_rate.mean(), order.index(identity), identity))
    return min(feasible)[-1] if feasible else None


def run(output):
    if output.exists():
        raise ValueError('Use a fresh output directory')
    spec_path = replay.ROOT/'configs/service_aware_pilot.json'
    task_path = replay.ROOT/'configs/revision_task_acceptance.json'
    spec = json.loads(spec_path.read_text())
    task = json.loads(task_path.read_text())
    assert task['warning_deadline_s_after_entry'] == .9 and task['permitted_approach_buffer_m'] == 3.5
    assert task['require_complete_evidence'] and task['require_entry_and_outside_buffer_exposure']
    assert all(task[k] == 0 for k in ('maximum_late_entries', 'maximum_absent_entry_warnings', 'maximum_outside_buffer_warning_queries'))
    audit_path = replay.DEFAULT_BANK.parent/'full_audit.json'
    bank = json.loads(replay.DEFAULT_BANK.read_text())
    check_bank(bank, json.loads(audit_path.read_text()))
    output.mkdir(parents=True)
    (output/'protocol.json').write_text(json.dumps(spec, indent=2))
    (output/'status.json').write_text(json.dumps(dict(status='running', protocol_sha256=digest(spec_path))))
    choices = candidates(spec)
    rows, selections, inputs = [], [], {}
    for outer in sorted({e['outer'] for e in bank['trajectories']}):
        entries = [e for e in bank['trajectories'] if e['outer'] == outer and e['role'] == 'qualification_train']
        for e in entries:
            a = replay.load_entry(e)
            inputs[e['trajectory']] = e['sha256']
            bounds = np.array([[a['gt_east_m'][0]+s for s in SHIFTS], [a['gt_north_m'][0]+s for s in SHIFTS]])
            for budget in spec['budgets_per_second']:
                for candidate in choices:
                    start = time.perf_counter()
                    sent, forced, triggered = schedule(a, bounds, budget, candidate, 50)
                    runtime = time.perf_counter()-start
                    assert len(sent)-300 == len(np.arange(300, len(a['time_s']), 10//budget))
                    rows.append(dict(outer=outer, sequence=e['target'], seed=e['seed'], role=e['role'],
                        budget=budget, delay_ms=50, candidate=candidate['id'], method=candidate['method'],
                        transmissions=len(sent)-300, forced=forced, triggered=triggered, scheduler_s=runtime,
                        **score(a, sent, 50)))
        dev = aggregate(pd.DataFrame([r for r in rows if r['outer'] == outer]))
        for budget in spec['budgets_per_second']:
            selected = [choices[0]]
            for method in ('error', 'service'):
                identity = select(dev[dev.budget == budget], method, [c['id'] for c in choices])
                candidate = next(c for c in choices if c['id'] == (identity or 'periodic'))
                selected.append(dict(candidate, reporting_method=method))
                selections.append(dict(outer=outer, budget=budget, method=method, candidate=candidate['id'],
                    selection_failed=identity is None, development_recordings=';'.join(sorted(set(dev.sequence)))))
            # Freeze selections to disk before loading this outer test trajectory.
            pd.DataFrame(selections).to_csv(output/'selection.csv', index=False)
            for e in [e for e in bank['trajectories'] if e['outer'] == outer and e['role'] == 'outer_test']:
                a = replay.load_entry(e)
                inputs[e['trajectory']] = e['sha256']
                bounds = np.array([[a['gt_east_m'][0]+s for s in SHIFTS], [a['gt_north_m'][0]+s for s in SHIFTS]])
                for delay in spec['test_network_delays_ms']:
                    for candidate in selected:
                        start = time.perf_counter()
                        sent, forced, triggered = schedule(a, bounds, budget, candidate, delay)
                        runtime = time.perf_counter()-start
                        assert len(sent)-300 == len(np.arange(300, len(a['time_s']), 10//budget))
                        rows.append(dict(outer=outer, sequence=e['target'], seed=e['seed'], role=e['role'],
                            budget=budget, delay_ms=delay, candidate=candidate['id'],
                            method=candidate.get('reporting_method', candidate['method']),
                            transmissions=len(sent)-300, forced=forced, triggered=triggered, scheduler_s=runtime,
                            **score(a, sent, delay)))
        print('Completed outer', outer, flush=True)
        pd.DataFrame(rows).to_csv(output/'per_seed.csv', index=False)
    per_recording = aggregate(pd.DataFrame(rows))
    per_recording.to_csv(output/'per_recording.csv', index=False)
    test = per_recording[per_recording.role == 'outer_test']
    assert test.groupby(['sequence', 'budget', 'delay_ms']).transmissions.nunique().eq(1).all()
    test.groupby(['budget', 'delay_ms', 'method'], as_index=False).agg(
        recordings=('sequence', 'nunique'), passes=('qualified', 'sum'),
        entry_failure_fraction=('entry_failure_fraction', 'mean'), unnecessary_rate=('unnecessary_rate', 'mean'),
        late=('late', 'sum'), absent=('absent', 'sum'), unnecessary=('outside_buffer', 'sum'),
        transmissions=('transmissions', 'mean'), forced=('forced', 'mean'), scheduler_s=('scheduler_s', 'mean')).to_csv(output/'summary.csv', index=False)
    comparisons = []
    for (budget, delay), part in test.groupby(['budget', 'delay_ms']):
        service = part[part.method == 'service'].set_index('sequence').sort_index()
        periodic = part[part.method == 'periodic'].set_index('sequence').reindex(service.index)
        for method in ('periodic', 'error'):
            baseline = part[part.method == method].set_index('sequence').reindex(service.index)
            difference = (baseline.entry_failure_fraction-service.entry_failure_fraction).to_numpy()*100
            rng = np.random.default_rng(spec['bootstrap_seed'])
            boot = difference[rng.integers(0, len(difference), (spec['bootstrap_repeats'], len(difference)))].mean(axis=1)
            warning_change = service.unnecessary_rate.mean()-baseline.unnecessary_rate.mean()
            new_violations = int(((periodic.outside_buffer == 0) & (service.outside_buffer > 0)).sum())
            lost_passes = int(((baseline.qualified == 1) & (service.qualified == 0)).sum())
            low, high = np.percentile(boot, [2.5, 97.5])
            comparisons.append(dict(budget=budget, delay_ms=delay, baseline=method,
                benefit_pp=difference.mean(), ci_low_pp=low, ci_high_pp=high,
                unnecessary_rate_change=warning_change, new_unnecessary_recordings=new_violations,
                lost_passes=lost_passes, passes_go=bool(difference.mean() >= 5 and warning_change <= 1e-12
                    and new_violations == 0 and lost_passes == 0), strong=bool(low > 0)))
    pd.DataFrame(comparisons).to_csv(output/'paired_comparisons.csv', index=False)
    for name in ('configs/service_aware_pilot.json', 'configs/revision_task_acceptance.json',
                 'scripts/service_aware_pilot.py', 'scripts/compare_frozen_task_methods.py',
                 'scripts/revision_alert_decisions.py', 'DigitalTwin/analysis/revision_application_timing.py'):
        inputs[name] = digest(replay.ROOT/name)
    inputs[str(replay.DEFAULT_BANK.relative_to(replay.ROOT))] = digest(replay.DEFAULT_BANK)
    inputs[str(audit_path.relative_to(replay.ROOT))] = digest(audit_path)
    manifest = dict(status='complete', independent_unit='physical recording; seeds averaged for rates, all must pass task',
        budget_matching='exact per recording/seed/network, attempted packets including forced sends',
        inputs=inputs, outputs={p.name: digest(p) for p in output.glob('*.csv')})
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2))
    (output/'status.json').write_text(json.dumps(dict(status='complete')))
    print(pd.DataFrame(comparisons).to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
