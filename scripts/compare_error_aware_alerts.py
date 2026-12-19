"""Task-level evaluation of first-order dead-reckoning synchronization.

Adaptation of Kenny et al. (ISSC 2006): compare the source position with
its last transmitted position/velocity extrapolation and send on divergence.
No ground-truth input is used by the transmission or receiver policy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from DigitalTwin.analysis import revision_application_timing as replay
from scripts.revision_alert_decisions import classify_entries, SHIFTS


def schedule(a, policy, threshold=.5):
    t = a['time_s']
    xy = np.column_stack([a['estimate_east_m'], a['estimate_north_m']])
    velocity = np.column_stack([a['corrected_v_mps'] * np.cos(a['estimate_heading_rad']),
                                a['corrected_v_mps'] * np.sin(a['estimate_heading_rad'])])
    selected = [0]
    for i in range(1, len(t)):
        if policy.startswith('fixed_'):
            send = i % (10 // int(policy.split('_')[1])) == 0
        else:
            previous = selected[-1]
            dt = t[i] - t[previous]
            predicted = xy[previous] + velocity[previous] * dt
            send = np.linalg.norm(xy[i]-predicted) >= threshold or dt >= .7-1e-9
        if send:
            selected.append(i)
    return np.asarray(selected), xy, velocity


def receive(a, q, selected, xy, velocity, delay):
    arrival = a['time_s'][selected] + .1 + delay / 1000
    cursor = np.searchsorted(arrival, q, side='right')-1
    valid = cursor >= 0
    index = selected[np.maximum(cursor, 0)]
    age = q - a['time_s'][index]
    return xy[index] + velocity[index]*age[:, None], age, valid


def run(output):
    if output.exists():
        raise ValueError('Use a fresh output directory')
    bank = json.loads(replay.DEFAULT_BANK.read_text())
    entries = [e for e in bank['trajectories'] if e['role'] == 'outer_test']
    if bank['status'] != 'complete' or len(entries) != 30:
        raise ValueError('Expected complete causal outer-test bank')
    rows = []
    for entry in entries:
        a = replay.load_entry(entry)
        q = replay.query_clock(a['time_s'], 'asynchronous')
        ref = replay.reference_pose(a, q)
        for policy, threshold in [('fixed_2', .5), ('fixed_5', .5), ('fixed_10', .5),
                                  ('dead_reckoning', .25), ('dead_reckoning', .5),
                                  ('dead_reckoning', 1.)]:
            chosen, xy, velocity = schedule(a, policy, threshold)
            for delay in (0, 50, 200):
                pose, age, valid = receive(a, q, chosen, xy, velocity, delay)
                physical = np.linalg.norm(pose-ref[:, :2], axis=1) <= .5
                joint = physical & (age <= .7+1e-12)
                failures = replay.failure_metrics(q, ~joint, valid, a['time_s'][-1]-.1)
                for alert_policy in ('direct_position', 'buffered_alert'):
                    counts = dict(on_time=0, late=0, absent=0, right_censored=0)
                    false, samples = 0, 0
                    for axis in (0, 1):
                        for shift in SHIFTS:
                            boundary = a[('gt_east_m', 'gt_north_m')[axis]][0]+shift
                            truth = ref[:, axis] >= boundary
                            # Predicted positions refer to query time, so only the
                            # physical tolerance is added, not another age reach.
                            alert = pose[:, axis] + (.5 if alert_policy == 'buffered_alert' else 0) >= boundary
                            for event in classify_entries(q, truth, alert, valid, boundary, ref[:, axis], .9):
                                counts[event['outcome']] += 1
                            false += int((alert & ~truth & valid).sum())
                            samples += int(valid.sum())
                    sent = int((a['time_s'][chosen] >= 30).sum())
                    rows.append(dict(sequence=entry['target'], seed=entry['seed'], policy=policy,
                        threshold_m=threshold, delay_ms=delay, alert_policy=alert_policy,
                        sent=sent, rate_hz=sent/(a['time_s'][-1]-30),
                        joint_satisfaction=float(joint[valid].mean()), observability=float(valid.mean()),
                        false_alert_query_fraction=false/samples,
                        longest_failure_s=failures['max_failure_episode_s'], **counts))
        print(entry['target'], entry['seed'], flush=True)
    output.mkdir(parents=True)
    table = pd.DataFrame(rows)
    table.to_csv(output/'per_seed.csv', index=False)
    keys = ['sequence', 'policy', 'threshold_m', 'delay_ms', 'alert_policy']
    table.groupby(keys, as_index=False).mean(numeric_only=True).to_csv(output/'per_recording.csv', index=False)
    summary = table.groupby(keys[1:], as_index=False).agg(
        on_time=('on_time', 'sum'), late=('late', 'sum'), absent=('absent', 'sum'),
        rate_hz=('rate_hz', 'mean'), joint_satisfaction=('joint_satisfaction', 'mean'),
        false_alert_query_fraction=('false_alert_query_fraction', 'mean'))
    summary.to_csv(output/'summary.csv', index=False)
    metadata = dict(status='complete', literature='https://mural.maynoothuniversity.ie/id/eprint/1348/',
        method='First-order spatial divergence trigger; 0.7s heartbeat adaptation; not a full PBS reproduction',
        source='Saved causal GNSS-aided source; no additional OEM7 correction',
        processing_ms=100, network='deterministic matched delays, no loss or acknowledgement',
        receiver='first-order extrapolation for ALL methods; sender mirrors last sent state',
        primary_threshold_m=.5, threshold_rationale='same spatial resolution as declared task, not fitted to outcomes',
        statistical_unit='physical recording; three seeds and virtual boundaries are repeated observations',
        bank_sha256=hashlib.sha256(replay.DEFAULT_BANK.read_bytes()).hexdigest(),
        artifacts={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in output.glob('*.csv')})
    (output/'manifest.json').write_text(json.dumps(metadata, indent=2))
    print(summary[(summary.delay_ms==50)&(summary.threshold_m==.5)].to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=replay.ROOT/'results/error_aware_alert_comparison')
    run(parser.parse_args().output)
