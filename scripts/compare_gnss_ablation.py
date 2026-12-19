"""Exact saved-output EKF replay, changing only GNSS measurement availability."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from DigitalTwin.analysis import i2nav_loso_ablation as original
from DigitalTwin.analysis import i2nav_adaptive_q_baseline as raw
from DigitalTwin.analysis import revision_application_timing as replay
from DigitalTwin.analysis import revision_task_validation as task


def run(output):
    if output.exists():
        raise ValueError('Use a fresh output directory')
    bank = json.loads(replay.DEFAULT_BANK.read_text())
    entries = [e for e in bank['trajectories'] if e['role']=='outer_test']
    if bank['status']!='complete' or len(entries)!=30:
        raise ValueError('Incomplete source bank')
    files = {f.name:f for f in raw.discover_files(replay.ROOT/'public_datasets/im2nav')}
    args = SimpleNamespace(rate_hz=10., q_xy_sigma_mps=.05, q_heading_sigma_radps=.01,
        gnss_sigma_max_m=10., gnss_sigma_floor_m=.05, gnss_nis_gate=9.21,
        reacq_start_s=10., reacq_sigma_growth_mps=.05, reacq_sigma_max_m=5., reacq_consecutive=3)
    spec_path = replay.ROOT/'results/revision_task_validation_final/task_specification.json'
    contract = json.loads(spec_path.read_text())['contract']
    contract['maximum_measurement_age_s'] = .7
    output.mkdir(parents=True)
    source_rows, task_rows, event_rows, checks = [], [], [], []
    for entry in entries:
        path = replay.ROOT/entry['trajectory']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=entry['sha256']:
            raise ValueError('Source hash mismatch')
        df = pd.read_csv(path)
        f = files[entry['target']]
        gnss = raw.load_gnss(f.gnss, raw.load_groundtruth(f.groundtruth), 10., 1)
        seq = SimpleNamespace(name=f.name, files=f, grid=df.time_s.to_numpy(),
            gt_x=df.gt_east_m.to_numpy(), gt_y=df.gt_north_m.to_numpy(),
            gt_heading=df.gt_heading_rad.to_numpy(), odo_speed=df.odo_speed_mps.to_numpy(),
            imu_yaw_rate=df.imu_yaw_rate_radps.to_numpy(), odo_source='saved_source_inputs',gnss=gnss)
        corrections = df[['delta_v_mps','delta_omega_radps']].to_numpy()
        alphas = df[['alpha_xy','alpha_heading']].to_numpy()
        for mode in ('gnss_aided','gnss_free'):
            seq.gnss = gnss if mode=='gnss_aided' else None
            destination = output/'trajectories'/f'{f.name}_{entry["seed"]}_{mode}.csv'
            original.evaluate_predictions(fold=1,method=mode,sequence=seq,
                training_names=[],validation_names=[],corrections=corrections,
                alphas=alphas,args=args,trajectory_path=destination)
            result = pd.read_csv(destination)
            cols = ['estimate_east_m','estimate_north_m','estimate_heading_rad']
            difference = float(np.max(np.abs(result[cols].to_numpy()-df[cols].to_numpy())))
            if mode=='gnss_aided' and difference>1e-7:
                raise AssertionError(f'Exact replay failed: {f.name} {difference}')
            checks.append(dict(sequence=f.name,seed=entry['seed'],mode=mode,
                difference_from_saved_max=difference,gnss_present=gnss is not None))
            local_entry = dict(trajectory=str(destination.relative_to(replay.ROOT)),
                sha256=hashlib.sha256(destination.read_bytes()).hexdigest())
            a = replay.load_entry(local_entry)
            q = replay.query_clock(a['time_s'],'asynchronous')
            use = a['time_s']>=30
            error = np.linalg.norm(result[cols[:2]].to_numpy()-df[['gt_east_m','gt_north_m']].to_numpy(),axis=1)
            source_rows.append(dict(sequence=f.name,seed=entry['seed'],mode=mode,
                rmse_m=float(np.sqrt(np.mean(error[use]**2))),p95_m=float(np.quantile(error[use],.95))))
            for condition,(rate,delay) in zip(('ideal','practical','degraded'),replay.CONDITIONS):
                pose,age,valid = replay.receiver_pose(a,q,rate,delay,100,'hold')
                metrics,events = task.task_metrics(a,q,pose,age,valid,contract)
                common = dict(sequence=f.name,seed=entry['seed'],mode=mode,condition=condition)
                task_rows.append(dict(**common,**metrics))
                event_rows.extend(dict(**common,**e) for e in events)
        print(f.name,entry['seed'],'exact replay PASS',flush=True)
    for name,rows in [('source_per_seed',source_rows),('task_per_seed',task_rows),
                      ('alerts_per_seed',event_rows),('replay_checks',checks)]:
        pd.DataFrame(rows).to_csv(output/f'{name}.csv',index=False)
    source = pd.DataFrame(source_rows).groupby(['sequence','mode'],as_index=False).mean(numeric_only=True)
    source.to_csv(output/'source_per_recording.csv',index=False)
    alerts = pd.DataFrame(event_rows).groupby(['mode','condition','alert_policy'],as_index=False).agg(
        entries=('entries','sum'),missed=('missed_by_deadline','sum'),false_alert_fraction=('false_alert_fraction','mean'))
    alerts.to_csv(output/'alert_summary.csv',index=False)
    (output/'manifest.json').write_text(json.dumps(dict(status='complete',
        method='Original EKF evaluator; identical saved motion corrections, covariance multipliers, initial reference pose; GNSS only toggle',
        reference_registration='Original first quality-fix reference alignment retained in aided replay; three post-start anchors precede scoring warmup',
        source_bank_sha256=hashlib.sha256(replay.DEFAULT_BANK.read_bytes()).hexdigest(),
        protocol='asynchronous queries, 100ms processing, held receiver, 0.7s age, frozen task requirements',
        independent_unit='physical recording; seeds aggregated within recording',
        outputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in output.glob('*.csv')}),indent=2))
    print(source.groupby('mode').rmse_m.mean().to_string())
    print(alerts.to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=replay.ROOT/'results/gnss_ablation_exact')
    run(p.parse_args().output)
