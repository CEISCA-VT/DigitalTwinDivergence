"""Build compact recording-level rewrite evidence and paired cluster intervals."""
from __future__ import annotations
import argparse
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def interval(values, seed=20261216):
    values = np.asarray(values, float)
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError('Expected finite recording-level contrasts')
    draws = np.random.default_rng(seed).choice(values, (10000, len(values)), replace=True).mean(axis=1)
    return dict(recordings=len(values), mean_difference=float(values.mean()),
                lower_95=float(np.quantile(draws,.025)),upper_95=float(np.quantile(draws,.975)))


def run(out):
    if out.exists():
        raise ValueError('Use a fresh snapshot directory')
    out.mkdir(parents=True)
    comparisons = []
    source = pd.read_csv(ROOT/'results/gnss_ablation_exact/source_per_recording.csv')
    paired = source.pivot(index='sequence',columns='mode',values='rmse_m')
    comparisons.append(dict(analysis='source_rmse_m',contrast='GNSS aided minus GNSS free',**interval(paired.gnss_aided-paired.gnss_free)))
    alerts = pd.read_csv(ROOT/'results/gnss_ablation_exact/alerts_per_seed.csv')
    grouped = alerts.groupby(['sequence','mode','condition','alert_policy'],as_index=False).agg(entries=('entries','sum'),missed=('missed_by_deadline','sum'))
    grouped['miss_fraction'] = grouped.missed/grouped.entries.replace(0,np.nan)
    grouped.to_csv(out/'gnss_alerts_per_recording.csv',index=False)
    for (condition,policy),part in grouped.groupby(['condition','alert_policy']):
        p = part.pivot(index='sequence',columns='mode',values='miss_fraction').dropna()
        comparisons.append(dict(analysis=f'alert_miss_fraction_{condition}_{policy}',contrast='GNSS aided minus GNSS free',**interval(p.gnss_aided-p.gnss_free)))
    comparator = pd.read_csv(ROOT/'results/error_aware_alert_comparison/per_recording.csv')
    comparator = comparator[comparator.threshold_m.eq(.5)].copy()
    comparator['miss_fraction'] = (comparator.late+comparator.absent)/(comparator.on_time+comparator.late+comparator.absent)
    comparator.rename(columns={'false_alert_query_fraction':'outside_zone_alert_query_fraction'}).to_csv(out/'comparator_primary_per_recording.csv',index=False)
    for (delay,policy),part in comparator.groupby(['delay_ms','alert_policy']):
        for metric in ('miss_fraction','rate_hz','joint_satisfaction'):
            p = part.pivot(index='sequence',columns='policy',values=metric).dropna()
            comparisons.append(dict(analysis=f'comparator_{delay}ms_{policy}_{metric}',contrast='dead reckoning minus fixed 5Hz',**interval(p.dead_reckoning-p.fixed_5)))
    pd.DataFrame(comparisons).to_csv(out/'paired_recording_intervals.csv',index=False)
    paths = [
        'results/gnss_ablation_exact/source_per_recording.csv',
        'results/gnss_ablation_exact/task_per_seed.csv',
        'results/gnss_ablation_exact/alerts_per_seed.csv',
        'results/gnss_ablation_exact/replay_checks.csv',
        'results/gnss_ablation_exact/manifest.json',
        'results/error_aware_alert_comparison/summary.csv',
        'results/error_aware_alert_comparison/per_recording.csv',
        'results/error_aware_alert_comparison/manifest.json',
        'results/euroc_openvins_evidence/per_flight_metrics.csv',
        'results/euroc_openvins_evidence/delivery_ledger.csv',
        'results/euroc_openvins_evidence/manifest.json',
        'results/environment_holdout_evidence/manifest.json',
        'results/source_receiver_revision_audit_final/matched_position_error.csv',
        'results/source_receiver_revision_audit_final/gnss_registration.csv',
        'configs/revision_primary_protocol.json']
    inputs = {}
    for rel in paths:
        src = ROOT/rel
        destination = out/rel
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(src,destination)
        inputs[rel] = hashlib.sha256(src.read_bytes()).hexdigest()
    manifest = dict(status='complete',scope='compact analysis snapshot, not raw dataset or complete training archive',
        input_sha256=inputs,bootstrap='10000 paired physical-recording resamples; descriptive percentile intervals; no multiplicity adjustment',
        seed=20261216,primary_protocol='configs/revision_primary_protocol.json',
        outputs={p.relative_to(out).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in out.rglob('*') if p.is_file()})
    (out/'snapshot_manifest.json').write_text(json.dumps(manifest,indent=2))
    print(pd.DataFrame(comparisons).to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'evidence/revision_snapshot')
    run(p.parse_args().output)
