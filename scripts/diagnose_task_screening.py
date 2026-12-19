"""Prospective-feature task-screening extensions; no evaluation-reference features."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from DigitalTwin.analysis import revision_application_timing as replay

METHODS=('prefix_logistic_c01','prefix_logistic_c1','prefix_tree_d2','prefix_tree_d3')
FEATURES=['log_rate','delay','interaction','speed_mean','speed_p95','yaw_mean','yaw_p95',
          'accel_p95','correction_v_mean','correction_w_mean','prefix_displacement',
          'gnss_observed','gnss_good_rate','gnss_sigma','gnss_last_age']


def prefix_features(entry):
    path=replay.ROOT/entry['trajectory']
    if hashlib.sha256(path.read_bytes()).hexdigest()!=entry['sha256']:
        raise ValueError('Changed source trajectory')
    # Explicit column allowlist prevents accidental access to reference columns.
    cols=['time_s','odo_speed_mps','imu_yaw_rate_radps','delta_v_mps','delta_omega_radps',
          'estimate_east_m','estimate_north_m']
    f=pd.read_csv(path,usecols=cols,nrows=300)
    # Reserve 100ms processing before screening starts at elapsed time 30s.
    t=f.time_s.to_numpy(); use=t<=t[0]+29.9+1e-8; f=f[use]
    speed=f.odo_speed_mps.to_numpy(); yaw=np.abs(f.imu_yaw_rate_radps.to_numpy())
    features=dict(speed_mean=float(np.abs(speed).mean()),speed_p95=float(np.quantile(np.abs(speed),.95)),
        yaw_mean=float(yaw.mean()),yaw_p95=float(np.quantile(yaw,.95)),
        accel_p95=float(np.quantile(np.abs(np.diff(speed)/np.diff(f.time_s)),.95)),
        correction_v_mean=float(np.abs(f.delta_v_mps).mean()),correction_w_mean=float(np.abs(f.delta_omega_radps).mean()),
        prefix_displacement=float(np.hypot(f.estimate_east_m.iloc[-1]-f.estimate_east_m.iloc[0],
                                          f.estimate_north_m.iloc[-1]-f.estimate_north_m.iloc[0])),
        gnss_observed=0.,gnss_good_rate=0.,gnss_sigma=10.,gnss_last_age=30.)
    gnss_path=replay.ROOT/f'public_datasets/im2nav/{entry["target"]}/{entry["target"]}_OEM7_GNSS.pos'
    if gnss_path.exists():
        raw=np.loadtxt(gnss_path)
        prefix=raw[(raw[:,0]>=t[0])&(raw[:,0]<=t[0]+29.9)]
        if len(prefix):
            sigma=np.hypot(prefix[:,4],prefix[:,5]); good=np.isfinite(sigma)&(sigma<=10)
            features.update(gnss_observed=1.,gnss_good_rate=float(good.sum()/30),
                gnss_sigma=float(np.median(sigma[good])) if good.any() else 10.,
                gnss_last_age=float(t[0]+30-prefix[-1,0]))
    return features


def score(fit,test,method):
    if fit.qualified.nunique()==1: return np.full(len(test),fit.qualified.iloc[0])
    if 'logistic' in method:
        model=make_pipeline(StandardScaler(),LogisticRegression(C=.1 if method.endswith('c01') else 1.,
            max_iter=3000,random_state=42))
    else:
        model=DecisionTreeClassifier(max_depth=2 if method.endswith('d2') else 3,
            min_samples_leaf=12,random_state=42)
    model.fit(fit[FEATURES],fit.qualified)
    return model.predict_proba(test[FEATURES])[:,1]


def run(out):
    if out.exists(): raise ValueError('Use a fresh directory')
    bank=json.loads(replay.DEFAULT_BANK.read_text()); out.mkdir(parents=True)
    entries=bank['trajectories']
    if bank['status']!='complete' or len(entries)!=300: raise ValueError('Incomplete bank')
    features=[]
    for e in entries:
        features.append(dict(outer=e['outer'],sequence=e['target'],seed=e['seed'],**prefix_features(e)))
    features=pd.DataFrame(features).groupby(['outer','sequence'],as_index=False).mean(numeric_only=True)
    features.to_csv(out/'prefix_features.csv',index=False)
    labels_path=replay.ROOT/'results/task_screening_planning_final/nested_task_labels.csv'
    labels=pd.read_csv(labels_path)
    data=labels.merge(features,on=['outer','sequence'],validate='many_to_one')
    data['log_rate']=np.log2(data.rate_hz); data['delay']=data.delay_ms/100
    data['interaction']=data.log_rate*data.delay
    predictions=[]
    for (outer,policy),fold in data.groupby(['outer','policy']):
        dev=fold[fold.sequence!=outer]
        for method in METHODS:
            for held in sorted(fold.sequence.unique()):
                fit=dev[dev.sequence!=held]; test=fold[fold.sequence==held]
                if {outer,held}&set(fit.sequence): raise AssertionError('Leakage')
                scores=score(fit,test,method)
                for (_,r),value in zip(test.iterrows(),scores):
                    predictions.append(dict(outer=outer,sequence=held,policy=policy,method=method,
                        role='test' if held==outer else 'calibration',rate_hz=r.rate_hz,delay_ms=r.delay_ms,
                        actual=r.qualified,score=value,fit_sequences=';'.join(sorted(fit.sequence.unique()))))
    pred=pd.DataFrame(predictions); pred.to_csv(out/'predictions.csv',index=False)
    rows=[]
    for (outer,policy,method),fold in pred.groupby(['outer','policy','method']):
        dev=fold[fold.role=='calibration']; test=fold[fold.role=='test']
        feasible=[t for t in np.r_[np.inf,np.unique(dev.score)] if not ((dev.score>=t)&(dev.actual==0)).any()]
        cutoff=min(feasible); accepted=test.score>=cutoff
        rows.append(dict(sequence=outer,policy=policy,method=method,threshold=cutoff,
            accepted=int(accepted.sum()),false=int((accepted&(test.actual==0)).sum()),
            qualified=int(test.actual.sum()),cases=len(test)))
    per=pd.DataFrame(rows); per.to_csv(out/'per_recording.csv',index=False)
    summary=per.groupby(['policy','method'],as_index=False)[['accepted','false','qualified','cases']].sum()
    summary['risk']=summary['false']/summary.accepted.replace(0,np.nan)
    summary.to_csv(out/'summary.csv',index=False)
    # Method selection also uses only outer-specific cross-fitted development results.
    selected=[]
    for (outer,policy),fold in pred.groupby(['outer','policy']):
        ranking=[]
        for method,part in fold.groupby('method'):
            dev=part[part.role=='calibration']
            threshold=float(per[(per.sequence==outer)&(per.policy==policy)&(per.method==method)].threshold.iloc[0])
            ranking.append((int((dev.score>=threshold).sum()),method))
        method=sorted(ranking,key=lambda x:(-x[0],x[1]))[0][1]
        selected.append(per[(per.sequence==outer)&(per.policy==policy)&(per.method==method)].iloc[0].to_dict())
    pd.DataFrame(selected).to_csv(out/'development_selected_method.csv',index=False)
    (out/'manifest.json').write_text(json.dumps(dict(status='complete',
        study='Exploratory follow-up motivated by observed earlier failure, not untouched confirmatory test',
        inputs='first 30s only, source sensor inputs, model corrections, source displacement and contemporaneous GNSS metadata; no reference features',
        cutoff='unchanged zero observed false-development approval rule',
        source_bank_sha256=hashlib.sha256(replay.DEFAULT_BANK.read_bytes()).hexdigest(),
        labels_sha256=hashlib.sha256(labels_path.read_bytes()).hexdigest(),
        outputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*.csv')}),indent=2))
    print(summary.to_string(index=False))
    print(pd.DataFrame(selected).groupby('policy')[['accepted','false','qualified','cases']].sum().to_string())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=replay.ROOT/'results/task_screening_prefix_diagnosis')
    run(p.parse_args().output)
