"""Recompute development selections, matched budgets and held-out AoII replays."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.aoii_baseline_pilot import (aggregate, candidates, comparison, digest,
    network_draw, replay, schedule, score, select)
from scripts.service_aware_pilot import check_bank
from scripts.revision_alert_decisions import SHIFTS


def audit(out):
    root=replay.ROOT
    manifest=json.loads((out/'manifest.json').read_text())
    assert manifest['status']=='complete'
    for name,value in manifest['inputs'].items(): assert digest(root/name)==value,name
    for name,value in manifest['outputs'].items(): assert digest(out/name)==value,name
    assert digest(out/'protocol.json')==manifest['protocol_sha256']
    spec=json.loads((out/'protocol.json').read_text())
    assert spec==json.loads((root/'configs/aoii_baseline_pilot.json').read_text())
    bank=json.loads(replay.DEFAULT_BANK.read_text())
    check_bank(bank,json.loads((replay.DEFAULT_BANK.parent/'full_audit.json').read_text()))
    rows=pd.read_csv(out/'per_seed.csv'); rec=pd.read_csv(out/'per_recording.csv')
    keys=['outer','sequence','role','budget','load','candidate','method']
    assert len(rows)==4140 and len(rec)==1380
    pd.testing.assert_frame_equal(aggregate(rows).sort_values(keys).reset_index(drop=True),
        rec.sort_values(keys).reset_index(drop=True),check_dtype=False,atol=1e-10)
    assert rows.groupby(['outer','sequence','seed','budget','load']).transmissions.nunique().eq(1).all()
    selections=pd.read_csv(out/'selection.csv'); assert len(selections)==40
    for r in selections.itertuples():
        dev=rec[(rec.outer==r.outer)&(rec.role=='qualification_train')&(rec.budget==r.budget)]
        identity,guard=select(dev,r.method,candidates(spec))
        assert identity==r.candidate and guard==r.development_guardrail_passed
        assert set(r.development_recordings.split(';'))==set(dev.sequence)
        test=rec[(rec.outer==r.outer)&(rec.role=='outer_test')&(rec.budget==r.budget)&(rec.method==r.method)]
        assert len(test)==2 and test.candidate.eq(identity).all()
    pd.testing.assert_frame_equal(comparison(rec,spec),pd.read_csv(out/'paired_comparisons.csv'),check_dtype=False,atol=1e-9)
    # Rebuild every outer test schedule and outcome from authenticated source files.
    test=rows[rows.role=='outer_test']; count=0
    choices={c['id']:c for c in candidates(spec)}
    cache={}
    for e in bank['trajectories']:
        if e['role']=='outer_test': cache[e['target'],e['seed']]=e
    for (seq,seed),part in test.groupby(['sequence','seed']):
        a=replay.load_entry(cache[seq,int(seed)])
        bounds=np.array([[a[k][0]+s for s in SHIFTS] for k in ('gt_east_m','gt_north_m')])
        draw=network_draw(len(a['time_s']),int(seed))
        for r in part.itertuples():
            sent,arr,forced,requested=schedule(a,bounds,r.budget,choices[r.candidate],r.load,draw)
            assert len(sent)-300==r.transmissions and forced==r.forced and requested==r.requested
            result=score(a,sent,arr)
            for key in ('qualified','on_time','late','absent','right_censored','outside_buffer','negative_exposure'):
                assert result[key]==getattr(r,key),(seq,key)
            count+=1
    primary=pd.read_csv(out/'paired_comparisons.csv').query('budget == 2')
    verdict='GO' if primary.meets_go.all() else 'NO-GO'
    report=dict(status='PASS',verdict=verdict,source_pipelines_verified=300,
        matched_per_seed_rows=len(rows),recording_aggregate_rows=len(rec),
        selected_policies_verified=40,outer_replays_reproduced=count,
        aoii_development_guardrail_passes=int(selections[selections.method=='aoii'].development_guardrail_passed.sum()),
        analysis_manifest_sha256=digest(out/'manifest.json'),audit_code_sha256=digest(Path(__file__)),
        boundary='Same-workspace deterministic replay audit; binary native rule checked by unit tests, not full reproduction of paper experiments')
    (out/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=replay.ROOT/'results/aoii_baseline_pilot_final')
    audit(p.parse_args().output)
