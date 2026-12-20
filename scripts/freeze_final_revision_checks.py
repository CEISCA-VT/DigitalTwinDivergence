"""Verify and freeze warning sensitivities, HTTP audits and forward timing."""
import argparse
import contextlib
import hashlib
import io
import json
import shutil
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.revision_final_checks import replay,run

ROOT=replay.ROOT
SNAPSHOT=ROOT/'evidence/revision_final_checks_snapshot'


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition,message):
    if not condition: raise ValueError(message)


def audit_tables(folder):
    seed=pd.read_csv(folder/'warning_per_seed.csv')
    keys=['sequence','source','condition','warning_policy']
    require(len(seed)==720 and not seed.duplicated(keys+['seed']).any(),'Invalid warning grid')
    require(seed.groupby(keys).seed.nunique().eq(3).all(),'Missing seeds')
    require(set(seed.seed)=={42,1042,2042} and seed.sequence.nunique()==10,'Unexpected identities')
    require(set(seed.warning_policy)=={'age_expanded','fixed_0p5','fixed_2p6','fixed_3p5'},'Missing margin variants')
    expected=(seed.on_time>0)&(seed.negative_exposure>0)&seed[['late','absent','right_censored','outside_buffer']].eq(0).all(axis=1)
    require(seed.qualified.eq(expected).all(),'Task criterion mismatch')
    per=seed.groupby(keys,as_index=False).agg(qualified=('qualified','min'),late=('late','sum'),
        absent=('absent','sum'),outside_buffer=('outside_buffer','sum'))
    pd.testing.assert_frame_equal(per,pd.read_csv(folder/'warning_per_recording.csv'))
    summary=per.groupby(keys[1:],as_index=False).agg(passes=('qualified','sum'),recordings=('sequence','nunique'))
    pd.testing.assert_frame_equal(summary,pd.read_csv(folder/'warning_summary.csv'))
    frozen=pd.read_csv(ROOT/'evidence/revision_task_snapshot/entry_task_criteria_warning_region/per_recording.csv')
    frozen=frozen[frozen.policy=='buffered_alert']
    joined=per[per.warning_policy=='age_expanded'].merge(frozen,on=['sequence','source','condition'],validate='one_to_one')
    require(len(joined)==60 and joined.qualified.eq(joined.outcome.eq('pass')).all(),'Frozen label mismatch')
    http=pd.read_csv(folder/'ugv_http_trace_audit.csv')
    require(len(http)==20 and not http.duplicated(['policy','trial']).any(),'Incomplete HTTP audit')
    require(http.rows.sum()==2580 and http.monotonic_source.all() and http.monotonic_arrival.all(),'HTTP coverage/timing mismatch')
    timing=json.loads((folder/'local_forward_timing.json').read_text())
    require(timing['repeats']==300 and timing['warmup']==50,'Unexpected timing setup')
    require([r['threads'] for r in timing['results']]==[1,4],'Missing timing variants')
    require(all(0<r['median_ms']<=r['p95_ms']<=r['max_ms'] for r in timing['results']),'Invalid timing summaries')


def verify(folder):
    manifest=json.loads((folder/'manifest.json').read_text())
    require(manifest['status']=='complete','Incomplete package')
    for name,expected in manifest['outputs'].items():
        require(Path(name).name==name and digest(folder/name)==expected,f'Hash mismatch: {name}')
    audit_tables(folder)
    return manifest


def freeze(source,output):
    require(not output.exists(),'Use a fresh snapshot directory')
    original=json.loads((source/'manifest.json').read_text())
    for name,expected in original['outputs'].items(): require(digest(source/name)==expected,f'Output changed: {name}')
    for name,expected in original['inputs'].items(): require(digest(ROOT/name)==expected,f'Input changed: {name}')
    audit_tables(source)
    with tempfile.TemporaryDirectory(prefix='final_check_repeat_') as directory:
        repeat=Path(directory)/'repeat'
        with contextlib.redirect_stdout(io.StringIO()): run(repeat)
        for path in source.glob('*.csv'):
            pd.testing.assert_frame_equal(pd.read_csv(path),pd.read_csv(repeat/path.name),
                check_exact=False,rtol=1e-12,atol=1e-12)
    timing=json.loads((source/'local_forward_timing.json').read_text())
    require(digest(ROOT/timing['checkpoint'])==timing['sha256'],'Timing checkpoint changed')
    output.mkdir(parents=True)
    names=[*original['outputs'],'local_forward_timing.json']
    for name in names: shutil.copy2(source/name,output/name)
    audit=dict(status='PASS',raw_trajectories_replayed=60,warning_seed_rows=720,
        frozen_buffered_labels_reproduced=60,http_trials_recomputed=20,successful_http_responses=2580,
        forward_timing='Checkpoint hash and summary metadata checked; timing samples not saved; not independently reproduced end-to-end',
        reproducibility='Same-host fresh replay, not independent-person or independent-platform reproduction')
    (output/'audit.json').write_text(json.dumps(audit,indent=2))
    manifest=dict(status='complete',original_run_code_sha256=original['code_sha256'],
        input_hashes=original['inputs'],dependencies={str(p.relative_to(ROOT)):digest(p) for p in
            (Path(__file__),ROOT/'scripts/revision_final_checks.py',ROOT/'scripts/benchmark_i2nav_forward.py',
             ROOT/'scripts/compare_frozen_task_methods.py',ROOT/'DigitalTwin/analysis/revision_application_timing.py')},
        outputs={p.name:digest(p) for p in output.iterdir() if p.is_file()})
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    verify(output); print(json.dumps(audit,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--verify-only',action='store_true')
    p.add_argument('--source',type=Path,default=ROOT/'results/revision_final_checks')
    p.add_argument('--output',type=Path,default=SNAPSHOT)
    args=p.parse_args()
    if args.verify_only:
        verify(args.output); print('PASS: final-check hashes, criteria, aggregates and frozen labels')
    else: freeze(args.source,args.output)
