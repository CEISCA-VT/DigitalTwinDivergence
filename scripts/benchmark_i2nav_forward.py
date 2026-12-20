"""Local CPU checkpoint forward timing, not sensor-to-release pipeline latency."""
import hashlib
import json
import platform
import time
from pathlib import Path
import numpy as np
import torch
from DigitalTwin.analysis import i2nav_v2_full_loso as model_module


def run():
    root=Path(__file__).resolve().parents[1]
    for path in sorted((root/'results/doubly_nested_causal_loso_slurm').rglob('v2_slow_additive_yaw.pt')):
        checkpoint=torch.load(path,map_location='cpu',weights_only=False)
        if 'fast_feature_mean' in checkpoint and 'slow_feature_dim' in checkpoint: break
    else: raise ValueError('No V2 checkpoint available')
    model=model_module.V2SlowAdditiveYaw(len(checkpoint['fast_feature_mean']),checkpoint['slow_feature_dim'])
    model.load_state_dict(checkpoint['state_dict'],strict=True); model.eval()
    fast=torch.zeros(1,checkpoint['fast_window'],len(checkpoint['fast_feature_mean']))
    slow=torch.zeros(1,checkpoint['slow_feature_dim'])
    rows=[]
    with torch.inference_mode():
        for threads in (1,4):
            torch.set_num_threads(threads)
            for _ in range(50): model(fast,slow)
            timings=[]
            for _ in range(300):
                start=time.perf_counter_ns(); model(fast,slow)
                timings.append((time.perf_counter_ns()-start)/1e6)
            rows.append(dict(threads=threads,median_ms=float(np.median(timings)),
                p95_ms=float(np.quantile(timings,.95)),max_ms=float(max(timings))))
    report=dict(scope='Checkpoint forward only, batch1, zero standardized inputs; excludes feature construction, sensor IO, filtering, integration and deployment runtime',
        os=platform.platform(),cpu=platform.processor(),torch=torch.__version__,warmup=50,repeats=300,
        checkpoint=str(path.relative_to(root)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),results=rows)
    out=root/'results/revision_final_checks'; out.mkdir(exist_ok=True)
    (out/'local_forward_timing.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__': run()
