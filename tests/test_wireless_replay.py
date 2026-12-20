import hashlib
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import wireless_replay as w


def trial(rep=1, condition="baseline"):
    slots = np.arange(w.N)
    clock = 1234567890000 + slots*w.STEP
    name = f"{rep}_{condition}"
    common = dict(trial_id=name, measurement_phase="scored", packet_id=slots)
    send = pd.DataFrame(dict(**common, repetition=rep, condition=condition, rate_hz=5,
                             scheduled_release_ns=clock, actual_release_ns=clock+1000000))
    rx = pd.DataFrame(dict(**common, valid_payload=True, checksum_valid=True,
                           payload_bytes=128, arrival_ns=clock+50000000))
    trace = send.copy()
    trace["scheduled_offset_s"] = slots/5
    trace["actual_release_offset_s"] = slots/5+.001
    trace["arrival_offset_s"] = slots/5+.05
    trace["dispatch_delay_s"] = .001
    trace["application_path_delay_s"] = .049
    trace["total_delivery_offset_s"] = .05
    trace["valid"] = trace["host_released"] = True
    bg = pd.DataFrame(dict(device_id=["B","C"]*2, interval_duration_s=950,
                           interval_start_ns=[0,0,950000000000,950000000000],
                           burst_active=[condition!="baseline"]*2+[condition=="continuous"]*2))
    bg["submitted_packets"] = bg.burst_active.astype(int)*1000
    files = {key+".csv": frame.to_csv(index=False).encode() for key,frame in
             [("transmissions",send),("receptions",rx),("packet_trace",trace),("background_traffic",bg)]}
    files["system_metrics.csv"] = b"socket_drops,device_resets\n0,0\n"
    files["device_events.csv"] = b"event\nstart\nstop\n"
    files["audit.json"] = b'{"status":"pass"}'
    files["manifest.json"] = json.dumps(dict(trial_id=name, condition=condition,
        repetition=rep, status="complete", synthetic=True,
        sha256={k:hashlib.sha256(v).hexdigest() for k,v in files.items()})).encode()
    return files


def fixture(folder):
    archive = folder/"test.tar.gz"
    with tarfile.open(archive, "w:gz", compresslevel=1) as tar:
        for rep in range(1,4):
            for condition in w.CONDITIONS.values():
                for name, data in trial(rep,condition).items():
                    item = tarfile.TarInfo(f"physical_trials/{rep}_{condition}/{name}")
                    item.size = len(data)
                    tar.addfile(item, io.BytesIO(data))
    return w.audit_archive(archive, synthetic=True)


class WirelessTests(unittest.TestCase):
    def setUp(self):
        self.a = dict(time_s=np.arange(10)/10, estimate_east_m=np.arange(10.),
                      estimate_north_m=np.zeros(10), estimate_heading_rad=np.zeros(10))

    def test_fixed_equivalence(self):
        from DigitalTwin.analysis import revision_application_timing as rt

        q = np.arange(100)/100
        expected = rt.receiver_pose(self.a,q,5,50,100,"hold")
        actual = w.receive(self.a,q,np.full(5,50_000_000))
        for x,y in zip(expected,actual):
            np.testing.assert_allclose(x,y)

    def test_loss_and_reordering(self):
        q = np.array([.2,.3,.51,.71,.9])
        pose,_,_ = w.receive(self.a,q,np.array([600000000,0,np.nan,100000000,0]))
        np.testing.assert_allclose(pose[:,0],[np.nan,2,2,2,8])

    def test_reject_synthetic_and_tampered(self):
        files = trial()
        with self.assertRaises(ValueError):
            w.audit_trial(files)
        files["packet_trace.csv"] += b"0"
        with self.assertRaisesRegex(ValueError,"Hash"):
            w.audit_trial(files,synthetic=True)

    def test_complete_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            traces = fixture(Path(tmp))
            self.assertEqual(len(traces),9)
            for info, offsets in traces.values():
                self.assertEqual(info["delivered"],9500)
                np.testing.assert_array_equal(offsets,50000000)


if __name__ == "__main__":
    unittest.main()
