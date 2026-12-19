import hashlib
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.diagnose_task_screening import prefix_features


class PrefixFeatureTests(unittest.TestCase):
    def test_reference_and_future_perturbation_cannot_change_features(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'trajectory.csv'
            t=np.arange(400)/10
            frame=pd.DataFrame(dict(time_s=t,odo_speed_mps=t*0+1,imu_yaw_rate_radps=t*0,
                delta_v_mps=t*0,delta_omega_radps=t*0,estimate_east_m=t,
                estimate_north_m=t*0,gt_east_m=t))
            def features():
                frame.to_csv(path,index=False)
                return prefix_features(dict(trajectory=str(path),target='synthetic_no_gnss',
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            before=features()
            frame['gt_east_m']+=99999
            frame.loc[frame.time_s>=30,['odo_speed_mps','estimate_east_m']]+=99999
            self.assertEqual(before,features())

    def test_changed_input_hash_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'trajectory.csv'; path.write_text('wrong')
            with self.assertRaises(ValueError):
                prefix_features(dict(trajectory=str(path),target='synthetic',sha256='invalid'))
