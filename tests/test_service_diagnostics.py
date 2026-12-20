import unittest
import shutil
import tempfile
from pathlib import Path
import numpy as np
from scripts.explore_service_diagnostics import incorrect_age,motion_metrics
from scripts.freeze_service_diagnostics import SNAPSHOT,verify


class DiagnosticTests(unittest.TestCase):
    def test_incorrect_age_resets_on_correct_query(self):
        np.testing.assert_allclose(incorrect_age(np.array([0.,.1,.3,.4,.6]),
            np.array([False,True,True,False,True])),[0,.1,.3,0,.2])

    def test_always_moving_is_penalized(self):
        result=motion_metrics(np.arange(4,dtype=float),np.array([0,0,1,1]),
            np.ones(4),.2,np.ones(4,bool),4.)
        self.assertEqual(result['false_movement'],2)
        self.assertEqual(result['balanced_accuracy'],.5)

    def test_missing_class_does_not_create_balanced_accuracy(self):
        result=motion_metrics(np.arange(4,dtype=float),np.ones(4),
            np.ones(4),.2,np.ones(4,bool),4.)
        self.assertTrue(np.isnan(result['balanced_accuracy']))

    def test_vector_error_decomposition(self):
        source=np.array([[2.,1.],[-3.,4.]])
        motion=np.array([[-1.,.5],[2.,1.]])
        np.testing.assert_allclose(np.sum((source+motion)**2,axis=1),
            np.sum(source**2,axis=1)+np.sum(motion**2,axis=1)+2*np.sum(source*motion,axis=1))

    def test_snapshot_rejects_tampered_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            target=Path(directory)/'snapshot'
            shutil.copytree(SNAPSHOT,target)
            path=target/'motion_summary.csv'
            path.write_bytes(path.read_bytes()+b'corruption')
            with self.assertRaisesRegex(ValueError,'Hash mismatch'): verify(target)


if __name__=='__main__': unittest.main()
