import unittest

import numpy as np
import pandas as pd

from scripts.supplement_netem_task_diagnosis import captured_receiver, select_updates


class SupportedTraceReplayTests(unittest.TestCase):
    def test_reordered_packet_cannot_replace_newer_source(self):
        chosen, valid = select_updates(np.array([0., .1, .2]),
            np.array([.5, .2, .3]), np.array([.1, .2, .4, .6]))
        np.testing.assert_array_equal(valid, [False, True, True, True])
        np.testing.assert_allclose(chosen[valid], [.1, .2, .2])

    def test_exact_tie_is_available(self):
        chosen, valid = select_updates(np.array([0.]), np.array([.1]), np.array([.1]))
        self.assertTrue(valid[0])
        self.assertEqual(chosen[0], 0.)

    def test_capture_loss_pacing_and_readiness(self):
        t = np.arange(0., 2., .1)
        a = {'time_s': t, **{k:t.copy() for k in
            ('estimate_east_m','estimate_north_m','estimate_heading_rad')}}
        f = pd.DataFrame(dict(source_elapsed_s=[0., .2, .4],
            send_monotonic_ns=[1000000000, 1190000000, 1450000000],
            received=[True, False, True], measured_delay_ms=[10., np.nan, 20.]))
        q = np.array([.11, .31, .56, .58])
        pose, age, valid = captured_receiver(a,q,0.,{'configured_delay_ms':0},f,True)
        self.assertTrue(valid.all())
        np.testing.assert_allclose(pose[:,0],[0.,0.,0.,.4])
        self.assertTrue((age>=.1).all())

    def test_constant_capture_equals_fixed_delay_control(self):
        t = np.arange(0., 2., .1)
        a = {'time_s':t, **{k:t.copy() for k in
            ('estimate_east_m','estimate_north_m','estimate_heading_rad')}}
        f=pd.DataFrame(dict(source_elapsed_s=[0.,.2,.4],
            send_monotonic_ns=[1000000000,1200000000,1400000000],
            received=[True]*3,measured_delay_ms=[50.]*3))
        q=np.arange(.16,.7,.03)
        for x,y in zip(captured_receiver(a,q,0.,{'configured_delay_ms':50},f,True),
                       captured_receiver(a,q,0.,{'configured_delay_ms':50},f,False)):
            np.testing.assert_allclose(x,y)


if __name__=='__main__':
    unittest.main()
