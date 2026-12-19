import unittest
import numpy as np
from scripts.compare_error_aware_alerts import schedule, receive


class ErrorAwareTests(unittest.TestCase):
    def arrays(self):
        t = np.arange(30)/10
        return dict(time_s=t, estimate_east_m=t, estimate_north_m=t*0,
                    estimate_heading_rad=t*0, corrected_v_mps=t*0+1)

    def test_constant_velocity_needs_only_heartbeat(self):
        a = self.arrays()
        chosen, xy, v = schedule(a, 'dead_reckoning')
        np.testing.assert_array_equal(chosen, [0, 7, 14, 21, 28])
        q = np.array([.05, .2, .9])
        pose, age, valid = receive(a, q, chosen, xy, v, 50)
        np.testing.assert_array_equal(valid, [False, True, True])
        np.testing.assert_allclose(pose[valid, 0], q[valid])

    def test_reference_not_read_and_future_does_not_change_prefix(self):
        a = self.arrays()
        before, _, _ = schedule(a, 'dead_reckoning')
        a['estimate_east_m'][20:] += 50
        after, _, _ = schedule(a, 'dead_reckoning')
        np.testing.assert_array_equal(before[before<20], after[after<20])


if __name__ == '__main__':
    unittest.main()
