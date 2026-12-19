import unittest

import numpy as np
import pandas as pd

from scripts.revision_second_platform_resolution import mounted_rotation, native_angle, prefix_register
from scripts.revision_ugv01_robustness import bracket_valid, evaluate


class SecondPlatformTests(unittest.TestCase):
    def test_mount_is_proper_rotation(self):
        r = mounted_rotation()
        np.testing.assert_allclose(r @ r.T, np.eye(3), atol=2e-6)
        self.assertAlmostEqual(np.linalg.det(r), 1., places=5)

    def test_prefix_registration_ignores_future_reference(self):
        t = np.arange(101, dtype=float)
        xy = np.column_stack([t, .01 * t**2])
        ref = xy @ np.array([[0., 1.], [-1., 0.]]) + [3., 4.]
        result, info = prefix_register(t, xy, t, ref)
        ref[t > 30] += 10000.
        changed, _ = prefix_register(t, xy, t, ref)
        np.testing.assert_allclose(result, changed)
        self.assertLessEqual(info["last_fix_s"], 30.)

    def test_native_integration_ignores_absolute_clock_offset(self):
        stamps = np.array([0, 100000000, 250000000], dtype=np.int64)
        first = native_angle(pd.DataFrame(dict(timestamp_ns=stamps)), np.ones(3))
        second = native_angle(pd.DataFrame(dict(timestamp_ns=stamps + 1600000000000000000)), np.ones(3))
        np.testing.assert_allclose(first, [.0, .1, .25])
        np.testing.assert_allclose(first, second)

    def test_bracketing_rejects_missing_reference(self):
        np.testing.assert_array_equal(bracket_valid(np.array([0., 1., 3.]), np.array([-.1, 1., 2.]), 1.),
                                      [False, True, False])

    def test_error_allowance_widens_not_improves_lower_bound(self):
        t = np.arange(0, 20, .1)
        f = pd.DataFrame(dict(time_s=t, twin_east_m=t + .05, twin_north_m=0., gt_east_m=t, gt_north_m=0.))
        service = dict(horizon_s=0., position_tolerance_m=.1, aoi_limit_s=.6)
        exact = evaluate(f, service, 10, 0., 0., 0., .2)
        uncertain = evaluate(f, service, 10, 0., 0., .1, .2)
        self.assertLessEqual(uncertain["lower_joint"], exact["lower_joint"])
        self.assertGreaterEqual(uncertain["upper_joint"], exact["upper_joint"])


if __name__ == "__main__":
    unittest.main()
