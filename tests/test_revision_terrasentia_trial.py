import unittest
import numpy as np
import pandas as pd

from scripts.revision_terrasentia_position_trial import sample_hold, position_contract


class TerraSentiaTrialTests(unittest.TestCase):
    def test_causal_sensor_hold_and_unavailable_initial_input(self):
        stamps = np.array([100, 200, 300], np.int64)
        values = np.array([1., np.nan, 1000.])
        held, valid = sample_hold(stamps, values, np.array([50, 100, 250]), 200)
        np.testing.assert_array_equal(held, [0., 1., 1.])
        np.testing.assert_array_equal(valid, [False, True, True])

    def test_position_only_contract_and_zero_observation(self):
        t = np.arange(500) / 10
        frame = pd.DataFrame(dict(time_s=t, rtk_east_m=t, rtk_north_m=np.zeros(500),
                                  source_valid=np.ones(500, bool)))
        trajectory = pd.DataFrame(dict(x_T_m=t, y_T_m=np.zeros(500)))
        result = position_contract(frame, trajectory, 1., .1, .6, 10, 0, 0)
        self.assertEqual(result["qualified"], 1)
        self.assertAlmostEqual(result["physical_satisfaction"], 1.)
        frame["source_valid"] = False
        result = position_contract(frame, trajectory, 1., .1, .6, 10, 0, 0)
        self.assertEqual(result["coverage"], 0.)
        self.assertTrue(np.isnan(result["joint_satisfaction"]))
        self.assertEqual(result["qualified"], 0)


if __name__ == "__main__":
    unittest.main()
