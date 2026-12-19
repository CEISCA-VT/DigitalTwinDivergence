import unittest
import numpy as np

from DigitalTwin.analysis import revision_shared_link as network
from DigitalTwin.analysis import delivery_feasibility as planning
from scripts.revision_source_and_platform_audit import sensor_only_rollout
from scripts.revision_matched_planner_policies import causal_indices
from scripts.revision_global_feasibility import bound
from tests.test_revision_application_timing import synthetic


class NextStepsTests(unittest.TestCase):
    def test_fixed_schedule_matches_existing_planner_and_accounting(self):
        a = synthetic()
        for rate in (1, 2, 5, 10):
            indices, transmissions = causal_indices([a, a, a], "fixed", rate)
            actions = np.full(2, np.flatnonzero(planning.STRIDES == 10 / rate)[0])
            expected = planning.schedule_indices(len(a["time_s"]), actions, 1)
            np.testing.assert_array_equal(indices, expected)
            self.assertEqual(transmissions, int(np.ceil((len(indices) - 300) * rate / 10)))

    def test_policy_and_rollout_ignore_future_and_later_reference(self):
        a = synthetic()
        expected, _ = causal_indices([a] * 3, "error", .1)
        rolled = sensor_only_rollout(a)
        a["gt_east_m"] += 10000
        a["estimate_east_m"][400:] += 10000
        other, _ = causal_indices([a] * 3, "error", .1)
        np.testing.assert_array_equal(expected[:400], other[:400])
        np.testing.assert_allclose(rolled["estimate_east_m"], sensor_only_rollout(a)["estimate_east_m"])

    def test_sensor_rollout_midpoint_straight_line(self):
        a = synthetic()
        out = sensor_only_rollout(a)
        np.testing.assert_allclose(out["estimate_east_m"], a["time_s"])
        np.testing.assert_allclose(out["estimate_north_m"], 0)

    def test_common_network_is_reproducible(self):
        a = synthetic()
        options = dict(common_channel=True, background_mean=.3)
        first = network.simulate([a, a], "fixed_5hz", 42, config=options)
        second = network.simulate([a, a], "fixed_5hz", 42, config=options)
        for left, right in zip(first, second):
            np.testing.assert_array_equal(left["indices"], right["indices"])
            self.assertEqual(left["dropped_packets"], right["dropped_packets"])

    def test_arbitrary_query_evaluation_matches_original_on_native_clock(self):
        a = synthetic()
        histories = network.simulate([a, a], "fixed_5hz", 42, False)
        for spec in planning.base.SERVICES:
            current = network.evaluate_arrivals(a, histories[0], a["time_s"], spec)
            expected = planning.replay(a, spec, histories[0]["indices"])
            for key in ("coverage", "physical_satisfaction", "freshness_satisfaction", "joint_satisfaction"):
                self.assertAlmostEqual(current[key], expected[key], places=12)

    def test_global_bound_honors_availability_and_missing_queries(self):
        a = synthetic()
        q = np.array([1., 2., 3., 4.])
        full, relaxed = bound([a], q, 0, .01, 5, 1, .95)
        self.assertEqual((full, relaxed), (1., 1.))
        full, relaxed = bound([a], q, 200, .01, 5, 1, .95)
        self.assertEqual((full, relaxed), (0., 0.))
        a["estimate_east_m"][20] += 100
        full, relaxed = bound([a], q, 0, .01, 5, 1, .75)
        self.assertEqual(full, .75)
        self.assertEqual(relaxed, 1.)


if __name__ == "__main__":
    unittest.main()
