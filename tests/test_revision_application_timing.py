import unittest

import numpy as np

from DigitalTwin.analysis import service_timing_budget_study as base
from DigitalTwin.analysis import revision_application_timing as study


def synthetic():
    t = np.arange(0., 50., .1)
    return dict(time_s=t, gt_east_m=t.copy(), gt_north_m=np.zeros(len(t)),
                gt_heading_rad=np.zeros(len(t)), estimate_east_m=t.copy(),
                estimate_north_m=np.zeros(len(t)), estimate_heading_rad=np.zeros(len(t)),
                corrected_v_mps=np.ones(len(t)), corrected_omega_radps=np.zeros(len(t)))


class RevisionReplayTests(unittest.TestCase):
    def test_exact_arrival_and_processing_latency(self):
        a = synthetic()
        q = np.array([30.2, 30.225])
        pose, age, _ = study.receiver_pose(a, q, 2, 200, 0, "hold")
        np.testing.assert_allclose(age, [.2, .225])
        delayed, age2, _ = study.receiver_pose(a, q, 2, 200, 25, "hold")
        np.testing.assert_allclose(age2, [.7, .225])
        self.assertLess(delayed[0, 0], pose[0, 0])

    def test_prediction_is_causal_and_does_not_reset_age(self):
        a = synthetic()
        q = np.array([30.4])
        pose, age, _ = study.receiver_pose(a, q, 2, 200, 25, "constant_velocity")
        np.testing.assert_allclose(pose[:, 0], q)
        self.assertGreater(age[0], .3)
        a["estimate_east_m"][a["time_s"] > 30.] += 1000
        pose2, _, _ = study.receiver_pose(a, q, 2, 200, 25, "constant_velocity")
        np.testing.assert_allclose(pose, pose2)

    def test_aligned_matches_original_evaluator(self):
        a = synthetic()
        a["estimate_east_m"] += .03 * np.sin(a["time_s"])
        q = study.query_clock(a["time_s"], "aligned")
        for service in base.SERVICES:
            for rate, delay in study.CONDITIONS:
                pose, age, valid = study.receiver_pose(a, q, rate, delay, 0, "hold")
                result = study.service_metrics(a, q, pose, age, valid, service, rate, delay, 0, "hold")
                # Original evaluator's end is an exclusive 10-Hz sample index.
                expected = base.evaluate(a, service, rate, delay, end_s=a["time_s"][-1] - .1)
                for key in ("physical_satisfaction", "freshness_satisfaction", "joint_satisfaction"):
                    self.assertAlmostEqual(result[key], expected[key], places=12)

    def test_clock_phase_changes_freshness(self):
        a = synthetic()
        values = []
        for mode in ("aligned", "phase50"):
            q = study.query_clock(a["time_s"], mode)
            _, age, _ = study.receiver_pose(a, q, 2, 200, 0, "hold")
            values.append(np.mean(age <= .6 + 1e-12))
        self.assertEqual(values[0], 1.)
        self.assertAlmostEqual(values[1], .8, delta=.01)

    def test_wrapped_heading_reference_interpolation(self):
        a = synthetic()
        a["gt_heading_rad"][0:2] = np.deg2rad([179, -179])
        self.assertAlmostEqual(abs(study.reference_pose(a, np.array([.05]))[0, 2]), np.pi)

    def test_irregular_failure_duration_and_missing_break(self):
        q = np.array([0., .1, .4, .8])
        result = study.failure_metrics(q, np.ones(4, bool), np.array([True, True, False, True]), 1.)
        self.assertEqual(result["failure_episodes"], 2)
        self.assertAlmostEqual(result["max_failure_episode_s"], .4)
        self.assertAlmostEqual(result["failure_duration_s"], .6)

    def test_transition_match_is_one_to_one(self):
        truth = [((0, 0), (1, 0), 1.), ((0, 0), (1, 0), 1.1)]
        predicted = [((0, 0), (1, 0), 1.2)]
        result = study.match_events(truth, predicted)
        self.assertEqual(result["matched_transitions"], 1)
        self.assertEqual(result["missed_transitions"], 1)


if __name__ == "__main__":
    unittest.main()
