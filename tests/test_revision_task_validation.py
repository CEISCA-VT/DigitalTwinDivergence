import itertools
import unittest

import numpy as np

from DigitalTwin.analysis import revision_task_validation as task
from tests.test_revision_application_timing import synthetic


class TaskValidationTests(unittest.TestCase):
    def test_derivation_and_invalid_budget(self):
        c = task.derive_contract(3, 3.5, 1, .1, .1)
        self.assertAlmostEqual(c["position_tolerance_m"], .5)
        self.assertAlmostEqual(c["maximum_measurement_age_s"], .8)
        self.assertAlmostEqual(c["distance_budget_m"], 3.5)
        with self.assertRaises(ValueError):
            task.derive_contract(3, 2, 1, .1, .1)

    def test_real_gnss_filter_does_not_read_reference_or_future(self):
        a = synthetic()
        gnss = dict(time=np.array([0., 10., 20.]), east=np.array([0., 11., 22.]),
                    north=np.zeros(3), sigma_e=np.full(3, .1), sigma_n=np.full(3, .1))
        corrected, updates = task.correct_with_gnss(a, gnss)
        self.assertEqual(updates, 3)
        a["gt_east_m"] += 1000
        gnss["east"][-1] += 1000
        other, _ = task.correct_with_gnss(a, gnss)
        np.testing.assert_array_equal(corrected["estimate_east_m"][:200], other["estimate_east_m"][:200])

    def test_missing_evidence_bound_dominates_exhaustive_masks(self):
        scores = np.array([0, 1, 2, 3])
        upper = task.observation_relaxed_upper_bound(scores, 3, .75)
        for mask in itertools.product([False, True], repeat=4):
            if sum(mask) >= 3:
                self.assertLessEqual(scores[np.array(mask)].sum() / (3 * sum(mask)), upper + 1e-12)
        self.assertGreaterEqual(upper, scores.mean() / 3)

    def test_innovation_gate_rejects_gross_position_outlier(self):
        a = synthetic()
        gnss = dict(time=np.array([0., 10.]), east=np.array([0., 1000.]),
                    north=np.zeros(2), sigma_e=np.full(2, .1), sigma_n=np.full(2, .1))
        corrected, accepted = task.correct_with_gnss(a, gnss, innovation_gate=9.21034037197618)
        self.assertEqual(accepted, 1)
        np.testing.assert_array_equal(corrected["estimate_east_m"], a["estimate_east_m"])

    def test_alert_events_with_incomplete_followup_are_censored(self):
        a = {k: v[:256] for k, v in synthetic().items()}
        q = a["time_s"][:-1]
        pose = np.column_stack((q, np.zeros(len(q)), np.zeros(len(q))))
        contract = task.derive_contract(3, 3.5, 1, .1, .1)
        _, events = task.task_metrics(a, q, pose, np.zeros(len(q)), np.ones(len(q), bool), contract)
        boundary = next(e for e in events if e["axis"] == 0 and e["boundary_shift_m"] == 25
                        and e["alert_policy"] == "buffered_alert")
        self.assertEqual(boundary["entries"], 0)
        self.assertEqual(boundary["right_censored_entries"], 1)


if __name__ == "__main__":
    unittest.main()
