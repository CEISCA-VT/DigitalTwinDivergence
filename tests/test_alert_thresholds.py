import unittest

import pandas as pd

from scripts.analyze_alert_thresholds import sweep, crossfit


class AlertThresholdTests(unittest.TestCase):
    def test_sweep_counts_false_and_rejected_good(self):
        rows = pd.DataFrame({
            "sequence": ["a", "b"], "condition": ["ideal", "ideal"],
            "task_joint_satisfaction": [0.8, 0.7],
            "observable_fraction": [1.0, 1.0],
            "missed_fraction": [0.1, 0.0],
            "mean_false_alert_fraction": [0.0, 0.0],
        })
        result = sweep(rows, 0.05)
        point = result[(result.scope == "ideal") & (result.joint_threshold == 0.8)].iloc[0]
        self.assertEqual(point.accepted_missing_alert_target, 1)
        self.assertEqual(point.rejected_meeting_alert_target, 1)

    def test_crossfit_does_not_use_held_recording_for_cutoff(self):
        rows = pd.DataFrame({
            "sequence": ["a", "b"], "condition": ["ideal", "ideal"],
            "task_joint_satisfaction": [0.8, 0.6],
            "observable_fraction": [1.0, 1.0],
            "missed_fraction": [0.2, 0.0],
            "mean_false_alert_fraction": [0.0, 0.0],
        })
        result = crossfit(rows, 0.05).set_index("held_recording")
        self.assertEqual(result.loc["a", "selected_threshold"], 0.5)
        self.assertEqual(result.loc["a", "accepted_missing_alert_target"], 1)
        self.assertEqual(result.loc["b", "selected_threshold"], 0.9)


if __name__ == "__main__":
    unittest.main()
