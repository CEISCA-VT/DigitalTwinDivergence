import unittest
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from DigitalTwin.analysis import run_environment_holdout as runner
from DigitalTwin.analysis import i2nav_loso_ablation as v1
from DigitalTwin.analysis import i2nav_v2_full_loso as v2
from scripts import evaluate_environment_holdout as evidence


class EnvironmentHoldoutTests(unittest.TestCase):
    def test_complete_design_and_all_splits_exclude_environment(self):
        self.assertEqual(len(runner.tasks()), 120)
        for task in runner.tasks():
            extra = runner.exclusions(task)
            train, val = v1.build_fold_split(task.target, 2, None, extra)
            self.assertEqual((train, val), v2.restricted_fold_split(task.target, 2, None, extra))
            self.assertFalse((set(train) | set(val)) & set(runner.ENVIRONMENTS[task.outer]))
            self.assertNotIn(task.target, train + val)
            self.assertEqual(set(train + val), set(v1.SEQUENCES) - set(extra) - {task.target})

    def test_legacy_single_exclusion_stays_identical(self):
        for target in v1.SEQUENCES:
            for excluded in v1.SEQUENCES:
                if target != excluded:
                    self.assertEqual(v1.build_fold_split(target, 2, excluded),
                                     v1.build_fold_split(target, 2, None, (excluded,)))

    def test_rejects_test_or_unknown_exclusion(self):
        for extra in (("building00",), ("unknown",)):
            with self.assertRaises(ValueError):
                v1.build_fold_split("building00", 2, None, extra)

    def test_partial_bank_cannot_be_evaluated(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_text(json.dumps(dict(study="environment_holdout", status="partial")))
            with self.assertRaisesRegex(ValueError, "complete audited"):
                evidence.run(path, Path(directory) / "output", 100.)

    def test_trajectory_rows_match_legacy_aggregation_schema(self):
        t = np.arange(0, 55, .1)
        source = pd.DataFrame(dict(time_s=t, gt_east_m=t, gt_north_m=0., gt_heading_rad=0.,
            estimate_east_m=t, estimate_north_m=0., estimate_heading_rad=0.,
            odo_speed_mps=1., imu_yaw_rate_radps=0.))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trajectory.csv"
            source.to_csv(path, index=False)
            entry = dict(trajectory=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                         target="building00", seed=42)
            rows = evidence.trajectory_rows(entry, "building", 100.)
            self.assertEqual(len(rows), 80)
            grouped = evidence.base.sequence_rows(pd.DataFrame(rows * 3))
            self.assertEqual(len(grouped), 80)
            self.assertTrue(grouped.qualified.isin([0, 1]).all())

    def test_outer_labels_do_not_change_development_or_test_scores(self):
        rows = []
        for index, sequence in enumerate(("building00", "building01", "parking00", "street00")):
            for service in evidence.base.SERVICES:
                for rate in (2., 10.):
                    for delay in (0, 200):
                        numeric = {name: 0.1 for name in evidence.base.NUMERIC_FEATURES}
                        numeric.update(service)
                        rows.append(dict(numeric, sequence=sequence, rate_hz=rate, delay_ms=delay,
                            max_aoi_s=1/rate + delay/1000,
                            qualified=int((rate == 10.) != (index % 2 == 0))))
        table = pd.DataFrame(rows)
        first = evidence.fold_predictions(table, "building", ["building00", "building01"])
        mask = table.sequence.str.startswith("building")
        table.loc[mask, "qualified"] = 1 - table.loc[mask, "qualified"]
        changed = evidence.fold_predictions(table, "building", ["building00", "building01"])
        pd.testing.assert_series_equal(first.score, changed.score)
        pd.testing.assert_frame_equal(first[first.role.eq("development")], changed[changed.role.eq("development")])
        self.assertEqual(set(first[first.role.eq("test")].method),
                         {"service_empirical", "motion_logistic", "service_specific_logistic", "service_specific_tree",
                          "service_identity_only", "common", "aoi_only"})


if __name__ == "__main__":
    unittest.main()
