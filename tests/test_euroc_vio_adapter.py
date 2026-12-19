"""The external VIO adapter must preserve estimator timing across output phases."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.evaluate_euroc_vio import source_from_csv


class EuRoCVioAdapterTests(unittest.TestCase):
    def test_half_tick_output_phase_retains_actual_sensor_and_release_times(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            flight = "test_flight"
            prepared = root / flight
            prepared.mkdir()
            grid = 1_000_000_000 + np.arange(120, dtype=np.int64) * 100_000_000
            np.savez(prepared / "sensor_features.npz", timestamp_ns=grid)
            np.savez(prepared / "reference.npz", timestamp_ns=grid,
                     pose=np.repeat(np.eye(4)[None], len(grid), axis=0),
                     valid_intervals=np.ones(len(grid)-1, bool))
            stamps = grid[5:] + 50_000_000
            ready = stamps + 45_000_000
            csv = root / "poses.csv"
            pd.DataFrame(dict(sensor_timestamp_ns=stamps, ready_timestamp_ns=ready,
                px=np.zeros(len(stamps)), py=np.zeros(len(stamps)), pz=np.zeros(len(stamps)),
                qx=np.zeros(len(stamps)), qy=np.zeros(len(stamps)), qz=np.zeros(len(stamps)),
                qw=np.ones(len(stamps)))).to_csv(csv, index=False)

            source, info = source_from_csv(csv, root, flight)
            self.assertEqual(info["matched_source_rows"], 115)
            np.testing.assert_array_equal(source["timestamp_ns"][5:], stamps)
            np.testing.assert_array_equal(source["availability_ns"][5:], ready)
            self.assertFalse(source["sensor_valid"][:5].any())


if __name__ == "__main__":
    unittest.main()
