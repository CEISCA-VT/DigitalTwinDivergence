import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from DigitalTwin.analysis import euroc_data
from scripts.evaluate_euroc_vio import run as evaluate_external_vio, source_from_csv
from scripts.revision_alert_decisions import classify_entries
from scripts.summarize_revision_core import NETWORK, TASK, TIMING, summarize


class RevisionCoreTests(unittest.TestCase):
    def test_alert_decisions_include_preactive_late_and_absent(self):
        q = np.arange(12, dtype=float) * .2
        position = np.array([-1., -1., 1., 1., -1., -1., 1., 1., -1., -1., 1., 1.])
        truth = position >= 0
        valid = np.ones(len(q), bool)
        alert = np.zeros(len(q), bool)
        alert[1] = True
        alert[7] = True
        outcomes = classify_entries(q, truth, alert, valid, 0., position, .1)
        self.assertEqual([row["outcome"] for row in outcomes],
                         ["on_time", "late", "absent"])

    def test_saved_evidence_synthesis_keeps_recordings_as_unit(self):
        with tempfile.TemporaryDirectory() as folder:
            report = summarize(TASK, TIMING, NETWORK, Path(folder) / "summary")
            self.assertEqual(report["status"], "complete")
            rows = pd.DataFrame(report["application_summary"])
            self.assertEqual(len(rows), 6)
            self.assertEqual(rows.loc[(rows.condition == "ideal") &
                (rows.alert_policy == "direct_position"), "qualified_recordings"].item(), 1)

    def test_external_vio_rejects_future_and_missing_outputs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            flight = root / "flight"
            flight.mkdir()
            stamps = 1_000_000_000 + np.arange(120, dtype=np.int64) * 100_000_000
            reference = np.repeat(np.eye(4)[None], len(stamps), axis=0)
            np.savez(flight / "sensor_features.npz", timestamp_ns=stamps)
            np.savez(flight / "reference.npz", timestamp_ns=stamps,
                     pose=reference, valid_intervals=np.ones(len(stamps)-1, bool))
            csv = root / "poses.csv"
            frame = pd.DataFrame(dict(sensor_timestamp_ns=stamps,
                ready_timestamp_ns=stamps + 50_000_000, px=np.zeros(len(stamps)),
                py=np.zeros(len(stamps)), pz=np.zeros(len(stamps)), qx=np.zeros(len(stamps)),
                qy=np.zeros(len(stamps)), qz=np.zeros(len(stamps)), qw=np.ones(len(stamps))))
            frame.to_csv(csv, index=False)
            source, info = source_from_csv(csv, root, "flight")
            self.assertEqual(len(source["timestamp_ns"]), 120)
            self.assertAlmostEqual(info["median_processing_s"], .05)
            frame.loc[10, "ready_timestamp_ns"] = stamps[10] - 1
            frame.to_csv(csv, index=False)
            with self.assertRaisesRegex(ValueError, "before its sensor timestamp"):
                source_from_csv(csv, root, "flight")
            frame.loc[10, "ready_timestamp_ns"] = stamps[10] + 50_000_000
            frame.loc[10, "sensor_timestamp_ns"] += 10_000_000
            frame.to_csv(csv, index=False)
            source, info = source_from_csv(csv, root, "flight")
            self.assertTrue(source["sensor_valid"][10])
            self.assertEqual(source["timestamp_ns"][10], stamps[10] + 10_000_000)
            self.assertEqual(info["matched_source_rows"], 120)
            frame = frame.iloc[30:].copy()
            frame.to_csv(csv, index=False)
            source, info = source_from_csv(csv, root, "flight")
            self.assertEqual(len(source["timestamp_ns"]), 120)
            self.assertFalse(source["sensor_valid"][:30].any())
            self.assertEqual(info["matched_source_rows"], 90)

    def test_external_vio_runs_frozen_contracts_on_all_flights(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            prepared, inputs = root / "prepared", root / "input"
            inputs.mkdir()
            stamps = 1_000_000_000 + np.arange(120, dtype=np.int64) * 100_000_000
            reference = np.repeat(np.eye(4)[None], len(stamps), axis=0)
            for flight in euroc_data.FLIGHTS:
                directory = prepared / flight
                directory.mkdir(parents=True)
                np.savez(directory / "sensor_features.npz", timestamp_ns=stamps)
                np.savez(directory / "reference.npz", timestamp_ns=stamps,
                         pose=reference, valid_intervals=np.ones(len(stamps)-1, bool))
                pd.DataFrame(dict(sensor_timestamp_ns=stamps,
                    ready_timestamp_ns=stamps+50_000_000, px=np.zeros(len(stamps)),
                    py=np.zeros(len(stamps)), pz=np.zeros(len(stamps)),
                    qx=np.zeros(len(stamps)), qy=np.zeros(len(stamps)),
                    qz=np.zeros(len(stamps)), qw=np.ones(len(stamps)))).to_csv(inputs/f"{flight}.csv", index=False)
            (inputs / "provenance.json").write_text(json.dumps(dict(estimator="synthetic_test",
                estimator_commit="test", config_sha256="test", timing_capture="synthetic_test",
                ground_truth_subscription="none", replay_mode="causal_realtime_1x")), encoding="utf-8")
            evaluate_external_vio(inputs, prepared, root / "out")
            result = pd.read_csv(root / "out/per_flight_metrics.csv")
            self.assertEqual(len(result), 324)
            self.assertEqual(result.flight.nunique(), 6)


if __name__ == "__main__":
    unittest.main()
