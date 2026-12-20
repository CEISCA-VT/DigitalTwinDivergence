import shutil
import tempfile
import unittest
from pathlib import Path

from scripts.freeze_environment_support import SNAP, audit, table, verify


class EnvironmentSupportTests(unittest.TestCase):
    def test_replay(self):
        summary = verify()
        for rule, expected in [("original", (149, 37, 93, 21)),
                               ("OEM7_100_retain", (115, 9, 71, 5)),
                               ("OEM7_100_abstain", (93, 9, 57, 5))]:
            row = summary.loc[rule]
            self.assertEqual((row.accepted, row.false, row.distinct_accepted,
                              row.distinct_false), expected)
        flags = table(SNAP / "leave_one_out.csv").query("signal == 'OEM7'")
        self.assertTrue(flags.groupby("sequence").excluded.nunique().eq(1).all())
        self.assertEqual(set(flags[flags.excluded].sequence), {"building00", "building01"})

    def test_changed_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "snapshot"
            shutil.copytree(SNAP, folder)
            data = table(folder / "prefix.csv")
            data.loc[data.sequence == "building00", "OEM7"] = 0
            data.to_csv(folder / "prefix.csv", index=False)
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                verify(folder)
            with self.assertRaises(AssertionError):
                audit(folder)
