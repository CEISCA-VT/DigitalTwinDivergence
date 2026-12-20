import shutil
import tempfile
import unittest
from pathlib import Path
from scripts.freeze_final_revision_checks import SNAPSHOT,verify,audit_tables


class FinalChecksTests(unittest.TestCase):
    def test_snapshot_passes_without_raw_trajectories(self):
        verify(SNAPSHOT)

    def test_corrupt_output_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)/'snapshot'; shutil.copytree(SNAPSHOT,folder)
            path=folder/'warning_summary.csv'; path.write_bytes(path.read_bytes()+b'broken')
            with self.assertRaisesRegex(ValueError,'Hash mismatch'): verify(folder)

    def test_aggregate_edit_is_rejected_independently_of_hashes(self):
        import pandas as pd
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)/'snapshot'; shutil.copytree(SNAPSHOT,folder)
            path=folder/'warning_summary.csv'; frame=pd.read_csv(path)
            frame.loc[0,'passes']+=1; frame.to_csv(path,index=False)
            with self.assertRaises(AssertionError): audit_tables(folder)


if __name__=='__main__': unittest.main()
