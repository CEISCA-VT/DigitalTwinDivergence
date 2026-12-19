import json
import unittest
import numpy as np
from scripts.consolidate_revision_evidence import interval, ROOT


class ConsolidationTests(unittest.TestCase):
    def test_paired_interval_constant_and_reproducible(self):
        self.assertEqual(interval([2,2,2])['lower_95'],2)
        self.assertEqual(interval([1,2,3]),interval([1,2,3]))
        self.assertRaises(ValueError,interval,[np.nan,1])

    def test_age_derivation(self):
        protocol=json.loads((ROOT/'configs/revision_primary_protocol.json').read_text())
        task=protocol['task']; d=task['declared_inputs']
        derived=(d['spatial_buffer_m']-d['position_tolerance_m'])/d['maximum_speed_mps']-.2-d['actuation_budget_s']
        self.assertAlmostEqual(derived,task['derived_age_s'])
        self.assertIsNone(task['application_event_acceptance_threshold'])
