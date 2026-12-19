import unittest

import numpy as np

from DigitalTwin.analysis import revision_shared_link as link
from tests.test_revision_application_timing import synthetic


class SharedLinkTests(unittest.TestCase):
    def test_policy_is_reference_independent(self):
        a = synthetic()
        before = link.wants_packet(a, 304, 300, "error_trigger")
        a["gt_east_m"] += 10000
        self.assertEqual(before, link.wants_packet(a, 304, 300, "error_trigger"))

    def test_error_trigger_matches_actual_held_receiver(self):
        a = synthetic()
        self.assertTrue(link.wants_packet(a, 302, 300, "error_trigger"))

    def test_clean_link_respects_processing_and_packet_order(self):
        a = synthetic()
        outcomes = link.simulate([a, a], "fixed_10hz", 42, False)
        for result in outcomes:
            idx = result["indices"]
            self.assertEqual(idx[0], -1)
            self.assertTrue(np.all(idx[1:] <= np.arange(1, len(idx)) - 1))
            self.assertTrue(np.all(np.diff(idx) >= 0))

    def test_congestion_loss_and_transmission_accounting(self):
        a = synthetic()
        outcomes = link.simulate([a, a], "fixed_10hz", 42, True)
        self.assertGreater(sum(x["dropped_packets"] for x in outcomes), 0)
        self.assertEqual(outcomes[0]["transmissions"], len(a["time_s"]) - 301)


if __name__ == "__main__":
    unittest.main()
