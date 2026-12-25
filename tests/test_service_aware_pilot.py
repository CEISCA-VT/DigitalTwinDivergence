import unittest

import numpy as np
import pandas as pd

from scripts.service_aware_pilot import schedule, select, score
from scripts.compare_frozen_task_methods import evaluate, replay


class ServiceAwareTests(unittest.TestCase):
    def arrays(self):
        t = np.arange(553)/10
        return dict(time_s=t, estimate_east_m=t*.2, estimate_north_m=np.sin(t),
            estimate_heading_rad=np.zeros(len(t)), corrected_v_mps=np.full(len(t), .2),
            gt_east_m=t*.2, gt_north_m=np.sin(t), gt_heading_rad=np.zeros(len(t)))

    def test_exact_budget_every_frame_and_partial_tail(self):
        a = self.arrays()
        boundaries = np.array([[5., 10.], [0., 1.]])
        for method in ('periodic', 'error', 'service'):
            c = dict(method=method, horizon=.9, threshold=.5, heartbeat=.7)
            for budget in (2, 5):
                sent, _, _ = schedule(a, boundaries, budget, c, 50)
                self.assertEqual(len(sent)-300, len(np.arange(300, len(a['time_s']), 10//budget)))
                for start in range(300, 550, 10):
                    self.assertEqual(((sent >= start) & (sent < start+10)).sum(), budget)
                self.assertTrue(np.all(np.diff(sent) > 0))

    def test_no_future_or_reference_dependence(self):
        a = self.arrays()
        b = {k: v.copy() for k, v in a.items()}
        for key in b:
            if key.startswith('gt_'):
                b[key][:] = 99999
            elif key != 'time_s':
                b[key][411:] += 1234
        boundaries = np.array([[5., 10.], [0., 1.]])
        for method in ('error', 'service'):
            c = dict(method=method, horizon=.9, threshold=.5, heartbeat=.7)
            x = schedule(a, boundaries, 2, c, 200)[0]
            y = schedule(b, boundaries, 2, c, 200)[0]
            np.testing.assert_array_equal(x[x <= 410], y[y <= 410])

    def test_periodic_replay_equivalence(self):
        a = self.arrays()
        sent = schedule(a, np.zeros((2, 2)), 5, dict(method='periodic'), 50)[0]
        q = replay.query_clock(a['time_s'], 'asynchronous')
        cursor = np.searchsorted(replay.ns(a['time_s'][sent])+150000000, replay.ns(q), side='right')-1
        ids = sent[cursor]
        xy = np.column_stack([a['estimate_east_m'][ids], a['estimate_north_m'][ids]])
        age = (replay.ns(q)-replay.ns(a['time_s'][ids]))/1e9
        expected = evaluate(a, q, xy, age, cursor >= 0, 'buffered_alert')
        actual = score(a, sent, 50)
        for key in expected:
            self.assertEqual(expected[key], actual[key], key)

    def test_selector_rejects_test_labels_and_guardrail_violations(self):
        rows = []
        for i in range(9):
            for candidate, method, failure, warning in [('periodic', 'periodic', .3, .1),
                    ('error', 'error', .2, .11), ('service', 'service', .2, .09)]:
                rows.append(dict(sequence=str(i), candidate=candidate, method=method,
                    role='qualification_train', entry_failure_fraction=failure, unnecessary_rate=warning))
        dev = pd.DataFrame(rows)
        self.assertIsNone(select(dev, 'error', ['error']))
        self.assertEqual(select(dev, 'service', ['service']), 'service')
        dev.loc[0, 'role'] = 'outer_test'
        with self.assertRaises(ValueError):
            select(dev, 'service', ['service'])


if __name__ == '__main__':
    unittest.main()
