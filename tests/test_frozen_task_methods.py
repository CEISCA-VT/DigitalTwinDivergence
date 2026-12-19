import unittest
import numpy as np
from scipy.sparse import csc_matrix
from scripts.compare_frozen_task_methods import evaluate, greedy_actions
from tests import test_task_screening_planning as fixtures
from DigitalTwin.analysis import revision_application_timing as replay


class FrozenTaskMethodsTests(unittest.TestCase):
    def test_always_on_warning_fails(self):
        a=fixtures.TaskPlanningTests().arrays(); q=replay.query_clock(a['time_s'],'asynchronous')
        result=evaluate(a,q,np.full((len(q),2),100.),q*0,np.ones(len(q),bool),'direct_position')
        self.assertFalse(result['qualified'])
        self.assertGreater(result['outside_buffer'],0)

    def test_missing_evidence_fails(self):
        a=fixtures.TaskPlanningTests().arrays(); q=replay.query_clock(a['time_s'],'asynchronous')
        pose=replay.reference_pose(a,q); valid=np.ones(len(q),bool); valid[0]=False
        self.assertFalse(evaluate(a,q,pose,q*0,valid,'buffered_alert')['qualified'])

    def test_greedy_preserves_constraints_and_reduces_cost(self):
        matrix=csc_matrix([[0,1,1,1,0,1,1,1]])
        result=greedy_actions(np.tile([1,2,5,10],(2,1)),matrix,np.array([1]),
            np.array([np.inf]),np.ones((2,4),bool),3)
        np.testing.assert_array_equal(result,[0,1])


if __name__=='__main__':
    unittest.main()
