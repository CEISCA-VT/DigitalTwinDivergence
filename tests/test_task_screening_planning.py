import unittest
import numpy as np
import pandas as pd
from itertools import product
from scripts.task_screening_planning import planning, predict, task_counts
from DigitalTwin.analysis import revision_application_timing as replay


class TaskPlanningTests(unittest.TestCase):
    def arrays(self):
        t=np.arange(1000)/10
        return dict(time_s=t,gt_east_m=t*.1,gt_north_m=t*0,gt_heading_rad=t*0,
                    estimate_east_m=t*.1,estimate_north_m=t*0,estimate_heading_rad=t*0)

    def test_planner_witness_passes_task(self):
        a=self.arrays()
        actions,info=planning([a,a,a],'buffered_alert')
        self.assertIsNotNone(actions)
        self.assertTrue(info['replay_pass'])
        self.assertEqual(info['status'],'optimal')

    def test_impossible_source_is_not_given_schedule(self):
        a=self.arrays(); a['estimate_east_m']=a['estimate_east_m']+100
        actions,info=planning([a,a,a],'buffered_alert')
        self.assertIsNone(actions)
        self.assertIn('infeasible',info['status'])

    def test_always_on_warning_fails(self):
        a=self.arrays(); q=replay.query_clock(a['time_s'],'asynchronous')
        pose=np.column_stack([q*0+100,q*0+100,q*0])
        counts=task_counts(a,q,pose,q*0,np.ones(len(q),bool),'direct_position')
        self.assertEqual(counts['qualified'],0)
        self.assertGreater(counts['outside_buffer'],0)

    def test_surface_uses_each_recording_once(self):
        fit=pd.DataFrame(dict(rate_hz=[1,1],delay_ms=[50,50],qualified=[0,1]))
        query=pd.DataFrame(dict(rate_hz=[1],delay_ms=[50]))
        np.testing.assert_allclose(predict(fit,query,'surface'),[.5])

    def test_milp_matches_exhaustive_short_schedule_search(self):
        a=self.arrays()
        a={k:v[:420].copy() for k,v in a.items()}
        a['gt_east_m']=a['time_s']*.15
        a['estimate_east_m']=a['gt_east_m'].copy()
        actions,info=planning([a,a,a],'buffered_alert')
        q=replay.query_clock(a['time_s'],'asynchronous')
        feasible=[]
        for choices in product((1,2,5,10),repeat=2):
            sent=np.r_[np.arange(300),np.arange(300,400,10//choices[0]),np.arange(400,420,10//choices[1])]
            cursor=np.searchsorted(a['time_s'][sent]+.15,q,side='right')-1
            ids=sent[np.maximum(cursor,0)]
            pose=np.column_stack([a[k][ids] for k in ('estimate_east_m','estimate_north_m','estimate_heading_rad')])
            result=task_counts(a,q,pose,q-a['time_s'][ids],cursor>=0,'buffered_alert')
            if result['qualified']: feasible.append(len(sent)-300)
        self.assertTrue(feasible)
        self.assertEqual(info['transmissions'],min(feasible))
