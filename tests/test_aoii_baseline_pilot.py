import unittest
import numpy as np
import pandas as pd

from scripts.aoii_baseline_pilot import native_request, network_draw, simulate, select


class AoIIPilotTests(unittest.TestCase):
    def test_native_threshold_matches_enumerated_binary_state_machine(self):
        # Exhaustive binary paths, deterministic two-slot service, held estimate.
        # Independent reference: last agreement time, not incrementing a counter.
        for mask in range(256):
            x=[(mask>>i)&1 for i in range(8)]
            for threshold in (0,1,3):
                receiver=x[0]; pending=None; ready=0; age=0; agreement=0
                for i in range(8):
                    if pending is not None and i==ready:
                        receiver=pending; pending=None
                    age=0 if x[i]==receiver else age+1
                    if x[i]==receiver: agreement=i
                    busy=pending is not None
                    actual=native_request(age,threshold,busy)
                    expected=not busy and i-agreement>=threshold
                    self.assertEqual(actual,expected)
                    if actual: pending=x[i]; ready=i+2

    def data(self,n=650):
        t=np.arange(n)/10
        xy=np.column_stack((np.sin(t),np.cos(t)))
        v=np.column_stack((np.cos(t),-np.sin(t)))
        bounds=np.array([[-15.,-5.,5.,15.,25.]]*2)
        return t,xy,v,bounds

    def test_exact_attempt_budget_all_policies_and_loads(self):
        t,xy,v,b=self.data()
        draw=network_draw(len(t),42)
        for budget in (2,5):
            counts=[]
            for load in (0.,.85):
                for kind,threshold in ((0,0),(1,.5),(2,3)):
                    sent,arr,forced,requested=simulate(t,xy,v,b,budget,kind,threshold,load,*draw)
                    counts.append(len(sent)-300)
                    self.assertTrue(np.all(arr[np.isfinite(arr)]>=t[np.isfinite(arr)]+.1))
                    for start in range(300,len(t)-9,10):
                        self.assertEqual(((sent>=start)&(sent<start+10)).sum(),budget)
            self.assertEqual(len(set(counts)),1)

    def test_future_source_changes_cannot_change_earlier_sends(self):
        t,xy,v,b=self.data(); draw=network_draw(len(t),1042)
        for kind in (0,1,2):
            sent=simulate(t,xy,v,b,2,kind,1,.85,*draw)[0]
            changed=xy.copy(); changed[450:]+=100
            other=simulate(t,changed,v,b,2,kind,1,.85,*draw)[0]
            np.testing.assert_array_equal(sent[sent<450],other[other<450])

    def test_selector_rejects_outer_rows(self):
        with self.assertRaises(AssertionError):
            select(pd.DataFrame(dict(role=['outer_test'],outer=['x'],sequence=['x'])),'aoii',[])

    def test_periodic_fifo_matches_existing_simulator(self):
        from DigitalTwin.analysis import revision_shared_link as link
        t,xy,v,b=self.data()
        a={'time_s':t,'estimate_east_m':xy[:,0],'estimate_north_m':xy[:,1],
           'estimate_heading_rad':np.zeros(len(t))}
        for load in (0.,.85):
            sent,arr,_,_=simulate(t,xy,v,b,5,0,0.,load,*network_draw(len(t),42))
            # Compare after common prefix; the reference has fixed 5Hz prefix,
            # so make its prefix 10Hz through the public scheduling function.
            from unittest.mock import patch
            original=link.wants_packet
            def wants(a,index,last,policy,**kw):
                return True if index<300 else original(a,index,last,policy,**kw)
            with patch.object(link,'wants_packet',wants):
                ref=link.simulate([a],'fixed_5hz',42,config=dict(processing_s=.1,
                    background_mean=load,background_amplitude=.2,common_channel=True))[0]
            q=t[(t>=30)&(t<t[-1]-.2)]
            actual=[]
            for time in q:
                available=sent[arr[sent]<=time+1e-12]
                actual.append(max(available) if len(available) else -1)
            idx=np.searchsorted(ref['arrival_times_s'],q+1e-12,side='right')-1
            expected=ref['arrival_source_indices'][np.maximum(idx,0)]
            np.testing.assert_array_equal(actual,expected)


if __name__=='__main__': unittest.main()
