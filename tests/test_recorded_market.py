from dataclasses import replace
import unittest

import numpy as np

from edfc.experiments import recorded_market as m


def make_tape():
    n=12
    times=np.array([100000000,100000000,600000000,1000000000,1200000000,1800000000,
                    2100000000,2400000000,3100000000,3500000000,4100000000,5000000000],dtype=np.int64)
    ask=10000+np.arange(n)*100
    bid=ask-100
    level=np.column_stack((ask,np.full(n,10),bid,np.full(n,10))).reshape(n,1,4)
    levels=np.repeat(level,5,axis=1)
    signs=np.array([0,1,-1,0,0,1,0,1,-1,0,0,0],dtype=np.int8)
    return m.Tape(times,np.where(signs==0,1,4),signs,levels,signs*10,{})


class ReplayTest(unittest.TestCase):
    def test_exact_timestamp(self):
        self.assertEqual(m.ns_exact("34200.004241176"),34200004241176)
        self.assertEqual(m.ns_exact("34200.00426064"),34200004260640)
        with self.assertRaises(ValueError):
            m.ns_exact("34200.1234567891")

    def test_rightmost_same_time_and_freshness(self):
        tape=make_tape()
        s=m.snapshots(tape,np.array([99999999,100000000,599999999,600000000]),m.NS//4)
        self.assertEqual(s.row.tolist(),[-1,1,1,2])
        self.assertEqual(s.ok.tolist(),[False,True,False,True])

    def test_noncausal_suffix_does_not_change_features(self):
        tape=make_tape()
        marks=np.arange(1,6)*m.NS
        cfg={"particles":64,"seed":17,"start_seconds":0,"clock_seconds":1}
        s=m.snapshots(tape,marks,2*m.NS);rates=np.array([[.2,.2],[1.3,1.]])
        ref,_=m.features(tape,s,cfg,rates,"python")
        edited=replace(tape,levels=tape.levels.copy(),sign=tape.sign.copy())
        suffix=edited.ns>3*m.NS
        edited.levels[suffix,:,0]+=1000
        edited.levels[suffix,:,2]+=1000
        edited.sign[suffix]*=-1
        x=m.snapshots(edited,marks,2*m.NS)
        out,_=m.features(edited,x,cfg,rates,"python")
        for k in ref:
            np.testing.assert_array_equal(ref[k][:3],out[k][:3])
        self.assertFalse(np.array_equal(ref["event_particle"][3:],out["event_particle"][3:]))

    def test_readout_fit_ignores_held_out_targets(self):
        rng=np.random.default_rng(17)
        x=rng.normal(size=(64,3)); y=rng.normal(size=(64,2))
        fit=np.arange(len(x))<32
        a=m.readout(x,y,fit,10.)
        y[~fit]+=999
        np.testing.assert_array_equal(a,m.readout(x,y,fit,10.))

    def test_paired_interval_zero(self):
        a=np.arange(32).reshape(16,2)-8
        out=m.paired_block_mae_delta(a,a,np.arange(16)*m.NS,4,100,17)
        self.assertEqual(out["paired_delta"],[0.,0.])
        self.assertEqual(out["conditional_percentile_95"],[[0.,0.],[0.,0.]])

    def test_unwind_cash_reconciliation_and_mark_latency(self):
        tape=make_tape()
        marks=np.arange(1,6)*m.NS
        s=m.snapshots(tape,marks,2*m.NS)
        f=m.snapshots(tape,marks+m.NS//4,2*m.NS)
        cfg={"commission_per_share_usd":.003,"extra_slippage_per_share_usd":.001,
             "inventory_penalty_usd_per_share2_second":.0005,"clock_seconds":1,
             "unwind_deadline_seconds":1,"unwind_spacing_seconds":2}
        out=m.unwind_replay(s,f,np.arange(4),None,cfg)
        self.assertEqual(out["filled"],2)
        self.assertEqual(out["unfilled_by_deadline"],0)
        self.assertAlmostEqual(out["inventory_penalized_cost_usd"],
                               out["crossing_plus_fees_usd_filled"]+out["mid_move_cost_usd_filled"]+
                               out["inventory_penalty_usd_filled"],13)
        unfillable=replace(f,ok=np.zeros(len(f.ok),dtype=bool))
        failure=m.unwind_replay(s,unfillable,np.arange(4),None,cfg)
        self.assertEqual(failure["unfilled_by_deadline"],2)
        self.assertIsNone(failure["inventory_penalized_cost_usd"])

    def test_native_reference_recursions(self):
        try:
            import edfc_native
        except ImportError:
            self.skipTest("optional native extension not built")
        tape=make_tape()
        marks=np.arange(1,6)*m.NS
        cfg={"particles":64,"seed":17,"start_seconds":0,"clock_seconds":1}
        s=m.snapshots(tape,marks,2*m.NS);rates=np.array([[.2,.2],[1.3,1.]])
        x,d=m.features(tape,s,cfg,rates,"native")
        y,_=m.features(tape,s,cfg,rates,"python")
        np.testing.assert_allclose(x["event_particle"],y["event_particle"],atol=2e-12,rtol=0.)
        self.assertGreater(d["step_counts"]["arrival"],0)
        self.assertGreater(d["step_counts"]["mark"],0)


if __name__=="__main__":
    unittest.main()
