"""Causality, finite-hypothesis likelihood, solver parity and HJB audit."""
import unittest
import numpy as np
from scipy.integrate import solve_ivp

from edfc.control import CondensedMPC, solve_qp
from edfc.stress_model import BatchMPC, HiddenSwitch, linear_cost_hjb, max_drawdown
from edfc.experiments.stress_control import tail


class StressTests(unittest.TestCase):
    def test_exact_likelihood_first_regime_informative_no_event_gap(self):
        dt=.2
        h=HiddenSwitch([1.],[[.25]],[[1.]],dt,[1],.5,[.25,.85])
        m=h.maps(np.zeros((1,1)),np.ones((1,1)))
        times=np.array([.25]); ch=np.zeros(len(times),int)
        w,p,_=h.causal_windows(times,ch,3,2,m)
        self.assertEqual(p[0],0.)
        self.assertAlmostEqual(p[1],.5)
        # Event occurs after one possible switch, but before excitation differs.
        # Only the subsequent silence is informative at the next decision.
        d=.4-.25
        logodds=-(.85-.25)*(-np.expm1(-d))
        self.assertAlmostEqual(p[2],1/(1+np.exp(-logodds)),places=14)
        self.assertEqual(w[0].shape,(2,2))

    def test_future_arrivals_cannot_change_past_actions_forecasts(self):
        h=HiddenSwitch([.6,.7],[[.3,.2],[.15,.3]],[[1.,1.3],[1.5,1.1]],.2,
                          [1,3],.45,[.25,.85])
        data=[.08,.38,.54,.81]
        m=h.maps(np.eye(2)*(-.4),np.eye(2))
        a,pa,_=h.causal_windows(np.asarray(data),np.array([0,1,1,0]),5,3,m)
        b,pb,_=h.causal_windows(np.asarray(data[:2]),np.array([0,1]),5,3,m)
        for ka,kb in zip(a[:3],b[:3]):np.testing.assert_array_equal(ka,kb)
        np.testing.assert_array_equal(pa[:3],pb[:3])
        self.assertFalse(np.allclose(a[3],b[3]))
        np.testing.assert_allclose(h.radius,[.25,.85],atol=1e-14,rtol=0.)

    def test_conditioning_uses_same_prior_at_origin(self):
        h=HiddenSwitch([1.],[[.25]],[[1.]],.2,[1,3],.6,[.25,.85])
        m=h.maps(np.zeros((1,1)),np.ones((1,1)))
        a,*_=h.causal_windows(np.array([]),np.array([],int),5,3,m)
        b=h.nominal_windows(5,3,m)
        np.testing.assert_allclose(a[0],b[0],rtol=0,atol=1e-14)

    def test_batch_condensation_matches_serial_with_active_caps(self):
        opts={"rho":1.2,"absolute_tol":1e-8,"max_iter":1600}
        a=np.eye(1); b=np.array([.2]); w=np.array([.1]); pw=np.array([1.5])
        L=6; n=12
        m=BatchMPC(a,b,w,.045,pw,1.1,1.2,L,opts)
        old=CondensedMPC(a,b,w,.045,pw,1.1,1.2)
        x=np.linspace(-1.2,1.2,n)[:,None]; inc=np.zeros((n,L,1)); rng=np.random.default_rng(31214)
        c=rng.normal(scale=.4,size=(n,L+1,1))
        first,ok,prim,dual=m.solve(x,inc,c)
        expected=np.array([old.first(state,u,q,opts)[0] for state,u,q in zip(x,inc,c)])
        self.assertTrue(ok.all())
        np.testing.assert_allclose(first,expected,rtol=0,atol=2e-7)
        self.assertLessEqual(max(prim),1e-8); self.assertLessEqual(max(dual),1e-8)
        self.assertTrue(np.all(abs(x[:,0]+.2*first)<=1.2+1e-14))

    def test_affine_hjb_control_vs_independent_backward_ode(self):
        t,a,b,pt,c,q=2.,.45,.22,1.5,.4,-.3
        def field(t,state):
            P,s=state
            return (a-P*P/b,c/2-P*s/b)
        P,s=solve_ivp(field,[0,t],[pt,0.],rtol=1e-12,atol=1e-13).y[:,-1]
        self.assertAlmostEqual(linear_cost_hjb(q,t,a,b,pt,c),-(P*q+s)/b,places=11)

    def test_tail_and_drawdown_definitions(self):
        x=np.arange(1000.)
        self.assertEqual(tail(x,10),994.5)
        self.assertEqual(max_drawdown([0,3,1,6,-4,1]),10)
        np.testing.assert_array_equal(max_drawdown([[0,3,2],[0,-2,-1]]),[1,2])


if __name__=="__main__":
    unittest.main()
