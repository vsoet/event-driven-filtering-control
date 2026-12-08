import unittest
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import LinearConstraint, minimize
from edfc.control import (CondensedMPC, HawkesForecast, analytic_hjb_curvature,
                          discrete_riccati_curvature, inventory_dp, solve_qp)


class ControlTests(unittest.TestCase):
    def test_active_mixed_bounds_independent(self):
        H=np.array([[3.,.4],[.4,2.]])
        f=np.array([-3.,-5.])
        C=np.array([[1.,0.],[0.,1.],[1.,1.]])
        l=np.array([-np.inf,-.5,-np.inf]); u=np.array([1.,2.,1.3])
        sol=solve_qp(H,f,C,l,u)
        ref=minimize(lambda x:.5*x@H@x+f@x,np.zeros(2),jac=lambda x:H@x+f,
                     constraints=[LinearConstraint(C,l,u)],method='SLSQP', options={'ftol':1e-13})
        self.assertTrue(sol.success and ref.success)
        np.testing.assert_allclose(sol.x,ref.x,atol=5e-8,rtol=0)
        self.assertLessEqual(sol.primal_inf,1e-8)
        self.assertLessEqual(sol.dual_inf,1e-8)

    def test_cap_fallback_and_no_false_success(self):
        sol=solve_qp([[1]],[-20],[[1],[1]],[2,-1],[3,1],max_iter=20)
        self.assertFalse(sol.success)
        model=CondensedMPC(np.eye(1),np.array([.5]),np.zeros(1),.1,np.zeros(1),1,1.)
        opts={"rho":1.2,"absolute_tol":1e-8,"max_iter":1}
        u, sol=model.first(np.array([1.]),np.zeros((2,1)),np.array([[-40.],[-40.],[-40.]]),opts)
        self.assertFalse(sol.success)
        self.assertEqual(u,0.)

    def test_riccati_against_ode(self):
        q,r,p=.5,.3,1.7
        ans=solve_ivp(lambda _,x:q-x*x/r,[0.,3.],np.array([p]),rtol=1e-11,atol=1e-12).y[0,-1]
        self.assertAlmostEqual(analytic_hjb_curvature(3,q,r,p),ans,places=10)
        self.assertLess(abs(discrete_riccati_curvature(.001,3000,q,r,p)-ans),.001)

    def test_linear_condensation_known_one_step(self):
        # Inventory 0.95 with a large positive desired trade hits exactly 1.
        model=CondensedMPC(np.eye(1),np.array([.25]),np.array([.5]),.1,np.array([1.]),1,1.)
        inc=np.zeros((1,1)); c=np.array([[0.],[-8.]])
        H,f,C,l,u,base=model.problem(np.array([.95]),inc,c)
        s=solve_qp(H,f,C,l,u)
        self.assertTrue(s.success)
        self.assertAlmostEqual(s.x[0],.2,places=7)
        best=0.5*s.x@H@s.x+f@s.x+base
        dp=inventory_dp(np.zeros(1),.95,1.,1.,.25,.5,.1,1.,grid_points=401,action_points=201)
        self.assertGreater(dp,best) # DP has no signed terminal stimulus.
        self.assertAlmostEqual(best,.5*.95**2+.1*.2**2+1-8,places=6)

    def test_forecast_matches_independent_augmented_ode(self):
        mu=np.array([.4,.8]); alpha=np.array([[.2,.35],[.5,.15]])
        beta=np.array([[1.4,1.1],[1.7,1.9]])
        init=np.array([[.1,.2],[.3,.4]])
        A=np.array([[0,1],[0,-.5]])
        J=np.array([[0.,0.],[.2,-.3]])
        dt=.35
        counts = HawkesForecast(mu,alpha,beta,dt).intervals(init,2)
        forces = HawkesForecast(mu,alpha,beta,dt,A,J).intervals(init,2)
        def field(t,v):
            z=v[:4].reshape(2,2)
            lam=mu+z.sum(axis=1)
            return np.r_[(-beta*z+alpha*lam).ravel(),lam,A@v[6:]+J@lam]
        z=init
        for k in range(2):
            out=solve_ivp(field,[0,dt],np.r_[z.ravel(),np.zeros(4)],rtol=1e-12,atol=1e-13).y[:,-1]
            z=out[:4].reshape(2,2)
            np.testing.assert_allclose(out[4:6],counts[k],atol=1e-11,rtol=0.)
            np.testing.assert_allclose(out[6:],forces[k],atol=1e-11,rtol=0.)


if __name__=="__main__":
    unittest.main()
