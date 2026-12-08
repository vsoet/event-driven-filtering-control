"""Optional binding parity on actual condensed finance and rotor QP shapes."""
import unittest
import numpy as np

from edfc.control import CondensedMPC, solve_qp
from edfc.linear import discretize

try:
    import edfc_native
except ImportError:
    edfc_native = None


@unittest.skipIf(edfc_native is None, "C++ extension not built")
class NativeControlTests(unittest.TestCase):
    def test_condensed_finance_and_rotor_parity(self):
        dt=.2
        A=np.array([[0.,1.],[0.,-.8/1.1]])
        F,G,_=discretize(A,np.array([[0.],[1/1.1]]),np.zeros((2,1)),dt)
        finance=CondensedMPC(np.eye(1),np.array([dt]),np.array([.09]),.044,
                              np.array([1.5]),1.1,1.2)
        rotor=CondensedMPC(F,G.ravel(),dt*np.array([2.2,.35]),.044,np.array([3.,.7]),.65)
        rng=np.random.default_rng(5514)
        for track in (finance,rotor):
            n=len(track.state_weights)
            for k in range(24):
                L=1+k%10
                x0=np.array([(-1)**k*(.67+.52*(k%3)/2)]) if n==1 else rng.normal(size=n)
                d=np.zeros((L,n)) if n==1 else rng.normal(scale=.2,size=(L,n))
                c=np.zeros((L+1,n))
                if n==1: c[:-1,0]=rng.normal(scale=.6,size=L)
                H,f,C,l,u,_=track.problem(x0,d,c)
                py=solve_qp(H,f,C,l,u,rho=1.2,tol=1e-8,max_iter=1600)
                cpp=edfc_native.solve_qp(H,f,C,l,u,1.2,1e-8,1600)
                self.assertTrue(py.success and cpp[1])
                self.assertLessEqual(cpp[3],1e-8)
                self.assertLessEqual(cpp[4],1e-8)
                np.testing.assert_allclose(py.x,cpp[0],atol=4e-7,rtol=0)


if __name__=="__main__":
    unittest.main()
