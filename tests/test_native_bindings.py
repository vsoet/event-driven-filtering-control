"""Cross-language checks; skipped if the optional C++ extension is not built."""
import unittest

import numpy as np

try:
    import edfc_native as native
except ImportError:
    native = None

from edfc import control, hawkes, linear, particle


@unittest.skipIf(native is None, 'optional native extension not built')
class TestNative(unittest.TestCase):
    def test_exact_transition_and_guarded_joseph(self):
        rng=np.random.default_rng(112)
        for dt in (0., 1e-6, .013, 1., 800.):
            a=np.array([[-1.2,.4],[-.25,-.8]])
            b=rng.normal(size=2); s=rng.normal(size=(2,2))
            fp,gp,qp=linear.discretize(a,b[:,None],s,dt)
            fn,gn,qn=native.discretize2(a,b,s,dt)
            np.testing.assert_allclose(gn,gp[:,0],atol=3e-13,rtol=3e-13)
            np.testing.assert_allclose(fn,fp,atol=3e-13,rtol=3e-13)
            np.testing.assert_allclose(qn,qp,atol=3e-13,rtol=3e-13)
            x=rng.normal(size=2); p=np.eye(2); h=rng.normal(size=2); y=float(rng.normal())
            x.setflags(write=False); p.setflags(write=False)
            xp,pp=linear.predict(x,p,fp,gp,qp,np.array([.3]))
            mp,pp,lp=linear.update(xp,pp,h,.4,y)
            mn,pn,ln=native.kf_step2(x,p,fn,gn,qn,.3,h,.4,y)
            np.testing.assert_allclose(mn,mp,atol=3e-13,rtol=3e-13)
            np.testing.assert_allclose(pn,pp,atol=3e-13,rtol=3e-13)
            self.assertAlmostEqual(ln,lp,places=12)
            np.testing.assert_array_equal(p,np.eye(2))

    def test_array_contract_no_implicit_copy(self):
        a=np.eye(2); g=np.ones(2)
        with self.assertRaises(TypeError):
            native.discretize2(a.astype(np.float32),g,a,1.)
        with self.assertRaises(TypeError):
            native.discretize2(np.ones((2,4))[:,::2],g,a,1.)
        with self.assertRaises(ValueError):
            native.discretize2(a,np.ones(3),a,1.)
        raw=bytearray(8*4+1)
        unaligned=np.ndarray((2,2),dtype=np.float64,buffer=raw,offset=1)
        with self.assertRaisesRegex(ValueError,'aligned'):
            native.discretize2(unaligned,g,a,1.)

    def test_unequal_decay_and_arrival_likelihood(self):
        mu=np.array([.8,1.2]); al=np.array([[.1,.6],[.2,.3]]); be=np.array([[1.,2.],[3.,4.]])
        ref=hawkes.Hawkes(mu,al,be); model=native.Hawkes2(mu,al,be)
        z=np.array([[.2,.7],[.6,.3]])
        for t,m in [(0.,0),(.3,0),(8.44,1),(2.2,0)]:
            pre=ref.decay(z,t)
            za,v=model.arrival(z,t,m)
            expected=np.log(ref.intensity(pre)[m])-ref.integrated_total(z,t)
            np.testing.assert_allclose(za,ref.jump(pre,m),atol=1e-14,rtol=1e-14)
            np.testing.assert_allclose(model.decay(z,t),pre,atol=1e-14,rtol=1e-14)
            self.assertAlmostEqual(v,expected,places=12)
            np.testing.assert_allclose(model.mean_excitations(z,t),ref.mean_excitations(z,t),atol=1e-13,rtol=1e-13)
            np.testing.assert_allclose(model.intensity(pre),ref.intensity(pre),atol=1e-14,rtol=1e-14)
            np.testing.assert_allclose(model.jump(pre,m),za,atol=1e-14,rtol=1e-14)
            self.assertAlmostEqual(model.integrated_total(z,t),ref.integrated_total(z,t),places=13)
            z=za
        with self.assertRaises(ValueError):
            model.arrival(z,1.,2)
        with self.assertRaises(ValueError):
            native.Hawkes2(mu,be,be)

    def test_native_thinning_poisson_limit_and_replay(self):
        model=native.Hawkes2(np.array([2.,3.]),np.zeros((2,2)),np.ones((2,2)))
        z=np.zeros((2,2))
        ts,ms=model.simulate(1000.,452,z)
        replay=model.simulate(1000.,452,z)
        np.testing.assert_array_equal(ts,replay[0])
        np.testing.assert_array_equal(ms,replay[1])
        self.assertTrue(np.all(np.diff(ts)>0.) and ts[0]>0. and ts[-1]<1000.)
        wanted=np.array([2000.,3000.])
        np.testing.assert_array_less(np.abs(np.bincount(ms)-wanted),6*np.sqrt(wanted))
        with self.assertRaises(RuntimeError):
            model.simulate(1000.,452,z,1)

    def test_systematic_skips_zero_weights(self):
        w=np.array([0.,.2,0.,.5,.3])
        for uniform in (0.,.375,.9):
            cs=np.cumsum(w/w.sum()); cs[-1]=1.
            expected=np.searchsorted(cs,(np.arange(len(w))+uniform)/len(w),side='right')
            np.testing.assert_array_equal(native.systematic_resample(w,uniform),expected)
        with self.assertRaises(ValueError):
            native.systematic_resample(np.zeros(10),.5)

    def test_large_dynamic_range_normalization(self):
        scores=np.array([-np.inf,-5000.,-3.,-2.])
        obtained=native.normalize_log_weights(scores)
        expected=particle.normalize(scores)
        np.testing.assert_allclose(obtained[0],expected[0],atol=3e-15,rtol=0)
        self.assertAlmostEqual(obtained[1],expected[1],places=14)
        with self.assertRaises(ValueError):
            native.normalize_log_weights(np.full(12,-np.inf))

    def test_particle_step_paired_hidden_excitation_mode_draws(self):
        rng=np.random.default_rng(117)
        modes=rng.integers(2,size=24)
        states=rng.normal(size=(24,2))
        lw=np.full(24,-np.log(24))
        xdraw=rng.normal(scale=.04,size=(24,2))
        phi=np.diag([.8,.9]);drift=np.array([.2,-.3]);h=np.array([1.,-.1])
        mu=np.array([.8,1.2]); al=np.array([[.1,.6],[.2,.3]]); be=np.array([[1.,2.],[3.,4.]])
        ref=[hawkes.Hawkes(mu, al*s, be) for s in (.6,1.)]
        cpp=[native.Hawkes2(mu, al*s, be) for s in (.6,1.)]
        z=np.array([[.2,.7],[.6,.3]])
        dt=.7
        modes=modes.astype(np.int64)
        for mark in (None,.25):
            args=() if mark is None else (h,.13,mark)
            if mark is None:
                d_p=np.array([-a.integrated_total(z*s,dt) for a,s in zip(ref,(.6,1.),strict=True)])
                d_n=np.array([-a.integrated_total(z*s,dt) for a,s in zip(cpp,(.6,1.),strict=True)])
            else:
                d_p=np.array([np.log(a.intensity(a.decay(z*s,dt))[1])-a.integrated_total(z*s,dt) for a,s in zip(ref,(.6,1.),strict=True)])
                d_n=np.array([a.arrival(z*s,dt,1)[1] for a,s in zip(cpp,(.6,1.),strict=True)])
            xn,ln,wn,essn,mn,vn,pn=native.particle_step2(states,lw,xdraw,modes,d_n,phi,drift,*args)
            xp=states@phi.T+drift+xdraw
            lp=lw+d_p[modes]
            if mark is not None:
                lp-=.5*(mark-xp@h)**2/.13
            wp,essp=particle.normalize(lp)
            mp,vp=particle.moments(xp,wp)
            np.testing.assert_allclose(xn,xp,atol=2e-15,rtol=0)
            np.testing.assert_allclose(ln,lp,atol=8e-15,rtol=0)
            np.testing.assert_allclose(wn,wp,atol=2e-15,rtol=0)
            np.testing.assert_allclose(mn,mp,atol=2e-15,rtol=0)
            np.testing.assert_allclose(vn,vp,atol=2e-15,rtol=0)
            np.testing.assert_allclose(pn,np.bincount(modes,weights=wp),atol=2e-15,rtol=0)
            self.assertAlmostEqual(essn,essp,places=12)
            states,lw=xn,np.log(wn)

    def test_nonbox_qp_bounds_and_forced_failure(self):
        h=np.array([[2.,.2],[.2,1.]])
        f=np.array([-3.,-2.])
        c=np.array([[1.,0.],[0.,1.],[1.,1.]])
        lo=np.array([-.5,-.5,-np.inf]); hi=np.array([1.,1.,.8])
        n=native.solve_qp(h,f,c,lo,hi)
        p=control.solve_qp(h,f,c,lo,hi)
        self.assertTrue(n[1] and p[1])
        self.assertLessEqual(max(n[3:]),1e-8)
        np.testing.assert_allclose(n[0],p[0],atol=2e-9,rtol=2e-9)
        self.assertFalse(native.solve_qp(h,f,c,lo,hi,max_iter=1)[1])
        with self.assertRaises(ValueError):
            native.solve_qp(-h,f,c,lo,hi)
