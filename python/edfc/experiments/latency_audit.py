"""Paired CPU audit of the native two-channel, 2D/1-input research kernels.

Run from repo root with PYTHONPATH=python:<cmake build> and BLAS limited
to one thread. Timed calls include the Python APIs and returned arrays.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import scipy
from scipy.linalg import expm

import edfc_native as native
from edfc.control import solve_qp
from edfc.hawkes import Hawkes
from edfc.linear import discretize, predict, update


A = np.array([[-.4, .7],[-.1, -.8]])
B = np.array([.3,1.])
SIGMA = np.array([[.15,.06], [.03,.1]])
MU = np.array([.8,.6])
ALPHA = np.array([[.12,.18],[.15,.14]])
BETA = np.array([[1.1,1.5],[.9,1.7]])
H = np.array([[1.,.12],[.1,1.]])
R = np.array([.3,.2])
P = np.array([[.6,.1],[.1,.4]])
QP_H = np.ascontiguousarray(np.eye(5)*1.4 + .15)
QP_C = np.ascontiguousarray(np.r_[np.eye(5), .1*np.tril(np.ones((5,5)))])
LO = np.r_[np.full(5,-.65),np.full(5,-.1)]
HI = -LO
F = np.array([-.8,.2,.1,-.6,.3])
TOL = 1e-8


def functions():
    py_model, cpp_model = Hawkes(MU, ALPHA, BETA), native.Hawkes2(MU, ALPHA, BETA)

    def ref_arrival(z, dt, channel):
        pre = py_model.decay(z, dt)
        score = np.log(py_model.intensity(pre)[channel]) - py_model.integrated_total(z, dt)
        return py_model.jump(pre, channel), score

    def ref_kf(mean,cov,phi,g,q,u,h,r,y):
        a,b=predict(mean,cov,phi,g[:,None],q,np.array([u]))
        return update(a,b,h,r,y)

    def ref_dt(dt):
        phi,g,q=discretize(A,B[:,None],SIGMA,dt)
        return phi,g[:,0],q

    def cpp_dt(dt):
        return native.discretize2(A,B,SIGMA,dt)

    def ref_systematic(w,offset):
        cs=np.cumsum(w/w.sum())
        cs[-1]=1.
        return np.searchsorted(cs,(np.arange(len(w))+offset)/len(w),side='right')

    def action(ref, dt, m, z, channel, y):
        trans, est, arrive, solver = (
            (ref_dt, ref_kf, ref_arrival, solve_qp) if ref else
            (cpp_dt, native.kf_step2, cpp_model.arrival, native.solve_qp)
        )
        phi,g,q=trans(dt)
        p,c,ll=est(m,P,phi,g,q,.2,H[channel],float(R[channel]),y)
        excite, event_ll=arrive(z,dt,channel)
        # Both paths use identical small dense QP assembly and tolerances.
        gradient=F + .10*p[0] + .03*excite[0].sum()
        x,ok,it,pr,d=solver(QP_H,gradient,QP_C,LO,HI,tol=TOL)
        if not ok:
            raise RuntimeError(f"paired native audit: solver did not converge ({pr}, {d})")
        return np.r_[p,c.ravel(),ll,excite.ravel(),event_ll,x[0]],it

    return dict(
        transition=(ref_dt,cpp_dt),
        arrival=(ref_arrival,cpp_model.arrival),
        kalman=(ref_kf,native.kf_step2),
        resample=(ref_systematic,native.systematic_resample),
        qp=(solve_qp,native.solve_qp),
        event_to_action=(lambda *args: action(True,*args), lambda *args: action(False,*args)),
    )


def sample_workload(n=64):
    rng=np.random.default_rng(71004)
    m=np.zeros(2)
    phi,g,q=native.discretize2(A,B,SIGMA,.11)
    z=np.array([[.1,.2],[.3,.4]])
    samples={k:[] for k in ('transition','arrival','kalman','resample','qp','event_to_action')}
    for i in range(n):
        dt=float(rng.uniform(.005,.8)); obs=float(rng.normal())
        c=i%2
        samples['transition'].append((dt,))
        samples['arrival'].append((z+dt,dt,c))
        samples['kalman'].append((m+.1*obs,P,phi,g,q,.2,H[c],float(R[c]),obs))
        samples['resample'].append((rng.uniform(.001,1.,128), float(rng.random())))
        samples['qp'].append((QP_H,F+obs*.1,QP_C,LO,HI))
        samples['event_to_action'].append((dt,m+.1*obs,z,c,obs))
    return samples


def diff_nested(a,b):
    if isinstance(a,(tuple,list)):
        return max(diff_nested(x,y) for x,y in zip(a,b,strict=True))
    if isinstance(a,(bool,np.bool_)):
        if bool(a)!=bool(b):
            raise AssertionError('success-status parity failure')
        return 0.
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))


def parity(outputs,cpp_outputs,label):
    if label=='qp':
        if not outputs[1] or not cpp_outputs[1]:
            raise AssertionError('QP did not converge')
        # A residual or iteration count can differ without changing the answer.
        assert max(outputs[3:])<=TOL and max(cpp_outputs[3:])<=TOL
        return diff_nested(outputs[0],cpp_outputs[0])
    if label=='event_to_action':
        return diff_nested(outputs[0],cpp_outputs[0])
    return diff_nested(outputs,cpp_outputs)


def distribution(values):
    a=np.asarray(values,dtype=float)/1000.
    return {
        'calls':len(a),'p50_us':float(np.quantile(a,.5)),
        'p95_us':float(np.quantile(a,.95)),'p99_us':float(np.quantile(a,.99)),
        'max_us':float(a.max()),'calls_above_1ms':int(np.count_nonzero(a>1000)),
    }


def measure(n=64,repeats=5):
    rows=functions()
    samples=sample_workload(n)
    result={}
    for label,(ref,cpp) in rows.items():
        timing={}
        worst=max(parity(ref(*x),cpp(*x),label) for x in samples[label])
        assert worst < 5e-8,(label,worst)
        ns=[[],[]]
        for run in range(repeats):
            for k in (range(2) if run%2==0 else range(1,-1,-1)):
                f=(ref,cpp)[k]
                for s in samples[label]:
                    t=perf_counter_ns()
                    f(*s)
                    ns[k].append(perf_counter_ns()-t)
        for k,name in enumerate(('python','native')):
            timing[name]=distribution(ns[k])
        result[label]={'max_abs_parity_error':worst,**timing,
                       'median_speedup':timing['python']['p50_us']/timing['native']['p50_us']}
    return result


def cold_event_action():
    # A separate fresh interpreter per backend; imports and setup are outside timer.
    import subprocess
    obs=[]
    for backend in ('python','native'):
        code=(
            'from edfc.experiments.latency_audit import functions; '
            'from time import perf_counter_ns; import numpy as np; '
            f'f=functions()["event_to_action"][{int(backend=="native")}]; '
            'args=(.1,np.zeros(2),np.ones((2,2))*.2,0,.3); '
            't=perf_counter_ns();f(*args);print(perf_counter_ns()-t)'
        )
        samples=[int(subprocess.check_output([sys.executable,'-c',code])) for _ in range(3)]
        obs.append((backend,distribution(samples)))
    return dict(obs)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('results/native/latency.json'))
    p.add_argument('--cases',type=int,default=64)
    p.add_argument('--repeats',type=int,default=5)
    args=p.parse_args()
    if min(args.cases,args.repeats)<1:
        p.error('cases and repeats must both be positive')
    cpu=platform.processor()
    if Path('/proc/cpuinfo').exists():
        cpu=next(line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name'))
    result=dict(
        cases=args.cases,repeats=args.repeats,platform=platform.platform(),cpu=cpu,
        python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
        native=getattr(native,'build_config','C++17, Eigen, pybind11'),
        cold_first_event_to_action=cold_event_action(),warm=measure(args.cases,args.repeats),
        scope='2-state, scalar-input, scalar-observation, two Hawkes channels, 5-input dense QP; no deadline guarantee',
    )
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
