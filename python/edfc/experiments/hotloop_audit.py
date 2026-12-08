"""Run isolated steady_clock and matching pybind dispatch latency audits."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
from scipy.optimize import minimize
import edfc_hotloop


def stats(us: np.ndarray) -> dict:
    count = int(np.count_nonzero(us > 15.))
    return dict(count=len(us), p50_us=float(np.quantile(us, .50)),
                p95_us=float(np.quantile(us, .95)), p99_us=float(np.quantile(us, .99)),
                max_us=float(us.max()), over_15us=count,
                target_all_under_or_equal_15us=count == 0,
                strict_target_all_below_15us=bool(us.max() < 15.))


def independent_parity(n: int, horizon: int) -> dict:
    """Check direct NumPy Joseph propagation and an independent L-BFGS-B QP."""
    k=edfc_hotloop.Kernel(n,horizon,120)
    H,F,Rmap,mu,alpha,beta,bound=k.diagnostic_constants()
    # No use of the native solver's factorization or warm state in the oracle.
    mean=np.zeros(n)
    cov=.4*np.eye(n)
    z=np.zeros((2,2))
    applied_last=0.
    e_mean=e_cov=e_z=e_action=e_gradient=e_plan=e_transition=0.
    checkpoints=0
    for i in range(120):
        dt,c,mark,burst,phi,g,q,row=k.diagnostic_event(i)
        j=np.arange(n,dtype=float)
        drift=-.45-.14*j
        exp=np.exp(drift*dt)
        g_ref=np.expm1(drift*dt)/drift/(1.+.45*j)
        q_ref=(.13+.04*j)**2*np.expm1(2.*drift*dt)/(2.*drift)
        e_transition=max(e_transition,*[float(np.max(np.abs(a-b)))
                         for a,b in ((exp,phi),(g_ref,g),(q_ref,q))])
        want_mean=exp*mean+g_ref*applied_last
        want_cov=exp[:,None]*cov*exp[None,:]+np.diag(q_ref)
        r=.09+.02*c
        gain=want_cov@row/(row@want_cov@row+r)
        mean=want_mean+gain*(mark-row@want_mean)
        U=np.eye(n)-np.outer(gain,row)
        cov=U@want_cov@U.T+r*np.outer(gain,gain)
        z=z*np.exp(-beta*dt)
        z[:,c]+=alpha[:,c]
        f=F@mean + Rmap@z.ravel(order="C")

        action,_,ok=k.step(i)
        if not ok:
            raise AssertionError("native setup replay QP failed")
        nmean,ncov,nz,x,gradient=k.diagnostic_state()
        e_mean=max(e_mean,float(np.max(np.abs(nmean-mean))))
        e_cov=max(e_cov,float(np.max(np.abs(ncov-cov))))
        e_z=max(e_z,float(np.max(np.abs(nz-z))))
        e_gradient=max(e_gradient,float(np.max(np.abs(gradient-f))))
        if i%11==0 or burst:
            out=minimize(lambda p:(.5*p@H@p+f@p,H@p+f), np.zeros(horizon),jac=True,
                         bounds=[(-bound,bound)]*horizon,method="L-BFGS-B",
                         options={"ftol":1e-15,"gtol":1e-10,"maxiter":1000})
            independent_residual=np.max(np.abs(out.x-np.clip(out.x-(H@out.x+f),-bound,bound)))
            if not out.success or independent_residual>1e-6:
                raise AssertionError(f"independent box-QP audit failed: {out.message}")
            e_plan=max(e_plan,float(np.max(np.abs(out.x-x))))
            e_action=max(e_action,abs(out.x[0]-action))
            checkpoints+=1
        applied_last=action
    if max(e_mean,e_cov,e_z,e_gradient,e_transition)>2e-11 or max(e_plan,e_action)>5e-6:
        raise AssertionError((n,horizon,e_mean,e_cov,e_z,e_gradient,e_plan,e_action))
    return {"checked_filter_events":120,"checked_qps":checkpoints,
            "max_mean_error":e_mean,"max_cov_error":e_cov,"max_excitation_error":e_z,
            "max_gradient_error":e_gradient,"max_transition_error":e_transition,
            "max_plan_error":e_plan,"max_action_error":e_action}


def audit(binary: Path, samples: int, cpu: str) -> dict:
    allowed = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    pinned = None
    if cpu != "none":
        if not allowed:
            if cpu != "auto":
                raise RuntimeError("CPU affinity is unavailable")
        else:
            pinned = allowed[-1] if cpu == "auto" else int(cpu)
            if pinned not in allowed:
                raise ValueError(f"CPU {pinned} is outside process affinity")
            os.sched_setaffinity(0, [pinned])
    try:
        independent={(n,N):independent_parity(n,N) for n in (2,4,8) for N in (10,20,40)}
        raw = json.loads(subprocess.check_output([str(binary.resolve()), str(samples)], text=True))
        warmup = raw["warmup_events"]
        raw["platform"] = platform.platform()
        raw["measured_at_utc"] = datetime.now(timezone.utc).isoformat()
        raw["python"] = platform.python_version()
        raw["numpy"] = np.__version__
        raw["cpu_affinity"] = pinned
        info = Path('/proc/cpuinfo')
        raw["cpu"] = (next((s.split(':',1)[1].strip() for s in info.read_text().splitlines()
                           if s.startswith('model name')), platform.processor())
                      if info.exists() else platform.processor())
        for row in raw["combinations"]:
            n, horizon = row["state_dimension"],row["horizon"]
            row["independent_numerical_parity"]=independent[n,horizon]
            for name in ("filter","qp","event_to_action"):
                row[name]["strict_target_all_below_15us"]=row[name]["max_us"] < 15.
            engine = edfc_hotloop.Kernel(n, horizon, samples+warmup)
            step = engine.step
            for i in range(warmup):
                step(i)
            values=np.empty(samples)
            weighted=absolute=0.
            count_iters=failures=0
            for j in range(samples):
                i=j+warmup
                start=time.perf_counter_ns()
                action, iterations, ok=step(i)
                end=time.perf_counter_ns()
                values[j]=(end-start)/1000.
                weighted+=(1.+j%19)*action
                absolute+=abs(action)
                count_iters+=iterations
                failures+=not ok
            parity=(abs(weighted-row["action_checksum"]) <= 5e-11*max(1.,abs(weighted))
                    and abs(absolute-row["sum_absolute_action"]) <= 5e-11*max(1.,abs(absolute))
                    and count_iters==row["iteration_checksum"] and failures==row["iteration_limit_failures"])
            if not parity:
                raise AssertionError(f"binding replay mismatch for {(n,horizon)}")
            row["pybind_event_to_action"]={**stats(values), "weighted_action_checksum":weighted,
                                         "absolute_action_checksum":absolute, "iteration_checksum":count_iters,
                                         "aggregate_replay_parity":parity}
        raw["interpretation"] = (
            "Numerical hot-loop fixture only. Steady-clock stopwatch around C++ processing; separately "
            "paired Python-dispatched run includes wrapper, return tuple, timer, and ordinary scheduling. "
            "Timing differences are not a measurement of isolated binding cost. All outliers retained."
        )
        return raw
    finally:
        if pinned is not None:
            os.sched_setaffinity(0, allowed)


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary",type=Path,required=True)
    p.add_argument("--events",type=int,default=100_000)
    p.add_argument("--cpu",default="auto",help="Linux pin: auto, none, or explicit allowed logical CPU")
    p.add_argument("--out",type=Path,default=Path("results/hotloop/audit.json"))
    a=p.parse_args()
    out=audit(a.binary,a.events,a.cpu)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(f"Wrote {len(out['combinations'])} paired combinations to {a.out}")
    for r in out["combinations"]:
        c, py=r["event_to_action"],r["pybind_event_to_action"]
        print(f"{r['state_dimension']} / {r['horizon']}: C++ p50={c['p50_us']:.3f} us, "
              f"p99={c['p99_us']:.3f} us, >15us={c['over_15us']}/{c['count']}; "
              f"pybind p50={py['p50_us']:.3f} us, p99={py['p99_us']:.3f} us")


if __name__=="__main__":
    main()
