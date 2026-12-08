"""Frozen paired synthetic control experiment; no live feeds or order routing.

Run from repository root: PYTHONPATH=python python -m edfc.experiments.control_regret_study
"""
import argparse
import csv
import hashlib
import json
from math import exp, expm1
from pathlib import Path

import numpy as np
from scipy.optimize import LinearConstraint, minimize
from scipy.stats import t as student_t

from edfc.hawkes import Hawkes
from edfc.linear import discretize
from edfc.control import (CondensedMPC, HawkesForecast, analytic_hjb_curvature,
                          discrete_riccati_curvature, inventory_dp, solve_qp)


def reference_checks(spec, counts, stationary_count):
    dt,f=spec["dt"],spec["finance"]
    q,r,p=f["inventory_penalty"],f["rate_cost"],f["terminal_penalty"]
    exact=analytic_hjb_curvature(6,q,r,p)
    hjb=[{"dt":h,"curvature":discrete_riccati_curvature(h,n,q,r,p)}
         for h,n in [(0.2,30),(.05,120),(.0125,480),(.003125,1920)]]
    assert all(abs(a["curvature"]-exact)>abs(b["curvature"]-exact) for a,b in zip(hjb,hjb[1:]))
    cap,rate,x0=f["inventory_cap"],f["max_rate"],f["initial_inventory"]
    model=CondensedMPC(np.eye(1),np.array([dt]),np.array([dt*q]),dt*r,np.array([p]),rate,cap)
    L=len(counts); linear=np.zeros((L+1,1)); linear[:-1,0]=counts@f["signed_event_cost"]
    H,v,C,lo,hi,k=model.problem(np.array([x0]),np.zeros((L,1)),linear)
    def cost(u):return .5*u@H@u+v@u+k
    admm=solve_qp(H,v,C,lo,hi)
    independent=minimize(cost,np.zeros(L),jac=lambda u:H@u+v,
                         constraints=[LinearConstraint(C,lo,hi)],method="SLSQP",
                         options={"ftol":1e-12,"maxiter":1000})
    values=[{"state_grid":m,"action_grid":n,
             "objective":inventory_dp(linear[:-1,0],x0,cap,rate,dt,q,r,p,
                                      grid_points=m,action_points=n)}
            for m,n in [(121,61),(241,121),(481,241),(961,481)]]
    ref=float(independent.fun)
    assert admm.success and independent.success and abs(cost(admm.x)-ref)<1e-8
    assert abs(values[-1]["objective"]-ref)<1e-4
    receding={}
    for label,prediction in (("nominal",np.broadcast_to(stationary_count,counts.shape)),
                             ("aware",counts)):
        x=x0; stage=0.; fails=0
        for j in range(L):
            horizon=min(spec["prediction_steps"],L-j)
            c=np.zeros((horizon+1,1))
            c[:-1,0]=prediction[j:j+horizon]@f["signed_event_cost"]
            u,sol=model.first(np.array([x]),np.zeros((horizon,1)),c,spec["solver"])
            fails+=int(not sol.success)
            stage+=dt*(q*x*x+r*u*u)+linear[j,0]*x
            x+=dt*u
        objective=stage+p*x*x
        assert fails==0 and objective >= ref-1e-7
        receding[label]={"objective":float(objective),
                         "objective_minus_refined_dp":float(objective-values[-1]["objective"]),
                         "objective_minus_full_horizon_qp":float(objective-ref)}
    return {"analytic_hjb_curvature":float(exact),"riccati_refinement":hjb,
            "constrained_same_forecast": {"actual_horizon_steps":L,"joint_objective_value":ref,
            "admm_objective_value":float(cost(admm.x)),
            "first_actions_admm_slsqp":[float(admm.x[0]),float(independent.x[0])],
            "admm_minus_refined_dp":float(cost(admm.x)-values[-1]["objective"]),
            "absolute_dp_gap":abs(ref-values[-1]["objective"]),"dp_refinement":values,
            "mpc_against_same_forecast_dp":receding,
            "fixture":"deterministic full horizon expected flow after one channel-0 event at t=0"}}


def paired_summary(rows):
    result={}
    for track in ("finance","rotor"):
        subset=[p for p in rows if p["track"]==track]
        pairs=len(subset)//2
        a,b=([p["cost"] for p in subset if p["policy"]==name]
             for name in ("nominal","aware"))
        delta=np.asarray(b)-np.asarray(a)
        avg=float(delta.mean())
        error=0. if pairs<2 else float(student_t.ppf(.975,pairs-1)*delta.std(ddof=1)/np.sqrt(pairs))
        result[track]={"pairs":pairs,"nominal_mean":float(np.mean(a)),"aware_mean":float(np.mean(b)),
            "mean_aware_minus_nominal":avg,"paired_95_ci":[avg-error,avg+error],
            "fraction_lower_cost":float(np.mean(delta<0)),
            "mean_control_turnover_or_absolute_effort":{
                name: float(np.mean([p["absolute_control_integral"] for p in subset if p["policy"]==name]))
                for name in ("nominal","aware")},
            "mean_integrated_squared_control":{
                name: float(np.mean([p["squared_control_integral"] for p in subset if p["policy"]==name]))
                for name in ("nominal","aware")},
            "fallbacks":sum(p["fallbacks"] for p in subset),
            "constraint_violations":sum(p["constraint_violations"] for p in subset),
            "max_primal_residual":max(p["max_primal_residual"] for p in subset),
            "max_stationarity_residual":max(p["max_stationarity_residual"] for p in subset)}
    return result


def run(spec,pilot=False):
    g=spec["hawkes"]; dt=spec["dt"]; steps=spec["steps"]; N=spec["prediction_steps"]
    f,r,qs=spec["finance"],spec["rotor"],spec["solver"]
    mu,alpha,beta=(np.asarray(g[k]) for k in ("mu","alpha","beta"))
    h=Hawkes(mu,alpha,beta)
    stationary_z = (alpha/beta)*np.linalg.solve(np.eye(len(mu))-alpha/beta,mu)[None,:]
    A=np.array([[0.,1.],[0.,-r["damping"]/r["inertia"]]])
    B=np.array([[0.],[1/r["inertia"]]])
    marks=np.stack((np.zeros(2),np.asarray(r["signed_impulse"])/r["inertia"]))
    F,G,_=discretize(A,B,np.zeros((2,1)),dt)
    force=HawkesForecast(mu,alpha,beta,dt,A,marks)
    counts=HawkesForecast(mu,alpha,beta,dt)
    static_count=counts.intervals(stationary_z,N)
    static_force=force.intervals(stationary_z,N)
    initial_z=h.jump(np.zeros_like(alpha),0)
    reference=reference_checks(spec,counts.intervals(initial_z,steps), static_count[0])
    finance=CondensedMPC(np.eye(1),np.array([dt]),np.array([dt*f["inventory_penalty"]]),
                           dt*f["rate_cost"],np.array([f["terminal_penalty"]]),f["max_rate"],
                           f["inventory_cap"])
    rotor=CondensedMPC(F,G.ravel(),dt*np.asarray(r["running_weights"]),dt*r["effort_cost"],
                        np.asarray(r["terminal_weights"]),r["torque_limit"])
    rows=[]
    examples={}
    if pilot:
        seeds=spec["pilot_seeds"]
    else:
        start=spec["evaluation_seed_start"]; seeds=range(start,start+spec["evaluation_seed_count"])
    for seed in seeds:
        # Policies consume no randomness; all four use the one exogenous timestamp/channel stream.
        rng=np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
        times,channels=h.simulate(dt*steps,rng)
        ends=np.minimum(np.searchsorted(times,dt*np.arange(steps+1),side="left"), len(times))
        exc=np.zeros_like(alpha)
        dyn_count=[]; dyn_force=[]; realized_cost=[]; realized_jumps=[]
        for j in range(steps):
            t0=j*dt; t1=(j+1)*dt; L=min(N,steps-j)
            dyn_count.append(counts.intervals(exc,L))
            dyn_force.append(force.intervals(exc,L))
            t=t0; j_cost=0.; j_jump=np.zeros(2)
            for k in range(ends[j],ends[j+1]):
                s=float(times[k]); c=int(channels[k]); delta=t1-s
                exc=h.jump(h.decay(exc,s-t),c); t=s
                j_cost += f["signed_event_cost"][c]
                damping=r["damping"]/r["inertia"]
                j_jump += marks[1,c]*np.array([-expm1(-damping*delta)/damping,exp(-damping*delta)])
            exc=h.decay(exc,t1-t)
            realized_cost.append(j_cost); realized_jumps.append(j_jump)
        if seed == seeds[0]:
            examples["times_s"]=np.asarray(times).tolist()
            examples["event_channels"]=np.asarray(channels).tolist()
        for track,model,x0,dyn,static in (
              ("finance",finance,[f["initial_inventory"]],dyn_count,static_count),
              ("rotor",rotor,r["initial_state"],dyn_force,static_force)):
            for policy in ("nominal","aware"):
                x=np.array(x0,dtype=float); trace=[x.tolist()]; inputs=[]
                value=0.; fails=0; bad=0; primal=0.; residual=0.; max_state=0.; max_u=0.; maxiter=0
                for j in range(steps):
                    L=min(N,steps-j)
                    forecast=static[:L] if policy=="nominal" else dyn[j]
                    inc=np.zeros((L,len(x))); c=np.zeros((L+1,len(x)))
                    if track=="finance":
                        c[:-1,0]=forecast@f["signed_event_cost"]
                    else:
                        inc[:]=forecast
                    u,sol=model.first(x,inc,c,qs)
                    primal=max(primal,sol.primal_inf); residual=max(residual,sol.dual_inf)
                    fails+=int(not sol.success); maxiter=max(maxiter,sol.iterations)
                    value += float(model.state_weights@(x*x))+model.rate_weight*u*u
                    if track=="finance":
                        value += realized_cost[j]*x[0]
                    x=model.transition@x+model.input_map*u
                    if track=="rotor":
                        x+=realized_jumps[j]
                    max_state=max(max_state,float(abs(x[0])))
                    max_u=max(max_u,abs(u))
                    bad+=int(abs(u)>model.rate_limit+1e-10 or
                             model.inventory_cap is not None and abs(x[0])>model.inventory_cap+1e-10)
                    trace.append(x.tolist()); inputs.append(u)
                value+=float(model.terminal_weights@(x*x))
                rows.append(dict(seed=int(seed),track=track,policy=policy,events=len(times),
                    cost=float(value),max_abs_state0=max_state,max_applied_input=max_u,
                    absolute_control_integral=float(dt*np.sum(np.abs(inputs))),
                    squared_control_integral=float(dt*np.sum(np.square(inputs))),
                    terminal_abs_state0=float(abs(x[0])),
                    fallbacks=fails,constraint_violations=bad,max_iterations=maxiter,
                    max_primal_residual=primal,max_stationarity_residual=residual))
                if seed==seeds[0]:
                    examples[track+"_"+policy]={"state":trace,"applied_input":inputs}
    summary=paired_summary(rows)
    return (dict(is_pilot=pilot,comparison=summary,reference=reference,
            branching_radius=float(h.radius),
            constraint_gate={k:bool(v["constraint_violations"]==0 and v["fallbacks"]==0 and
                  v["max_primal_residual"]<=qs["pass_feasibility"] and
                  v["max_stationarity_residual"]<=qs["pass_stationarity"]) for k,v in summary.items()},
            first_seed_example=examples),rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,default=Path("configs/frozen_control_eval.json"))
    p.add_argument("--out",type=Path,default=Path("results/control"))
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    raw=a.config.read_bytes()
    result,rows=run(json.loads(raw),a.pilot)
    result["config_sha256"]=hashlib.sha256(raw).hexdigest()
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"summary.json").write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode())
    with (a.out/"trials.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n");w.writeheader();w.writerows(rows)
    print(json.dumps(result["comparison"],indent=2))
    print("Constraint/KKT gates:",result["constraint_gate"])


if __name__=="__main__":
    main()
