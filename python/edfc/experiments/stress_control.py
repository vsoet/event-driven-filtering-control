"""Frozen paired hidden-regime stress study with boundary-aware HJB slice."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from math import ceil,exp,expm1

import numpy as np
from scipy.stats import t as tdist

from edfc.control import inventory_dp
from edfc.linear import discretize
from edfc.stress_model import BatchMPC, HiddenSwitch, linear_cost_hjb, max_drawdown


def read(path):
    raw=path.read_bytes()
    return json.loads(raw),hashlib.sha256(raw).hexdigest()


def tapes(cfg,base,h,regime,pilot,plant,marks):
    s=base["steps"]; L=base["prediction_steps"]; dt=h.dt
    n=cfg["pilot_trials_per_regime_track"] if pilot else cfg["trials_per_regime_track"]
    seed0=cfg["pilot_seed_start" if pilot else "seed_start"][regime]
    cut=np.arange(s+1)*dt
    windows=[np.zeros((n,min(L,s-j),h.m+len(plant))) for j in range(s)]
    true_cost=np.zeros((n,s))
    true_jump=np.zeros((n,s,len(plant)))
    posterior=np.zeros((n,s)); posterior_exc=np.zeros((n,s))
    switch=np.full(n,-1); counts=np.zeros(n,int)
    maps=h.maps(plant,marks)
    nominal=h.nominal_windows(s,L,maps)
    gamma=-plant[1,1]
    for i in range(n):
        regime_rng, arrival_rng=map(np.random.default_rng,np.random.SeedSequence(seed0+i).spawn(2))
        # Regime target is a simulation input only, never passed to causal_windows.
        change = None if regime=="calm" else int(regime_rng.choice(cfg["switch_decisions"]))
        if change is not None:switch[i]=change
        times,ch=h.simulate(s,arrival_rng,change)
        counts[i]=len(ch)
        fore,posterior[i],posterior_exc[i]=h.causal_windows(times,ch,s,L,maps)
        for j in range(s):windows[j][i]=fore[j]
        b=np.searchsorted(cut,times,side="right")-1
        for t,k,j in zip(times,ch,b):
            remain=cut[j+1]-t
            true_cost[i,j]+=base["finance"]["signed_event_cost"][k]
            true_jump[i,j]+=marks[1,k]*np.array([-expm1(-gamma*remain)/gamma,exp(-gamma*remain)])
    return {"seeds":np.arange(seed0,seed0+n),"events":counts,"switch":switch,"windows":windows,
            "nominal":nominal,"cost":true_cost,"jump":true_jump,"posterior":posterior,
            "posterior_exc":posterior_exc}


def simulate_policy(base,tape,track,policy,F,G):
    f,r=base["finance"],base["rotor"]
    dt=base["dt"]; N,s=tape["cost"].shape; aware=policy=="aware"
    if track=="finance":
        A=np.eye(1); B=np.array([dt]); x0=[f["initial_inventory"]]
        w=np.array([dt*f["inventory_penalty"]]); terminal=np.array([f["terminal_penalty"]])
        expense=dt*f["rate_cost"]; limit=f["max_rate"]; cap=f["inventory_cap"]
        unit_marks=np.asarray(f["signed_event_cost"])
    else:
        A=F;B=G; x0=r["initial_state"]
        w=dt*np.asarray(r["running_weights"]); terminal=np.asarray(r["terminal_weights"])
        expense=dt*r["effort_cost"]; limit=r["torque_limit"]; cap=None
    n=len(A); x=np.broadcast_to(x0,(N,n)).copy()
    solvers={}; cost=np.zeros(N); equity=np.zeros((N,s+1))
    effort=np.zeros(N); fallbacks=np.zeros(N,int); violations=np.zeros(N,int)
    saturations=np.zeros(N,int); prim=np.zeros(N); dual=np.zeros(N); peak=np.abs(x[:,0])
    if track=="rotor":equity[:,0]=-peak
    for j in range(s):
        forecast=tape["windows"][j] if aware else np.broadcast_to(tape["nominal"][j],tape["windows"][j].shape)
        L=len(forecast[0])
        if L not in solvers:solvers[L]=BatchMPC(A,B,w,expense,terminal,limit,cap,L,base["solver"])
        inc=np.zeros((N,L,n)); c=np.zeros((N,L+1,n))
        if track=="finance":c[:,:-1,0]=forecast[:,:,:len(unit_marks)]@unit_marks
        else:inc=forecast[:,:,-n:]
        u,ok,p,d=solvers[L].solve(x,inc,c)
        fallbacks+=~ok; prim=np.maximum(prim,p); dual=np.maximum(dual,d)
        effort+=dt*np.abs(u); saturations+=np.abs(u)>=limit-1e-7
        fee=expense*u*u
        cost+=x*x@w+fee
        if track=="finance":
            signed_mark_charge=tape["cost"][:,j]*x[:,0]
            cost+=signed_mark_charge
            equity[:,j+1]=equity[:,j]-fee-signed_mark_charge
        x=x@A.T+u[:,None]*B
        if track=="rotor":
            x+=tape["jump"][:,j]; equity[:,j+1]=-np.abs(x[:,0])
        peak=np.maximum(peak,np.abs(x[:,0]))
        violations+=(np.abs(u)>limit+1e-10)
        if cap is not None:violations+=np.abs(x[:,0])>cap+1e-10
    cost+=x*x@terminal
    return {"loss":cost,"drawdown":max_drawdown(equity),"abs_effort":effort,"peak_state0":peak,
            "fallbacks":fallbacks,"violations":violations,"saturated_actions":saturations,
            "primal":prim,"stationarity":dual}


def tail(x,k):
    return np.mean(np.partition(x,-k,axis=-1)[...,-k:],axis=-1)


def paired_mean(a,b):
    d=np.asarray(b)-a;n=len(d);mean=float(d.mean())
    se=float(d.std(ddof=1)/np.sqrt(n))
    half=float(tdist.ppf(.975,n-1)*se)
    return {"nominal_mean":float(np.mean(a)),"aware_mean":float(np.mean(b)),
            "difference_aware_minus_nominal":mean,"paired_95_ci":[mean-half,mean+half],
            "two_sided_p":float(2*tdist.sf(abs(mean)/se,n-1)) if se>0 else None,
            "frac_aware_lower":float(np.mean(d<0))}


def report(a,b,portion,B,seed):
    n=len(a["loss"]); k=ceil(portion*n)
    al,bl=a["loss"],b["loss"]
    dif=[]
    rng=np.random.default_rng(seed)
    for j in range(0,B,100):
        idx=rng.integers(0,n,size=(min(100,B-j),n))
        dif.extend(tail(bl[idx],k)-tail(al[idx],k))
    ac,bc=float(tail(al,k)),float(tail(bl,k))
    return {"pairs":n,"loss":paired_mean(al,bl),
            "upper_99_cvar":{"order_statistics":k,"nominal":ac,"aware":bc,"difference":bc-ac,
                             "paired_bootstrap_95_ci":np.quantile(dif,[.025,.975]).tolist()},
            "path_drawdown":paired_mean(a["drawdown"],b["drawdown"])|{
                              "max_nominal":float(a["drawdown"].max()),"max_aware":float(b["drawdown"].max())},
            "violations":[int(x["violations"].sum()) for x in (a,b)],
            "fallbacks":[int(x["fallbacks"].sum()) for x in (a,b)],
            "saturated_actions":[int(x["saturated_actions"].sum()) for x in (a,b)],
            "max_primal":[float(x["primal"].max()) for x in (a,b)],
            "max_stationarity":[float(x["stationarity"].max()) for x in (a,b)],
            "mean_abs_effort":[float(x["abs_effort"].mean()) for x in (a,b)]}


def surface(cfg,base,h):
    # x is deliberately fixed scalar pressure, not a second uncontrolled process.
    # lam is frozen (constant) throughout the HJB horizon only on this panel.
    s=cfg["surface"]; dt=base["dt"]; f=base["finance"]
    T=s["time_remaining"]; L=int(round(T/dt)); assert abs(L*dt-T)<1e-12
    q=np.asarray(s["inventory_grid"],float)
    a,b,p=f["inventory_penalty"],f["rate_cost"],f["terminal_penalty"]
    maxu,cap=f["max_rate"],f["inventory_cap"]
    signs=np.asarray(f["signed_event_cost"])
    model=BatchMPC(np.eye(1),np.array([dt]),np.array([dt*a]),dt*b,np.array([p]),maxu,cap,L,base["solver"])
    K=h.alpha[0]/h.beta; nominal_intensity=np.linalg.solve(np.eye(h.m)-K,h.mu)
    inc=np.zeros((len(q),L,1)); rows=[]
    # Independent action extraction from a refined Bellman value-to-go.
    for xs in s["signal_slices"]:
        for intensity in s["toxicity_multipliers"]:
            lam=nominal_intensity+np.r_[float(intensity),0.]
            c=float(signs@lam+s["signal_inventory_loading"]*xs)
            c_nom=float(signs@nominal_intensity+s["signal_inventory_loading"]*xs)
            def mpc(z):
                cs=np.zeros((len(q),L+1,1));cs[:,:-1,0]=dt*z
                result,ok,*_=model.solve(q[:,None],inc,cs)
                if not ok.all():raise RuntimeError("surface MPC did not converge")
                return result
            ref=inventory_dp([dt*c]*L,float(q[len(q)//2]),cap,maxu,dt,a,b,p,
                             grid_points=s["reference_state_grid"],action_points=s["reference_action_grid"])
            u_open=linear_cost_hjb(q,T,a,b,p,c)
            u_clip=np.clip(u_open,np.maximum(-maxu,(-cap-q)/dt),np.minimum(maxu,(cap-q)/dt))
            for qi,uo,uc,un,ua in zip(q,u_open,u_clip,mpc(c_nom),mpc(c)):
                rows.append(dict(signal_x=xs,inventory_q=qi,extra_intensity_channel0=intensity,
                    lambda0_hat=float(lam[0]),lambda1_hat=float(lam[1]),
                    u_hjb=uo,u_hjb_clipped=uc,u_nominal_mpc=un,u_aware_mpc=ua,
                    dp_value_at_central_q=ref,c=c))
    return rows


def csvout(path,rows):
    with path.open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,default=Path("configs/frozen_stress_eval.json"))
    p.add_argument("--out",type=Path,default=Path("results/stress"))
    p.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    cfg,hashcfg=read(args.config)
    base,hashbase=read(Path(cfg["base_model"]))
    g=base["hawkes"]; dt=base["dt"]; r=base["rotor"]
    h=HiddenSwitch(g["mu"],g["alpha"],g["beta"],dt,cfg["switch_decisions"],cfg["prior_no_switch"],
                   [cfg["rho_calm"],cfg["rho_clustered"]])
    A=np.array([[0.,1.],[0.,-r["damping"]/r["inertia"]]])
    B=np.array([[0.],[1/r["inertia"]]])
    J=np.array([np.zeros(len(h.mu)),np.asarray(r["signed_impulse"])/r["inertia"]])
    F,G,_=discretize(A,B,np.zeros((2,1)),dt)
    out={"pilot":args.pilot,"config_sha256":hashcfg,"base_config_sha256":hashbase,
         "branching_radii":h.radius.tolist(),"policy_order":["nominal","aware"],"regimes":{}}
    args.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for ri,regime in enumerate(("calm","clustered")):
        tape=tapes(cfg,base,h,regime,args.pilot,A,J)
        result={"events_mean":float(tape["events"].mean()),"mean_regime_posterior_at_last_decision":
                float(tape["posterior"][:,-1].mean()),
                "mean_posterior_trajectory":tape["posterior"].mean(axis=0).tolist(),
                "n_switches":int(np.sum(tape["switch"]>=0))}
        for ti,track in enumerate(("finance","rotor")):
            p1,p2=[simulate_policy(base,tape,track,p,F,G.ravel()) for p in ("nominal","aware")]
            result[track]=report(p1,p2,cfg["upper_cvar_fraction"],cfg["num_bootstrap"],19217+10*ri+ti)
            for i,seed in enumerate(tape["seeds"]):
                info=dict(regime=regime,track=track,seed=int(seed),event_count=int(tape["events"][i]),
                          true_switch_decision=int(tape["switch"][i]))
                info.update({f"{k}_{l}":float(d[k][i]) for l,d in (("nominal",p1),("aware",p2)) for k in d})
                rows.append(info)
        out["regimes"][regime]=result
        print("Completed",regime,len(tape["seeds"]),"paired episodes per track",flush=True)
    csvout(args.out/"trials.csv",rows)
    curve=surface(cfg,base,h)
    csvout(args.out/"hjbsurface.csv",curve)
    (args.out/"summary.json").write_bytes((json.dumps(out,indent=2,allow_nan=False)+"\n").encode())
    print(json.dumps({k:{track:v[track]["loss"] for track in ("finance","rotor")}
                      for k,v in out["regimes"].items()},indent=2),flush=True)


if __name__=="__main__":
    main()
