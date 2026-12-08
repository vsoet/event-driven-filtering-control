"""Temporal research replay of one public LOBSTER sample; no raw data output."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from hashlib import sha256
from itertools import zip_longest
import io
import json
import math
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

from edfc.hawkes import Hawkes
from edfc.particle import normalize, systematic_resample

NS = 10**9
TICK = .01
SCALE = 10_000
DECAY = np.array([1.4, 1.0])
REF_SIGMA = np.array([1.2, .28])
REF_R = np.array([3.0**2, .30**2])
EYES = np.eye(2)
BETA = np.full((2,2), 3.)
BRANCHING = np.array([[.24,.06],[.06,.24]])
ALPHA = BETA * BRANCHING
MODE_CENTRE = np.array([math.log(2), math.log(4)])
MODE_SIGMA = np.array([[.78,.23],[1.62,.37]])
MODE_TRADE_JUMP = np.array([.13,.31])
MAX_SPREAD_TICKS = 1000
REGRESSION_NAMES = ("reference", "fixed_clock_kalman", "event_particle")


@dataclass
class Tape:
    ns: np.ndarray
    event: np.ndarray
    sign: np.ndarray
    levels: np.ndarray
    signed_shares: np.ndarray
    metadata: dict


def hash_file(path):
    h = sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(128*1024), b""):
            h.update(b)
    return h.hexdigest()


def ns_exact(x):
    sec, _, frac = x.partition(".")
    if len(frac)>9 or not sec.isdecimal() or (frac and not frac.isdecimal()):
        raise ValueError(f"unexpected LOBSTER time {x!r}")
    return int(sec)*NS+int(frac.ljust(9,"0") or 0)


def cached_archive(path, cfg):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".partial")
        with urlopen(cfg["url"], timeout=45) as response, part.open("wb") as f:
            while b := response.read(128*1024):
                f.write(b)
        if hash_file(part) != cfg["archive_sha256"]:
            raise ValueError("downloaded unexpected vendor archive")
        part.replace(path)
    if hash_file(path) != cfg["archive_sha256"]:
        raise ValueError("cached unexpected vendor archive")
    return path


def load_tape(path, cfg):
    names = [f"{cfg['ticker']}_{cfg['session_date']}_34200000_57600000_{k}_5.csv"
             for k in ("message", "orderbook")]
    stop = (cfg["end_seconds"]+1)*NS
    times, kinds, sides, sz, book, rows, last = [], [], [], [], [], 0, -1
    counters = {}
    with ZipFile(path) as z:
        digests = {}
        for name in names:
            with z.open(name) as member:
                h = sha256()
                for block in iter(lambda: member.read(128*1024),b""):
                    h.update(block)
                digests[name] = h.hexdigest()
        with z.open(names[0]) as fm,z.open(names[1]) as fb:
            m, b = map(lambda f: csv.reader(io.TextIOWrapper(f, encoding="ascii")), (fm,fb))
            for fields, levels in zip_longest(m,b):
                rows += 1
                if fields is None or levels is None or len(fields)!=6 or len(levels)!=20:
                    raise ValueError("message/book shape or lockstep row count mismatch")
                t = ns_exact(fields[0])
                if t < last:
                    raise ValueError("nonmonotone event timestamp")
                last = t
                if cfg["start_seconds"]*NS <= t <= stop:
                    typ, qty, resting = int(fields[1]), int(fields[3]), int(fields[5])
                    counters[typ] = counters.get(typ,0)+1
                    if typ == 7:
                        raise ValueError("halt in selected study window: expert handling needed")
                    if typ==4 and (resting not in (-1,1) or qty<=0):
                        raise ValueError("invalid visible execution marker")
                    times.append(t); kinds.append(typ)
                    sides.append(-resting if typ==4 else 0); sz.append(-resting*qty if typ==4 else 0)
                    book.append(list(map(int,levels)))
    if not times or times[-1] < cfg["end_seconds"]*NS:
        raise ValueError("market archive does not cover evaluation clock")
    return Tape(np.asarray(times,dtype=np.int64),np.asarray(kinds,dtype=np.int8),
                np.asarray(sides,dtype=np.int8),np.asarray(book,dtype=np.int64).reshape(-1,5,4),
                np.asarray(sz,dtype=np.int64),
                {"archive_url":cfg["url"], "archive_sha256": hash_file(path),"member_sha256":digests,
                 "aligned_archive_rows":rows,"selected_rows":len(times),"selected_event_counts":counters,
                 "duplicate_timestamp_rows_in_window":int(np.sum(np.diff(times)==0)),
                 "visible_trade_type":4,"aggressor_sign":"negative of resting order side",
                 "effective_date_NASDAQ_ET":cfg["session_date"], "symbol":cfg["ticker"]})


@dataclass
class Snapshot:
    row: np.ndarray
    ns: np.ndarray
    ask: np.ndarray
    bid: np.ndarray
    ask_size: np.ndarray
    bid_size: np.ndarray
    mid_tick: np.ndarray
    spread_tick: np.ndarray
    imbalance: np.ndarray
    ok: np.ndarray
    age_ns: np.ndarray


def snapshots(tape, marks, max_age):
    idx = np.searchsorted(tape.ns, marks, side="right")-1
    book = tape.levels[np.maximum(idx,0)]
    ask,ask_sz,bid,bid_sz = book[:,0,:].T
    age = marks-tape.ns[np.maximum(idx,0)]
    spread = (ask-bid)/(SCALE*TICK)
    ask_depth = np.maximum(book[:,:,1],0).sum(axis=1)
    bid_depth = np.maximum(book[:,:,3],0).sum(axis=1)
    ok = ((idx>=0)&(age>=0)&(age<=max_age)&(bid>0)&(spread>0)&(spread<=MAX_SPREAD_TICKS)&(ask_sz>0)&(bid_sz>0))
    return Snapshot(idx,marks,ask/SCALE,bid/SCALE,ask_sz,bid_sz,(ask+bid)/(2*SCALE*TICK),
                    spread,(bid_depth-ask_depth)/np.maximum(bid_depth+ask_depth,1),ok,age)


def fit_rates(tape, cfg):
    trade_ns = tape.ns[tape.sign!=0]
    sign = tape.sign[tape.sign!=0]
    left,right = cfg["start_seconds"]*NS,cfg["fit_rates_until_seconds"]*NS
    mask = (trade_ns>left)&(trade_ns<right)
    bins = (trade_ns[mask]-left)//(10*NS)
    count = np.zeros(((right-left)//(10*NS),2), dtype=float)
    np.add.at(count,(bins,(sign[mask]<0).astype(int)),1)
    cut = np.median(count.sum(axis=1))
    modes = np.stack((count[count.sum(axis=1)<=cut].mean(axis=0),
                      count[count.sum(axis=1)>cut].mean(axis=0))) / 10
    if not np.isfinite(modes).all():
        raise ValueError("insufficient rate-fit variation")
    return np.maximum(modes @ (np.eye(2)-BRANCHING).T,.02), int(mask.sum())


class PF:
    def __init__(self, rates, cfg, backend):
        self.backend = backend
        self.native = backend == "native"
        if self.native:
            import edfc_native as native
            self.lib = native
            self.hawkes = [native.Hawkes2(mu, ALPHA, BETA) for mu in rates]
        else:
            self.hawkes = [Hawkes(mu,ALPHA,BETA) for mu in rates]
        self.rng = np.random.default_rng(cfg["seed"])
        n = cfg["particles"]
        self.mode = np.arange(n,dtype=np.int64)%2
        self.x = np.column_stack((self.rng.normal(0,1,n),MODE_CENTRE[self.mode]+self.rng.normal(0,.25,n)))
        self.logw = np.full(n,-math.log(n))
        self.w = np.full(n,1/n)
        self.z = [np.zeros((2,2)) for _ in self.hawkes]
        self.last = cfg["start_seconds"]*NS
        self.ess_history = []
        self.resamples = 0
        self.calls = {"arrival":0,"silent":0,"mark":0,"native_resample":0}

    def step(self, time, channel=None, mark_idx=None, mark=0.):
        dt = (int(time)-self.last)/NS
        if dt<0:
            raise ValueError("PF time reversed")
        self.last=int(time)
        if dt:
            # Two-state symmetric CTMC transition over observed gap; freeze sampled
            # endpoint mode inside the interval for the conditional likelihood.
            p = -.5*math.expm1(-2.*.11*dt)
            flips = self.rng.random(len(self.mode))<p
            self.mode[flips] = 1-self.mode[flips]
        phase=np.zeros(len(self.hawkes))
        if dt or channel is not None:
            for i,h in enumerate(self.hawkes):
                z = self.z[i]
                if channel is not None and self.native:
                    self.z[i],phase[i]=h.arrival(z,dt,channel)
                else:
                    self.z[i] = h.decay(z,dt)
                    phase[i] = -h.integrated_total(z,dt)
                    if channel is not None:
                        phase[i]+=math.log(h.intensity(self.z[i])[channel])
                        self.z[i]=h.jump(self.z[i],channel)
        a = np.exp(-DECAY*dt)
        delta = np.zeros_like(self.x)
        if dt:
            delta = self.rng.normal(size=self.x.shape) * MODE_SIGMA[self.mode] * np.sqrt(-np.expm1(-2*DECAY*dt)/(2*DECAY))
            delta[:,1] += MODE_CENTRE[self.mode]*(1-a[1])
        if channel is not None:
            delta[:,0] += (1 if channel==0 else -1)*MODE_TRADE_JUMP[self.mode]
        method = "arrival" if channel is not None else ("mark" if mark_idx is not None else "silent")
        self.calls[method]+=1
        if self.native:
            (self.x, _, self.w, ess, mean, _, masses) = self.lib.particle_step2(
                self.x,self.logw,delta,self.mode,phase,np.diag(a),np.zeros(2),
                None if mark_idx is None else EYES[mark_idx],1. if mark_idx is None else REF_R[mark_idx],mark)
        else:
            self.x=self.x*a+delta
            self.logw += phase[self.mode]
            if mark_idx is not None:
                self.logw -= .5*np.square(mark-self.x[:,mark_idx])/REF_R[mark_idx]
            self.w,ess=normalize(self.logw)
            mean=self.w @ self.x
            masses=np.bincount(self.mode,weights=self.w,minlength=2)
        with np.errstate(divide="ignore"):
            self.logw=np.log(self.w)
        if ess < .55*len(self.w):
            if self.native:
                idx=self.lib.systematic_resample(self.w,float(self.rng.random()))
                self.calls["native_resample"] += 1
            else:
                idx=systematic_resample(self.w,self.rng)
            self.x=self.x[idx];self.mode=self.mode[idx]
            self.w=np.full(len(idx),1/len(idx));self.logw=np.full(len(idx),-math.log(len(idx)))
            self.resamples+=1
        return mean,masses,ess

    def mark(self, time, obs_ret, obs_spread):
        if obs_ret is None:
            return self.step(time)
        self.step(time, mark_idx=0, mark=obs_ret)
        return self.step(time, mark_idx=1, mark=obs_spread)

    def features(self, mean, masses):
        rates = sum(w*h.intensity(z) for w,h,z in zip(masses,self.hawkes,self.z))
        return [*mean, math.log1p(rates.sum()), (rates[0]-rates[1])/rates.sum(), masses[1]]


class ClockKF:
    def __init__(self, interval):
        self.dt = interval
        self.phi = np.exp(-DECAY*interval)
        self.q = np.square(REF_SIGMA)*(-np.expm1(-2*DECAY*interval)/(2*DECAY))
        self.x=np.array([0.,math.log(3)])
        self.p=np.ones(2)
        self.flow=np.zeros(2)

    def step(self,n_buy,n_sell,ret,spread):
        self.x = self.phi*self.x+(1-self.phi)*np.array([0.,math.log(3)])
        self.x[0]+=.22*(n_buy-n_sell)
        self.p=self.phi**2*self.p+self.q
        if ret is not None:
            g=self.p/(self.p+REF_R)
            self.x += g*(np.array([ret,spread])-self.x)
            self.p=(1-g)*self.p
        self.flow=.55*self.flow+.45*np.array([n_buy,n_sell])/self.dt
        return [*self.x, math.log1p(self.flow.sum()), (self.flow[0]-self.flow[1])/max(self.flow.sum(),1e-9),0.]


def features(tape, s, cfg, rates, backend):
    pf=PF(rates,cfg,backend)
    kf=ClockKF(cfg["clock_seconds"])
    t_times=tape.ns[tape.sign!=0]; sign=tape.sign[tape.sign!=0]; share=tape.signed_shares[tape.sign!=0]
    start=np.searchsorted(t_times,cfg["start_seconds"]*NS,side="right")
    ends=np.searchsorted(t_times,s.ns,side="right")
    data={name:[] for name in REGRESSION_NAMES}
    for j,(target,e) in enumerate(zip(s.ns,ends)):
        for i in range(start,e):
            pf.step(t_times[i],channel=int(sign[i]<0))
        buy=int(np.sum(sign[start:e]>0));sell=e-start-buy
        flow=float(np.sum(share[start:e]))
        start=e
        observed = bool(j and s.ok[j] and s.ok[j-1])
        ret=float(np.clip(s.mid_tick[j]-s.mid_tick[j-1],-30,30)) if observed else None
        spread=math.log(float(s.spread_tick[j])) if observed else None
        quote=[float(s.imbalance[j]),float(s.spread_tick[j]) if s.ok[j] else 1.,0. if ret is None else ret,
               math.log1p(buy+sell),(buy-sell)/max(buy+sell,1),np.sign(flow)*math.log1p(abs(flow))]
        mean,masses,ess=pf.mark(target,ret,spread)
        pf.ess_history.append(ess)
        data["reference"].append(quote)
        data["event_particle"].append(quote+pf.features(mean,masses))
        data["fixed_clock_kalman"].append(quote+kf.step(buy,sell,ret,spread))
    return {k:np.asarray(v,float) for k,v in data.items()}, {
        "backend":backend,"step_counts":pf.calls,"resamples":pf.resamples,"n":cfg["particles"],
        "clock_mark_ess_p05":float(np.quantile(pf.ess_history,.05)),
        "clock_mark_ess_median":float(np.median(pf.ess_history)),
        "build":dict(pf.lib.build_config) if pf.native else None}


def readout(x, y, fit, alpha):
    mu=x[fit].mean(axis=0); sd=np.maximum(x[fit].std(axis=0),1e-8)
    z=np.clip((x-mu)/sd,-8,8)
    yc=y[fit]-y[fit].mean(axis=0)
    coef=np.linalg.solve(z[fit].T @ z[fit]+alpha*np.eye(z.shape[1]),z[fit].T @ yc)
    pred=z @ coef+y[fit].mean(axis=0)
    return pred


def paired_block_mae_delta(a,b,times,block_seconds,draws,seed):
    block=(times-times[0])//(block_seconds*NS)
    k=np.unique(block)
    sums=np.stack([np.abs(a[block==j]).sum(axis=0)-np.abs(b[block==j]).sum(axis=0) for j in k])
    n=np.array([np.count_nonzero(block==j) for j in k])
    sampled=np.random.default_rng(seed).integers(len(k),size=(draws,len(k)))
    boot=sums[sampled].sum(axis=1)/n[sampled].sum(axis=1)[:,None]
    return {"blocks":len(k),"paired_delta":((sums.sum(axis=0)/n.sum())).tolist(),
            "conditional_percentile_95":np.quantile(boot,[.025,.975],axis=0).tolist()}


def execute_replay(s, fills, indices, pred, cfg):
    """One-share top-of-book synthetic crossing, identical policy across forecasts."""
    inventory=0
    cash=frictions=inventory_cost=0.
    trades=denied=0
    max_abs=0
    friction=cfg["commission_per_share_usd"]+cfg["extra_slippage_per_share_usd"]
    clock=cfg["clock_seconds"]
    for j in indices:
        half=s.spread_tick[j]*TICK/2
        # Only the origin quote is used to decide; future quote is only a fill
        # or denial timestamp. Forecast units are one-cent ticks.
        edge=pred[j,0]*TICK
        risk=cfg["inventory_penalty_usd_per_share2_second"]*clock
        choices=range(-cfg["inventory_cap_shares"],cfg["inventory_cap_shares"]+1)
        target=max(choices,key=lambda q:(edge*q-risk*q*q-abs(q-inventory)*(half+friction),-abs(q-inventory)))
        delta=target-inventory if s.ok[j] else 0
        if delta:
            enough=fills.ask_size[j] if delta>0 else fills.bid_size[j]
            if fills.ok[j] and enough>=abs(delta):
                cross=fills.ask[j] if delta>0 else fills.bid[j]
                cash-=delta*cross+abs(delta)*friction
                frictions+=abs(delta)*(abs(cross-fills.mid_tick[j]*TICK)+friction)
                inventory=target
                trades+=abs(delta)
            else:
                denied+=1
        max_abs=max(max_abs,abs(inventory))
        inventory_cost += risk*inventory*inventory
    j=indices[-1]+1
    if inventory:
        if not s.ok[j]:
            raise ValueError("cannot liquidate at fixed terminal clock")
        cross=s.bid[j] if inventory>0 else s.ask[j]
        size=s.bid_size[j] if inventory>0 else s.ask_size[j]
        if size<abs(inventory):
            raise ValueError("cannot liquidate with observed top-of-book depth")
        cash+=inventory*cross-abs(inventory)*friction
        frictions+=abs(inventory)*(abs(cross-s.mid_tick[j]*TICK)+friction)
        trades+=abs(inventory)
    return {"inventory_penalized_cost_usd":float(-cash+inventory_cost),"gross_crossing_commission_slippage_usd":float(frictions),
            "closing_cash_usd_synthetic":float(cash),"inventory_penalty_usd":float(inventory_cost),
            "shares_crossed_including_liquidation":trades,"denied_orders":denied,"max_abs_inventory_shares":max_abs,
            "final_inventory":0}


def unwind_replay(s, fills, indices, pred, cfg):
    """Dispose of one inherited share (sign alternates) in each fixed episode.

    No alpha entry is credited. A missed deadline stays visible and cannot be
    silently removed from the paired mandate comparison.
    """
    friction=cfg["commission_per_share_usd"]+cfg["extra_slippage_per_share_usd"]
    risk=cfg["inventory_penalty_usd_per_share2_second"]
    clock=cfg["clock_seconds"]
    width=cfg["unwind_deadline_seconds"]//clock
    stride=cfg["unwind_spacing_seconds"]//clock
    if not 0<width<stride:
        raise ValueError("bad unwind schedule")
    episode_starts=indices[::stride]
    total=spread_fee=holding=mid_move=0.
    count=cancelled=misses=denied=hold_steps=0
    for ep,j in enumerate(episode_starts):
        terminal=min(j+width,indices[-1])
        # The decision to skip an unavailable start is contemporaneous and is
        # policy-independent; balance is predetermined, not data-selected.
        if not s.ok[j]:
            cancelled+=1
            continue
        start_mid=s.mid_tick[j]*TICK
        side=1 if ep%2==0 else -1
        for k in range(j,terminal+1):
            if not s.ok[k]:
                if k<terminal:
                    hold_steps+=1
                continue
            if pred is None:
                wait=False
            else:
                advantage=side*pred[k,0]*TICK+(s.spread_tick[k]-pred[k,1])*TICK*.5
                wait=advantage>risk*clock and k<terminal
            if not wait:
                depth=fills.bid_size[k] if side>0 else fills.ask_size[k]
                if fills.ok[k] and depth>=1:
                    cross=fills.bid[k] if side>0 else fills.ask[k]
                    midpoint=fills.mid_tick[k]*TICK
                    spread_fee+=abs(cross-midpoint)+friction
                    mid_move+=side*(start_mid-midpoint)
                    total+=side*(start_mid-cross)+friction
                    holding+=risk*clock*(k-j)
                    count+=1
                    break
                denied+=1
            if k<terminal:
                hold_steps+=1
        else:
            misses+=1
    # A remaining position invalidates the matched mandate comparison. Record
    # counts and partial costs but expose no matched aggregate cost.
    return {"scheduled_episodes":len(episode_starts),"cancelled_at_stale_start":cancelled,
            "unfilled_by_deadline":misses,"attempts_denied":denied,"filled":count,
            "shares_crossed":count,"holding_clock_steps":hold_steps,
            "mid_move_cost_usd_filled":float(mid_move),
            "crossing_plus_fees_usd_filled":float(spread_fee),
            "inventory_penalty_usd_filled":float(holding),
            "inventory_penalized_cost_usd":float(total+holding) if misses==0 else None}


def run(tape,cfg,backend):
    step=cfg["clock_seconds"]*NS
    if cfg["forecast_seconds"]!=cfg["clock_seconds"]:
        raise ValueError("this experiment freezes one clock step as forecast horizon")
    clocks=np.arange(cfg["start_seconds"]*NS+step,cfg["end_seconds"]*NS+1,step,dtype=np.int64)
    maxage=int(NS*cfg["max_snapshot_age_seconds"])
    s=snapshots(tape,clocks,maxage)
    f=snapshots(tape,clocks+int(NS*cfg["research_execution_latency_seconds"]),maxage)
    rates,rate_count=fit_rates(tape,cfg)
    x,diag=features(tape,s,cfg,rates,backend)
    y=np.column_stack((np.diff(s.mid_tick),s.spread_tick[1:]))
    valid=s.ok[:-1]&s.ok[1:]
    fit=valid&(clocks[:-1]>=cfg["fit_rates_until_seconds"]*NS)&(clocks[1:]<cfg["fit_readout_until_seconds"]*NS)
    test_window=clocks[:-1]>=cfg["fit_readout_until_seconds"]*NS
    test=valid&test_window
    if fit.sum()<100 or test.sum()<100:
        raise ValueError("insufficient paired fresh quotes")
    predictions={"persistence":np.column_stack((np.zeros(len(y)),s.spread_tick[:-1]))}
    for name,vals in x.items():
        # Fit linear forecast of spread changes, retaining a noncrossed one-tick floor.
        orig_spread=s.spread_tick[:-1]
        target=np.column_stack((y[:,0],y[:,1]-orig_spread))
        out=readout(vals[:-1],target,fit,cfg["ridge_alpha"])
        out[:,1]=np.maximum(1.,out[:,1]+orig_spread)
        predictions[name]=out
    scored={}
    errors={}
    rows=np.flatnonzero(test)
    # Score forecasts on fresh origin/target pairs; policy replay instead uses ALL
    # holdout clock steps, including future target staleness, to avoid look-ahead.
    policy_rows=np.flatnonzero(test_window)
    for name,vals in predictions.items():
        err=vals[test]-y[test];errors[name]=err
        policy=vals.copy()
        policy[~s.ok[:-1],0]=0.  # policy also forbids new orders for invalid quote
        scored[name]={"price_mae_ticks":float(np.mean(abs(err[:,0]))),"price_rmse_ticks":float(np.sqrt(np.mean(err[:,0]**2))),
                      "spread_mae_ticks":float(np.mean(abs(err[:,1]))),"spread_rmse_ticks":float(np.sqrt(np.mean(err[:,1]**2))),
                      "model_control":execute_replay(s,f,policy_rows,policy,cfg)}
    mandated={"immediate":unwind_replay(s,f,policy_rows,None,cfg)}
    mandated.update({name:unwind_replay(s,f,policy_rows,vals,cfg) for name,vals in predictions.items()})
    block=paired_block_mae_delta(errors["event_particle"],errors["fixed_clock_kalman"],clocks[rows],
                                 cfg["block_seconds"],cfg["block_bootstrap_draws"],cfg["seed"])
    return {"source":tape.metadata,"config":cfg,"fit":{"activity_trade_count":rate_count,
            "hawkes_baseline_buy_sell_per_second":rates.tolist(),"expected_branching_radius":.30,
            "readout_fit_rows":int(np.sum(fit)),"last_readout_label_second":int(clocks[1:][fit][-1]//NS)},
            "test":{"clock_rows":int(test_window.sum()),"paired_scored_rows":int(test.sum()),
            "first_origin_second":int(clocks[:-1][test][0]//NS),"last_target_second":int(clocks[1:][test][-1]//NS),
            "stale_origin_count":int((test_window&(s.age_ns[:-1]>maxage)).sum()),
            "stale_target_count":int((test_window&(s.age_ns[1:]>maxage)).sum()),
            "unscored_pairs":int((test_window&~valid).sum()),
            "median_book_snapshot_age_ms":float(np.median(s.age_ns[:-1][test])/1e6),
            "p95_book_snapshot_age_ms":float(np.quantile(s.age_ns[:-1][test],.95)/1e6)},
            "scored":scored,"balanced_mandatory_unwind":mandated,"event_minus_clock_mae_paired_blocks_price_then_spread":block,"particle":diag,
            "scope":["one sample session and symbol; no across-day claim",
                     "latency and commission are synthetic, displayed NBBO not claimed (NASDAQ book only)",
                     "no order-placement effect, passive queues, adverse selection estimate, or profit claim"]}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=Path("configs/recorded_market.json"))
    parser.add_argument("--cache",type=Path,default=Path("local_data/recorded_market/aapl.zip"))
    parser.add_argument("--output",type=Path,default=Path("results/recorded_market/summary.json"))
    parser.add_argument("--backend",choices=("native","python"),default="native")
    a=parser.parse_args()
    cfg=json.loads(a.config.read_text())
    r=run(load_tape(cached_archive(a.cache,cfg),cfg),cfg,a.backend)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(r,sort_keys=True,indent=2,allow_nan=False)+"\n")
