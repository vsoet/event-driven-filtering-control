"""Causal finite-mixture Hawkes regime forecasts and vectorized constrained MPC."""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor,cho_solve,expm
from scipy.special import logsumexp


class HiddenSwitch:
    """One independent hidden switch at a grid boundary, with shared edge decays.

    Excitation does not reset at the switch. The jump kernel for later events
    changes; an existing excitation continues to decay at its original rate.
    Simulation knows its own switch time. The forecast sees only event history.
    """
    def __init__(self,mu,alpha,beta,dt,switches,prior_no_switch,targets):
        self.mu,self.beta=np.asarray(mu),np.asarray(beta)
        self.m=len(mu); self.d=self.m*self.m; self.dt=dt
        self.switches=np.asarray(switches+[np.iinfo("int32").max])
        self.prior=np.array([(1-prior_no_switch)/len(switches)]*len(switches)+[prior_no_switch])
        radius=max(abs(np.linalg.eigvals(np.asarray(alpha)/self.beta)))
        self.alpha=np.stack([np.asarray(alpha)*(float(r)/radius) for r in targets])
        self.radius=np.array([max(abs(np.linalg.eigvals(a/self.beta))) for a in self.alpha])

    def simulate(self,steps,rng,switch_decision=None):
        """Exact thinning, restarting the proposal envelope at known simulator switch."""
        z=np.zeros_like(self.beta); horizon=steps*self.dt; clock=0.
        switch=horizon if switch_decision is None else switch_decision*self.dt
        times,channels=[],[]
        while clock<horizon:
            bound=float(self.mu.sum()+z.sum())
            proposed=clock+rng.exponential(1/bound)
            if proposed>=switch>clock:
                z*=np.exp(-self.beta*(switch-clock))
                clock=switch
                continue
            if proposed>=horizon:break
            if proposed<=clock:raise FloatingPointError("thinning clock resolution")
            z*=np.exp(-self.beta*(proposed-clock))
            clock=proposed
            ch=np.searchsorted(np.cumsum(self.mu+z.sum(axis=1)),rng.random()*bound,side="right")
            if ch<self.m:
                times.append(clock); channels.append(int(ch))
                z[:,ch]+=self.alpha[int(clock>=switch),:,ch]
        return np.asarray(times),np.asarray(channels,dtype=int)

    def maps(self,A,J):
        """One-step expectation of edge excitation, bin counts, and plant response."""
        n=len(A); d,m=self.d,self.m; levels=[]
        D=np.zeros((m,d+1))
        for i in range(m):D[i,i*m:(i+1)*m]=1
        D[:,-1]=self.mu
        for alpha in self.alpha:
            g=np.zeros((d+1+m+n,d+1+m+n))
            for i in range(m):
                for j in range(m):
                    g[i*m+j,:d+1]=alpha[i,j]*D[j]
                    g[i*m+j,i*m+j]-=self.beta[i,j]
            g[d+1:d+1+m,:d+1]=D
            g[d+1+m:,:d+1]=J@D
            g[d+1+m:,d+1+m:]=A
            levels.append(expm(g*self.dt)[:,:d+1])
        return np.stack(levels)

    def _gap(self,z,logw,d):
        logw-=self.mu.sum()*d+np.sum(z*(-np.expm1(-self.beta*d))/self.beta,axis=(1,2))
        z*=np.exp(-self.beta*d)

    def causal_windows(self,times,channels,steps,horizon,maps):
        """Causal forecasts [step, horizon, count streams + rotor increments]."""
        m,d=self.m,self.d
        z=np.zeros((len(self.prior),m,m))
        logw=np.log(self.prior)
        i=0; results=[]; regime=[]; exc_mass=[]
        for j in range(steps):
            w=np.exp(logw-logsumexp(logw))
            L=min(horizon,steps-j)
            v=np.c_[z.reshape(len(w),-1),np.ones(len(w))]
            result=[]
            for k in range(L):
                mode=(j+k>=self.switches).astype(int)
                e=np.einsum("hij,hj->hi",maps[mode],v)
                result.append(w@e[:,d+1:])
                v=e[:,:d+1]
            results.append(np.stack(result))
            regime.append(w@(j>=self.switches))
            exc_mass.append(w@z.sum(axis=(1,2)))
            t=j*self.dt; end=(j+1)*self.dt
            mode=(j>=self.switches).astype(int)
            while i<len(times) and times[i]<end:
                s=float(times[i]); c=int(channels[i])
                self._gap(z,logw,s-t)
                logw+=np.log(self.mu[c]+z[:,c,:].sum(axis=1))
                z[:,:,c]+=self.alpha[mode,:,c]
                i+=1; t=s
            self._gap(z,logw,end-t)
            logw-=logsumexp(logw)
        return results,np.array(regime),np.array(exc_mass)

    def nominal_windows(self,steps,horizon,maps):
        # The same prior as the aware policy, but no event conditioning.
        z=np.c_[np.zeros((len(self.prior),self.d)),np.ones(len(self.prior))]
        means=[]
        for j in range(steps):
            mode=(j>=self.switches).astype(int)
            out=np.einsum("hij,hj->hi",maps[mode],z)
            means.append(self.prior@out[:,self.d+1:])
            z=out[:,:self.d+1]
        means=np.stack(means)
        return [means[j:j+horizon] for j in range(steps)]



class BatchMPC:
    """Positive-definite condensed QP with per-path linear terms and bounds."""
    def __init__(self,F,G,w,r,end,limit,cap,L,opts):
        self.F,self.G,self.limit,self.cap = F,G,limit,cap
        self.L=L; n=len(w)
        S=np.zeros((L+1,n,L))
        for k in range(L):
            S[k+1]=F@S[k]
            S[k+1,:,k]+=G
        self.W=np.r_[np.tile(w,L),end]
        self.S=S.reshape((L+1)*n,L)
        H=2*(self.S.T@(self.W[:,None]*self.S)+r*np.eye(L))
        C=np.eye(L) if cap is None else np.vstack((np.eye(L),S[1:,0,:]))
        self.H,self.C=H,C
        self.Hinv=cho_solve(cho_factor(H),np.eye(L))
        self.rho=opts["rho"]; self.tol=opts["absolute_tol"]; self.max_iter=opts["max_iter"]
        self.inverse=cho_solve(cho_factor(H+self.rho*C.T@C),np.eye(L))

    def solve(self,x,inc,linear):
        N,n=x.shape; L=self.L
        z0=np.zeros((N,L+1,n)); z0[:,0]=x
        for j in range(L):z0[:,j+1]=z0[:,j]@self.F.T+inc[:,j]
        a=z0.reshape(N,-1)
        f=(2*a*self.W+linear.reshape(N,-1))@self.S
        lo=np.full((N,L),-self.limit); hi=-lo
        if self.cap is not None:
            lo,hi=np.c_[lo,-self.cap-z0[:,1:,0]],np.c_[hi,self.cap-z0[:,1:,0]]
        u,ok,prim,dual=self.solve_condensed(f,lo,hi)
        first=np.where(ok,u[:,0],0.)
        lo1=lo[:,0]; hi1=hi[:,0]
        if self.cap is not None:
            lo1=np.maximum(lo1,(-self.cap-x[:,0])/self.G[0])
            hi1=np.minimum(hi1,(self.cap-x[:,0])/self.G[0])
        return np.clip(first,lo1,hi1),ok,prim,dual

    def solve_condensed(self,f,lo,hi):
        N=len(f)
        C,H,tol,rho=self.C,self.H,self.tol,self.rho
        x=-f@self.Hinv.T
        vx=x@C.T
        dual=np.max(np.abs(x@H+f),axis=1)
        violation=np.maximum(0.,np.maximum(np.max(lo-vx,axis=1),np.max(vx-hi,axis=1)))
        ok=(violation<=tol)&(dual<=tol)
        live=np.flatnonzero(~ok)
        xx=x[live]; z=np.clip(vx[live],lo[live],hi[live]); y=np.zeros_like(z)
        fl=f[live]; ll=lo[live]; uu=hi[live]
        for _ in range(self.max_iter):
            if len(live)==0:break
            xx=(-fl+rho*((z-y)@C))@self.inverse.T
            cx=xx@C.T
            z=np.clip(cx+y,ll,uu)
            y+=cx-z
            eps=np.max(np.abs(cx-z),axis=1)
            dd=np.max(np.abs(xx@H+fl+rho*(y@C)),axis=1)
            vv=np.maximum(0.,np.maximum(np.max(ll-cx,axis=1),np.max(cx-uu,axis=1)))
            yes=(eps<=tol)&(dd<=tol)
            x[live]=xx; dual[live]=dd; violation[live]=vv
            ok[live[yes]]=True
            keep=~yes
            live, z,y,fl,ll,uu=live[keep],z[keep],y[keep],fl[keep],ll[keep],uu[keep]
        return x,ok,violation,dual


def max_drawdown(equity):
    """Pathwise largest drop from prior high water mark, including start."""
    equity=np.asarray(equity)
    return np.max(np.maximum.accumulate(equity,axis=-1)-equity,axis=-1)


def linear_cost_hjb(q,t,a,b,end,c):
    """Exact finite-horizon unconstrained q'=u with a*q^2+b*u^2+c*q."""
    k=np.sqrt(a/b); P0=np.sqrt(a*b); ratio=end/P0
    z=k*t
    D=np.cosh(z)+ratio*np.sinh(z)
    integ=(np.sinh(z)+ratio*2*np.sinh(z/2)**2)/k
    P=P0*(np.sinh(z)+ratio*np.cosh(z))/D
    s=.5*c*integ/D
    return -(P*q+s)/b
