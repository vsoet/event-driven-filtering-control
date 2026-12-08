"""Synthetic constrained control: condensed QP, Riccati and independent DP."""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple
import numpy as np
from scipy.linalg import cho_factor, cho_solve, expm


class QPSolution(NamedTuple):
    x: np.ndarray
    success: bool
    iterations: int
    primal_inf: float
    dual_inf: float


def _qp_inputs(H, f, C, lower, upper):
    H, f, C, lower, upper = [np.asarray(x, dtype=float) for x in (H,f,C,lower,upper)]
    if H.ndim != 2 or H.shape[0] == 0 or H.shape[0] != H.shape[1]:
        raise ValueError("H must be nonempty square")
    n = H.shape[0]
    if (f.shape != (n,) or C.ndim != 2 or C.shape[1] != n or not len(C)
            or lower.shape != (len(C),) or upper.shape != (len(C),)):
        raise ValueError("inconsistent QP dimensions")
    if (not all(np.isfinite(x).all() for x in (H,f,C)) or
        np.isnan(lower).any() or np.isnan(upper).any() or
        np.isposinf(lower).any() or np.isneginf(upper).any() or (lower > upper).any()):
        raise ValueError("invalid QP inputs or bounds")
    if not np.allclose(H, H.T, rtol=0, atol=1e-12):
        raise ValueError("H must be symmetric")
    cho_factor(H)
    return H, f, C, lower, upper


def solve_qp(H, f, C, lower, upper, rho=1.0, tol=1e-8, max_iter=12000):
    """Solve .5*x.T H x+f.T x, lower<=C x<=upper via scaled ADMM.

    Returns (x, success, iterations, max bound violation, stationarity inf norm).
    Convergence also requires ||Cx-z||_infty <= tol. No claim of infeasibility
    is made if the iteration budget expires.
    """
    H,f,C,lower,upper = _qp_inputs(H,f,C,lower,upper)
    if min(rho,tol) <= 0 or not np.isfinite(rho+tol) or max_iter < 1:
        raise ValueError("invalid ADMM parameters")
    system = cho_factor(H+rho*(C.T@C))
    x = np.zeros(len(f))
    z = np.clip(C@x, lower, upper)
    y = np.zeros(len(C))
    for k in range(1,max_iter+1):
        x = cho_solve(system,-f+rho*(C.T@(z-y)), check_finite=False)
        cx = C@x
        z = np.clip(cx+y, lower, upper)
        y += cx-z
        equality = float(np.max(np.abs(cx-z)))
        dual = float(np.max(np.abs(H@x+f+rho*(C.T@y))))
        if equality <= tol and dual <= tol:
            break
    primal = max(0.,float(np.max(lower-cx)),float(np.max(cx-upper)))
    return QPSolution(x, equality<=tol and dual<=tol, k, primal,dual)


def analytic_hjb_curvature(t_to_go, q, r, terminal):
    """V(x,t)=P(T-t)*x*x for dx=u dt, integral q*x*x+r*u*u."""
    if min(q, r) <= 0 or terminal < 0 or t_to_go < 0:
        raise ValueError("positive state/control costs and nonnegative horizon required")
    p = (q*r)**.5
    h = np.tanh(t_to_go*(q/r)**.5)
    return p*(terminal+p*h)/(p+terminal*h)


def discrete_riccati_curvature(dt, steps, q, r, terminal):
    p = terminal
    for _ in range(steps):
        p = dt*q + p - (dt*p)**2/(dt*r + dt**2*p)
    return p


def inventory_dp(price, x0, cap, rate, dt, q, r, terminal, *, grid_points, action_points):
    """Independent Bellman grid: affine interpolation in inventory and feasible rate grid."""
    grid = np.linspace(-cap,cap,grid_points)
    lower, upper = np.maximum(-rate,(-cap-grid)/dt), np.minimum(rate,(cap-grid)/dt)
    actions = lower[:,None]+(upper-lower)[:,None]*np.linspace(0,1,action_points)
    next_inventory = np.clip(grid[:,None]+dt*actions, -cap, cap)
    values = terminal*grid**2
    for c in reversed(price):
        value = (dt*q*grid**2+c*grid)[:,None]+dt*r*actions**2+np.interp(
            next_inventory,grid,values)
        which = np.argmin(value,axis=1)
        values = value[np.arange(len(grid)),which]
    return float(np.interp(x0,grid,values))


@dataclass(frozen=True)
class CondensedMPC:
    """Single-input linear MPC. Costs apply at state grid heads + terminal."""
    transition: np.ndarray
    input_map: np.ndarray
    state_weights: np.ndarray
    rate_weight: float
    terminal_weights: np.ndarray
    rate_limit: float
    inventory_cap: float | None = None

    def problem(self, x0, increments, state_linear):
        A, B = self.transition, self.input_map
        L,n = increments.shape
        affine = np.zeros((L+1,n)); affine[0] = x0
        response = np.zeros((L+1,n,L))
        for k in range(L):
            affine[k+1] = A@affine[k]+increments[k]
            response[k+1] = A@response[k]
            response[k+1,:,k] += B
        weights = np.vstack((np.broadcast_to(self.state_weights,(L,n)),self.terminal_weights))
        flat = response.reshape((L+1)*n,L)
        H = 2*(flat.T@(weights.ravel()[:,None]*flat)+self.rate_weight*np.eye(L))
        f = 2*flat.T@(weights*affine).ravel()+flat.T@state_linear.ravel()
        C = np.eye(L)
        lower = np.full(L,-self.rate_limit); upper = -lower
        if self.inventory_cap is not None:
            if n != 1 or abs(affine[0,0]) > self.inventory_cap+1e-10:
                raise ValueError("inventory state outside modeled constraint")
            C = np.vstack((C,response[1:,0,:]))
            lower = np.r_[lower,-self.inventory_cap-affine[1:,0]]
            upper = np.r_[upper, self.inventory_cap-affine[1:,0]]
        constant = float(np.sum(weights*affine**2+state_linear*affine))
        return H,f,C,lower,upper,constant

    def first(self,x,inc,c,opts):
        sol = solve_qp(*self.problem(x,inc,c)[:-1],rho=opts["rho"],
                       tol=opts["absolute_tol"],max_iter=opts["max_iter"])
        u = float(sol.x[0]) if sol.success else 0.
        lo, hi = -self.rate_limit,self.rate_limit
        if self.inventory_cap is not None:
            lo = max(lo,(-self.inventory_cap-float(x[0]))/self.input_map[0])
            hi = min(hi,( self.inventory_cap-float(x[0]))/self.input_map[0])
        return float(np.clip(u,lo,hi)), sol


class HawkesForecast:
    """Exact interval expected counts and expected linear-plant increments.

    Augment z with constant one and either integrated count or zero-origin
    linear response to mean impulsive forcing. z is recipient-by-source.
    """
    def __init__(self, mu, alpha, beta, dt, plant_A=None, mark_map=None):
        mu,alpha,beta = map(np.asarray,(mu,alpha,beta))
        m = len(mu); d = m*m
        output = m if plant_A is None else len(plant_A)
        mat = np.zeros((d+1+output,d+1+output))
        intensity = np.zeros((m,d+1))
        for i in range(m):
            intensity[i,i*m:(i+1)*m] = 1
        intensity[:,-1] = mu
        for i in range(m):
            for j in range(m):
                mat[i*m+j,:d+1] = alpha[i,j]*intensity[j]
                mat[i*m+j,i*m+j] -= beta[i,j]
        if plant_A is None:
            mat[d+1:,:d+1] = intensity
        else:
            mat[d+1:,:d+1] = mark_map @ intensity
            mat[d+1:,d+1:] = plant_A
        self.m=m; self.d=d; self.output=output
        self.step=expm(dt*mat)

    def intervals(self, z, steps):
        v = np.r_[np.asarray(z).reshape(self.d),1.,np.zeros(self.output)]
        result = []
        for _ in range(steps):
            v = self.step@v
            result.append(v[self.d+1:].copy())
            v[self.d+1:] = 0
        return np.asarray(result)
