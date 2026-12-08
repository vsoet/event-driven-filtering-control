"""Exact time update and asynchronous Gaussian measurement/jump update."""
import math

import numpy as np
from scipy.linalg import cho_factor, cho_solve, expm


def _sym(x):
    return (x + x.T) * 0.5


def discretize(A, B, Sigma, dt):
    """Return (Phi, G, Q) for drift A x + B u, Brownian loading Sigma and ZOH u."""
    A, B, Sigma = (np.asarray(x, dtype=float) for x in (A, B, Sigma))
    dt = float(dt)
    if A.ndim != 2 or A.shape[0] == 0 or A.shape[1] != A.shape[0]:
        raise ValueError("A must be a nonempty square matrix")
    n = A.shape[0]
    if any(x.ndim != 2 or x.shape[0] != n for x in (B, Sigma)):
        raise ValueError("B and Sigma must be matrices with A.shape[0] rows")
    if not math.isfinite(dt) or dt < 0 or not all(np.isfinite(x).all() for x in (A, B, Sigma)):
        raise ValueError("nonfinite input or negative interval")
    D = Sigma @ Sigma.T
    # Compute on a shorter interval and compose if the inverse-transition
    # block of the Van Loan exponential would otherwise become very large.
    growth = np.linalg.norm(A, ord=1) * dt
    if not np.isfinite(growth):
        raise FloatingPointError("transition scale overflow")
    squarings = max(0, math.ceil(math.log2(growth / 8))) if growth > 8 else 0
    h = math.ldexp(dt, -squarings)
    van = expm(h * np.block([[A, D], [np.zeros_like(A), -A.T]]))
    Phi = van[:n, :n]
    G = expm(h * np.block([[A, B], [np.zeros((B.shape[1], n + B.shape[1]))]]))[:n, n:]
    Q = _sym(van[:n, n:] @ Phi.T)
    for _ in range(squarings):
        G, Q, Phi = G + Phi @ G, _sym(Q + Phi @ Q @ Phi.T), Phi @ Phi
    if not all(np.isfinite(x).all() for x in (Phi, G, Q)):
        raise FloatingPointError("nonfinite discretized linear model")
    return Phi, G, Q


def predict(mean, cov, Phi, G, Q, u):
    """Carry a Gaussian mean/covariance across a constant-input no-jump segment."""
    return Phi @ mean + G @ u, _sym(Phi @ cov @ Phi.T + Q)


def jump(mean, cov, offset, jump_cov=None):
    """Apply a known offset or an independent conditional-Gaussian jump."""
    return mean + offset, cov if jump_cov is None else _sym(cov + jump_cov)


def update(mean, cov, H, R, y):
    """Joseph covariance update with innovation log likelihood."""
    H, R, y = (np.asarray(x, dtype=float) for x in (H, R, y))
    if H.ndim == 1:
        H = H[None, :]
    if R.ndim == 0:
        R = R.reshape((1, 1))
    if y.ndim == 0:
        y = y.reshape((1,))
    innov = y - H @ mean
    innovation_cov = _sym(H @ cov @ H.T + R)
    f = cho_factor(innovation_cov, lower=True)
    gain = cho_solve(f, H @ cov).T
    U = np.eye(len(mean)) - gain @ H
    posterior_cov = _sym(U @ cov @ U.T + gain @ R @ gain.T)
    value = -0.5 * (
        len(y) * math.log(2 * math.pi) + 2 * np.log(np.diag(f[0])).sum() + innov @ cho_solve(f, innov)
    )
    return mean + gain @ innov, posterior_cov, float(value)
