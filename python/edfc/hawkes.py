"""Positive linear Hawkes dynamics with one exponential memory per directed edge."""
from functools import lru_cache
import operator

import numpy as np
from scipy.linalg import expm


class Hawkes:
    """alpha[m,l], beta[m,l] are the response of recipient m to source l."""

    def __init__(self, mu, alpha, beta):
        self.mu, self.alpha, self.beta = (
            np.array(x, dtype=float, copy=True) for x in (mu, alpha, beta)
        )
        if self.mu.ndim != 1 or not self.mu.size:
            raise ValueError("mu must be a nonempty vector")
        self.m = self.mu.size
        if self.alpha.shape != (self.m, self.m) or self.beta.shape != self.alpha.shape:
            raise ValueError("alpha and beta must be square, matching mu")
        if not all(np.isfinite(x).all() for x in (self.mu, self.alpha, self.beta)):
            raise ValueError("nonfinite Hawkes parameter")
        if np.any(self.mu <= 0) or np.any(self.alpha < 0) or np.any(self.beta <= 0):
            raise ValueError("require mu > 0, alpha >= 0 and beta > 0")
        self.branching = self.alpha / self.beta
        self.radius = float(np.max(np.abs(np.linalg.eigvals(self.branching))))
        if self.radius >= 1:
            raise ValueError("nonstationary Hawkes model: spectral radius >= 1")
        self.stationary_mean = np.linalg.solve(np.eye(self.m) - self.branching, self.mu)
        size = self.m ** 2
        # Vectorization is in row-major recipient x source order.
        generator = np.zeros((size + 1, size + 1))
        generator[:size, :size] = np.diag(-self.beta.ravel())
        for m in range(self.m):
            for l in range(self.m):
                j = m * self.m + l
                generator[j, l * self.m:(l + 1) * self.m] += self.alpha[m, l]
                generator[j, size] = self.alpha[m, l] * self.mu[l]
        for x in (self.mu, self.alpha, self.beta, self.branching, self.stationary_mean):
            x.setflags(write=False)
        self._generator = generator
        # Bound the cache per instance, to avoid retaining one-off models.
        self._forecast_maps = lru_cache(maxsize=64)(self._forecast_map)

    def _excitation(self, z):
        z = np.asarray(z, dtype=float)
        if z.shape != self.alpha.shape or not np.isfinite(z).all() or np.any(z < 0):
            raise ValueError("excitation must be a finite, nonnegative recipient-by-source matrix")
        return z

    @staticmethod
    def _dt(dt):
        dt = float(dt)
        if not np.isfinite(dt) or dt < 0:
            raise ValueError("interval length must be finite and nonnegative")
        return dt

    def decay(self, z, dt):
        return self._excitation(z) * np.exp(-self.beta * self._dt(dt))

    def intensity(self, z):
        return self.mu + self._excitation(z).sum(axis=1)

    def jump(self, z, channel):
        channel = operator.index(channel)
        if not 0 <= channel < self.m:
            raise ValueError("invalid event channel")
        result = self._excitation(z).copy()
        result[:, channel] += self.alpha[:, channel]
        return result

    def integrated_total(self, z, dt):
        """Total compensator along the *no-event* trajectory starting at z."""
        dt = self._dt(dt)
        z = self._excitation(z)
        return float(dt * self.mu.sum() + np.sum(z * (-np.expm1(-self.beta * dt)) / self.beta))

    def _forecast_map(self, dt):
        return expm(self._generator * dt)

    def mean_excitations(self, z, dt):
        """Conditional expectation allowing unobserved future events."""
        dt = self._dt(dt)
        return (self._forecast_maps(dt) @ np.r_[self._excitation(z).ravel(), 1.0])[:-1].reshape(
            self.alpha.shape
        )

    def simulate(self, horizon, rng, initial=None, max_events=1_000_000):
        """Ogata thinning on [0,horizon); fails rather than truncating a capped path."""
        horizon = self._dt(horizon)
        max_events = operator.index(max_events)
        if max_events < 1:
            raise ValueError("max_events must be positive")
        z = np.zeros_like(self.alpha) if initial is None else self._excitation(initial).copy()
        t = 0.0
        times, channels = [], []
        while t < horizon:
            envelope = float(self.mu.sum() + z.sum())
            if not np.isfinite(envelope):
                raise FloatingPointError("Hawkes intensity overflow")
            dt = rng.exponential(1.0 / envelope)
            next_t = t + dt
            if next_t >= horizon:
                break
            if next_t <= t:
                raise FloatingPointError("event time is below floating point resolution")
            t = next_t
            z *= np.exp(-self.beta * dt)
            intensity = self.mu + z.sum(axis=1)
            mass = float(rng.random()) * envelope
            totals = np.cumsum(intensity)
            channel = int(np.searchsorted(totals, mass, side="right"))
            if channel < self.m:
                if len(times) == max_events:
                    raise RuntimeError("Hawkes event cap exceeded")
                times.append(t)
                channels.append(channel)
                z[:, channel] += self.alpha[:, channel]
        return np.asarray(times, dtype=float), np.asarray(channels, dtype=int)
