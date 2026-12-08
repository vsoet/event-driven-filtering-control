"""Reusable log-weight and systematic-resampling primitives."""
import numpy as np


def normalize(log_weights):
    """Normalize log weights, returning probabilities and pre-resampling ESS."""
    scores = np.asarray(log_weights, dtype=float)
    if scores.ndim != 1 or not len(scores) or np.isnan(scores).any() or np.isposinf(scores).any():
        raise ValueError("expected finite or negative-infinite one-dimensional log weights")
    maximum = np.max(scores)
    if not np.isfinite(maximum):
        raise ValueError("all particles have zero likelihood")
    weights = np.exp(scores - maximum)
    weights /= weights.sum()
    return weights, float(1 / (weights @ weights))


def systematic_resample(weights, rng):
    """Draw equally spaced points with one random origin and invert the CDF."""
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1 or not len(w) or not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError("expected a finite nonnegative weight vector")
    mass = w.sum()
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError("weights must have finite positive mass")
    cdf = np.cumsum(w / mass)
    cdf[-1] = 1.0
    strata = np.arange(len(w))
    points = (rng.random() + strata) / len(w)
    # Addition may round an interior point onto the excluded right endpoint.
    np.minimum(points, np.nextafter((strata + 1) / len(w), 0.0), out=points)
    return np.searchsorted(cdf, points, side="right")


def moments(samples, weights):
    """Weighted mean and marginal variances for an N x d particle array."""
    mean = weights @ samples
    return mean, weights @ np.square(samples - mean)
