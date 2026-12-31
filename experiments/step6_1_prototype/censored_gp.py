"""Mat?rn-5/2 Gaussian and Laplace GP regression on normalized coordinates."""
import math

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.special import erfcx, log_ndtr, ndtr
from scipy.spatial.distance import cdist

LENGTHSCALES = (0.28, 0.35)
NOISE = 0.25
VARIANCE = 1.0


def matern52_ard(X, Z=None, lengthscales=LENGTHSCALES, variance=VARIANCE):
    X = np.atleast_2d(X) / lengthscales
    Z = X if Z is None else np.atleast_2d(Z) / lengthscales
    q = math.sqrt(5) * cdist(X, Z)
    return variance * (1 + q + q**2 / 3) * np.exp(-q)


def _mills(u):
    tail = u < -25
    ratio = np.empty_like(u)
    ratio[tail] = math.sqrt(2 / math.pi) / erfcx(-u[tail] / math.sqrt(2))
    # The leading tail expansion is -u - 1/u. The scaled erfc
    # preserves the higher-order terms needed by the curvature test.
    with np.errstate(under="ignore"):
        ratio[~tail] = np.exp(-0.5 * u[~tail]**2 - 0.5 * math.log(2 * math.pi)
                              - log_ndtr(u[~tail]))
    return ratio


def tobit_terms(f, values, censored, sigma=1., thresholds=None):
    """Return log likelihood, gradient, and negative Hessian diagonal."""
    f, values = np.asarray(f, float), np.asarray(values, float)
    c = np.asarray(censored, bool)
    b = values if thresholds is None else np.asarray(thresholds, float)
    z = (values - f) / sigma
    ll = -0.5 * z**2 - math.log(sigma * math.sqrt(2 * math.pi))
    grad = z / sigma
    W = np.full_like(f, sigma**-2)
    u = (f[c] - b[c]) / sigma
    h = _mills(u)
    ll[c], grad[c], W[c] = log_ndtr(u), h / sigma, h * (h + u) / sigma**2
    return ll, grad, W


def probit_terms(f, y, noise):
    sign = 2 * np.asarray(y, float) - 1
    u = sign * f / noise
    h = _mills(u)
    return log_ndtr(u), sign * h / noise, h * (h + u) / noise**2


class ExactGaussianGP:
    def __init__(self, lengthscales=LENGTHSCALES, variance=VARIANCE,
                 noise=NOISE, mean=0.):
        self.lengthscales = lengthscales
        self.variance = variance
        self.noise = noise
        self.mean = mean

    def _kernel(self, X, Z=None):
        return matern52_ard(X, Z, self.lengthscales, self.variance)

    def fit(self, X, y):
        self.X = np.array(X, float).reshape(-1, 2)
        K = self._kernel(self.X)
        K.flat[::len(K) + 1] += self.noise**2
        if len(K):
            self.factor = cho_factor(K, lower=True)
            self.alpha = cho_solve(self.factor, np.asarray(y) - self.mean)
        return self

    def predict(self, Xstar):
        if not len(self.X):
            return np.full(len(Xstar), self.mean), np.full(len(Xstar), self.variance)
        k = self._kernel(self.X, Xstar)
        mu = self.mean + k.T @ self.alpha
        var = self.variance - np.sum(k * cho_solve(self.factor, k), axis=0)
        return mu, np.maximum(var, 0)

    def predict_prob_below(self, Xstar, threshold=0.):
        mu, var = self.predict(Xstar)
        return ndtr((threshold - mu) / np.sqrt(var + self.noise**2))


class CensoredLaplaceGP(ExactGaussianGP):
    def fit(self, X, values, censored=None, thresholds=None):
        if censored is None:
            censored = np.zeros(len(values), bool)
        return self._fit(X, lambda f: tobit_terms(f, values, censored, self.noise, thresholds))

    def _fit(self, X, terms):
        self.X = np.array(X, float).reshape(-1, 2)
        n = len(self.X)
        if n == 0:
            return self
        K = self._kernel(self.X)
        K.flat[::n + 1] += 1e-9
        self.K = K
        prior = np.linalg.cholesky(K)
        identity = np.eye(n)
        a = np.zeros(n)
        # Newton in prior-whitened coordinates is algebraically equivalent
        # to Algorithm 3.1 and avoids inversion with repeated locations.
        for _ in range(80):
            f = self.mean + prior @ a
            ll, g, W = terms(f)
            grad = prior.T @ g - a
            H = identity + prior.T @ (W[:, None] * prior)
            step = cho_solve(cho_factor(H, lower=True), grad)
            if np.max(np.abs(step)) < 1e-10:
                break
            old = ll.sum() - 0.5 * (a @ a)
            scale = 1.
            while scale >= 2**-20:
                candidate = a + scale * step
                new = terms(self.mean + prior @ candidate)[0].sum() - 0.5 * (candidate @ candidate)
                if new >= old - 1e-12:
                    a = candidate
                    break
                scale *= 0.5
            else:
                raise RuntimeError("Laplace line search failed")
        else:
            raise RuntimeError("Laplace MAP did not converge")
        self.f = self.mean + prior @ a
        _, self.grad, W = terms(self.f)
        self.sqrt_W = np.sqrt(W)
        self.L = np.linalg.cholesky(identity + self.sqrt_W[:, None] * K * self.sqrt_W)
        return self

    def predict(self, Xstar):
        if not len(self.X):
            return super().predict(Xstar)
        k = self._kernel(self.X, Xstar)
        q = solve_triangular(self.L, self.sqrt_W[:, None] * k, lower=True)
        return self.mean + k.T @ self.grad, np.maximum(self.variance - np.sum(q**2, axis=0), 0)


class ProbitLaplaceGP(CensoredLaplaceGP):
    def fit(self, X, y):
        return self._fit(X, lambda f: probit_terms(f, y, self.noise))

    def predict_proba(self, Xstar):
        mu, var = self.predict(Xstar)
        return ndtr(mu / np.sqrt(var + self.noise**2))


def estimate_timing_feasibility(profile_delays, profile_weights, s, tau_u, T_max, rng):
    delays = np.asarray(profile_delays, float)
    weights = np.asarray(profile_weights, float)
    weights = weights / weights.sum()
    cycle_cost = weights @ (delays + s)
    steady = (weights @ np.maximum(delays - s, 0)) / cycle_cost
    cycles = max(2, int(T_max // cycle_cost))
    draws = rng.choice(delays, size=(2000, cycles), p=weights)
    ratios = np.maximum(draws - s, 0).sum(axis=1) / (draws + s).sum(axis=1)
    return float(steady), max(1e-3, float(np.mean(ratios <= tau_u)))
