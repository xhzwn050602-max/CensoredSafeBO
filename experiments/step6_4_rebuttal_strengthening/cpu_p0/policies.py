
"""Finite-grid policies and the reference-compatible compute timer."""
from __future__ import annotations

import math
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
from scipy.linalg import cho_solve
from scipy.optimize import linprog
from scipy.special import ndtr
from scipy.stats import beta, binom

import step62d_bo as reference
from censored_gp import CensoredLaplaceGP, ExactGaussianGP, LENGTHSCALES, matern52_ard
from run_gap3_cpu_ablations import AblationBO


TOBIT = reference.TOBIT
NO_M1 = "Ablation-No-M1"


class ReplayBO(reference.BO):
    """Reuse archived decisions with the ledger-specific initializer."""

    def __init__(self, method, seed, timing, repeats):
        if (4, 10) in reference.CONFIGS:
            super().__init__(method, seed, timing, max_repeats=repeats)
        else:
            from eval_step6_3_jit10hz_bo import JitBO
            JitBO.__init__(self, method, seed, timing, range(repeats))


def cvar_bounds(delays, weights, s, radius, alpha, d_min, d_max):
    """Exact worst-case tail transportation plus the draft's Lipschitz cap."""
    losses = np.maximum(delays - s, 0) / s
    order = np.argsort(delays)[::-1]
    tail_mass = np.minimum(weights[order], np.maximum(0, alpha - np.r_[0, np.cumsum(weights[order][:-1])]))
    empirical = tail_mass @ losses[order] / alpha
    ceiling = max(0, d_max - s) / s
    bound = min(ceiling, empirical + radius / (alpha * s))

    # For a fixed destination measure CVaR is the best alpha-mass submeasure.
    # Transport that submeasure and leave the remaining source mass at identity.
    # On [d_min,d_max] loss and cost are piecewise linear with integer knots.
    support = np.arange(d_min, d_max + 1)
    target_losses = np.maximum(support - s, 0) / s
    if weights[delays == d_max].sum() >= alpha - 1e-12 or ceiling == 0:
        return float(ceiling), float(bound), float(empirical)
    # Independent check: the largest source atoms dominate smaller ones.
    # Assign transport to their ceiling moves in decreasing gain/cost order.
    d = delays[order]
    available_cost = tail_mass * (d_max - d)
    slope = np.divide(ceiling - losses[order], d_max - d, out=np.zeros(len(d)), where=d < d_max)
    moves = np.argsort(slope)[::-1]
    costs = available_cost[moves]
    spent = np.minimum(costs, np.maximum(0, radius - np.r_[0, np.cumsum(costs[:-1])]))
    greedy = empirical + spent @ slope[moves] / alpha
    n = len(delays)
    a_ub = np.vstack((np.kron(np.eye(n), np.ones(len(support))),
                      abs(delays[:, None] - support[None, :]).reshape(1, -1)))
    lp = linprog(-np.tile(target_losses, n) / alpha, A_ub=a_ub, b_ub=np.r_[weights, radius],
                 A_eq=np.ones((1, n * len(support))), b_eq=[alpha], method="highs")
    if not lp.success or -lp.fun > bound + 1e-9 or not np.isclose(-lp.fun, greedy, atol=1e-9):
        raise ValueError(f"CVaR transport failed or exceeded bound: {lp.message}, {lp.fun}, {bound}")
    return float(-lp.fun), float(bound), float(empirical)


class AblatedBO(AblationBO):
    """Use the archived No-M1 safety model for both CEI and EIpu."""

    def __init__(self, seed, timing, max_repeats, use_eipu):
        super().__init__(NO_M1, seed, timing, max_repeats=max_repeats, use_eipu=use_eipu)


class AdaptiveBO(ReplayBO):
    """Update cell-specific timing beta means and switch on an exact binomial check."""

    def __init__(self, seed, timing, max_repeats, settings):
        super().__init__(TOBIT, seed, timing.copy(), repeats=max_repeats)
        self.prior_p = np.clip(timing, 1e-3, 1 - 1e-3)
        self.settings = settings
        self.passes = np.zeros(len(timing), int)
        self.labels = np.zeros(len(timing), int)
        self.switched = np.zeros(len(timing), bool)

    def observe(self, query, row):
        super().observe(query, row)
        if row.abort == "physical":
            return
        self.labels[query] += 1
        self.passes[query] += row.abort != "timing" and row.combined <= 0
        n, k = self.labels[query], self.passes[query]
        prior = self.prior_p[query]
        strength = self.settings["prior_strength"]
        self.timing[query] = (strength * prior + k) / (strength + n)
        if n >= self.settings["minimum_labels"] and binom.cdf(k, n, prior) <= self.settings["contradiction_p"]:
            self.switched[query] = True

    def posterior(self):
        cached = self._posterior is not None
        mu, var, p = super().posterior()
        if not cached and self.switched.any():
            ids = np.asarray(self.ids)
            combined = CensoredLaplaceGP(noise=self.noise).fit(
                reference.X[ids], [r.combined for r in self.rows], [r.combined_censored for r in self.rows]
            ).predict_prob_below(reference.X)
            p[self.switched] = combined[self.switched]
        return mu, var, p


class DROBO(ReplayBO):
    def __init__(self, seed, repeats, risk, limit):
        self.risk = risk
        self.feasible = risk <= limit
        # First use the common anchor when it passes the timing certificate.
        super().__init__(TOBIT, seed, np.ones(len(risk)), repeats=repeats)
        if self.feasible.any() and not self.feasible[self.anchor]:
            self.anchor = int(np.argmin(risk))
        self.mask = self.feasible.copy()
        # A deterministic least-risk fallback provides a defined recommendation
        # even if the certificate rules out the whole grid.
        if not self.feasible.any():
            self.anchor = int(np.argmin(risk))
            self.mask[self.anchor] = True
        self.order = self.order[self.mask[self.order]]


class IndependentArms(ReplayBO):
    """Shared arm counts with no spatial smoothing."""

    def __init__(self, seed, timing, repeats, bandit, config):
        super().__init__(NO_M1, seed, timing, repeats=repeats)
        self.bandit = bandit
        self.threshold = config["recommendation_p"]
        self.prior = config["bandit"]["beta_prior"]
        self.confidence = config["bandit"]["confidence"]
        self.safe_count = np.zeros(len(timing), int)
        self.reward_count = np.zeros(len(timing), int)

    def observe(self, query, row):
        super().observe(query, row)
        self.safe_count[query] += row.safe
        self.reward_count[query] += row.reward

    def posterior(self):
        a, b = self.prior
        p = (self.safe_count + a) / (self.counts + a + b)
        reward = (self.reward_count + a) / (self.counts + a + b)
        return reward, None, p

    def query(self):
        if not self.rows:
            return self.anchor
        available = self.order[self.counts[self.order] < self.max_repeats]
        if not len(available):
            return None
        if not self.bandit:
            return int(available[np.argmin(self.counts[available])])
        a, b = self.prior
        n = self.counts[available]
        k = self.safe_count[available]
        safe_ucb = beta.ppf(self.confidence, a + k, b + n - k)
        viable = available[safe_ucb >= self.threshold]
        if not len(viable):
            return int(available[np.argmax(safe_ucb)])
        n = self.counts[viable]
        k = self.reward_count[viable]
        reward_ucb = beta.ppf(self.confidence, a + k, b + n - k)
        return int(viable[np.argmax(reward_ucb)])

    def recommend(self, rule="observed_p70"):
        obs = self.order[self.counts[self.order] > 0]
        safety = self.safe_count[obs] / self.counts[obs]
        eligible = obs[safety >= self.threshold]
        if len(eligible):
            return int(eligible[np.argmax(self.reward_count[eligible] / self.counts[eligible])])
        return int(obs[np.argmax(safety)])


class SafeOpt(ReplayBO):
    """Multi-output discrete SafeOpt with GP-based expander tests."""

    def __init__(self, seed, timing, repeats, known_safe, config):
        super().__init__(NO_M1, seed, timing, repeats=repeats)
        self.anchor = known_safe
        self.threshold = config["recommendation_p"]
        self.settings = config["safeopt"]
        self.safe_set = np.array([self.anchor])
        self.maximizers = np.array([], int)
        self.expanders = np.array([], int)

    def posterior(self):
        if self._posterior is None:
            grid = reference.X
            ids = np.asarray(self.ids)
            g = self.settings
            objective = ExactGaussianGP(noise=reference.REWARD_NOISE, mean=reference.REWARD_PRIOR)
            safety = ExactGaussianGP(noise=g["safety_noise"], mean=g["safety_prior"],
                                     variance=g["safety_variance"])
            objective.fit(grid[ids], [r.reward for r in self.rows])
            safety.fit(grid[ids], [int(r.safe) for r in self.rows])
            mean, var = objective.predict(grid)
            mu, v = safety.predict(grid)
            centers = np.array([mean, mu])
            radius = g["confidence_width"] * np.sqrt([var, v])
            self.lower, self.upper = centers - radius, centers + radius
            certified = self.lower[1] >= self.threshold
            certified[self.anchor] = True
            self.safe_set = self.order[certified[self.order]]
            self.maximizers = self.safe_set[
                self.upper[0, self.safe_set] >= self.lower[0, self.safe_set].max()]
            unsafe = self.order[~certified[self.order]]
            # Optimistic fictitious observation at u_t(x). Use the exact
            # rank-one posterior update for the safety GP's current factor.
            kernel = matern52_ard(grid, variance=safety.variance)
            k = safety._kernel(safety.X, grid)
            cov = kernel - k.T @ cho_solve(safety.factor, k)
            den = v + safety.noise**2
            optimistic = mu[:, None] + cov * ((self.upper[1] - mu) / den)[None, :]
            deviation = np.sqrt(np.maximum(0, v[:, None] - cov**2 / den[None, :]))
            possible = optimistic - g["confidence_width"] * deviation >= self.threshold
            self.expanders = self.safe_set[np.any(possible[np.ix_(unsafe, self.safe_set)], axis=0)]
            self._posterior = mean, var, np.clip(mu, 0, 1)
        return self._posterior

    def query(self):
        if not self.rows:
            return self.anchor
        self.posterior()
        candidate = self.order[np.isin(self.order, np.union1d(self.expanders, self.maximizers))]
        candidate = candidate[self.counts[candidate] < self.max_repeats]
        if not len(candidate):
            return None
        width = (self.upper - self.lower).max(axis=0)
        return int(candidate[np.argmax(width[candidate])])

    def recommend(self, rule="observed_p70"):
        self.posterior()
        visited = self.safe_set[self.counts[self.safe_set] > 0]
        return int(visited[np.argmax(self.lower[0, visited])])


class ComputeTimer:
    """Clock the unaltered GP fit bodies, posterior prediction, and CEI."""

    def __init__(self):
        self.steps = []
        self.durations = {}

    def gp(self, cls, key):
        timer = self

        class TimedGP(cls):
            def fit(self, *args, **kwargs):
                start = perf_counter_ns()
                value = super().fit(*args, **kwargs)
                timer.durations[key] = perf_counter_ns() - start
                return value

        return TimedGP

    def query(self, bo):
        if not bo.rows or np.all(bo.counts >= bo.max_repeats):
            return bo.query()
        with patch.multiple(reference, CensoredLaplaceGP=self.gp(CensoredLaplaceGP, "tobit_fit_ns"),
                            ExactGaussianGP=self.gp(ExactGaussianGP, "reward_fit_ns")):
            self.durations = {}
            start = perf_counter_ns()
            bo.posterior()
            self.durations["posterior_ns"] = perf_counter_ns() - start
        start = perf_counter_ns()
        query = bo.query()
        self.durations["acquisition_ns"] = perf_counter_ns() - start
        self.steps.append(self.durations)
        return query


def scaled_gp(cls, scale):
    def with_scale(**kwargs):
        return cls(lengthscales=tuple(x * scale for x in LENGTHSCALES), **kwargs)
    return with_scale
