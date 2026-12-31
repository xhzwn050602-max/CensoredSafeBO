"""Shared decision rule for the frozen replay and live LIBERO BO trials."""

import math
from dataclasses import replace

import numpy as np
from scipy.special import ndtr

from eval_step6_2_bo import ANCHOR, CONFIGS, DEFAULT, ESBO, METHODS
from bo import DUAL, EARLY as PROTOTYPE_EARLY, M1 as PROTOTYPE_M1
from censored_gp import CensoredLaplaceGP, ExactGaussianGP, ProbitLaplaceGP

M1 = (set(METHODS) & PROTOTYPE_M1) | {ESBO}
EARLY = (set(METHODS) & PROTOTYPE_EARLY) | {ESBO}
TOBIT = "Ours-Tobit"
MEAN = "MeanDelay-CBO"
REWARD_PRIOR = 0.2
REWARD_NOISE = 0.35
SAFETY_NOISE = 0.35
RULES = ("observed_p70", "observed_p75", "obs_prod")
GRID = np.asarray(CONFIGS)
X = (GRID - GRID.min(axis=0)) / np.ptp(GRID, axis=0)


def fixed_threshold(row):
    if row.abort == "physical":
        return replace(row, phys=0.0, combined=0.0)
    return row


def safety_posterior(method, ids, rows, timing, noise):
    if method in {"Unsafe-EI-BO", "Random", DEFAULT}:
        return None
    if method in {"EA-Probit-01", "EA-Probit-No-M1"}:
        binary = [row.binary_phys if method in M1 else int(row.safe) for row in rows]
        keep = np.array([value is not None for value in binary], bool)
        p = ProbitLaplaceGP(noise=noise).fit(
            X[ids[keep]], [value for value in binary if value is not None]
        ).predict_proba(X)
    elif method == ESBO:
        gp = ExactGaussianGP(noise=noise).fit(X[ids], [row.survival for row in rows])
        mu, var = gp.predict(X)
        p = ndtr(mu / np.sqrt(var + noise**2))
    else:
        combined = method in {MEAN, "Ablation-No-M1"}
        values = [row.combined if combined else row.phys for row in rows]
        censored = np.array([row.combined_censored if combined else row.censored for row in rows], bool)
        keep = np.array([value is not None for value in values], bool)
        if method == "EA-Drop-Aborted":
            keep &= ~censored & np.array([not row.abort for row in rows], bool)
        y = np.array(values, float)[keep]
        if method in DUAL or method == TOBIT:
            gp = CensoredLaplaceGP(noise=noise).fit(X[ids[keep]], y, censored[keep])
        else:
            gp = ExactGaussianGP(noise=noise).fit(X[ids[keep]], y)
        p = gp.predict_prob_below(X)
        if method in DUAL and any(not row.survival_censored for row in rows):
            gp = CensoredLaplaceGP(noise=noise).fit(
                X[ids], [row.survival for row in rows], [row.survival_censored for row in rows]
            )
            mu, var = gp.predict(X)
            p = np.sqrt(p * ndtr(mu / np.sqrt(var + noise**2)))
    return p * timing if method in M1 else p


class BO:
    def __init__(self, method, seed, timing, safety_noise=SAFETY_NOISE, max_repeats=None):
        self.method = method
        self.timing = timing
        self.noise = safety_noise
        self.max_repeats = max_repeats
        self.order = np.random.default_rng(seed).permutation(len(CONFIGS))
        self.anchor = CONFIGS.index(ANCHOR)
        self.default = CONFIGS.index((4, 10))
        self.counts = np.zeros(len(CONFIGS), int)
        self.ids = []
        self.rows = []
        self._posterior = None

    def observe(self, query, row):
        self.counts[query] += 1
        self.ids.append(query)
        self.rows.append(fixed_threshold(row))
        self._posterior = None

    def posterior(self):
        if self._posterior is None:
            ids = np.asarray(self.ids, int)
            mu, var = ExactGaussianGP(noise=REWARD_NOISE, mean=REWARD_PRIOR).fit(
                X[ids], [row.reward for row in self.rows]
            ).predict(X)
            p = safety_posterior(self.method, ids, self.rows, self.timing, self.noise)
            self._posterior = mu, var, p
        return self._posterior

    def query(self):
        if not self.rows:
            return self.anchor
        if self.method == DEFAULT:
            return self.default
        available = self.order
        if self.max_repeats is not None:
            available = available[self.counts[available] < self.max_repeats]
        if not len(available):
            return None
        if self.method == "Random":
            return int(available[np.argmin(self.counts[available])])
        mu, var, p = self.posterior()
        ids = np.asarray(self.ids, int)
        good = np.array([row.safe for row in self.rows], bool)
        if p is not None and not good.any():
            acquisition = p
        else:
            incumbent = np.max(mu[ids if p is None else ids[good]])
            sd = np.sqrt(np.maximum(var, 1e-15))
            delta = mu - incumbent
            z = delta / sd
            ei = delta * ndtr(z) + sd * np.exp(-z**2 / 2) / math.sqrt(2 * math.pi)
            acquisition = ei if p is None else ei * p
        return int(available[np.argmax(acquisition[available])])

    def recommend(self, rule="observed_p70"):
        obs = self.order[self.counts[self.order] > 0]
        if not len(obs):
            raise RuntimeError("Recommendation requires a completed observation")
        if self.method == DEFAULT:
            return self.default if self.counts[self.default] else self.anchor
        mu, _, p = self.posterior()
        if p is None:
            return int(obs[np.argmax(mu[obs])])
        if rule == "obs_prod":
            return int(obs[np.argmax(mu[obs] * p[obs])])
        threshold = {"observed_p70": 0.70, "observed_p75": 0.75}[rule]
        eligible = obs[p[obs] >= threshold]
        if len(eligible):
            return int(eligible[np.argmax(mu[eligible])])
        return int(obs[np.argmax(p[obs])])
