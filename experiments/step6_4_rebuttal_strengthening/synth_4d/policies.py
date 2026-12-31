"""Matched BO policies, with independent-arm controls and finite-grid SafeOpt."""
import math

import numpy as np
from scipy.special import betaincinv, ndtr
from scipy.spatial.distance import cdist

from censored_gp import CensoredLaplaceGP, ExactGaussianGP, ProbitLaplaceGP


TOBIT = "Ours-Tobit (b_i=0)"
DUAL = "Ours-DualCensored"
OVERSHOOT = "Ours-Tobit (b_i=R, Overshoot)"
PROBIT = "EA-Probit-01"
CLIPPED = "EA-Clipped-Naive"
DROP = "EA-Drop-Aborted"
COST = "CostDiv-Trap (EI_pu)"
MEAN = "MeanDelay-CBO"
SAFEOPT = "SafeOpt"
GUARDED_SAFEOPT = "Guarded-SafeOpt"
ROUND_ROBIN = "Guarded-RoundRobin"
BANDIT = "Safe-UCB-Bandit"
RANDOM = "Random"
CEI = {TOBIT, DUAL, OVERSHOOT, PROBIT, CLIPPED, DROP, COST, MEAN}
ARM_METHODS = {ROUND_ROBIN, BANDIT, RANDOM}
SAFEOPT_METHODS = {SAFEOPT, GUARDED_SAFEOPT}
M1 = (CEI - {MEAN}) | {ROUND_ROBIN, BANDIT}
GUARDED = M1 | {GUARDED_SAFEOPT}


def expected_improvement(mu, variance, incumbent):
    sd = np.sqrt(np.maximum(variance, 1e-15))
    delta = mu - incumbent
    z = delta / sd
    return delta * ndtr(z) + sd * np.exp(-z**2 / 2) / math.sqrt(2 * math.pi)


def posterior_physical(method, x, ids, rows, gp):
    observed = np.asarray([r.physical is not None for r in rows], bool)
    y = np.asarray([r.physical for r in rows], float)[observed]
    aborted = np.array([r.abort == "physical" for r in rows], bool)[observed]
    risk_args = dict(lengthscales=gp["lengthscales"][:x.shape[1]],
                     mean=gp["log_risk_mean"], variance=gp["log_risk_variance"],
                     noise=gp["log_risk_noise"])
    if method == PROBIT:
        risk_args["mean"] *= -1
        model = ProbitLaplaceGP(**risk_args).fit(x[ids[observed]], ~aborted)
        return model.predict_proba(x)
    if method == CLIPPED:
        model = ExactGaussianGP(**risk_args).fit(x[ids[observed]], np.where(aborted, 0, y))
    elif method == DROP:
        model = ExactGaussianGP(**risk_args).fit(x[ids[observed][~aborted]], y[~aborted])
    else:
        threshold = y if method == OVERSHOOT else np.zeros(len(y))
        model = CensoredLaplaceGP(**risk_args).fit(x[ids[observed]], y, aborted, threshold)
    return model.predict_prob_below(x)


class Policy:
    def __init__(self, method, x, anchor, timing, config, order):
        self.method = method
        self.x = x
        self.anchor = anchor
        self.timing = timing
        self.config = config
        self.threshold = config["feasibility"]
        self.order = order
        self.counts = np.zeros(len(x), int)
        self.ids = []
        self.rows = []
        gp = config["gp"]
        self.lengthscales = gp["lengthscales"][:x.shape[1]]
        if method not in ARM_METHODS:
            self.reward_gp = ExactGaussianGP(
                self.lengthscales, gp["reward_variance"], gp["reward_noise"], gp["reward_mean"])
        if method in SAFEOPT_METHODS:
            lipschitz = config["safeopt"]["normalized_lipschitz"]
            self.reach_penalty = lipschitz * cdist(x, x)
            self.lower = np.full(len(x), -np.inf)
            self.upper = np.full(len(x), np.inf)
            self.lower[anchor] = self.threshold

    def observe(self, query, row):
        self.ids.append(query)
        self.rows.append(row)
        self.counts[query] += 1

    def posterior(self):
        if self.method in ARM_METHODS:
            return self.arm_posterior()
        x, rows = self.x, self.rows
        ids = np.asarray(self.ids, int)
        gp = self.config["gp"]
        self.mu, self.var = self.reward_gp.fit(x[ids], [r.reward for r in rows]).predict(x)
        if self.method in SAFEOPT_METHODS:
            self.safeopt_posterior(ids)
        elif self.method == MEAN:
            model = ExactGaussianGP(self.lengthscales, gp["log_risk_variance"],
                                    gp["log_risk_noise"], gp["log_risk_mean"])
            self.safety = model.fit(x[ids], [r.mean_delay_risk for r in rows]).predict_prob_below(x)
        else:
            self.safety = posterior_physical(self.method, x, ids, rows, gp)
            self.cost = None
            if self.method in {DUAL, COST}:
                self.survival_posterior(ids)
            self.safety *= self.timing

    def survival_posterior(self, ids):
        if self.method == DUAL:
            times = [r.survival for r in self.rows]
            uncensored = np.asarray([r.physical_event for r in self.rows], bool)
        else:
            horizon = self.config["environment"]["horizon"]
            times = [math.log(r.steps / horizon) for r in self.rows]
            uncensored = np.asarray([bool(r.abort) for r in self.rows], bool)
        if not uncensored.any():
            return
        gp = self.config["gp"]
        survival = CensoredLaplaceGP(self.lengthscales, gp["survival_variance"],
                                     gp["survival_noise"], gp["survival_mean"])
        survival.fit(self.x[ids], times, ~uncensored)
        mu, var = survival.predict(self.x)
        sigma = np.sqrt(var + survival.noise**2)
        p_full = ndtr(mu / sigma)
        if self.method == DUAL:
            self.safety = np.sqrt(self.safety * p_full)
        else:
            frac = np.exp(mu + sigma**2 / 2) * ndtr((-mu - sigma**2) / sigma) + p_full
            env = self.config["environment"]
            # Add the same startup-delay estimate to every candidate. The survival
            # GP models elapsed time to either kind of guard stop.
            startup = env["latency"]["intercept_seconds"]
            self.cost = (env["reset_seconds"] + startup + env["horizon"] * env["step_seconds"] * frac
                         + env["abort_recovery_seconds"] * (1 - p_full))

    def safeopt_posterior(self, ids):
        p = self.config["safeopt"]
        model = ExactGaussianGP(self.lengthscales, p["safety_variance"],
                                p["safety_noise"], p["safety_mean"])
        mean, variance = model.fit(self.x[ids], [r.safe for r in self.rows]).predict(self.x)
        self.safety = np.clip(mean, 0, 1)
        width = p["confidence_multiplier"] * np.sqrt(variance)
        lo, hi = np.clip(mean - width, 0, 1), np.clip(mean + width, 0, 1)
        # Keep accumulated certificates. When approximate intervals disagree,
        # preserve their previous intersection rather than creating an empty interval.
        lower, upper = np.maximum(self.lower, lo), np.minimum(self.upper, hi)
        valid = lower <= upper
        self.lower[valid], self.upper[valid] = lower[valid], upper[valid]
        self.upper[self.anchor] = max(self.upper[self.anchor], self.threshold)
        self.certified = self.lower >= self.threshold
        reachable = np.max(self.lower[self.certified, None] - self.reach_penalty[self.certified], axis=0)
        self.certified |= reachable >= self.threshold

    def arm_posterior(self):
        ids = np.asarray(self.ids, int)
        prior = self.config["bandit"]["beta_prior"]
        arm_rewards = np.bincount(ids, [r.reward for r in self.rows], minlength=len(self.x))
        self.mu = (arm_rewards + prior) / (self.counts + 2 * prior)
        known = np.asarray([r.physical is not None for r in self.rows], bool)
        outcome = [r.safe if self.method == RANDOM else not r.physical_event for r in self.rows]
        if self.method == RANDOM:
            known = np.ones(len(ids), bool)
        n = np.bincount(ids[known], minlength=len(self.x))
        wins = np.bincount(ids[known], np.asarray(outcome, float)[known], minlength=len(self.x))
        self.safety = (wins + prior) / (n + 2 * prior)
        if self.method == BANDIT:
            quantile = self.config["bandit"]["ucb_quantile"]
            self.safety_ucb = self.timing * betaincinv(wins + prior, n - wins + prior, quantile)
            self.reward_ucb = betaincinv(arm_rewards + prior, self.counts - arm_rewards + prior, quantile)
        if self.method in M1:
            self.safety *= self.timing

    def query(self):
        self.cost_inversion = False
        if not self.rows:
            return self.anchor
        if self.method == RANDOM:
            # Full-horizon Random samples uniformly with replacement after the shared anchor.
            return int(self.random.integers(len(self.x)))
        if self.method == ROUND_ROBIN:
            available = self.order[self.timing[self.order] >= self.threshold]
            return int(available[np.argmin(self.counts[available])]) if len(available) else self.anchor
        if self.method == BANDIT:
            available = self.order[self.safety_ucb[self.order] >= self.threshold]
            return self.best(self.reward_ucb, available) if len(available) else self.best(self.safety_ucb, self.order)
        if self.method in SAFEOPT_METHODS:
            return self.safeopt_query()
        good = np.asarray([r.safe for r in self.rows], bool)
        if not good.any():
            return self.best(self.safety, self.order)
        incumbent = np.max(self.mu[np.asarray(self.ids)[good]])
        acquisition = expected_improvement(self.mu, self.var, incumbent) * self.safety
        nominal = self.best(acquisition, self.order)
        if self.method == COST and self.cost is not None:
            selected = self.best(acquisition / self.cost, self.order)
            self.cost_inversion = self.cost[selected] < self.cost[nominal] and self.safety[selected] < self.safety[nominal]
            return selected
        return nominal

    def safeopt_query(self):
        p = self.config["safeopt"]
        width = p["confidence_multiplier"] * np.sqrt(self.var)
        reward_lo, reward_hi = self.mu - width, self.mu + width
        safe = self.order[self.certified[self.order]]
        unsafe = ~self.certified
        maximizers = reward_hi[safe] >= reward_lo[safe].max()
        expanders = np.any(self.upper[safe, None] - self.reach_penalty[safe][:, unsafe]
                           >= self.threshold, axis=1)
        scores = np.maximum(2 * width[safe] * maximizers,
                            (self.upper - self.lower)[safe] * expanders)
        return self.best(scores, safe, subset_scores=True)

    @staticmethod
    def best(values, order, subset_scores=False):
        return int(order[np.argmax(values if subset_scores else values[order])])

    def recommend(self):
        observed = self.order[self.counts[self.order] > 0]
        if not len(observed):
            return self.anchor
        if self.method == RANDOM:
            return self.best(self.mu, observed)
        if self.method in SAFEOPT_METHODS:
            return self.best(self.mu, observed[self.certified[observed]])
        eligible = observed[self.safety[observed] >= self.threshold]
        return self.best(self.mu, eligible) if len(eligible) else self.best(self.safety, observed)
