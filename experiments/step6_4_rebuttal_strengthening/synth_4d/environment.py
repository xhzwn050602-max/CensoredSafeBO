"""CPU simulator with a finite-buffer renewal process and discrete contact guard."""
from dataclasses import dataclass
from itertools import product
import math

import numpy as np
from scipy.special import expit, ndtr


@dataclass(frozen=True, slots=True)
class Episode:
    wall: float
    steps: int
    safe: bool
    reward: bool
    physical: float | None
    physical_event: bool
    survival: float
    mean_delay_risk: float | None
    damage: float
    severe: bool
    underrun: int
    abort: str


def latency_mean(depth, pruning, parameters):
    return (parameters["intercept_seconds"] + parameters["seconds_per_depth"] * depth
            + parameters["seconds_for_unpruned_tokens"] * (1 - pruning))


def latency_delays(mean, jitter, bursts, parameters):
    bounded = np.clip(jitter, -parameters["jitter_bound"], parameters["jitter_bound"])
    return mean + parameters["jitter_seconds"] * bounded + parameters["burst_seconds"] * bursts


def latency_pmf(mean, step_seconds, parameters):
    """Distribution of ceil(GPU seconds / tick), including clipped jitter atoms."""
    sigma = parameters["jitter_seconds"]
    bound = parameters["jitter_bound"]
    last = math.ceil((mean + sigma * bound + parameters["burst_seconds"]) / step_seconds)
    delay = np.arange(1, last + 1)
    mixture = np.zeros(last)
    burst_prob = parameters["burst_probability"]
    for shift, weight in [(0, 1 - burst_prob), (parameters["burst_seconds"], burst_prob)]:
        z = (delay * step_seconds - mean - shift) / sigma
        cdf = np.where(z < -bound, 0.0, np.where(z >= bound, 1.0, ndtr(z)))
        mixture += weight * np.diff(cdf, prepend=0)
    nonzero = mixture > 0
    return delay[nonzero], mixture[nonzero]


def renewal_steady(delays, probabilities, chunk):
    return (probabilities @ np.maximum(delays - chunk, 0)) / (probabilities @ (delays + chunk))


def renewal_feasibility(delays, weights, chunk, horizon, limit):
    """Exact finite-horizon timing probability, including the partial final cycle."""
    if not np.any(delays > chunk):
        return 1.0
    chance = np.zeros((horizon + 1, limit + 1))
    chance[0] = 1
    for remaining in range(1, horizon + 1):
        for delay, weight in zip(delays, weights):
            cycle = chunk + delay
            if cycle >= remaining:
                missed = max(remaining - 2 * chunk, 0)
                chance[remaining, missed:] += weight
            else:
                missed = max(delay - chunk, 0)
                if missed <= limit:
                    chance[remaining, missed:] += weight * chance[remaining - cycle, :limit + 1 - missed]
    return float(np.clip(chance[horizon, limit], 0, 1))


def renewal_intervals(delays, chunk):
    ends = np.cumsum(delays + chunk, axis=-1)
    starts = ends - np.maximum(delays - chunk, 0)
    return starts, ends


class Deployment:
    def __init__(self, config):
        self.config = config
        self.env = env = config["environment"]
        self.latency = env["latency"]
        self.horizon = env["horizon"]
        self.ticks = np.arange(1, self.horizon + 1)
        self.tick_seconds = env["step_seconds"]
        self.limit = math.floor(self.horizon * env["max_underrun_ratio"])
        self.grid = np.array(list(product(*config["grid"])))
        self.normalized = (self.grid - self.grid.min(axis=0)) / np.ptp(self.grid, axis=0)
        self.anchor = int(np.flatnonzero(np.all(self.grid == config["anchor"], axis=1)).item())
        self.latency_means = latency_mean(self.grid[:, 1], self.grid[:, 2], self.latency)
        timing_truth = {}
        for x, mean in zip(self.grid, self.latency_means):
            chunk, depth, pruning, _ = x
            key = int(chunk), depth, pruning
            if key not in timing_truth:
                delays, weights = latency_pmf(mean, self.tick_seconds, self.latency)
                timing_truth[key] = (
                    renewal_steady(delays, weights, chunk),
                    renewal_feasibility(delays, weights, int(chunk), self.horizon, self.limit),
                )

        self.steady, self.timing = np.array(
            [timing_truth[tuple(x[:3])] for x in self.grid]
        ).T
        self.risk = self.latent_risk()
        self.goal = self.task_success()
        self.physical_safety = ndtr(-self.risk / env["risk"]["sigma"])
        self.safety = self.physical_safety * self.timing
        self.safe_success = self.safety * self.goal

    def latent_risk(self):
        chunk, depth, prune, stiffness = self.normalized.T
        p = self.env["risk"]
        return (p["intercept"]
                + p["stiffness_penalty"] * ((stiffness - p["stiffness_center"])
                                            / p["stiffness_scale"])**2
                + p["prune_penalty"] * prune**3 + p["drift_penalty"] * chunk**2
                + p["depth_penalty"] * (1 - depth)**2 + p["underflow_shock"] * self.steady
                + p["stiffness_prune_coupling"] * stiffness * prune
                + p["drift_prune_coupling"] * chunk * prune)

    def task_success(self):
        chunk, depth, prune, stiffness = self.grid.T
        p = self.env["reward"]
        return expit(p["intercept"]
                     - p["chunk_penalty"] * ((chunk - p["chunk_center"]) / p["chunk_scale"])**2
                     - p["depth_penalty"] * ((depth - p["depth_center"]) / p["depth_scale"])**2
                     - p["prune_penalty"] * ((prune - p["prune_center"]) / p["prune_scale"])**2
                     - p["stiffness_penalty"] * ((stiffness - p["stiffness_center"])
                                                 / p["stiffness_scale"])**2
                     - p["underflow_penalty"] * self.steady)

    def subset(self, dimensions):
        fixed = self.config["fixed_axes"][dimensions - 2:]
        indices = np.flatnonzero(np.all(self.grid[:, dimensions:] == fixed, axis=1))
        return indices, self.normalized[indices, :dimensions]

    def profile(self, seed):
        p = self.config["profiling"]
        generator = np.random.default_rng([self.config["master_seed"], 1, seed])
        depths, prunings = map(np.asarray, self.config["grid"][1:3])
        # One deepest decoder pass per mask, with timestamps at each depth prefix.
        # One stream per mask is measured sequentially on the simulated edge target.
        shape = (p["passes"], 1, len(prunings))
        mean = latency_mean(depths[:, None], prunings, self.latency)
        samples = latency_delays(mean, generator.normal(size=shape),
                                 generator.random(shape) < self.latency["burst_probability"],
                                 self.latency)
        wall = samples[:, -1, :].sum() + p["passes"] * p["setup_seconds_per_pass"]
        return samples, float(wall)

    def episode(self, index, seed, occurrence, guarded):
        rng = np.random.default_rng([self.config["master_seed"], 3, seed, index, occurrence])
        chunk = int(self.grid[index, 0])
        cycles = math.ceil(self.horizon / (chunk + 1))
        jitter = rng.normal(size=cycles + 1)
        bursts = rng.random(cycles + 1) < self.latency["burst_probability"]
        raw = latency_delays(self.latency_means[index], jitter, bursts, self.latency)
        delays = np.ceil(raw[1:] / self.tick_seconds).astype(int)
        starts, ends = renewal_intervals(delays, chunk)
        underrun = np.zeros(self.horizon + 1, dtype=int)
        for start, end in zip(starts, ends):
            if start >= self.horizon:
                break
            if start < end:
                underrun[start + 1] += 1
                if end < self.horizon:
                    underrun[end + 1] -= 1
        prefix = underrun.cumsum().cumsum()[1:]

        peak = self.risk[index] + self.env["risk"]["sigma"] * rng.normal()
        path = self.contact_path(index, peak, prefix, rng)
        physical = first_crossing(path > 0, self.horizon)
        timing = first_crossing(prefix > self.limit, self.horizon)
        failed_at = min(physical, timing)
        aborted = guarded and failed_at <= self.horizon
        steps = failed_at if aborted else self.horizon
        cause = ("physical" if physical <= timing else "timing") if aborted else ""
        physical_event = physical <= steps
        force_ratio = np.exp(path[:steps])
        outcome = failed_at > self.horizon
        reward = rng.random() < self.goal[index]
        used_delays = delays[np.r_[0, ends[:-1]] + chunk < steps]
        mean_u = max(used_delays.mean() - chunk, 0) / (used_delays.mean() + chunk) if len(used_delays) else 0.
        mean_delay_risk = max(peak, math.log(max(mean_u / self.env["max_underrun_ratio"], 1e-12)))
        wall = (self.env["reset_seconds"] + raw[0] + steps * self.tick_seconds
                + self.env["abort_recovery_seconds"] * aborted)
        return Episode(
            wall=float(wall), steps=steps, safe=outcome, reward=bool(outcome and reward),
            physical=None if cause == "timing" else float(path[steps - 1] if aborted else peak),
            physical_event=physical_event, survival=math.log(min(physical, steps) / self.horizon),
            mean_delay_risk=float(mean_delay_risk) if not guarded else None,
            damage=float(self.env["force_limit_newtons"] * np.maximum(force_ratio - 1, 0).sum()),
            severe=bool(force_ratio.max() > self.env["severe_ratio"]),
            underrun=int(prefix[steps - 1]), abort=cause,
        )

    def contact_path(self, index, peak, prefix_underflow, rng):
        p = self.env["contact"]
        chunk, _, prune, _ = self.normalized[index]
        nominal = p["onset_step"] + p["chunk_step_shift"] * chunk + p["retained_token_step_shift"] * (1 - prune)
        target = max(1, int(np.rint(nominal + p["onset_jitter_steps"] * rng.normal())))
        # Stalls postpone progress toward contact. Keep a distinct loading and release phase.
        onset = first_crossing(self.ticks - prefix_underflow >= target, self.horizon)
        onset = min(onset, self.horizon - p["rise_steps"])
        age = self.ticks - onset
        interval = p["load_update_steps"]
        load = np.clip((age // interval) * interval / p["rise_steps"], 0, 1)
        jump_gap = rng.uniform(p["impact_min_log_gap"], p["impact_max_log_gap"])
        precontact = min(peak, -jump_gap) + p["precontact_decay"] * age
        contact = peak - jump_gap * (1 - load) - p["unload_log_per_step"] * np.maximum(age - p["rise_steps"], 0)
        return np.where(age < 0, precontact, contact)


def first_crossing(condition, horizon):
    return int(condition.argmax()) + 1 if condition.any() else horizon + 1


def empirical_bootstrap(samples, chunk, horizon, limit, step_seconds, draws, rng):
    """Profile-only M1 estimate. The bootstrap has no access to the latency model."""
    delays = np.ceil(samples / step_seconds).astype(int)
    cycles = math.ceil(horizon / (chunk + 1))
    boot = rng.choice(delays, size=(draws, cycles), replace=True)
    starts, ends = renewal_intervals(boot, chunk)
    missed = np.clip(horizon - starts, 0, ends - starts).sum(axis=1)
    steady = renewal_steady(delays, np.full(len(delays), 1 / len(delays)), chunk)
    return steady, float(np.mean(missed <= limit))


def m1_estimates(config, samples, seed):
    p, env = config["profiling"], config["environment"]
    horizon = env["horizon"]
    limit = math.floor(env["max_underrun_ratio"] * horizon)
    rng = np.random.default_rng([config["master_seed"], 2, seed])
    est = np.empty((len(list(product(*config["grid"][:3]))), 2))
    for i, (chunk, depth, pruning) in enumerate(product(
            config["grid"][0], range(samples.shape[1]), range(samples.shape[2]))):
        est[i] = empirical_bootstrap(samples[:, depth, pruning], chunk, horizon, limit,
                                     env["step_seconds"], p["bootstrap_draws"], rng)
    est[:, 1] = np.maximum(p["probability_floor"], est[:, 1])
    return np.repeat(est, len(config["grid"][3]), axis=0)
