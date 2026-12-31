"""Step-by-step synthetic early-abort benchmark, with paired CPU simulation."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from itertools import product
import json
from pathlib import Path

import numpy as np

from bo import Episode, M1, METHODS, bo_run, score, summarize, timing_profile
from censored_gp import estimate_timing_feasibility

CONFIGS = list(product(range(4, 24, 2), range(2, 11)))
ANCHOR = (14, 4)
BUDGETS = (60, 120, 180, 240)
SEEDS = 30
TRUTH_DRAWS = 4096
T = 160
METHODS = METHODS + ("CostDiv-Trap",)


def base_delay(k, rng, size):
    mean = 4.2 + 1.1 * (k - 2)
    return np.maximum(1, np.floor(rng.normal(mean, 0.55 + 0.04 * (k - 2), size) + 0.5))


def trajectories(s, k, rng, draws):
    step = np.arange(1, T + 1)
    short = max(0, (12 - s) / 8)
    long = max(0, (s - 14) / 8)
    large = (k - 2) / 8
    base = base_delay(k, rng, (draws, 32))
    delay = base + 4 * (rng.random(base.shape) < .15)
    ends = np.cumsum(delay + s, axis=1) - s
    missed = np.maximum(delay - s, 0)
    missed[:, 0] = 0
    full_under = (np.clip(T - (ends - missed), 0, missed)).sum(axis=1)
    steady = full_under / (T - delay[:, 0])
    prefix = missed.cumsum(axis=1)
    prefix_steps = np.maximum(ends - delay[:, :1], 1)
    abort_time = (ends < T) & ((prefix > 16) |
                 ((np.arange(32) >= 2) & (prefix / prefix_steps > .15)))
    abort_time[:, 0] = False
    timing_stop = np.min(np.where(abort_time, ends, T), axis=1).astype(int)

    scene = rng.normal(0, .13, (draws, 1))
    jitter = rng.normal(0, .026, (draws, T))
    drift = rng.normal(.10, .08, (draws, 1)) * step / T
    early_center = rng.uniform(27, 49, (draws, 1))
    late_center = rng.uniform(112, 143, (draws, 1)) - 28 * long
    early = np.exp(-0.5 * ((step - early_center) / 8)**2)
    late = np.exp(-0.5 * ((step - late_center) / 14)**2)
    continued = np.clip((step - 46) / 70, 0, 1)
    risk = (0.35 + scene + jitter + drift + (.22 + 1.7 * large**2 + .9 * short**2) * early
            + (.28 + 1.75 * long**2) * late
            + (2.1 * large**2 + .45 * short**2 + .8 * long**2) * continued
            + .09 * rng.exponential(size=(draws, 1)) * np.exp(-0.5 * ((step - late_center) / 3)**2))
    physical_stop = np.min(np.where(risk > 1, step, T + 1), axis=1)
    goal = .97 * np.exp(-((s - 13) / 6)**2 - ((k - 2.6) / 4)**2)
    success = rng.random(draws) < np.clip(goal - .22 * steady + .16 * scene[:, 0], 0, 1)
    return risk, physical_stop, timing_stop, steady, success, ends, missed


def get_episode(config, config_idx, seed, occurrence, early):
    rng = np.random.default_rng(np.random.SeedSequence([421, seed, config_idx, occurrence]))
    risk, phys_stop, time_stop, steady, goal, ends, missed = trajectories(*config, rng, 1)
    p, t = int(phys_stop[0]), int(time_stop[0])
    steps = min(p, t, T) if early else T
    abort = ("physical" if p <= t else "timing") if steps < T else ""
    peak = float(risk[0, :steps].max())
    safe = bool(not abort and p > T and steady[0] <= .10)
    phys = float(np.log(max(peak, 1e-9)))
    under = int(np.clip(steps - (ends[0] - missed[0]), 0, missed[0]).sum())
    timing_ratio = under / max(1, T - int(ends[0, 0] - config[0])) / .10
    combined = float(np.log(max(peak, timing_ratio, 1e-9)))
    if abort == "timing":
        combined = max(0., combined)
    survival = float(np.log(steps / T))
    return Episode(1.5 + .08 * steps + 1.5 * bool(abort), steps, safe, int(safe and goal[0]),
                   phys, bool(abort), combined, bool(abort), survival, not abort,
                   None if abort == "timing" else int(p > T),
                   float(np.maximum(risk[0, :steps] - 1, 0).sum()), int(peak > 2),
                   under, abort)


def main():
    truth = []
    for s, k in CONFIGS:
        rng = np.random.default_rng(119503)
        _, p, t, u, y, _, _ = trajectories(s, k, rng, TRUTH_DRAWS)
        safe = (p > T) & (u <= .10) & (t == T)
        truth.append([float(safe.mean()), float((safe & y).mean())])
    safety, reward = np.asarray(truth).T
    runs = {m: [] for m in METHODS}
    profile_costs = []
    profiles = []
    for seed in range(SEEDS):
        rng = np.random.default_rng(np.random.SeedSequence([790, seed]))
        profile = {}
        cost = 0.
        for k in range(2, 11):
            d = base_delay(k, rng, 20)
            profile[k] = (np.r_[d, d + 4], np.repeat([.85 / 20, .15 / 20], 20))
            cost += float(d.sum()) * .05
        profile_costs.append(cost)
        ptime = timing_profile(CONFIGS, profile, rng, estimate_timing_feasibility)
        profiles.append(dict(delays={k: d.tolist() for k, (d, _) in profile.items()},
                             steady=ptime[:, 0].tolist(), probability=ptime[:, 1].tolist()))
        for method in METHODS:
            end_budget = BUDGETS[-1] - cost if method in M1 else BUDGETS[-1]
            snapshots, trace = bo_run(
                CONFIGS, method, CONFIGS.index(ANCHOR), ptime[:, 1],
                lambda i, n, early: get_episode(CONFIGS[i], i, seed, n, early), seed,
                [*BUDGETS, end_budget])
            for snap in snapshots.values():
                score(snap, safety, reward)
            runs[method].append(dict(seed=seed, rollout={str(b): snapshots[str(b)] for b in BUDGETS},
                                     e2e=snapshots[str(end_budget)], e2e_rollout_budget=end_budget,
                                     profile_cost=cost if method in M1 else 0., trace=trace))
    tables = {m: dict(rollout={str(b): summarize([r["rollout"][str(b)] for r in rr]) for b in BUDGETS},
                      e2e=summarize([r["e2e"] for r in rr])) for m, rr in runs.items()}
    output = dict(configs=CONFIGS, anchor=ANCHOR, seeds=SEEDS, truth_draws=TRUTH_DRAWS,
                  truth=truth, budgets=BUDGETS, profile_cost_seconds=profile_costs,
                  profiles=profiles, tables=tables, runs=runs)
    Path(__file__).with_name("synth_step6_1_results.json").write_text(
        json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
