"""Budgeted replay of frozen LIBERO calls and episode-level physical peaks."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import hashlib
import json
from pathlib import Path

import numpy as np

from bo import Episode, M1, METHODS, bo_run, score, summarize, timing_profile
from censored_gp import estimate_timing_feasibility

ROOT = (Path(__file__).resolve().parents[3] / "idea_A_endogenous_dro_mfbo"
        / "experiments" / "libero_endodro_pilot")
ANCHOR = (14, 4)
T = 160
BUDGET = 180
SEEDS = 30


def ledger(name):
    return [json.loads(line) for line in (ROOT / name).read_text(encoding="utf-8").splitlines() if line]


def timing(row):
    calls = row["calls"]
    cold = calls[0]["delay_executed"]
    under = row["buffer_underrun_steps"] - calls[0]["underrun_steps"]
    return under, under / max(1, row["steps"] - cold)


def profile_samples(metadata, m):
    profile = {}
    cost = 0.
    for key, record in metadata["profiles"].items():
        m_base = np.asarray(record["d_base"][:m])
        m_burst = np.asarray(record["d_burst"][:m])
        burst_prob = metadata["burst_probability"]
        profile[int(key)] = (np.r_[m_base, m_burst],
                             np.repeat([(1 - burst_prob) / m, burst_prob / m], m))
        cost += sum(record["infer_ms"][:m]) / 1000
    return profile, cost


def timing_prefix(row, chunk_size=50):
    """Recover the step boundary after each recorded call's delay prefix."""
    calls = row["calls"]
    cold = calls[0]["delay_executed"]
    used = missed = 0
    infer = 0.
    full_infer = sum(call["infer_ms"] for call in calls) / 1000
    for j, call in enumerate(calls, 1):
        used += call["delay_executed"]
        infer += call["infer_ms"] / 1000
        if j > 1:
            missed += call["underrun_steps"]
        ratio = missed / max(1, used - cold)
        if j >= 2 and used < row["steps"] and (missed > 16 or (j >= 3 and ratio > .15)):
            # Measured inference time plus executed-step share of the
            # remaining recorded wall time, then the recovery surcharge.
            residual = max(0., row["wall_seconds"] - full_infer)
            return j, used, missed, infer + residual * used / row["steps"] + 1.5
        if not call["chunk_expired"]:
            used += min(row["s"], chunk_size - call["delay"])
    return None


def physical_ratio(row, guard):
    p = max(row["peak_contact_force"] / 50, row["max_eef_jerk"] / 55)
    return max(p, row["peak_gripper_object_force"] / 15) if guard == 4 else p


def replay(row, guard, early, fraction=None):
    phys = physical_ratio(row, guard)
    under, u = timing(row)
    time_abort = timing_prefix(row) if early else None
    damage = max(0., row["peak_contact_force"] - 50)
    severe = int(row["peak_contact_force"] > 50)
    total, wall = row["steps"], row["wall_seconds"]
    if time_abort:
        _, step, missed, cost = time_abort
        if fraction is None or phys <= 1 or step <= total * fraction:
            # Full peaks are upper bounds on unknown prefix exposure.
            return Episode(cost, step, False, 0, None, True, 0., True,
                           float(np.log(step / T)), False, None, damage, severe, missed,
                           "timing", 0., 0)
    if early and phys > 1:
        if fraction is not None:
            wall = wall * fraction + 1.5
        # Neither the physical crossing step nor prefix underrun is observed.
        # Retain the recorded step/underrun upper bounds in every sensitivity run.
        return Episode(wall, total, False, 0, 0., True, 0., True, None, False, 0,
                       damage, severe, under, "physical")
    safe = phys <= 1 and u <= .10
    # A safe episode that finishes early via task completion survived 100% of its task
    # horizon without aborting (right-censored at log(1.0) = 0.0, not penalized for fast completion).
    return Episode(wall, total, safe, int(safe and row["success"]),
                   float(np.log(max(phys, 1e-9))), False,
                   float(np.log(max(phys, u / .10, 1e-9))), False,
                   0.0, True, int(phys <= 1), damage, severe, under)


def index_ledger(rows):
    result = {}
    for row in rows:
        config = (row["s"], row["K"])
        scenario = (row["task_id"], row["state_id"])
        result.setdefault(config, {})[scenario] = row
    return result


def truth(table, guard):
    result = {}
    for config, records in table.items():
        episodes = [replay(row, guard, False) for row in records.values()]
        result[config] = [float(np.mean([r.safe for r in episodes])),
                          float(np.mean([r.reward for r in episodes]))]
    return result


def add_heldout(snapshot, configs, held):
    config = configs[snapshot["recommendation"]]
    snapshot["heldout_covered"] = int(config in held)
    metrics = held.get(config, [None, None])
    snapshot["heldout_safety"], snapshot["heldout_safe_success"] = metrics


def run_mode(configs, grid, heldout, metadata, guard, m, fraction):
    profile, cost = profile_samples(metadata, m)
    truth_grid = truth(grid, guard)
    held = truth(heldout, guard)
    safety, reward = np.asarray([truth_grid[c] for c in configs]).T
    scenarios = sorted(grid[configs[0]])
    runs = {method: [] for method in METHODS}
    for seed in range(SEEDS):
        rng = np.random.default_rng(3300 + seed)
        estimates = timing_profile(configs, profile, rng, estimate_timing_feasibility)
        order = [scenarios[i] for i in rng.permutation(len(scenarios))]
        for method in METHODS:
            end_budget = BUDGET - cost if method in M1 else BUDGET
            # Each configuration draws paired frozen scenarios without
            # replacement. Exhausted finite ledgers cannot supply new trials.
            snapshots, trace = bo_run(
                configs, method, configs.index(ANCHOR), estimates[:, 1],
                lambda i, n, early: replay(grid[configs[i]][order[n]], guard, early, fraction),
                seed, [BUDGET, end_budget], max_repeats=len(order))
            for snap in snapshots.values():
                score(snap, safety, reward)
                add_heldout(snap, configs, held)
            for trial in trace:
                config = trial["config"]
                trial["scenario"] = order[sum(t["config"] == config for t in trace
                                              if t["elapsed"] < trial["elapsed"])]
            runs[method].append(dict(seed=seed, scenario_order=order, rollout=snapshots[str(BUDGET)],
                                     e2e=snapshots[str(end_budget)], e2e_rollout_budget=end_budget,
                                     profiling_seconds=cost if method in M1 else 0., trace=trace))
    return dict(guardrail=guard, m=m, physical_fraction=fraction, profile_cost=cost,
                truth=[truth_grid[c] for c in configs],
                heldout_truth={str(c): v for c, v in held.items()},
                tables={method: {key: summarize([r[key] for r in rr]) for key in ("rollout", "e2e")}
                        for method, rr in runs.items()}, runs=runs)


def main():
    names = ("latency_profiles.json", "grid_episodes.jsonl", "heldout_episodes.jsonl")
    metadata = json.loads((ROOT / names[0]).read_text(encoding="utf-8"))
    grid_rows = ledger(names[1])
    held_rows = ledger(names[2])
    assert len(grid_rows) == 64 and len(held_rows) == 16
    grid, held = index_ledger(grid_rows), index_ledger(held_rows)
    configs = sorted(grid)
    output = dict(configs=configs, anchor=ANCHOR, seeds=SEEDS, budget=BUDGET,
                  inputs={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                          for name in names}, modes={})
    for guard in (3, 4):
        for m, fraction in [(10, None), (30, None), *((30, q) for q in (.35, .5, .65))]:
            key = f"guard{guard}_m{m}_{'conservative' if fraction is None else fraction}"
            output["modes"][key] = run_mode(configs, grid, held, metadata, guard, m, fraction)
    Path(__file__).with_name("libero_step6_1_results.json").write_text(
        json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()

