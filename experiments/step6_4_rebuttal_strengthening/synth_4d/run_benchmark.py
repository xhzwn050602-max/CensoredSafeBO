"""Run the paired synthetic wall-clock benchmark and write JSON and Markdown."""
import os

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                 "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter, perf_counter_ns, process_time_ns

import numpy as np
import scipy
from scipy.linalg import cho_factor, cho_solve
from scipy.special import log_ndtr
import yaml

from censored_gp import matern52_ard
from environment import Deployment, m1_estimates
from policies import (ARM_METHODS, BANDIT, CEI, GUARDED, M1, OVERSHOOT, PROBIT, ROUND_ROBIN,
                      SAFEOPT_METHODS, TOBIT, Policy, posterior_physical)
from reporting import write_report
from benchmark_stats import METRICS, compare, probability_metrics, summary, wilcoxon


ROOT = Path(__file__).resolve().parent


def snapshot(policy, truth, success, ids, ledger, elapsed):
    recommendation = policy.recommend()
    feasible = truth[recommendation] >= policy.threshold
    auc, brier = probability_metrics(policy.safety, truth)
    return dict(
        config_id=int(ids[recommendation]), spent_s=elapsed, coverage=len(set(policy.ids)),
        feas75=float(success[recommendation] * feasible), safe_success=float(success[recommendation]),
        true_safety=float(truth[recommendation]), feasible=float(feasible),
        damage=ledger["damage"], severe=ledger["severe"], underrun=ledger["underrun"],
        auroc=auc, brier=brier, episodes=len(policy.rows),
        bo_cpu_ms=ledger["bo_cpu_ms"] / max(1, len(policy.rows)),
        physical_aborts=ledger["physical"], timing_aborts=ledger["timing"],
        violations=ledger["violations"], cost_inversions=ledger["cost_inversions"],
    )


def run_policy(method, x, ids, deployment, m1, profile_wall, seed, order, checkpoints, get_episode):
    config = deployment.config
    clock_start = perf_counter_ns()
    start = process_time_ns()
    anchor = int(np.flatnonzero(ids == deployment.anchor).item())
    policy = Policy(method, x, anchor, m1[ids, 1], config, order)
    policy.random = np.random.default_rng([config["master_seed"], 5, seed])
    initial_cpu_ns = process_time_ns() - start
    initial_wall_ns = perf_counter_ns() - clock_start
    elapsed = profile_wall if method in M1 else 0.
    truth = deployment.safety[ids]
    success = deployment.safe_success[ids]
    pending = iter(checkpoints)
    budget = next(pending, None)
    records = {}
    ledger = Counter()
    while budget is not None:
        clock_start = perf_counter_ns()
        start = process_time_ns()
        policy.posterior()
        query = policy.query()
        cpu_ns = process_time_ns() - start + initial_cpu_ns
        wall_ns = perf_counter_ns() - clock_start + initial_wall_ns
        initial_cpu_ns = initial_wall_ns = 0
        row = get_episode(int(ids[query]), int(policy.counts[query]), method in GUARDED)
        end = elapsed + wall_ns / 1e9 + row.wall
        # When a rollout straddles a checkpoint, its results are still in flight.
        while budget is not None and end > budget:
            records[str(budget)] = snapshot(policy, truth, success, ids, ledger, elapsed)
            budget = next(pending, None)
        if budget is None:
            break
        policy.observe(query, row)
        elapsed = end
        ledger.update(damage=row.damage, severe=int(row.severe), underrun=row.underrun,
                      bo_cpu_ms=cpu_ns / 1e6, physical=int(row.abort == "physical"),
                      timing=int(row.abort == "timing"), violations=int(not row.safe),
                      cost_inversions=int(policy.cost_inversion))
    return records


def fisher_information(standardized_risk, sigma):
    """Expected information in a physical label after reaching the force outcome."""
    u = standardized_risk
    log_phi = -0.5 * u**2 - 0.5 * np.log(2 * np.pi)
    log_unsafe, log_safe = log_ndtr(u), log_ndtr(-u)
    probit = np.exp(2 * log_phi - log_unsafe - log_safe)
    tobit = np.exp(log_safe) + u * np.exp(log_phi) + np.exp(2 * log_phi - log_unsafe)
    return {TOBIT: tobit / sigma**2, PROBIT: probit / sigma**2}


def fisher_variance(x, queries, held_out, weights, gp):
    """Expected local curvature updates the GP prior at the queried cells."""
    lengthscales = gp["lengthscales"][:x.shape[1]]
    variance = gp["log_risk_variance"]
    k = matern52_ard(x[queries], x[held_out], lengthscales, variance)
    kernel = matern52_ard(x[queries], lengthscales=lengthscales, variance=variance)
    kernel.flat[::len(kernel) + 1] += 1 / weights
    v = variance - np.sum(k * cho_solve(cho_factor(kernel, lower=True), k), axis=0)
    return float(v.mean())



def replay_diagnostic(x, ids, order, deployment, get_episode):
    """Same queries, same guarded outcomes, and the same held-out prediction cells."""
    config = deployment.config
    count = config["diagnostic_episodes"]
    # Leave half the cells untouched where possible. Repeat in a fixed order on
    # the smaller grids so that the information comparison has equal sample size.
    design = order[:min(count, len(order) // 2)]
    queries = np.resize(design, count)
    visits = list(occurrence_numbers(queries))
    rows = [get_episode(int(ids[q]), visit, True) for q, visit in zip(queries, visits)]
    held_out = np.setdiff1d(order, design)
    truth = deployment.physical_safety[ids[held_out]]
    usable = queries[[r.physical is not None for r in rows]]
    sigma = config["environment"]["risk"]["sigma"]
    weights = fisher_information(deployment.risk[ids[usable]] / sigma, sigma)
    full = [get_episode(int(ids[q]), visit, False)
            for q, visit in zip(queries, visits)]
    result = {"guard_counterfactual": {
        "guarded_damage": float(sum(row.damage for row in rows)),
        "full_damage": float(sum(row.damage for row in full)),
        "guarded_wall": float(sum(row.wall for row in rows)),
        "full_wall": float(sum(row.wall for row in full)),
        "overshoots": [row.physical for row in rows if row.abort == "physical"],
        "safe_successes_retained": all(a.reward == b.reward for a, b in zip(rows, full)),
    }}
    for method in (TOBIT, PROBIT, OVERSHOOT):
        prediction = posterior_physical(method, x, queries, rows, config["gp"])[held_out]
        auc, brier = probability_metrics(prediction, truth)
        result[method] = {"auroc": auc, "brier": brier, "mse": float(np.mean((prediction - truth)**2)),
                          "safety_bias": float(np.mean(prediction - truth))}
        if method in weights:
            result[method]["fisher_variance"] = fisher_variance(
                x, usable, held_out, weights[method], config["gp"])
    return result


def occurrence_numbers(queries):
    visits = Counter()
    for query in queries:
        yield visits[query]
        visits[query] += 1


def describe_truth(deployment, ids):
    c = deployment.config
    feasible = ids[deployment.safety[ids] >= c["feasibility"]]
    optimum = feasible[np.argmax(deployment.safe_success[feasible])]
    return dict(cells=len(ids), feasible_count=len(feasible), optimum_id=int(optimum),
                optimum=deployment.grid[optimum].tolist(),
                optimum_safety=float(deployment.safety[optimum]),
                optimum_success=float(deployment.safe_success[optimum]))


def aggregate(methods, budgets, scores_by_seed, diagnostics):
    result = {}
    for budget in budgets:
        key = str(budget)
        ref = [seed[TOBIT][key] for seed in scores_by_seed]
        result[key] = {}
        for method in methods:
            rows = [seed[method][key] for seed in scores_by_seed]
            result[key][method] = {
                "metrics": compare(rows, ref),
                "diagnostics": {field: summary([r[field] for r in rows]) for field in
                                ("spent_s", "coverage", "physical_aborts", "timing_aborts",
                                 "violations", "cost_inversions")},
            }
    paired = {}
    for metric in ("auroc", "brier", "mse", "safety_bias"):
        values = {m: np.asarray([d[m][metric] for d in diagnostics]) for m in (TOBIT, PROBIT, OVERSHOOT)}
        paired[metric] = {m: dict(**summary(a), p=wilcoxon(np.round(a - values[TOBIT], 12)))
                          for m, a in values.items()}
    metric = "fisher_variance"
    a, b = (np.asarray([d[m][metric] for d in diagnostics]) for m in (TOBIT, PROBIT))
    paired[metric] = {TOBIT: dict(**summary(a), p=1.0),
                      PROBIT: dict(**summary(b), p=wilcoxon(np.round(a - b, 12)))}
    return result, paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "benchmark.yaml")
    parser.add_argument("--seeds", type=int, help="Smoke-run override. Skips writing production artifacts.")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.seeds is not None:
        if args.seeds < 2:
            parser.error("--seeds must be at least 2 to estimate the standard error")
        config["seeds"] = args.seeds

    start = perf_counter()
    deployment = Deployment(config)
    methods = config["methods"]
    if set(methods) != CEI | ARM_METHODS | SAFEOPT_METHODS:
        raise ValueError("The configured methods must match the registered benchmark policies")
    dimensions = config["dimensions"]
    subsets = {dim: deployment.subset(dim) for dim in dimensions}
    truth = {str(dim): describe_truth(deployment, subsets[dim][0]) for dim in dimensions}
    ratio = truth["4"]["feasible_count"] / truth["4"]["cells"]
    optimum = deployment.normalized[truth["4"]["optimum_id"]]
    assert 0.15 <= ratio <= 0.22 and ((optimum > 0) & (optimum < 1)).all()
    assert deployment.safety[deployment.anchor] >= config["feasibility"]
    print(f"World ready: {truth['4']['feasible_count']}/256 feasible, optimum {truth['4']['optimum']}", flush=True)

    scores = {dim: [] for dim in dimensions}
    replay = {dim: [] for dim in dimensions}
    checkpoints = {dim: config["checkpoints"] if dim == 4 else [config["primary_budget"]]
                   for dim in dimensions}
    profile_walls = []
    bootstrap_walls = []
    profile_ledgers = []
    for seed in range(config["seeds"]):
        samples, wall = deployment.profile(seed)
        start_bootstrap = perf_counter()
        m1 = m1_estimates(config, samples, seed)
        bootstrap_wall = perf_counter() - start_bootstrap
        bootstrap_walls.append(bootstrap_wall)
        wall += bootstrap_wall
        profile_walls.append(wall)
        profile_ledgers.append(samples.tolist())
        permutation = np.random.default_rng([config["master_seed"], 4, seed]).permutation(len(deployment.grid))
        order_rank = np.argsort(permutation)
        cache = {}

        def get_episode(index, occurrence, guarded):
            key = index, occurrence, guarded
            if key not in cache:
                cache[key] = deployment.episode(index, seed, occurrence, guarded)
            return cache[key]

        for dim, (ids, x) in subsets.items():
            order = np.argsort(order_rank[ids])
            result = {}
            for method in methods:
                result[method] = run_policy(method, x, ids, deployment, m1, wall, seed, order,
                                            checkpoints[dim], get_episode)
            scores[dim].append(result)
            replay[dim].append(replay_diagnostic(x, ids, order, deployment, get_episode))
        if (seed + 1) % 5 == 0 or seed + 1 == config["seeds"]:
            print(f"{seed + 1}/{config['seeds']} paired seeds complete ({perf_counter() - start:.1f} s)", flush=True)

    tables, fixed_design = {}, {}
    for dim in dimensions:
        tables[str(dim)], fixed_design[str(dim)] = aggregate(methods, checkpoints[dim], scores[dim], replay[dim])
    scaling = {}
    primary = str(config["primary_budget"])
    for method in (PROBIT, ROUND_ROBIN, BANDIT):
        scaling[method] = {}
        for metric in ("feas75", "auroc"):
            gap = {}
            for dim in dimensions:
                gap[dim] = np.asarray([row[TOBIT][primary][metric] - row[method][primary][metric]
                                       for row in scores[dim]])
            growth = gap[dimensions[-1]] - gap[dimensions[0]]
            scaling[method][metric] = dict(**summary(growth), p=wilcoxon(np.round(growth, 12)))
    # Store per-seed vectors with a single field dictionary to keep the JSON compact.
    sample_fields = tuple(next(iter(scores[4][0][TOBIT].values())))
    packed_scores = {
        str(dim): {str(b): {m: [[rows[m][str(b)][field] for field in sample_fields] for rows in scores[dim]]
                           for m in methods} for b in checkpoints[dim]}
        for dim in dimensions
    }
    result = dict(
        schema_version=1, config=config, versions=dict(python=sys.version.split()[0], numpy=np.__version__,
                                                        scipy=scipy.__version__, pyyaml=yaml.__version__),
        cpu_runtime_s=perf_counter() - start, metric_labels=METRICS,
        world=dict(truth=truth, known_safe_seed_id=deployment.anchor,
                   grids={str(dim): subsets[dim][0].tolist() for dim in dimensions},
                   columns=["config", "normalized", "latent_log_risk", "steady_underrun", "p_timing",
                            "p_physical", "p_safe", "p_goal_given_safe", "p_safe_success"],
                   cells=list(zip(deployment.grid.tolist(), deployment.normalized.tolist(),
                                  deployment.risk.tolist(), deployment.steady.tolist(),
                                  deployment.timing.tolist(), deployment.physical_safety.tolist(),
                                  deployment.safety.tolist(), deployment.goal.tolist(),
                                  deployment.safe_success.tolist()))),
        profiling=dict(cost_s=summary(profile_walls), seed_cost_s=profile_walls,
                       seed_bootstrap_s=bootstrap_walls, seed_passes_seconds=profile_ledgers,
                       axes=["pass", "depth", "pruning"]),
        tables=tables, scaling_gap_4d_minus_2d=scaling, matched_observation_diagnostic=fixed_design,
        matched_observation_per_seed={str(dim): replay[dim] for dim in dimensions},
        seed_record_fields=sample_fields, seed_records=packed_scores,
    )
    if args.seeds is None:
        ROOT.joinpath("synth_4d_results.json").write_text(
            json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
        write_report(result, ROOT / "synth_4d_report.md")
    else:
        for dim in dimensions:
            print(dim, {method: tables[str(dim)][str(config["primary_budget"])][method]["metrics"]["feas75"]
                        for method in (TOBIT, PROBIT, BANDIT, ROUND_ROBIN)})
    print(f"Complete in {perf_counter() - start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
