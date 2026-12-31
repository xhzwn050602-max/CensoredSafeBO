"""Run the paired v2 synthetic VLA benchmark on CPU."""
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
from scipy.special import betaincinv, ndtr, ndtri
import scipy
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from benchmark_stats import METRICS, probability_metrics, summary, wilcoxon
from censored_gp import ExactGaussianGP, ProbitLaplaceGP
from environment import Deployment, m1_estimates
from policies import (CEI, CLIPPED, DROP, GUARDED_SAFEOPT, MEAN, PROBIT, RANDOM,
                      SAFEOPT_METHODS, TOBIT, Policy, posterior_physical)
from run_benchmark import aggregate, describe_truth, occurrence_numbers, replay_diagnostic
from reporting import table

ROUND_ROBIN = "Guarded-RoundRobin (No-GP, M1)"
PURE_BANDIT = "Safe-UCB-Bandit (No-GP, No-M1)"
M1_BANDIT = "M1+Safe-UCB-Bandit (No-GP)"
BANDITS = {PURE_BANDIT, M1_BANDIT}
ARM_METHODS = BANDITS | {ROUND_ROBIN, RANDOM}
PROFILED = (CEI - {MEAN}) | {ROUND_ROBIN, M1_BANDIT}
GUARDED = PROFILED | {PURE_BANDIT, GUARDED_SAFEOPT}
SCALE_COMPARISONS = (PROBIT, ROUND_ROBIN, PURE_BANDIT, M1_BANDIT)
V2_METRICS = dict(METRICS, feasible="Feasible fraction")
CALIBRATION_METHODS = (TOBIT, PROBIT, CLIPPED, DROP, MEAN)


class CompliantDeployment(Deployment):
    def latent_risk(self):
        chunk, depth, prune, stiffness = self.normalized.T
        p = self.env["risk"]
        hold = chunk ** p["chunk_risk_power"]
        low_depth = 1 - depth
        stiffness_center = p["stiffness_center"] - p["compliance_shift"] * hold * low_depth
        return (p["intercept"]
                + p["stiffness_penalty"] * ((stiffness - stiffness_center) / p["stiffness_scale"])**2
                + p["prune_penalty"] * prune**3
                + p["drift_penalty"] * hold * stiffness
                + p["depth_penalty"] * low_depth**2 * (1 - hold)
                + p["underflow_shock"] * self.steady
                + p["stiffness_prune_coupling"] * stiffness * prune
                + p["drift_prune_coupling"] * chunk * prune)


def empirical_profile(config, samples, seed):
    """Expose only queue geometry, raw samples and bootstrap settings to M1."""
    environment = config["environment"]
    geometry = {k: environment[k] for k in ("horizon", "max_underrun_ratio", "step_seconds")}
    inputs = {"environment": geometry, "profiling": config["profiling"],
              "grid": config["grid"], "master_seed": config["master_seed"]}
    return m1_estimates(inputs, samples, seed)


def calibrate_kernel(deployment, ids, x):
    config = deployment.config
    settings = config["kernel_calibration"]
    first = settings["first_seed"]
    if first < config["seeds"]:
        raise ValueError("Choose kernel calibration seeds outside the paired study.")
    seeds = list(range(first, first + settings["seed_count"]))
    candidates = settings["candidates"]
    design_size = config["diagnostic_episodes"]
    scores = [[] for _ in candidates]
    for seed in seeds:
        samples, _ = deployment.profile(seed)
        timing = empirical_profile(config, samples, seed)[ids, 1]
        rng = np.random.default_rng([config["master_seed"], 4, seed])
        order = rng.permutation(len(ids))
        observed, held_out = order[:design_size], order[design_size:]
        queries = list(zip(ids[observed], occurrence_numbers(observed)))
        guarded = [deployment.episode(int(i), seed, visit, True) for i, visit in queries]
        full = [deployment.episode(int(i), seed, visit, False).mean_delay_risk for i, visit in queries]
        truth = deployment.safety[ids[held_out]]
        for lengthscales, records in zip(candidates, scores):
            gp = dict(config["gp"], lengthscales=lengthscales)
            mean_delay = ExactGaussianGP(lengthscales, gp["log_risk_variance"],
                                         gp["log_risk_noise"], gp["log_risk_mean"])
            predictions = {
                method: posterior_physical(method, x, observed, guarded, gp)[held_out] * timing[held_out]
                for method in CALIBRATION_METHODS if method != MEAN
            }
            predictions[MEAN] = mean_delay.fit(x[observed], full).predict_prob_below(x[held_out])
            records.append([probability_metrics(predictions[method], truth)[0]
                            for method in CALIBRATION_METHODS])
    calibration = []
    for lengthscales, records in zip(candidates, scores):
        values = np.asarray(records)
        calibration.append(dict(
            lengthscales=lengthscales, pooled_auroc=summary(values.mean(axis=1)),
            per_method={method: summary(values[:, j]) for j, method in enumerate(CALIBRATION_METHODS)},
        ))
    winner = max(calibration, key=lambda item: item["pooled_auroc"]["mean"])
    config["gp"]["lengthscales"] = winner["lengthscales"]
    return dict(seeds=seeds, design_size=design_size, candidates=calibration,
                selected=winner["lengthscales"])


class ArmPolicy:
    """Independent Beta posteriors. Unqueried arms share the same empirical prior."""
    def __init__(self, method, x, anchor, timing, config, order):
        self.method = method
        self.anchor = anchor
        self.timing = timing
        self.config = config
        self.order = order
        self.counts = np.zeros(len(x), int)
        self.ids = []
        self.rows = []
        self.cost_inversion = False

    observe = Policy.observe

    def posterior(self):
        ids = np.asarray(self.ids, int)
        prior = self.config["bandit"]["beta_prior"]
        rewards = np.bincount(ids, [r.reward for r in self.rows], minlength=len(self.counts))
        self.mu = (rewards + prior) / (self.counts + 2 * prior)
        if self.method in PROFILED:
            known = np.asarray([r.physical is not None for r in self.rows], bool)
            success = np.asarray([not r.physical_event for r in self.rows], float)[known]
            trials = np.bincount(ids[known], minlength=len(self.counts))
            wins = np.bincount(ids[known], success, minlength=len(self.counts))
        else:
            trials = self.counts
            wins = np.bincount(ids, [r.safe for r in self.rows], minlength=len(self.counts))
        self.safety = self.timing * (wins + prior) / (trials + 2 * prior)
        if self.method in BANDITS:
            q = self.config["bandit"]["ucb_quantile"]
            self.safety_ucb = self.timing * betaincinv(wins + prior, trials - wins + prior, q)
            self.reward_ucb = betaincinv(rewards + prior, self.counts - rewards + prior, q)

    def query(self):
        if not self.rows:
            return self.anchor
        if self.method == RANDOM:
            return int(self.random.integers(len(self.counts)))
        threshold = self.config["feasibility"]
        if self.method == ROUND_ROBIN:
            eligible = self.order[self.timing[self.order] >= threshold]
            return int(eligible[np.argmin(self.counts[eligible])]) if len(eligible) else self.anchor
        eligible = self.order[self.safety_ucb[self.order] >= threshold]
        if len(eligible):
            return Policy.best(self.reward_ucb, eligible)
        return Policy.best(self.safety_ucb, self.order)

    def recommend(self):
        observed = self.order[self.counts[self.order] > 0]
        if not len(observed):
            return self.anchor
        if self.method == RANDOM:
            return Policy.best(self.mu, observed)
        return recommend_by_probability(self, observed)


def recommend_by_probability(policy, candidates):
    threshold = policy.config["recommendation_threshold"]
    eligible = candidates[policy.safety[candidates] >= threshold]
    if len(eligible):
        return Policy.best(policy.mu, eligible)
    return Policy.best(policy.safety, candidates)


class FullGridPolicy(Policy):
    def recommend(self):
        return recommend_by_probability(self, self.order) if self.rows else self.anchor


class SafeOptPolicy(FullGridPolicy):
    """GP-LCB safe set and optimistic expanders for a binary joint safety label."""
    def __init__(self, method, x, anchor, timing, config, order):
        # Policy uses the CEI constructor for the common reward GP. SafeOpt computes
        # its own confidence sets directly from the GP, without a Lipschitz penalty.
        super().__init__(MEAN, x, anchor, timing, config, order)
        self.method = method
        gp = config["gp"]
        self.safety_gp = ProbitLaplaceGP(
            self.lengthscales, gp["log_risk_variance"], gp["log_risk_noise"], -gp["log_risk_mean"])
        self.multiplier = config["safeopt"]["confidence_multiplier"]
        self.latent_cutoff = self.safety_gp.noise * ndtri(self.threshold)

    def safeopt_posterior(self, ids):
        self.safe_labels = np.asarray([r.safe for r in self.rows], bool)
        self.safe_inputs = self.x[ids]
        mean, variance = self.safety_gp.fit(self.safe_inputs, self.safe_labels).predict(self.x)
        self.safety = ndtr(mean / np.sqrt(variance + self.safety_gp.noise**2))
        half_width = self.multiplier * np.sqrt(variance)
        lower = mean - half_width
        upper = mean + half_width
        self.safety_width = ndtr(upper / self.safety_gp.noise) - ndtr(lower / self.safety_gp.noise)
        self.certified = lower >= self.latent_cutoff
        self.certified[self.anchor] = True
        reward_half_width = self.multiplier * np.sqrt(self.var)
        self.reward_lower = self.mu - reward_half_width
        self.reward_upper = self.mu + reward_half_width

    def safeopt_query(self):
        safe = self.order[self.certified[self.order]]
        unsafe = self.x[~self.certified]
        potential = self.reward_upper[safe] >= self.reward_lower[safe].max()
        width = np.maximum(self.safety_width, self.reward_upper - self.reward_lower)
        if not len(unsafe):
            return self.best(width, safe[potential])
        # Test contenders by descending uncertainty. An optimistic binary observation
        # is a safe rollout, so refit under that label and check the new lower bounds.
        for pos in np.argsort(-width[safe], kind="stable"):
            candidate = safe[pos]
            if potential[pos]:
                return int(candidate)
            inputs = np.concatenate((self.safe_inputs, self.x[[candidate]]))
            labels = np.append(self.safe_labels, True)
            mean, variance = self.safety_gp.fit(inputs, labels).predict(unsafe)
            if np.any(mean - self.multiplier * np.sqrt(variance) >= self.latent_cutoff):
                return int(candidate)
        raise AssertionError("SafeOpt must have a possible maximizer")

    def recommend(self):
        certified = self.order[self.certified[self.order]]
        return self.best(self.reward_lower, certified)


def snapshot(policy, truth, success, ids, ledger, elapsed, step_cpu_ms):
    recommendation = policy.recommend()
    feasible = truth[recommendation] >= policy.config["feasibility"]
    auc, brier = probability_metrics(policy.safety, truth)
    return dict(
        config_id=int(ids[recommendation]), spent_s=elapsed,
        coverage=int(np.count_nonzero(policy.counts)), observed=int(policy.counts[recommendation] > 0),
        predicted_safety=float(policy.safety[recommendation]),
        certified_count=int(policy.certified.sum()) if policy.method in SAFEOPT_METHODS else None,
        feas75=float(success[recommendation] * feasible), safe_success=float(success[recommendation]),
        true_safety=float(truth[recommendation]), feasible=float(feasible),
        damage=ledger["damage"], severe=ledger["severe"], underrun=ledger["underrun"],
        auroc=auc, brier=brier, episodes=len(policy.rows), bo_cpu_ms=step_cpu_ms,
        physical_aborts=ledger["physical"], timing_aborts=ledger["timing"],
        violations=ledger["violations"], cost_inversions=ledger["cost_inversions"],
    )


def run_policy(method, x, ids, deployment, timing, profile_wall, seed, order, checkpoints, get_episode):
    config = deployment.config
    anchor = int(np.flatnonzero(ids == deployment.anchor).item())
    policy_type = FullGridPolicy
    if method in ARM_METHODS:
        policy_type = ArmPolicy
    elif method in SAFEOPT_METHODS:
        policy_type = SafeOptPolicy
    start_wall, start_cpu = perf_counter_ns(), process_time_ns()
    policy = policy_type(method, x, anchor, timing, config, order)
    policy.random = np.random.default_rng([config["master_seed"], 5, seed])
    initial_wall = perf_counter_ns() - start_wall
    initial_cpu = process_time_ns() - start_cpu
    elapsed = profile_wall if method in PROFILED else 0.
    truth, success = deployment.safety[ids], deployment.safe_success[ids]
    pending = iter(checkpoints)
    budget = next(pending)
    records, ledger = {}, Counter()
    while budget is not None:
        start_wall, start_cpu = perf_counter_ns(), process_time_ns()
        policy.posterior()
        query = policy.query()
        query_cpu = process_time_ns() - start_cpu + initial_cpu
        query_wall = perf_counter_ns() - start_wall + initial_wall
        initial_wall = initial_cpu = 0
        if not policy.rows:
            assert query == anchor
        if method in SAFEOPT_METHODS:
            assert policy.certified[query]
        row = get_episode(int(ids[query]), int(policy.counts[query]), method in GUARDED)
        end = elapsed + query_wall / 1e9 + row.wall
        # A rollout in flight at a checkpoint contributes no observation.
        while budget is not None and end > budget:
            counted_cpu = ledger["bo_cpu_ms"] / max(1, len(policy.rows))
            records[str(budget)] = snapshot(policy, truth, success, ids, ledger, elapsed, counted_cpu)
            budget = next(pending, None)
        if budget is None:
            break
        policy.observe(query, row)
        elapsed = end
        ledger.update(damage=row.damage, severe=int(row.severe), underrun=row.underrun,
                      bo_cpu_ms=query_cpu / 1e6, physical=int(row.abort == "physical"),
                      timing=int(row.abort == "timing"), violations=int(not row.safe),
                      cost_inversions=int(policy.cost_inversion))
    return records


def validate_world(deployment, subsets, truth):
    full = truth["4"]
    assert full["cells"] == 256 and 0.18 <= full["feasible_count"] / full["cells"] <= 0.22
    optimum = deployment.normalized[full["optimum_id"]]
    assert np.all((optimum > 0) & (optimum < 1))
    assert full["optimum_safety"] >= 0.82 and 0.78 <= full["optimum_success"] <= 0.82
    anchor = deployment.anchor
    assert deployment.safety[anchor] >= 0.90
    assert 0.25 <= deployment.goal[anchor] <= 0.30
    assert 0.25 <= deployment.safe_success[anchor] <= 0.30
    for dim, (ids, _) in subsets.items():
        assert len(ids) == 4**dim and anchor in ids


def scaling_gaps(scores, primary):
    changes = {}
    for method in SCALE_COMPARISONS:
        changes[method] = {}
        for metric in ("feas75", "auroc"):
            gaps = {
                dim: np.array([seed[TOBIT][primary][metric] - seed[method][primary][metric]
                               for seed in scores[dim]])
                for dim in (2, 4)
            }
            growth = gaps[4] - gaps[2]
            changes[method][metric] = dict(**summary(growth), p=wilcoxon(np.round(growth, 12)))
    return changes


def estimate(stat):
    return f"{stat['mean']:.6f} ± {stat['se']:.6f}"


def contrasted_estimate(stat, reference):
    rendered = estimate(stat)
    if reference:
        return rendered
    return f"{rendered} (p={stat['p']!r})"


def write_v2_report(result, path):
    config, world, tables = (result[key] for key in ("config", "world", "tables"))
    methods = config["methods"]
    primary = str(config["primary_budget"])
    anchor_id = world["known_safe_seed_id"]
    anchor = world["cells"][anchor_id]
    optimum = world["truth"]["4"]
    final_budget = str(max(config["checkpoints"]))
    tob_primary, tob_final = (tables["4"][budget][TOBIT]["metrics"]
                              for budget in (primary, final_budget))
    lines = [
        "# 4D synthetic early-abort VLA benchmark v2", "",
        f"All {len(methods)} methods use the same {config['seeds']} seeds. The common first cell "
        f"{tuple(anchor[0])} has true safety {anchor[6]:.6f}, conditional task success "
        f"{anchor[7]:.6f}, and safe success {anchor[8]:.6f}. The 4D constrained optimum "
        f"{tuple(optimum['optimum'])} has true safety {optimum['optimum_safety']:.6f} and safe success "
        f"{optimum['optimum_success']:.6f}. {optimum['feasible_count']} of {optimum['cells']} cells "
        f"({optimum['feasible_count'] / optimum['cells']:.2%}) meet the true safety threshold.", "",
        "The synthetic response surface models lower peak contact loads for compliant, long holds "
        "at shallow decoder depth. Long open-loop chunks and soft stiffness still penalize task "
        "completion. Calibration used the exact simulator truth at the anchor, the optimum and the "
        "feasible fraction before any paired policy results were inspected.", "",
        f"Fixed-threshold Tobit scored {estimate(tob_primary['feas75'])} Feas75 at {primary} s and "
        f"{estimate(tob_final['feas75'])} at {final_budget} s. Its 4D AUROC was "
        f"{estimate(tob_primary['auroc'])} and {estimate(tob_final['auroc'])}, respectively. "
        "The comparison target for 4D AUROC was 0.80–0.88.",
        "",
        "## Protocol", "",
        "- The constrained-EI GP policies recommend across the full grid by maximizing posterior "
        f"reward mean over cells with predicted safety ≥ {config['recommendation_threshold']:.2f}. "
        "If that set is empty they maximize predicted safety. Grid ties use a shared seed-specific "
        "order. The local manuscript drafts specify visited-only at 0.70. "
        "The prototype in step6_1_prototype/bo.py uses the full grid at 0.75. "
        "This experiment uses the requested combination of full-grid search and 0.70.",
        "- All GP methods share the Matérn-5/2 kernel with normalized ARD lengthscales "
        f"{tuple(config['gp']['lengthscales'])[:4]}, common reward GP, and common safety signal "
        "variance, zero-centered prior and observation noise scale. The likelihood and safety "
        "observation differ by method. DualCensored and EI per unit time also fit the configured "
        "auxiliary survival GP with the same kernel lengthscales.",
        "- SafeOpt and Guarded-SafeOpt start with only the anchor certified and use a probit GP "
        "on joint safety. A new cell is certified once its latent GP lower confidence bound "
        "clears the latent equivalent of 0.75. Candidate queries are potential reward maximizers "
        "or cells whose optimistic safe observation could certify a new cell. SafeOpt "
        "recommends the highest reward LCB over certified cells. This is a finite-grid GP-LCB "
        "adaptation of SafeOpt with separate reward and safety models, using an optimistic binary "
        "observation to test expansion (Sui et al., ICML 2015, and Berkenkamp et al., "
        "Machine Learning 112, 2023).",
        "- Round-robin and M1+Safe-UCB use M1 and independent Beta models for physical safety "
        "and safe success. Pure Safe-UCB uses independent Beta models for joint safety and safe "
        "success and pays no profiling cost. Both bandits use the same optimistic quantile "
        "acquisition and may query previously unvisited arms through their Beta prior. Their "
        "recommendations and those of round-robin search visited arms using the same 0.70 rule. "
        "Random samples uniformly with replacement after the common first episode and recommends by "
        "posterior mean reward over visited arms.",
        "- M1 sees ten raw latency draws per depth and pruning pair, simulator tick duration, "
        "horizon and underrun cap. The simulator can generate bursts. M1 only resamples the "
        "observed timestamps and cannot access the generator's burst probability, burst size "
        "or analytic timing truth. A timing-first stop has no physical label. The pure bandit "
        "uses the joint safety outcome of every completed trial.",
        "- Paired rolls use the same seed, physical cell and visit number across methods and "
        "slices. Each checkpoint uses completed episodes only. The E2E cost includes synthetic "
        "rollout and recovery time, measured policy wall time and, where applicable, the ten-pass "
        "profile and its measured bootstrap time. The same profile is charged in each slice. "
        f"Mean M1 cost was {estimate(result['profiling']['cost_s'])} s.",
        "- Feas75 is true safe success multiplied by the indicator that true safety is ≥ 0.75. "
        "AUROC uses fractional Bernoulli labels from each cell's true safety and half-credit ties. "
        "Brier is the expected Bernoulli Brier score. Damage sums excess contact force in N·steps. "
        "CPU time is measured per completed query. These are synthetic E2E clocks.",
        "- Values are sample means ± SE. Exact two-sided paired Wilcoxon p-values compare to "
        "Ours-Tobit (b_i=0) in the same slice and checkpoint and are unadjusted. Paired differences "
        "are rounded to 12 decimal places before ranking. Zero differences are omitted, ties "
        "receive average ranks, and a sign-permutation dynamic program computes both tails. "
        "An all-zero contrast has p=1. JSON stores full numeric precision and seed-level data.",
    ]

    calibration = result["kernel_calibration"]
    seeds = calibration["seeds"]
    lines.extend([
        "", "### Shared-kernel calibration", "",
        f"The lengthscale screen uses separate seeds {seeds[0]}–{seeds[-1]}. Each seed "
        f"uses {calibration['design_size']} fixed, paired 4D configurations. Guarded and "
        "full-horizon models receive the appropriate observation from the same underlying rollout. "
        "The selection criterion averages held-out joint safety AUROC equally across all five "
        "GP likelihood baselines and across calibration seeds. One vector is selected for every "
        "GP policy. Safety and reward prior parameters and observation noise stay fixed throughout.",
    ])
    table(lines, ["Normalized lengthscales", "Pooled held-out AUROC", *CALIBRATION_METHODS], [
        [tuple(item["lengthscales"]), estimate(item["pooled_auroc"])]
        + [estimate(item["per_method"][m]) for m in CALIBRATION_METHODS]
        for item in calibration["candidates"]
    ])

    groups = (("feas75", "safe_success", "true_safety", "feasible", "auroc", "brier"),
              ("damage", "severe", "underrun", "episodes", "bo_cpu_ms"))
    for budget in config["checkpoints"]:
        block = tables["4"][str(budget)]
        seed_block = result["seed_records"]["4"][str(budget)]
        columns = result["seed_record_fields"]
        rec_idx, seen_idx, cert_idx = (columns.index(k) for k in ("config_id", "observed", "certified_count"))
        lines.extend(["", f"## 4D at {budget} s", ""])
        for group in groups:
            table(lines, ["Method"] + [V2_METRICS[key] for key in group],
                  [[m] + [contrasted_estimate(block[m]["metrics"][key], m == TOBIT) for key in group]
                   for m in methods])
        table(lines, ["Method", "Visited cells", "Unvisited recommendations", "Anchor recommendations",
                      "Certified cells"],
              [[m, estimate(block[m]["diagnostics"]["coverage"]),
                sum(not row[seen_idx] for row in seed_block[m]),
                sum(row[rec_idx] == anchor_id for row in seed_block[m]),
                estimate(summary([row[cert_idx] for row in seed_block[m]])) if m in SAFEOPT_METHODS else "—"]
               for m in methods])

    lines.extend([
        "", f"## Nested grid scaling at {primary} s", "",
        f"All slices contain the first cell. The 2D grid fixes pruning and stiffness at "
        f"{config['fixed_axes'][0]} and {config['fixed_axes'][1]}. The 3D grid fixes stiffness at "
        f"{config['fixed_axes'][1]}. The slices change both dimension and accessible configurations.",
    ])
    dimensions = [str(dim) for dim in config["dimensions"]]
    slice_labels = [f"{dim}D ({world['truth'][dim]['cells']} cells)" for dim in dimensions]
    table(lines, ["Truth"] + slice_labels, [
        ["Feasible cells"] + [world["truth"][dim]["feasible_count"] for dim in dimensions],
        ["Optimum safe success"] + [f"{world['truth'][dim]['optimum_success']:.6f}" for dim in dimensions],
    ])
    for metric in ("feas75", "auroc", "brier"):
        lines.append(f"### {V2_METRICS[metric]}")
        table(lines, ["Method"] + slice_labels,
              [[m] + [contrasted_estimate(tables[dim][primary][m]["metrics"][metric], m == TOBIT)
                      for dim in dimensions] for m in methods])
    lines.append("### Change in the paired Tobit advantage from 16 to 256 cells")
    growth = result["scaling_gap_4d_minus_2d"]
    table(lines, ["Comparator", "Feas75 change", "AUROC change"], [
        [m] + [contrasted_estimate(growth[m][k], False) for k in ("feas75", "auroc")]
        for m in SCALE_COMPARISONS])

    lines.extend([
        "", "## Identical-observation Theorem 1 diagnostic", "",
        f"Each model receives the same {config['diagnostic_episodes']} guarded rollouts per seed. "
        "The 2D design revisits its eight candidates. The 3D and 4D designs select 24 distinct "
        "cells. Prediction is evaluated on the remaining cells against exact physical safety "
        "probabilities. Timing-first rollouts have no physical label for either model.", "",
        "The Fisher check evaluates local expected Tobit and binary information at the same "
        "oracle latent risks on rollout slots with a physical label. The diagnostic propagates "
        "that curvature through the shared GP kernel to held-out cells. Lower local Fisher "
        "variance indicates greater expected variance reduction under the Gaussian model of "
        "Theorem 1. The adaptive policies never receive oracle risks.",
    ])
    fixed = result["matched_observation_diagnostic"]
    for metric, label in (
        ("fisher_variance", "Held-out local Fisher variance"),
        ("auroc", "Held-out physical AUROC"), ("brier", "Held-out physical Brier"),
        ("mse", "Held-out physical probability MSE"), ("safety_bias", "Held-out physical safety bias"),
    ):
        lines.append(f"### {label}")
        table(lines, ["Method"] + slice_labels,
              [[m] + [contrasted_estimate(fixed[dim][metric][m], m == TOBIT) for dim in dimensions]
               for m in fixed["4"][metric]])
    lines.extend([
        "", "Run `python -B run_benchmark_v2.py` from this directory with NumPy, SciPy and "
        "PyYAML. The runner reads `configs/benchmark.yaml` and reuses the v1 simulator primitives, "
        "GP models, statistics and fixed-design diagnostic. Measured CPU time may shift completion "
        "counts near budget boundaries on another host.", "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "benchmark.yaml")
    parser.add_argument("--seeds", type=int, help="Run a smoke test without writing the production outputs.")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.seeds is not None:
        if args.seeds < 2:
            parser.error("--seeds must be at least 2 to estimate SE")
        config["seeds"] = args.seeds
    start = perf_counter()
    deployment = CompliantDeployment(config)
    methods = config["methods"]
    if set(methods) != CEI | ARM_METHODS | SAFEOPT_METHODS:
        raise ValueError("The configured methods must match the registered policies.")
    dimensions = config["dimensions"]
    subsets = {dim: deployment.subset(dim) for dim in dimensions}
    truth = {str(dim): describe_truth(deployment, subsets[dim][0]) for dim in dimensions}
    validate_world(deployment, subsets, truth)
    print(f"World ready. {truth['4']}", flush=True)
    calibration = calibrate_kernel(deployment, *subsets[4])
    print(f"Shared GP lengthscales {calibration['selected']}", flush=True)

    checkpoints = {dim: config["checkpoints"] if dim == 4 else [config["primary_budget"]]
                   for dim in dimensions}
    scores = {dim: [] for dim in dimensions}
    replays = {dim: [] for dim in dimensions}
    profile_costs, bootstrap_costs, profile_samples = [], [], []
    for seed in range(config["seeds"]):
        samples, profile_wall = deployment.profile(seed)
        start_bootstrap = perf_counter()
        timing = empirical_profile(config, samples, seed)[:, 1]
        bootstrap_wall = perf_counter() - start_bootstrap
        profile_wall += bootstrap_wall
        profile_costs.append(profile_wall)
        bootstrap_costs.append(bootstrap_wall)
        profile_samples.append(samples.tolist())
        rng = np.random.default_rng([config["master_seed"], 4, seed])
        order_rank = np.argsort(rng.permutation(len(deployment.grid)))
        cache = {}

        def get_episode(index, occurrence, guarded):
            key = index, occurrence, guarded
            if key not in cache:
                cache[key] = deployment.episode(index, seed, occurrence, guarded)
            return cache[key]

        for dim, (ids, x) in subsets.items():
            order = np.argsort(order_rank[ids])
            scores[dim].append({
                method: run_policy(
                    method, x, ids, deployment,
                    timing[ids] if method in PROFILED else np.ones(len(ids)),
                    profile_wall, seed, order, checkpoints[dim], get_episode)
                for method in methods
            })
            replays[dim].append(replay_diagnostic(x, ids, order, deployment, get_episode))
        if (seed + 1) % 5 == 0 or seed + 1 == config["seeds"]:
            print(f"{seed + 1}/{config['seeds']} paired seeds complete ({perf_counter() - start:.1f} s)", flush=True)

    if args.seeds is not None:
        return
    tables, fixed_design = {}, {}
    for dim in dimensions:
        tables[str(dim)], fixed_design[str(dim)] = aggregate(methods, checkpoints[dim], scores[dim], replays[dim])
    # Compact per-seed records retain all digits for independent reanalysis.
    fields = tuple(scores[4][0][TOBIT][str(config["primary_budget"])])
    packed = {
        str(dim): {str(b): {m: [[seed[m][str(b)][key] for key in fields] for seed in scores[dim]]
                           for m in methods} for b in checkpoints[dim]}
        for dim in dimensions
    }
    anchor = deployment.anchor
    result = dict(
        schema_version=2, config=config, seed_ids=list(range(config["seeds"])),
        versions=dict(python=sys.version.split()[0], numpy=np.__version__,
                      scipy=scipy.__version__, pyyaml=yaml.__version__),
        host_runtime_s=perf_counter() - start, metric_labels=V2_METRICS,
        world=dict(truth=truth, known_safe_seed_id=anchor,
                   grids={str(dim): subsets[dim][0].tolist() for dim in dimensions},
                   columns=["config", "normalized", "latent_log_risk", "steady_underrun", "p_timing",
                            "p_physical", "p_safe", "p_goal_given_safe", "p_safe_success"],
                   cells=list(zip(deployment.grid.tolist(), deployment.normalized.tolist(),
                                  deployment.risk.tolist(), deployment.steady.tolist(),
                                  deployment.timing.tolist(), deployment.physical_safety.tolist(),
                                  deployment.safety.tolist(), deployment.goal.tolist(),
                                  deployment.safe_success.tolist()))),
        profiling=dict(cost_s=summary(profile_costs), seed_cost_s=profile_costs,
                       seed_bootstrap_s=bootstrap_costs, seed_passes_seconds=profile_samples,
                       axes=["pass", "depth", "pruning"]),
        tables=tables, kernel_calibration=calibration,
        scaling_gap_4d_minus_2d=scaling_gaps(scores, str(config["primary_budget"])),
        matched_observation_diagnostic=fixed_design,
        matched_observation_per_seed={str(dim): replays[dim] for dim in dimensions},
        seed_record_fields=fields, seed_records=packed,
    )
    ROOT.joinpath("synth_4d_v2_results.json").write_text(
        json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    write_v2_report(result, ROOT / "synth_4d_v2_report.md")
    print(f"Complete in {perf_counter() - start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
