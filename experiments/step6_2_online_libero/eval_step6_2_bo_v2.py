"""Evaluate fixed-threshold, observed-only BO on all 128 frozen LIBERO traces."""

import hashlib
from collections import Counter
from pathlib import Path

import numpy as np

from eval_step6_2_bo import (
    ANCHOR, BUDGETS, CONFIGS, DEFAULT, METHODS, PROFILE, PROFILE_COST, ROOT, SCENARIOS,
    SEEDS, estimate_timing_feasibility, load_ledger, load_profile, replay_full_trace,
    score, summarize, timing_profile,
)
from online_libero_runner import write_json
from step62d_bo import BO, EARLY, M1, REWARD_NOISE, REWARD_PRIOR, RULES, SAFETY_NOISE, TOBIT

NOISES = (SAFETY_NOISE, 0.25, 0.50)
MODES = {"rollout": BUDGETS, "end_to_end": (180, 240, 300)}
METRICS = (
    "feasible_safe_success_75", "safe_success", "true_safety", "feasible_rate_75",
    "damage", "severe", "underrun", "violation_rate", "episodes", "auroc", "brier",
    "wall_seconds", "end_to_end_seconds",
)
RECOMMENDATION_METRICS = METRICS[:4]
CONTRASTS = ("Ours-DualCensored", "MeanDelay-CBO", "EA-Probit-01", "EA-Clipped-Naive",
             "EA-Drop-Aborted", "ESBO-TR", "Ablation-No-M1", "Unsafe-EI-BO",
             "Default-(4,10)", "EA-Probit-No-M1", "Random")


def cost_for(method, m):
    return PROFILE_COST[m] if method in M1 else 0.0


def run_checkpoints(method, seed, timing, noise, order, replay, checkpoints):
    bo = BO(method, seed, timing, noise, max_repeats=None if method == DEFAULT else len(SCENARIOS))
    total = 0.0
    next_query = bo.query()
    for allowance in sorted(set(checkpoints)):
        while next_query is not None:
            repeat = bo.counts[next_query]
            row = replay[method in EARLY][next_query][order[repeat % len(order)]]
            if total + row.wall > allowance + 1e-10:
                break
            bo.observe(next_query, row)
            total += row.wall
            next_query = bo.query()
        _, _, p = bo.posterior()
        yield allowance, dict(
            predicted_safety=None if p is None else p.tolist(),
            recommendations={rule: bo.recommend(rule) for rule in RULES},
            observed_counts=bo.counts.tolist(),
            damage=sum(row.damage for row in bo.rows),
            severe=sum(row.severe for row in bo.rows),
            underrun=sum(row.underrun for row in bo.rows),
            violation_rate=sum(not row.safe for row in bo.rows) / len(bo.rows),
            episodes=len(bo.rows), wall_seconds=total,
        )


def evaluate_profile(replay, safety, reward, profile, m, noise):
    allowance = {
        mode: {budget: {method: round(budget - (cost_for(method, m) if mode == "end_to_end" else 0), 2)
                        for method in METHODS}
               for budget in budgets}
        for mode, budgets in MODES.items()
    }
    blocks = {mode: {budget: {method: [] for method in METHODS} for budget in budgets}
              for mode, budgets in MODES.items()}
    for seed in SEEDS:
        order = np.random.default_rng(seed).permutation(len(SCENARIOS))
        timing = timing_profile(CONFIGS, profile, np.random.default_rng(seed), estimate_timing_feasibility)[:, 1]
        for method in METHODS:
            limits = {key: allowance[key[0]][key[1]][method]
                      for mode, budgets in MODES.items() for key in ((mode, b) for b in budgets)}
            snapshots = dict(run_checkpoints(method, seed, timing, noise, order, replay, limits.values()))
            for (mode, budget), cap in limits.items():
                snapshot = snapshots[cap]
                rec = snapshot["recommendations"][RULES[0]]
                row = dict(snapshot, seed=seed, recommendation=rec,
                           end_to_end_seconds=snapshot["wall_seconds"] + cost_for(method, m))
                score(row, safety, reward)
                row["feasible_rate_75"] = int(safety[rec] >= 0.75)
                row["feasible_safe_success_75"] = row["safe_success"] * row["feasible_rate_75"]
                row["recommendation_sensitivity"] = {
                    rule: dict(recommendation=option, safe_success=float(reward[option]),
                               true_safety=float(safety[option]), feasible_rate_75=int(safety[option] >= 0.75),
                               feasible_safe_success_75=float(reward[option]) if safety[option] >= 0.75 else 0.0)
                    for rule, option in snapshot["recommendations"].items() if rule != RULES[0]
                }
                blocks[mode][budget][method].append(row)

    def rollup(rows):
        result = summarize(rows)
        return {metric: result.get(metric) for metric in METRICS}

    def summarize_sensitivity(rows, rule):
        variants = [row["recommendation_sensitivity"][rule] for row in rows]
        scores = summarize(variants)
        return dict(metrics={key: scores[key] for key in RECOMMENDATION_METRICS},
                    recommendation_counts=dict(Counter(str(CONFIGS[row["recommendation"]])
                                                       for row in variants)))

    def paired(rows, baseline):
        pair = [{field: left[field] - right[field] for field in
                 (*RECOMMENDATION_METRICS, "damage", "severe", "underrun", "episodes", "wall_seconds")}
                for left, right in zip(rows, baseline)]
        win_loss = {}
        for field in ("feasible_safe_success_75", "safe_success"):
            wins = sum(row[field] > 0 for row in pair)
            losses = sum(row[field] < 0 for row in pair)
            win_loss[field] = dict(wins=wins, ties=len(pair) - wins - losses, losses=losses)
        return dict(difference=summarize(pair), wins_ties_losses=win_loss)

    summaries, sensitivities, contrasts = {}, {}, {}
    for mode, budgets in blocks.items():
        summaries[mode], sensitivities[mode], contrasts[mode] = {}, {}, {}
        for budget, rows in budgets.items():
            summaries[mode][budget] = {method: rollup(samples) for method, samples in rows.items()}
            sensitivities[mode][budget] = {
                method: {rule: summarize_sensitivity(samples, rule) for rule in RULES[1:]}
                for method, samples in rows.items()
            }
            contrasts[mode][budget] = {method: paired(rows[TOBIT], rows[method]) for method in CONTRASTS}
    return dict(rollout_allowance=allowance, summary=summaries, per_seed=blocks,
                recommendation_sensitivity=sensitivities, paired_tobit_minus_baseline=contrasts)


def main():
    ledger, digest = load_ledger(ROOT / "full_traces.jsonl")
    profiles = {m: load_profile(PROFILE, m) for m in PROFILE_COST}
    result = dict(
        trace_sha256=digest, episode_count=len(ledger), configs=CONFIGS, scenarios=SCENARIOS,
        profile_sha256=hashlib.sha256(PROFILE.read_bytes()).hexdigest(),
        seeds=SEEDS, methods=METHODS, primary=TOBIT, comparators=CONTRASTS, primary_guard=3,
        anchor=ANCHOR, M1_methods=sorted(M1), early_abort_methods=sorted(EARLY),
        noise=SAFETY_NOISE, noise_sensitivity=NOISES[1:], reward_prior=REWARD_PRIOR, reward_noise=REWARD_NOISE,
        observation_model=dict(physical_right_censor_threshold=0.0, clipped_naive_uncensored_value=0.0,
                               replay_abort_recovery_seconds=1.5),
        recommendation_rules=dict(observed_p70="Primary, filter visited candidates at 0.70",
                                  observed_p75="Sensitivity, filter visited candidates at 0.75",
                                  obs_prod="Sensitivity, maximize posterior reward × safety among visited candidates",
                                  unconstrained="Maximize posterior reward among visited candidates",
                                  default="Recommend the fixed default once visited, otherwise recommend the anchor"),
        scenario_schedule="Same seeded permutation across methods, cycled by repeat count within each configuration",
        verification=dict(unique_cartesian_keys=len(ledger), paired_initial_states=len(SCENARIOS),
                          finite_numbers_and_aligned_step_arrays=True),
        guards={},
    )
    for guard in (3, 4):
        replay = {early: [[replay_full_trace(ledger[(*scenario, *config)], guard, early)
                           for scenario in SCENARIOS] for config in CONFIGS] for early in (False, True)}
        safety = np.array([np.mean([row.safe for row in rows]) for rows in replay[False]])
        reward = np.array([np.mean([row.reward for row in rows]) for rows in replay[False]])
        summaries = {}
        result["guards"][str(guard)] = dict(true_safety=safety.tolist(), safe_success=reward.tolist(),
                                           profiles=summaries)
        for m, (profile, seconds) in profiles.items():
            by_noise = {}
            summaries[str(m)] = dict(profile_cost_per_m1_method=PROFILE_COST[m],
                                     measured_profiling_seconds=seconds, noise=by_noise)
            for noise in NOISES:
                by_noise[f"{noise:.2f}"] = evaluate_profile(replay, safety, reward, profile, m, noise)
                print(f"Guard {guard}, m={m}, safety noise {noise:.2f}: {len(SEEDS)} seeds complete", flush=True)
    write_json(ROOT / "step6_2_bo_results_v2.json", result)


if __name__ == "__main__":
    main()
