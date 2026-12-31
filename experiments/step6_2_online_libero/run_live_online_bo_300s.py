"""Gap 2: Run 5 paired fresh-policy LIBERO BO trials with a real 300 s E2E stopwatch.

Writes strictly to fresh files (`live_bo_300s_episodes.jsonl`, `live_bo_300s_summary.json`,
`live_bo_300s_sim.log`) without touching the archived 180 s live study (`live_bo_summary.json`).
Also records exact prefix-evaluated checkpoints at 180 s, 240 s, and 300 s E2E from the same
real-clock trajectories so convergence across wall-clock time is audited transparently.
"""

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from eval_step6_2_bo import (
    ANCHOR, CONFIGS, PROFILE, PROFILE_COST, SCENARIOS, load_ledger, load_profile,
    replay_full_trace, timing_profile, estimate_timing_feasibility,
)
from online_libero_runner import (
    BURST_MS, BURST_P, CAP, FRICTION, GPU, HARNESS, MODEL, REVISION, ROOT, Policy, run_episode,
    sha256, simulator, warmups, write_json,
)
from step62d_bo import BO, MEAN, SAFETY_NOISE, TOBIT
from step62d_live_io import append_episode, check_trace, open_ledger

DEFAULT_SEEDS = (0, 1, 2, 3, 4)
E2E = 300.0
CHECKPOINTS_E2E = (180.0, 240.0, 300.0)
M = 10
GUARD = 3
MIN_LAUNCH_SECONDS = 0.5
RESULTS = ROOT / "live_bo_300s_summary.json"
LEDGER = ROOT / "live_bo_300s_episodes.jsonl"
SIM_LOG = ROOT / "live_bo_300s_sim.log"
ALGORITHMS = (TOBIT, MEAN)
FILE_DIGESTS = (Path(__file__), ROOT / "step62d_bo.py", ROOT / "online_libero_runner.py", HARNESS)


def as_observation(row):
    if row["abort_reason"] == "budget":
        raise ValueError("Budget interruption cannot train the GP")
    observation = replay_full_trace(row, GUARD, False)
    reason = row["abort_reason"]
    if reason is None:
        return observation
    observation.safe = False
    observation.reward = 0
    observation.abort = "timing" if reason == "timing" else "physical"
    observation.phys = None if reason == "timing" else 0.0
    observation.censored = True
    observation.combined = 0.0
    observation.combined_censored = True
    observation.binary_phys = None if reason == "timing" else 0
    return observation


def summarize_run(method, bo, rows, active_seconds, allowance, prof_cost, ledger):
    rec = safety = reward = feasible_reward = None
    if bo.rows:
        rec = list(CONFIGS[bo.recommend()])
        full = [replay_full_trace(ledger[(*scenario, *rec)], GUARD, False) for scenario in SCENARIOS]
        safety = sum(row.safe for row in full) / len(full)
        reward = sum(row.reward for row in full) / len(full)
        feasible_reward = reward if safety >= 0.75 else 0.0
    reasons = Counter(row["abort_reason"] for row in rows)
    return dict(
        method=method,
        x_rec=rec,
        true_safety=safety,
        safe_success=reward,
        feasible_safe_success_75=feasible_reward,
        training_episodes=len(bo.rows),
        episodes_started=len(rows),
        episodes_completed=len(rows) - reasons["budget"],
        budget_interruptions=reasons["budget"],
        guard_aborts={reason: reasons[reason] for reason in ("force", "jerk", "timing")},
        cumulative_excess_force=sum(row["cum_excess_force"] for row in rows),
        severe_episodes=sum(row["peak_contact_force"] > 100 for row in rows),
        steady_underrun_steps=sum(row["steady_underrun_steps"] for row in rows),
        episode_wall_seconds=sum(row["real_wall_seconds"] for row in rows),
        rollout_wall_seconds=active_seconds,
        rollout_allowance=allowance,
        e2e_wall_seconds=active_seconds + prof_cost,
        overrun_seconds=max(0.0, active_seconds - allowance),
        completed_safe_episodes=sum(row.safe for row in bo.rows),
        completed_safe_successes=sum(row.reward for row in bo.rows),
    )


def summarize_prefix_checkpoint(method, seed, timing, rows, ckpt_e2e, prof_cost, ledger):
    """Deterministically evaluate exact prefix state at intermediate E2E wall-clock checkpoint."""
    ckpt_allow = ckpt_e2e - prof_cost
    bo_p = BO(method, seed, timing, max_repeats=len(SCENARIOS))
    prefix_rows = []
    for row in rows:
        if row["active_wall_seconds"] <= ckpt_allow and row["abort_reason"] != "budget":
            q = bo_p.query()
            assert q is not None and CONFIGS[q] == (row["s"], row["K"])
            bo_p.observe(q, as_observation(row))
            prefix_rows.append(row)
        else:
            break
    active = prefix_rows[-1]["active_wall_seconds"] if prefix_rows else 0.0
    return summarize_run(method, bo_p, prefix_rows, active, ckpt_allow, prof_cost, ledger)


def aggregate_runs(runs_dict, seeds):
    agg = {}
    for method in ALGORITHMS:
        vals = [runs_dict[str(s)][method] for s in seeds if method in runs_dict.get(str(s), {})]
        if not vals:
            continue
        n = len(vals)
        def ms(key):
            samples = [v[key] for v in vals]
            if None in samples:
                return dict(mean=None, se=None, sum=None)
            arr = np.asarray(samples, dtype=float)
            return dict(mean=float(arr.mean()), se=float(arr.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
                        sum=float(arr.sum()))
        agg[method] = dict(
            n_seeds=n,
            feasible_safe_success_75=ms("feasible_safe_success_75"),
            safe_success=ms("safe_success"),
            true_safety=ms("true_safety"),
            feasible_rate_75=(float(np.mean([v["true_safety"] >= 0.75 for v in vals]))
                              if all(v["true_safety"] is not None for v in vals) else None),
            cumulative_excess_force=ms("cumulative_excess_force"),
            severe_episodes=ms("severe_episodes"),
            steady_underrun_steps=ms("steady_underrun_steps"),
            training_episodes=ms("training_episodes"),
            x_recs=[v["x_rec"] for v in vals],
        )
    return agg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--e2e", type=float, default=E2E)
    args = parser.parse_args()

    seeds = tuple(args.seeds)
    e2e_budget = float(args.e2e)
    frozen, trace_sha = load_ledger(ROOT / "full_traces.jsonl")
    profile, measured_cost = load_profile(PROFILE, M)
    protocol = dict(
        gpu=GPU, model=MODEL, revision=REVISION, e2e_budget=e2e_budget, m=M, guard=GUARD,
        friction=FRICTION, burst_probability=BURST_P, burst_ms=BURST_MS, cap=CAP,
        anchor=list(ANCHOR), seeds=list(seeds), safety_noise=SAFETY_NOISE,
        profile_sha256=sha256(PROFILE), frozen_trace_sha256=trace_sha,
        code_sha256={path.name: sha256(path) for path in FILE_DIGESTS},
        profiling_cost={TOBIT: PROFILE_COST[M], MEAN: 0.0},
        original_profile_seconds=measured_cost, timings="measured_m1_profile_reused",
    )
    fingerprint = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    plan = [(seed, method) for seed in seeds for method in (ALGORITHMS if seed % 2 == 0 else ALGORITHMS[::-1])]

    with open_ledger(LEDGER, args.resume) as (stream, saved):
        result = dict(
            protocol=protocol,
            scenario_orders={},
            runs={str(seed): {} for seed in seeds},
            checkpoints={str(int(c)): {str(seed): {} for seed in seeds} for c in CHECKPOINTS_E2E if c <= e2e_budget},
        )
        if RESULTS.exists():
            if not args.resume:
                raise FileExistsError(f"{RESULTS.name} already exists. Use --resume.")
            old = json.loads(RESULTS.read_text(encoding="utf-8"))
            if old["protocol"] != protocol:
                raise ValueError("Live 300s protocol changed")
        else:
            old = None

        grouped = {entry: [] for entry in plan}
        hashes = {(task, state): frozen[(task, state, *ANCHOR)]["init_state_hash"] for task, state in SCENARIOS}
        for row in saved:
            method, seed = row["method"], row["bo_seed"]
            if row["protocol_sha256"] != fingerprint:
                raise ValueError("Episode protocol changed")
            check_trace(row, hashes, allow_empty=row["abort_reason"] == "budget")
            grouped[(seed, method)].append(row)

        if old and all(method in old["runs"].get(str(seed), {}) for seed, method in plan):
            policy = None
        else:
            policy = Policy()

        with simulator(SIM_LOG) as rpc:
            if policy is not None:
                warmups(rpc, policy, *SCENARIOS[0])
            for seed, method in plan:
                order = [SCENARIOS[i] for i in np.random.default_rng(seed).permutation(len(SCENARIOS))]
                result["scenario_orders"][str(seed)] = order
                prof_cost = protocol["profiling_cost"][method]
                allowance = e2e_budget - prof_cost
                timing = timing_profile(CONFIGS, profile, np.random.default_rng(seed),
                                        estimate_timing_feasibility)[:, 1]
                bo = BO(method, seed, timing, max_repeats=len(SCENARIOS))
                rows = grouped[(seed, method)]
                accounted = 0.0
                for index, row in enumerate(rows):
                    query = bo.query()
                    if (row["episode_index"] != index or (row["task_id"], row["state_id"]) != order[index % len(order)]
                            or query is None or (row["s"], row["K"]) != CONFIGS[query]
                            or row["early_abort"] != (method == TOBIT)
                            or row["active_wall_seconds"] < accounted + row["real_wall_seconds"] - 1e-8
                            or row["bo_observed"] != (row["abort_reason"] != "budget"
                                                      and row["active_wall_seconds"] <= allowance)
                            or (index and not rows[index - 1]["bo_observed"])):
                        raise ValueError(f"Invalid resumed BO sequence at {seed}, {method}, {index}")
                    accounted = row["active_wall_seconds"]
                    if row["bo_observed"]:
                        bo.observe(query, as_observation(row))

                old_run = old["runs"].get(str(seed), {}).get(method) if old else None
                if old_run:
                    active = old_run["rollout_wall_seconds"]
                elif rows and not rows[-1]["bo_observed"]:
                    active = accounted
                else:
                    start = time.perf_counter()
                    deadline = start + allowance - accounted
                    early = method == TOBIT
                    while deadline - time.perf_counter() > MIN_LAUNCH_SECONDS:
                        query = bo.query()
                        if query is None or deadline - time.perf_counter() <= MIN_LAUNCH_SECONDS:
                            break
                        task, state = order[len(rows) % len(order)]
                        s, k = CONFIGS[query]
                        episode_start = time.perf_counter()
                        row = run_episode(rpc, policy, task, state, s, k, early_abort=early,
                                          deadline=deadline, full_precision=True)
                        ended = time.perf_counter()
                        active = accounted + (ended - start)
                        observed = row["abort_reason"] != "budget" and active <= allowance
                        row.update(
                            bo_seed=seed, method=method, episode_index=len(rows), bo_observed=observed,
                            active_wall_seconds=active, real_wall_seconds=ended - episode_start,
                            protocol_sha256=fingerprint,
                        )
                        check_trace(row, hashes, allow_empty=row["abort_reason"] == "budget")
                        append_episode(stream, row)
                        rows.append(row)
                        if observed:
                            bo.observe(query, as_observation(row))
                        print(f"[300s] {method} seed={seed} ep={len(rows)} ({s},{k}) task={task} state={state} "
                              f"{row['real_wall_seconds']:.2f}s run={active:.2f}/{allowance:.2f}s "
                              f"steps={row['steps']} abort={row['abort_reason']} train={observed}", flush=True)
                        if not observed:
                            break
                    active = accounted + (time.perf_counter() - start)

                run = summarize_run(method, bo, rows, active, allowance, prof_cost, frozen)
                result["runs"][str(seed)][method] = run
                for c in CHECKPOINTS_E2E:
                    if c <= e2e_budget:
                        result["checkpoints"][str(int(c))][str(seed)][method] = summarize_prefix_checkpoint(
                            method, seed, timing, rows, c, prof_cost, frozen
                        )
                result["aggregate"] = aggregate_runs(result["runs"], seeds)
                result["checkpoint_aggregates"] = {
                    k: aggregate_runs(v, seeds) for k, v in result["checkpoints"].items()
                }
                result["complete"] = sum(map(len, result["runs"].values())) == len(plan)
                result["episode_ledger_sha256"] = sha256(LEDGER)
                write_json(RESULTS, result)
                feasible_reward = run["feasible_safe_success_75"]
                feasible_text = "n/a" if feasible_reward is None else f"{feasible_reward:.3f}"
                print(f"[300s] Finished seed={seed} {method} rec={run['x_rec']} "
                      f"Feas75={feasible_text} dmg={run['cumulative_excess_force']:.1f} "
                      f"und={run['steady_underrun_steps']} active={active:.2f}s", flush=True)


if __name__ == "__main__":
    main()
