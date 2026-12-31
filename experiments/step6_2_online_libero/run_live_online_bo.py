"""Run three paired fresh-policy LIBERO BO trials with a real stopwatch."""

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

SEEDS = (0, 1, 2)
E2E = 180.0
M = 10
GUARD = 3
MIN_LAUNCH_SECONDS = 0.5
RESULTS = ROOT / "live_bo_summary.json"
LEDGER = ROOT / "live_bo_episodes.jsonl"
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


def summarize_run(method, bo, rows, active_seconds, allowance, ledger):
    rec = CONFIGS[bo.recommend()]
    full = [replay_full_trace(ledger[(*scenario, *rec)], GUARD, False) for scenario in SCENARIOS]
    safety = sum(row.safe for row in full) / len(full)
    reward = sum(row.reward for row in full) / len(full)
    reasons = Counter(row["abort_reason"] for row in rows)
    return dict(method=method, x_rec=rec, true_safety=safety, safe_success=reward,
                feasible_safe_success_75=reward if safety >= 0.75 else 0.0,
                training_episodes=len(bo.rows), episodes_started=len(rows),
                episodes_completed=len(rows) - reasons["budget"],
                budget_interruptions=reasons["budget"],
                guard_aborts={reason: reasons[reason] for reason in ("force", "jerk", "timing")},
                cumulative_excess_force=sum(row["cum_excess_force"] for row in rows),
                severe_episodes=sum(row["peak_contact_force"] > 100 for row in rows),
                steady_underrun_steps=sum(row["steady_underrun_steps"] for row in rows),
                episode_wall_seconds=sum(row["real_wall_seconds"] for row in rows),
                rollout_wall_seconds=active_seconds, rollout_allowance=allowance,
                e2e_wall_seconds=active_seconds + E2E - allowance,
                overrun_seconds=max(0.0, active_seconds - allowance),
                completed_safe_episodes=sum(row.safe for row in bo.rows),
                completed_safe_successes=sum(row.reward for row in bo.rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    frozen, trace_sha = load_ledger(ROOT / "full_traces.jsonl")
    profile, measured_cost = load_profile(PROFILE, M)
    protocol = dict(gpu=GPU, model=MODEL, revision=REVISION, e2e_budget=E2E, m=M, guard=GUARD,
                    friction=FRICTION, burst_probability=BURST_P, burst_ms=BURST_MS, cap=CAP,
                    anchor=list(ANCHOR), seeds=list(SEEDS), safety_noise=SAFETY_NOISE,
                    profile_sha256=sha256(PROFILE), frozen_trace_sha256=trace_sha,
                    code_sha256={path.name: sha256(path) for path in FILE_DIGESTS},
                    profiling_cost={TOBIT: PROFILE_COST[M], MEAN: 0.0},
                    original_profile_seconds=measured_cost, timings="measured_m1_profile_reused")
    fingerprint = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    plan = [(seed, method) for seed in SEEDS for method in (ALGORITHMS if seed % 2 == 0 else ALGORITHMS[::-1])]

    with open_ledger(LEDGER, args.resume) as (stream, saved):
        result = dict(protocol=protocol, scenario_orders={}, runs={str(seed): {} for seed in SEEDS})
        if RESULTS.exists():
            if not args.resume:
                raise FileExistsError(f"{RESULTS.name} already exists. Use --resume.")
            old = json.loads(RESULTS.read_text(encoding="utf-8"))
            if old["protocol"] != protocol:
                raise ValueError("Live protocol changed")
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
        if old and all(method in old["runs"][str(seed)] for seed, method in plan):
            policy = None
        else:
            policy = Policy()
        with simulator(ROOT / "live_bo_sim.log") as rpc:
            if policy is not None:
                warmups(rpc, policy, *SCENARIOS[0])
            for seed, method in plan:
                order = [SCENARIOS[i] for i in np.random.default_rng(seed).permutation(len(SCENARIOS))]
                result["scenario_orders"][str(seed)] = order
                allowance = E2E - protocol["profiling_cost"][method]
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
                old_run = old["runs"][str(seed)].get(method) if old else None
                if old_run:
                    active = old_run["rollout_wall_seconds"]
                    if active < accounted or json.loads(json.dumps(
                            summarize_run(method, bo, rows, active, allowance, frozen))) != old_run:
                        raise ValueError(f"Completed run disagrees with episode ledger for {seed}, {method}")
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
                        active = accounted + ended - start
                        observed = row["abort_reason"] != "budget" and ended <= deadline
                        row.update(bo_seed=seed, method=method, episode_index=len(rows), bo_observed=observed,
                                   active_wall_seconds=active, real_wall_seconds=ended - episode_start,
                                   protocol_sha256=fingerprint)
                        check_trace(row, hashes, allow_empty=row["abort_reason"] == "budget")
                        append_episode(stream, row)
                        rows.append(row)
                        if observed:
                            bo.observe(query, as_observation(row))
                        print(f"{method} seed={seed} ep={len(rows)} ({s},{k}) task={task} state={state} "
                              f"{row['real_wall_seconds']:.3f}s run={active:.3f}/{allowance:.2f}s "
                              f"steps={row['steps']} abort={row['abort_reason']} train={observed}", flush=True)
                        if not observed:
                            break
                    active = accounted + time.perf_counter() - start
                run = summarize_run(method, bo, rows, active, allowance, frozen)
                result["runs"][str(seed)][method] = run
                result["complete"] = sum(map(len, result["runs"].values())) == len(plan)
                result["episode_ledger_sha256"] = sha256(LEDGER)
                write_json(RESULTS, result)
                print(f"Finished seed={seed} {method} rec={run['x_rec']} active={active:.3f}s", flush=True)


if __name__ == "__main__":
    main()
