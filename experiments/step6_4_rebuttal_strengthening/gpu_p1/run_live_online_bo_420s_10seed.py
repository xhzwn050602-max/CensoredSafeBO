"""Run ten paired live LIBERO BO seeds with per-seed empirical M1 profiling."""

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

OUT = Path(__file__).resolve().parent
REFERENCE = OUT.parents[1] / "step6_2_online_libero"
sys.dont_write_bytecode = True
sys.path.insert(0, str(REFERENCE))
sys.path.append(str(REFERENCE / '.step62d_deps'))

import numpy as np
import yaml

from eval_step6_2_bo import (
    ANCHOR, CONFIGS, SCENARIOS, estimate_timing_feasibility, load_ledger, timing_profile,
)
from online_libero_runner import (
    BURST_MS, BURST_P, CAP, FRICTION, GPU, HARNESS, KS, MODEL, REVISION, SIM, STEP_MS,
    WARMUPS_PER_K, Policy, delay_steps, episode_seed, reset, sha256,
)
from run_live_online_bo_300s import as_observation, summarize_prefix_checkpoint, summarize_run
from step62d_bo import BO, EARLY, M1, MEAN, SAFETY_NOISE, TOBIT
from step62d_live_io import append_episode, check_trace, open_ledger

from live_bo_stopwatch import Simulator, run_episode
from summarize_live_bo_420s import add_aggregates, make_report


STEM = "live_bo_420s_10seed"
CONFIG = OUT / f"{STEM}.yaml"
SUMMARY = OUT / f"{STEM}_summary.json"
LEDGER = OUT / f"{STEM}_episodes.jsonl"
PROFILES = OUT / f"{STEM}_profiles.json"
MANIFEST = OUT / f"{STEM}_reference_manifest.json"
SIM_LOG = OUT / f"{STEM}_sim.log"
REPORT = OUT / f"{STEM}_report.md"


def atomic_write(path, contents):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        handle.write(contents)
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_json(path, value):
    atomic_write(path, json.dumps(value, allow_nan=False, indent=2) + "\n")


def manifest():
    return {
        path.relative_to(REFERENCE).as_posix(): [*file_identity(path)]
        for path in sorted(REFERENCE.rglob("*")) if path.is_file()
    }


def file_identity(path):
    metadata = path.stat()
    return metadata.st_size, metadata.st_mtime_ns, sha256(path)


def verify_manifest():
    before = json.loads(MANIFEST.read_bytes()) if MANIFEST.exists() else None
    current = manifest()
    if before is None:
        write_json(MANIFEST, current)
    elif current != before:
        changed = sorted(name for name in current.keys() | before.keys() if current.get(name) != before.get(name))
        raise RuntimeError(f"Protected Step 6.2 directory changed: {changed}")
    return dict(unchanged=True, files_compared=len(current), manifest_sha256=sha256(MANIFEST))


def make_protocol(config, trace_hash):
    code = [
        Path(__file__), OUT / "live_bo_stopwatch.py", OUT / "summarize_live_bo_420s.py",
        REFERENCE / "run_live_online_bo_300s.py", REFERENCE / "online_libero_runner.py",
        REFERENCE / "eval_step6_2_bo.py", REFERENCE / "step62d_bo.py",
        REFERENCE / "step62d_live_io.py", HARNESS,
        REFERENCE.parent / "step6_1_prototype" / "bo.py",
        REFERENCE.parent / "step6_1_prototype" / "censored_gp.py",
    ]
    seeds, methods = config["seeds"], config["methods"]
    orders = {str(seed): methods[seed % len(methods):] + methods[:seed % len(methods)] for seed in seeds}
    return dict(
        **config, configs=[list(x) for x in CONFIGS], scenarios=[list(x) for x in SCENARIOS],
        anchor=list(ANCHOR), method_orders=orders, wsl_distribution="Ubuntu-22.04", wsl_user="xh",
        gpu=GPU, model=MODEL, revision=REVISION, local_files_only=True, live_policy_inference=True,
        sim_environment=dict(MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl"),
        friction=FRICTION, cap=CAP, step_ms=STEP_MS, burst_ms=BURST_MS, burst_probability=BURST_P,
        guard_final_limits=dict(force_N=50.0, jerk_m_per_s3=55.0, steady_underrun_fraction=0.10),
        guard_early_timing=dict(underrun_steps_limit=16, underrun_ratio_limit=0.15),
        warmups_per_k_per_session=WARMUPS_PER_K, max_repeats=len(SCENARIOS),
        recommendation="observed_p70", acquisition="cost-free CEI",
        m1_input="fresh realized step delays only, equal empirical weights",
        burst_injection="sampled per forward pass and added in delay conversion",
        config_sha256=sha256(CONFIG), frozen_trace_sha256=trace_hash,
        code_sha256={path.name: sha256(path) for path in code},
    )


def collect_profile(policy, initial, seed, config):
    burst_rng = random.Random(config["profile_burst_seed_offset"] + seed)
    policy_seed = config["profile_policy_seed_offset"] + seed * len(KS)
    delays = {}
    start = time.perf_counter()
    for i, k in enumerate(KS):
        policy.configure(k, policy_seed + i)
        delays[str(k)] = []
        for _ in range(config["profile_samples_per_k"]):
            _, elapsed_ms = policy.act(initial["obs"], initial["language"])
            burst = burst_rng.random() < BURST_P
            delays[str(k)].append(delay_steps(elapsed_ms, burst))
    return dict(realized_step_delays=delays, profile_wall_s=time.perf_counter() - start)


def profile_timing(profile, seed, sample_count):
    delays = profile["realized_step_delays"]
    if (set(delays) != {str(k) for k in KS}
            or any(len(values) != sample_count or any(type(d) is not int or d < 1 for d in values)
                   for values in delays.values())):
        raise ValueError(f"Invalid empirical profile for seed {seed}")
    boot = {k: (delays[str(k)], [1.0 / sample_count] * sample_count) for k in KS}
    return timing_profile(CONFIGS, boot, np.random.default_rng(seed), estimate_timing_feasibility)[:, 1]


def validate_trace(row, hashes):
    checked = row
    if row["init_state_hash"] is None:
        if row["budget_phase"] != "reset" or row["steps"] or row["calls"]:
            raise ValueError("Only a budget-interrupted reset can lack a live state hash")
        key = row["task_id"], row["state_id"]
        checked = dict(row, init_state_hash=hashes[key])
    check_trace(checked, hashes, allow_empty=row["abort_reason"] == "budget")


def replay_progress(rows, method, seed, timing, order, allowance, hashes):
    bo = BO(method, seed, timing, max_repeats=len(SCENARIOS))
    active = 0.0
    for index, row in enumerate(rows):
        query = bo.query()
        if (row["episode_index"] != index or (row["task_id"], row["state_id"]) != order[index % len(order)]
                or query is None or (row["s"], row["K"]) != CONFIGS[query]
                or row["early_abort"] != (method in EARLY)
                or row["seed"] != episode_seed(*order[index % len(order)])
                or row["active_wall_seconds"] < active + row["real_wall_seconds"] - 1e-8
                or row["bo_observed"] != (row["abort_reason"] != "budget" and row["active_wall_seconds"] <= allowance)
                or (index and not rows[index - 1]["bo_observed"])):
            raise ValueError(f"Invalid resumed episode at {seed}, {method}, {index}")
        validate_trace(row, hashes)
        active = row["active_wall_seconds"]
        if row["bo_observed"]:
            bo.observe(query, as_observation(row))
    return bo, active


def live_run(sim, policy, seed, method, bo, rows, order, hashes, allowance, accounted, stream,
             fingerprint, launch_minimum):
    start = time.perf_counter()
    deadline = start + allowance - accounted
    clock_stopped = None
    while deadline - time.perf_counter() > launch_minimum:
        query = bo.query()
        if query is None or deadline - time.perf_counter() <= launch_minimum:
            break
        task, state = order[len(rows) % len(order)]
        s, k = CONFIGS[query]
        began = time.perf_counter()
        row = run_episode(sim, policy, task, state, s, k, early_abort=method in EARLY,
                          deadline=deadline, initial_hash=hashes[(task, state)])
        ended = time.perf_counter()
        active = accounted + (ended - start)
        observed = row["abort_reason"] != "budget" and active <= allowance
        row.update(bo_seed=seed, method=method, episode_index=len(rows), bo_observed=observed,
                   active_wall_seconds=active, real_wall_seconds=ended - began, protocol_sha256=fingerprint)
        if not observed:
            clock_stopped = ended
            if sim.inflight is not None:
                sim.close(cancel=True)
        validate_trace(row, hashes)
        append_episode(stream, row)
        rows.append(row)
        if observed:
            bo.observe(query, as_observation(row))
        print(f"[420s] seed={seed} {method} episode={len(rows)} ({s},{k}) task={task} state={state} "
              f"wall={active:.3f}/{allowance:.3f}s steps={row['steps']} "
              f"abort={row['abort_reason']} train={observed}", flush=True)
        if not observed:
            break
    remaining = deadline - time.perf_counter()
    if remaining > 0:
        time.sleep(remaining)
    if clock_stopped is None or clock_stopped < deadline:
        clock_stopped = time.perf_counter()
    policy.torch.cuda.synchronize()
    return accounted + (clock_stopped - start)


def run_experiment(args):
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    seeds, methods = config["seeds"], config["methods"]
    if (methods != [TOBIT, "EA-Probit-01", MEAN] or set(methods) & M1 != set(methods[:2])
            or set(methods) & EARLY != set(methods[:2]) or config["guard"] != 3
            or config["safety_noise"] != SAFETY_NOISE or config["sim_python"] != SIM
            or config["policy_python"] != sys.executable
            or os.environ.get("OPENBLAS_NUM_THREADS") != str(config["openblas_threads"])
            or os.environ.get("OMP_NUM_THREADS") != str(config["openmp_threads"])):
        raise ValueError("The local runtime or BO configuration differs from the requested protocol")
    frozen, trace_hash = load_ledger(REFERENCE / "full_traces.jsonl")
    protocol = make_protocol(config, trace_hash)
    fingerprint = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    plan = [(seed, method) for seed in seeds for method in protocol["method_orders"][str(seed)]]
    hashes = {scenario: frozen[(*scenario, *ANCHOR)]["init_state_hash"] for scenario in SCENARIOS}
    orders = {str(seed): [SCENARIOS[i] for i in np.random.default_rng(seed).permutation(len(SCENARIOS))]
              for seed in seeds}

    with open_ledger(LEDGER, args.resume) as (stream, saved):
        if not args.resume and any(path.exists() for path in (SUMMARY, PROFILES, MANIFEST, REPORT)):
            raise FileExistsError("Existing run artifacts require --resume.")
        reference_check = verify_manifest()
        old = json.loads(SUMMARY.read_bytes()) if SUMMARY.exists() else None
        if old is not None and old["protocol"] != protocol:
            raise ValueError("Live 420 s protocol changed")
        if args.verify_only and (not old or not old["complete"]):
            raise ValueError("Only a completed experiment can be verified without GPU work.")
        if PROFILES.exists():
            profile_store = json.loads(PROFILES.read_bytes())
            if profile_store["protocol_sha256"] != fingerprint:
                raise ValueError("Empirical profile protocol changed")
        else:
            profile_store = dict(protocol_sha256=fingerprint, profiles={})
        profiles = profile_store["profiles"]
        for seed, profile in profiles.items():
            if int(seed) not in seeds or not math.isfinite(profile["profile_wall_s"]) or not (
                    0 < profile["profile_wall_s"] < min(config["checkpoints_e2e_s"])):
                raise ValueError(f"Invalid profiling cost or seed {seed}")
            profile_timing(profile, int(seed), config["profile_samples_per_k"])
        grouped = {entry: [] for entry in plan}
        for row in saved:
            if row["protocol_sha256"] != fingerprint:
                raise ValueError("Episode protocol changed")
            grouped[(row["bo_seed"], row["method"])].append(row)
        result = dict(
            protocol=protocol, protocol_sha256=fingerprint, profiles=profiles, scenario_orders=orders,
            runs={str(seed): {} for seed in seeds},
            checkpoints={str(int(c)): {str(seed): {} for seed in seeds} for c in config["checkpoints_e2e_s"]},
            reference_verification=reference_check,
        )
        initial = policy = None
        with SIM_LOG.open("ab", buffering=0) as log:
            sim = Simulator(config["sim_python"], log)

            def bootstrap():
                nonlocal policy, initial
                if policy is not None:
                    return
                policy = Policy()
                scenario = tuple(config["profile_scenario"])
                initial = reset(sim.rpc, *scenario, FRICTION)
                if initial["hash"] != hashes[scenario]:
                    raise ValueError("Warmup initial state differs from the frozen evaluator")
                for k in KS:
                    policy.configure(k, 8000 + k)
                    for _ in range(WARMUPS_PER_K):
                        policy.act(initial["obs"], initial["language"])
                print(f"[420s] Session warmup complete on {GPU}", flush=True)

            try:
                for index, (seed, method) in enumerate(plan, start=1):
                    key = str(seed)
                    rows = grouped[(seed, method)]
                    old_run = old["runs"][key].get(method) if old else None
                    profile = profiles.get(key) if method in M1 else None
                    if method in M1 and profile is None:
                        if rows or old_run:
                            raise ValueError(f"Missing completed empirical profile for seed {seed}")
                        bootstrap()
                        profile = collect_profile(policy, initial, seed, config)
                        profiles[key] = profile
                        write_json(PROFILES, profile_store)
                        print(f"[420s] Profile seed={seed} wall={profile['profile_wall_s']:.3f}s "
                              f"delays={profile['realized_step_delays']}", flush=True)
                    cost = profile["profile_wall_s"] if profile else 0.0
                    timing = profile_timing(profile, seed, config["profile_samples_per_k"]) if profile else None
                    allowance = config["e2e_budget_s"] - cost
                    order = orders[key]
                    bo, accounted = replay_progress(rows, method, seed, timing, order, allowance, hashes)
                    if old_run is not None:
                        if old_run["episodes_started"] != len(rows):
                            raise ValueError(f"Summary and durable ledger disagree for {seed}, {method}")
                        active = old_run["rollout_wall_seconds"]
                    elif rows and not rows[-1]["bo_observed"]:
                        active = max(allowance, accounted)
                    else:
                        bootstrap()
                        sim.restore()
                        policy.torch.cuda.synchronize()
                        active = live_run(sim, policy, seed, method, bo, rows, order, hashes, allowance,
                                          accounted, stream, fingerprint, config["minimum_episode_launch_s"])

                    run = summarize_run(method, bo, rows, active, allowance, cost, frozen)
                    run["profile_wall_s"] = cost
                    run["incomplete_budget_step_traces"] = sum(not row["step_trace_complete"] for row in rows)
                    result["runs"][key][method] = run
                    for cutoff, checkpoints in result["checkpoints"].items():
                        checkpoints[key][method] = summarize_prefix_checkpoint(
                            method, seed, timing, rows, float(cutoff), cost, frozen
                        )
                    if args.verify_only:
                        if old_run != run or any(result["checkpoints"][cutoff][key][method]
                                                 != old["checkpoints"][cutoff][key][method]
                                                 for cutoff in result["checkpoints"]):
                            raise ValueError(f"Finished run or checkpoints failed replay for {seed}, {method}")
                    else:
                        add_aggregates(result, seeds, methods)
                        if index == len(plan):
                            result["reference_verification"] = verify_manifest()
                        result.update(pairs_completed=index, pairs_total=len(plan), complete=index == len(plan),
                                      episodes_logged=sum(len(value) for value in grouped.values()),
                                      episode_ledger_sha256=sha256(LEDGER))
                        write_json(SUMMARY, result)
                        print(f"[420s] Finished {index}/{len(plan)} seed={seed} {method} "
                              f"train={run['training_episodes']} rec={run['x_rec']} "
                              f"Feas75={run['feasible_safe_success_75']} wall={run['e2e_wall_seconds']:.6f}s",
                              flush=True)
            finally:
                sim.close()

        if args.verify_only:
            add_aggregates(result, seeds, methods)
            for key in ("aggregate", "checkpoint_aggregates", "paired_wilcoxon"):
                if result[key] != old[key]:
                    raise ValueError(f"Saved {key} failed replay")
            if old["episode_ledger_sha256"] != sha256(LEDGER):
                raise ValueError("Saved episode ledger hash failed verification")
            if REPORT.read_text(encoding="utf-8") != make_report(old):
                raise ValueError("Saved report differs from the completed summary")
            print(f"[420s] Verified all {len(plan)} runs, checkpoints, aggregates, and report", flush=True)
        else:
            atomic_write(REPORT, make_report(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
