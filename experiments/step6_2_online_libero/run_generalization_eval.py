"""Evaluate frozen configurations on two held-out LIBERO-Spatial splits."""

import argparse
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path

from online_libero_runner import (
    BURST_MS, BURST_P, CAP, CONFIGS, FRICTION, GPU, HARNESS, MODEL, REVISION, ROOT,
    Policy, episode_seed, run_episode, sha256, simulator, warmups, write_json,
)
from step62d_live_io import append_episode, check_trace, open_ledger

SPLITS = {"unseen_initial_states": tuple((task, 2) for task in range(4)),
          "unseen_tasks": ((4, 0), (4, 1), (5, 0), (5, 1))}
BENCHMARK = ((14, 2), (22, 2), (8, 2), (4, 10))
RESULTS = ROOT / "generalization_summary.json"
LEDGER = ROOT / "generalization_episodes.jsonl"
PAIRING_ATTEMPT = ROOT / "generalization_shared_worker_attempt.jsonl"
LIVE = ROOT / "live_bo_summary.json"
FILE_DIGESTS = (Path(__file__), ROOT / "online_libero_runner.py", HARNESS)
FORCE, JERK, GRASP = 50.0, 55.0, 15.0


def guarded_prefix(row, guard):
    n = row["steps"]
    terminal = row["success"] or row["terminated"]
    force, jerk, grasp = row["step_forces"], row["step_jerks"], row["step_grasp_forces"]
    end = n
    reason = None
    used = steady = 0
    for index, call in enumerate(row["calls"], 1):
        after_delay = used + call["delay_executed"]
        after_fresh = after_delay + call["fresh_executed"]
        for i in range(used, after_fresh):
            if not (terminal and i + 1 == n):
                if force[i] > FORCE:
                    reason = "force"
                elif jerk[i] > JERK:
                    reason = "jerk"
                elif guard == 4 and grasp[i] > GRASP:
                    reason = "grasp"
            if reason is not None:
                end = i + 1
                break
            if i + 1 == after_delay and index > 1 and not (terminal and i + 1 == n):
                steady += call["underrun_steps"]
                if steady > 16 or (index >= 3 and steady / max(1, after_delay - row["cold_delay"]) > 0.15):
                    end, reason = after_delay, "timing"
                    break
        if reason is not None:
            break
        used = after_fresh

    damage = (sum(max(0.0, value - FORCE) for value in force[:end])
              if reason else row["cum_excess_force"])
    peak = max(force[:end])
    underrun = sum(row["step_is_underrun"][row["cold_delay"]:end])
    success = bool(row["success"] and reason is None)
    return dict(aborted=reason is not None, abort_reason=reason, abort_step=end if reason else None,
                steps=end, success=success, peak_contact_force=peak, cum_excess_force=damage,
                severe_episode=int(peak > 100.0), steady_underrun_steps=underrun,
                safe=bool(reason is None and full_safety(row, guard)),
                safe_success=int(success and full_safety(row, guard)),
                prefix_wall_seconds=row["step_cum_wall_s"][end - 1] if reason else row["real_wall_seconds"])


def full_safety(row, guard):
    return (row["peak_contact_force"] <= FORCE and row["max_eef_jerk"] <= JERK
            and (guard == 3 or row["peak_gripper_object_force"] <= GRASP)
            and row["steady_underrun_ratio"] <= 0.10)


def summarize(rows):
    def metrics(guard):
        prefixes = [row["guarded_replay"][str(guard)] for row in rows]
        n = len(rows)
        safe = sum(full_safety(row, guard) for row in rows)
        reward = sum(row["success"] and full_safety(row, guard) for row in rows)
        reasons = Counter(prefix["abort_reason"] for prefix in prefixes)
        return dict(safe_episodes=safe, safe_successes=reward, true_safety=safe / n, safe_success=reward / n,
                    feasible_rate_75=int(safe / n >= 0.75),
                    feasible_safe_success_75=reward / n if safe / n >= 0.75 else 0.0,
                    guarded_aborts={reason: reasons[reason] for reason in ("force", "jerk", "grasp", "timing")},
                    guarded_successes=sum(prefix["success"] for prefix in prefixes),
                    guarded_safe_successes=sum(prefix["safe_success"] for prefix in prefixes),
                    guarded_excess_force=sum(prefix["cum_excess_force"] for prefix in prefixes),
                    guarded_severe_episodes=sum(prefix["severe_episode"] for prefix in prefixes),
                    guarded_steady_underrun_steps=sum(prefix["steady_underrun_steps"] for prefix in prefixes))

    n = len(rows)
    return dict(episodes=n, raw_successes=sum(row["success"] for row in rows),
                average_peak_contact_force=sum(row["peak_contact_force"] for row in rows) / n,
                force_violation_episodes=sum(row["peak_contact_force"] > FORCE for row in rows),
                jerk_violation_episodes=sum(row["max_eef_jerk"] > JERK for row in rows),
                grasp_violation_episodes=sum(row["peak_gripper_object_force"] > GRASP for row in rows),
                underrun_violation_episodes=sum(row["steady_underrun_ratio"] > 0.10 for row in rows),
                cumulative_excess_force=sum(row["cum_excess_force"] for row in rows),
                severe_episodes=sum(row["peak_contact_force"] > 100.0 for row in rows),
                steady_underrun_steps=sum(row["steady_underrun_steps"] for row in rows),
                real_wall_seconds=sum(row["real_wall_seconds"] for row in rows),
                guards={str(guard): metrics(guard) for guard in (3, 4)})


def live_configurations():
    live = json.loads(LIVE.read_text(encoding="utf-8"))
    if not live["complete"] or len(live["runs"]) != 3 or any(len(runs) != 2 for runs in live["runs"].values()):
        raise ValueError("All six live BO runs must finish before freezing the held-out design")
    counts, tobit = Counter(), Counter()
    for runs in live["runs"].values():
        for method, run in runs.items():
            config = tuple(run["x_rec"])
            if config not in CONFIGS:
                raise ValueError(f"Invalid live recommendation: {config}")
            if config not in BENCHMARK:
                counts[config] += 1
                tobit[config] += method == "Ours-Tobit"
    ranked = sorted(counts, key=lambda config: (-counts[config], -tobit[config], CONFIGS.index(config)))
    return BENCHMARK + tuple(ranked[:1]), [dict(config=config, count=counts[config],
                                               tobit_count=tobit[config], selected=index == 0)
                                          for index, config in enumerate(ranked)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    configs, candidates = live_configurations()
    plan = []
    for split, scenarios in SPLITS.items():
        for task, state in scenarios:
            order = list(configs)
            random.Random(episode_seed(task, state)).shuffle(order)
            plan.extend((split, task, state, s, k) for s, k in order)
    legacy = []
    source = None
    if PAIRING_ATTEMPT.exists():
        attempted = [json.loads(line) for line in PAIRING_ATTEMPT.read_bytes().splitlines()]
        legacy = [row for row in attempted if row["split"] == "unseen_initial_states"]
        initial_size = len(SPLITS["unseen_initial_states"]) * len(configs)
        if len(legacy) != initial_size or legacy != attempted[:initial_size]:
            raise ValueError("Archived attempt does not contain the complete initial-state split")
        source = dict(sha256=sha256(PAIRING_ATTEMPT), retained_episodes=len(legacy),
                      retained_protocol_sha256=legacy[0]["protocol_sha256"])
    protocol = dict(
        configs=configs, splits=SPLITS, extra_live_candidates=candidates, plan=plan,
        worker_lifetime={"unseen_initial_states": "shared process", "unseen_tasks": "fresh process per episode"},
        archived_pairing_attempt=source,
        extra_selection_rule="Highest recommendation count, then Tobit count, then grid order",
        gpu=GPU, policy=MODEL, revision=REVISION, friction=FRICTION, early_abort=False,
        burst_probability=BURST_P, burst_ms=BURST_MS, cap=CAP,
        live_summary_sha256=sha256(LIVE), code_sha256={path.name: sha256(path) for path in FILE_DIGESTS},
        replay="Exact triggers and modeled prefixes of full-precision live traces, with terminal-step precedence",
    )
    fingerprint = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    training = {}
    for line in (ROOT / "full_traces.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        training.setdefault(row["task_id"], set()).add(row["init_state_hash"])
    with open_ledger(LEDGER, args.resume) as (stream, saved):
        hashes = {}
        if legacy and saved[:len(legacy)] != legacy:
            raise ValueError("Retained initial-state rows disagree with the archived attempt")

        def validate(row, index):
            key = (row["split"], row["task_id"], row["state_id"], row["s"], row["K"])
            expected_fingerprint = legacy[index]["protocol_sha256"] if index < len(legacy) else fingerprint
            if (index >= len(plan) or key != plan[index] or row["protocol_sha256"] != expected_fingerprint
                    or row["early_abort"] is not False or row["aborted"]
                    or row["init_state_hash"] in training.get(row["task_id"], set())):
                raise ValueError(f"Invalid held-out episode {key}")
            check_trace(row, hashes)
            for guard in (3, 4):
                prefix = row["guarded_replay"][str(guard)]
                if (prefix != guarded_prefix(row, guard)
                        or prefix["steps"] > row["steps"]
                        or prefix["cum_excess_force"] > row["cum_excess_force"]
                        or prefix["steady_underrun_steps"] > row["steady_underrun_steps"]):
                    raise ValueError(f"Invalid guard-{guard} prefix for {key}")

        for index, row in enumerate(saved):
            validate(row, index)
        if len(saved) < len(plan):
            policy = Policy()
            log = ROOT / "generalization_sim.log"

            def collect_episode(rpc):
                index = len(saved)
                split, task, state, s, k = plan[index]
                start = time.perf_counter()
                row = run_episode(rpc, policy, task, state, s, k, early_abort=False, full_precision=True)
                row.update(real_wall_seconds=time.perf_counter() - start, split=split,
                           protocol_sha256=fingerprint)
                row["guarded_replay"] = {str(guard): guarded_prefix(row, guard) for guard in (3, 4)}
                validate(row, index)
                append_episode(stream, row)
                saved.append(row)
                print(f"{index + 1}/{len(plan)} {split} task={task} state={state} ({s},{k}) "
                      f"{row['real_wall_seconds']:.3f}s success={row['success']} "
                      f"guard3={row['guarded_replay']['3']['abort_reason']}", flush=True)

            with simulator(log) as rpc:
                warmups(rpc, policy, *plan[len(saved)][1:3])
                while len(saved) < len(plan) and plan[len(saved)][0] == "unseen_initial_states":
                    collect_episode(rpc)
            while len(saved) < len(plan):
                # Reusing a worker can change the settled initial-state hash on Task 4.
                with simulator(log) as rpc:
                    collect_episode(rpc)
        groups = {
            split: {str(config): summarize([row for row in saved if row["split"] == split
                                            and (row["s"], row["K"]) == config])
                    for config in configs}
            for split in SPLITS
        }
        result = dict(protocol=protocol, episode_count=len(saved), complete=len(saved) == len(plan),
                      episode_ledger_sha256=sha256(LEDGER),
                      paired_init_hashes={f"{task},{state}": digest for (task, state), digest in hashes.items()},
                      splits=groups)
        write_json(RESULTS, result)


if __name__ == "__main__":
    main()
