"""Collect live SmolVLA rollouts on the expanded held-out Task 4-7 split."""

import argparse
import hashlib
import itertools
import json
import random
import re
import sys
import time
from pathlib import Path

OUT = Path(__file__).resolve().parent
REFERENCE = OUT.parents[1] / "step6_2_online_libero"
# Keep imports of the reference and its simulator read-only on the mounted drive.
sys.dont_write_bytecode = True
sys.path.insert(0, str(REFERENCE))

from online_libero_runner import (
    BURST_MS, BURST_P, CAP, FRICTION, GPU, HARNESS, MODEL, REVISION, SIM,
    STEP_MS, Policy, episode_seed, run_episode, sha256, simulator, warmups,
)
from run_generalization_eval import BENCHMARK, guarded_prefix
from step62d_live_io import append_episode, check_trace, open_ledger

CONFIGS = BENCHMARK
TASKS = range(4, 8)
STATES = range(3)
SPLIT = "unseen_tasks"
LEDGER = OUT / "unseen_tasks_12ep.jsonl"
BASELINE = REFERENCE / "generalization_summary.json"


def make_protocol(baseline):
    scenarios = tuple(itertools.product(TASKS, STATES))
    plan = []
    for task, state in scenarios:
        order = list(CONFIGS)
        random.Random(episode_seed(task, state)).shuffle(order)
        plan.extend((task, state, s, k) for s, k in order)
    probe = (OUT / "libero_init_state_probe.log").read_text(encoding="utf-8")
    counts = {int(task): int(n) for task, n in re.findall(r"(?m)^task=(\d+) initial_states=(\d+)$", probe)}
    if set(counts) != set(TASKS) or any(count <= max(STATES) for count in counts.values()):
        raise ValueError("The LIBERO probe must confirm the requested state IDs")
    digests = {path.name: sha256(path) for path in (
        REFERENCE / "run_generalization_eval.py", REFERENCE / "online_libero_runner.py", HARNESS,
    )}
    if not baseline["complete"] or digests != baseline["protocol"]["code_sha256"]:
        raise ValueError("The reference implementation differs from the completed baseline")
    return {
        "split": SPLIT, "suite": "libero_spatial", "scenarios": scenarios,
        "configs": CONFIGS, "plan": plan, "initial_state_counts": counts, "gpu": GPU,
        "policy": MODEL, "revision": REVISION, "local_files_only": True, "live_inference": True,
        "policy_python": sys.executable, "sim_python": SIM,
        "sim_environment": {"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl"},
        "worker_lifetime": "fresh process per episode", "initial_state_settle_steps": 10,
        "friction": FRICTION, "step_ms": STEP_MS, "burst_ms": BURST_MS, "burst_probability": BURST_P,
        "cap": CAP, "episode_seed": "1701 + 100*task + state", "burst_rng_seed": "episode_seed + 50000",
        "early_abort": False, "full_precision": True, "replay_guards": [3, 4],
        "reference_code_sha256": {**digests, "step62d_live_io.py": sha256(REFERENCE / "step62d_live_io.py")},
        "baseline_sha256": sha256(BASELINE), "training_trace_sha256": sha256(REFERENCE / "full_traces.jsonl"),
        "collector_sha256": sha256(Path(__file__)),
    }


def main():
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    baseline = json.loads(BASELINE.read_bytes())
    protocol = make_protocol(baseline)
    plan = protocol["plan"]
    fingerprint = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    training = set()
    for line in (REFERENCE / "full_traces.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        training.add((row["task_id"], row["init_state_hash"]))
    hashes = {}
    historical_hashes = baseline["paired_init_hashes"]

    def validate(row, index):
        task, state, s, k = key = tuple(row[field] for field in ("task_id", "state_id", "s", "K"))
        digest = row["init_state_hash"]
        if (index >= len(plan) or plan[index] != key or row["split"] != SPLIT
                or row["protocol_sha256"] != fingerprint or row["seed"] != episode_seed(task, state)
                or row["early_abort"] is not False or row["aborted"] or (task, digest) in training
                or (not (row["success"] or row["terminated"]) and row["steps"] != CAP)):
            raise ValueError(f"Invalid full-horizon held-out episode {key}")
        if historical_hashes.get(f"{task},{state}", digest) != digest:
            raise ValueError(f"Initial-state hash differs from the reference evaluation for {task},{state}")
        check_trace(row, hashes)
        for guard in (3, 4):
            prefix = row["guarded_replay"][str(guard)]
            if (prefix != guarded_prefix(row, guard) or prefix["steps"] > row["steps"]
                    or prefix["cum_excess_force"] > row["cum_excess_force"]
                    or prefix["steady_underrun_steps"] > row["steady_underrun_steps"]):
                raise ValueError(f"Invalid guard-{guard} prefix for {key}")

    log = OUT / "unseen_tasks_12ep_sim.log"
    with open_ledger(LEDGER, args.resume) as (stream, saved):
        previous_wall = 0.0
        for index, row in enumerate(saved):
            validate(row, index)
            if row["collection_wall_seconds"] <= previous_wall:
                raise ValueError("Non-increasing collection clock in ledger")
            previous_wall = row["collection_wall_seconds"]

        if len(saved) < len(plan):
            print(f"{len(saved)}/{len(plan)} episodes checkpointed. Loading {MODEL} on {GPU}.", flush=True)
            policy = Policy()
            with simulator(log) as rpc:
                warmups(rpc, policy, *plan[len(saved)][:2])
            print("Policy warmup complete. Starting fresh-worker episodes.", flush=True)
            for index in range(len(saved), len(plan)):
                task, state, s, k = plan[index]
                with simulator(log) as rpc:
                    episode_start = time.perf_counter()
                    row = run_episode(rpc, policy, task, state, s, k, early_abort=False, full_precision=True)
                    row.update(real_wall_seconds=time.perf_counter() - episode_start,
                               split=SPLIT, protocol_sha256=fingerprint)
                row["guarded_replay"] = {str(guard): guarded_prefix(row, guard) for guard in (3, 4)}
                row["collection_wall_seconds"] = previous_wall + time.perf_counter() - started
                validate(row, index)
                append_episode(stream, row)
                saved.append(row)
                print(f"{index + 1}/{len(plan)} task={task} state={state} ({s},{k}) "
                      f"{row['real_wall_seconds']:.3f}s success={row['success']} "
                      f"guard3={row['guarded_replay']['3']['abort_reason']} "
                      f"guard4={row['guarded_replay']['4']['abort_reason']}", flush=True)

        from summarize_unseen_tasks_12ep import write_reports
        write_reports(saved, protocol, fingerprint, hashes, sha256(LEDGER), baseline)


if __name__ == "__main__":
    main()
