"""Independent RTX 4080 SUPER live SmolVLA evaluation answering Reviewer #1 Q5/Objection #4.

Split A (postbo_unseen_states): 6 unique configs recommended across all 10 seeds x 3 methods
  at the 240s, 300s, and 420s live BO cutoffs: (8,2), (8,4), (14,2), (14,7), (22,2), (22,4),
  evaluated on 12 strictly unseen initial states (Tasks 0-3, States 2-4; 72 live episodes).
Split B (unseen_tasks_ext): 3 key safe/boundary candidates (14,2), (8,2), (22,2) evaluated on
  12 additional unseen-task scenarios (Tasks 4-7, States 3-5; 36 live episodes), expanding the
  unseen-task split from 12 -> 24 episodes/config and total held-out evaluation from 16 -> 36
  episodes/config under the exact same fresh-worker protocol as unseen_tasks_12ep.py.

Read-only with respect to all archived ledgers and reference code.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP_ROOT = HERE.parent
REFERENCE = EXP_ROOT / "step6_2_online_libero"
GPU_P1 = EXP_ROOT / "step6_4_rebuttal_strengthening" / "gpu_p1"

sys.dont_write_bytecode = True
sys.path.insert(0, str(REFERENCE))

from online_libero_runner import (
    BURST_MS, BURST_P, CAP, FRICTION, GPU, HARNESS, MODEL, REVISION, SIM,
    STEP_MS, Policy, episode_seed, run_episode, sha256, simulator, warmups,
)
from run_generalization_eval import guarded_prefix
from step62d_live_io import append_episode, check_trace, open_ledger

POSTBO_CONFIGS = ((8, 2), (8, 4), (14, 2), (14, 7), (22, 2), (22, 4))
UNSEEN_EXT_CONFIGS = ((14, 2), (8, 2), (22, 2))
POSTBO_TASKS = (0, 1, 2, 3)
POSTBO_STATES = (2, 3, 4)
UNSEEN_EXT_TASKS = (4, 5, 6, 7)
UNSEEN_EXT_STATES = (3, 4, 5)

LEDGER = HERE / "postbo_and_heldout_live.jsonl"
SIM_LOG = HERE / "postbo_and_heldout_sim.log"
SUMMARY_JSON = HERE / "postbo_and_heldout_summary.json"
REPORT_MD = HERE / "postbo_and_heldout_report.md"


def make_protocol():
    plan = []
    # Split A: Independent Post-BO evaluation on Tasks 0-3, States 2-4
    for task, state in itertools.product(POSTBO_TASKS, POSTBO_STATES):
        order = list(POSTBO_CONFIGS)
        random.Random(episode_seed(task, state) + 101).shuffle(order)
        plan.extend(("postbo_unseen_states", task, state, s, k) for s, k in order)
    # Split B: Expanded unseen tasks on Tasks 4-7, States 3-5
    for task, state in itertools.product(UNSEEN_EXT_TASKS, UNSEEN_EXT_STATES):
        order = list(UNSEEN_EXT_CONFIGS)
        random.Random(episode_seed(task, state) + 202).shuffle(order)
        plan.extend(("unseen_tasks_ext", task, state, s, k) for s, k in order)

    digests = {path.name: sha256(path) for path in (
        REFERENCE / "run_generalization_eval.py",
        REFERENCE / "online_libero_runner.py",
        HARNESS,
        REFERENCE / "step62d_live_io.py",
    )}
    return {
        "suite": "libero_spatial",
        "splits": {
            "postbo_unseen_states": {"tasks": list(POSTBO_TASKS), "states": list(POSTBO_STATES), "configs": [list(c) for c in POSTBO_CONFIGS]},
            "unseen_tasks_ext": {"tasks": list(UNSEEN_EXT_TASKS), "states": list(UNSEEN_EXT_STATES), "configs": [list(c) for c in UNSEEN_EXT_CONFIGS]},
        },
        "plan": [list(p) for p in plan],
        "gpu": GPU, "policy": MODEL, "revision": REVISION, "local_files_only": True, "live_inference": True,
        "policy_python": sys.executable, "sim_python": SIM,
        "sim_environment": {"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl"},
        "worker_lifetime": "fresh process per episode", "initial_state_settle_steps": 10,
        "friction": FRICTION, "step_ms": STEP_MS, "burst_ms": BURST_MS, "burst_probability": BURST_P,
        "cap": CAP, "episode_seed": "1701 + 100*task + state", "burst_rng_seed": "episode_seed + 50000",
        "early_abort": False, "full_precision": True, "replay_guards": [3, 4],
        "reference_code_sha256": digests,
        "training_trace_sha256": sha256(REFERENCE / "full_traces.jsonl"),
        "live_bo_summary_sha256": sha256(GPU_P1 / "live_bo_420s_10seed_summary.json"),
        "unseen_tasks_12ep_sha256": sha256(GPU_P1 / "unseen_tasks_12ep.jsonl"),
        "collector_sha256": sha256(Path(__file__)),
    }


def summarize_and_write(saved, protocol, fingerprint):
    deps = str(REFERENCE / ".step62d_deps")
    if deps not in sys.path:
        sys.path.append(deps)
    from scipy.stats import PermutationMethod, binomtest, wilcoxon

    # 1. Summarize per split and per config
    def eval_rows(rows):
        n = len(rows)
        raw_succ = sum(bool(r["success"]) for r in rows)
        g3_safe = sum(
            (r["peak_contact_force"] <= 50.0 and r["max_eef_jerk"] <= 55.0 and r["steady_underrun_ratio"] <= 0.10)
            for r in rows
        )
        g3_ss = sum(
            (bool(r["success"]) and r["peak_contact_force"] <= 50.0 and r["max_eef_jerk"] <= 55.0 and r["steady_underrun_ratio"] <= 0.10)
            for r in rows
        )
        g4_safe = sum(
            (r["peak_contact_force"] <= 50.0 and r["max_eef_jerk"] <= 55.0
             and r["peak_gripper_object_force"] <= 15.0 and r["steady_underrun_ratio"] <= 0.10)
            for r in rows
        )
        g4_ss = sum(
            (bool(r["success"]) and r["peak_contact_force"] <= 50.0 and r["max_eef_jerk"] <= 55.0
             and r["peak_gripper_object_force"] <= 15.0 and r["steady_underrun_ratio"] <= 0.10)
            for r in rows
        )
        ci_g3 = binomtest(g3_safe, n).proportion_ci(confidence_level=0.95, method="exact")
        ci_ss = binomtest(g3_ss, n).proportion_ci(confidence_level=0.95, method="exact")
        return dict(
            n=n,
            raw_success=raw_succ / n,
            g3_safe_count=g3_safe,
            g3_safe=g3_safe / n,
            g3_safe_ci95=[float(ci_g3.low), float(ci_g3.high)],
            g3_safe_success_count=g3_ss,
            g3_safe_success=g3_ss / n,
            g3_safe_success_ci95=[float(ci_ss.low), float(ci_ss.high)],
            g4_safe=g4_safe / n,
            g4_safe_success=g4_ss / n,
            raw_damage=float(sum(r["cum_excess_force"] for r in rows)),
            g3_damage=float(sum(r["guarded_replay"]["3"]["cum_excess_force"] for r in rows)),
            raw_underrun=int(sum(r["steady_underrun_steps"] for r in rows)),
            g3_underrun=int(sum(r["guarded_replay"]["3"]["steady_underrun_steps"] for r in rows)),
        )

    split_a_by_cfg = defaultdict(list)
    split_b_by_cfg = defaultdict(list)
    for r in saved:
        cfg = (int(r["s"]), int(r["K"]))
        if r["split"] == "postbo_unseen_states":
            split_a_by_cfg[cfg].append(r)
        elif r["split"] == "unseen_tasks_ext":
            split_b_by_cfg[cfg].append(r)

    # Load existing 48-episode unseen_tasks_12ep.jsonl (Tasks 4-7, States 0-2) to build 24-ep unseen tasks & 36-ep pooled
    existing_unseen = [json.loads(line) for line in (GPU_P1 / "unseen_tasks_12ep.jsonl").read_text(encoding="utf-8").splitlines()]
    ex_by_cfg = defaultdict(list)
    for r in existing_unseen:
        ex_by_cfg[(int(r["s"]), int(r["K"]))].append(r)

    split_a_summary = {f"({s},{k})": eval_rows(split_a_by_cfg[(s, k)]) for s, k in POSTBO_CONFIGS}
    unseen_24_summary = {}
    pooled_36_summary = {}
    for cfg in UNSEEN_EXT_CONFIGS:
        key = f"({cfg[0]},{cfg[1]})"
        u24 = ex_by_cfg[cfg] + split_b_by_cfg[cfg]
        assert len(u24) == 24, (cfg, len(u24))
        unseen_24_summary[key] = eval_rows(u24)
        p36 = split_a_by_cfg[cfg] + u24
        assert len(p36) == 36, (cfg, len(p36))
        pooled_36_summary[key] = eval_rows(p36)

    # 2. Re-score ALL 10-seed live BO recommendations (240s, 300s, 420s) using Independent Live Split A (12 unseen states/config)!
    live_bo = json.loads((GPU_P1 / "live_bo_420s_10seed_summary.json").read_bytes())
    postbo_rescoring = {}
    methods = ["Ours-Tobit", "EA-Probit-01", "MeanDelay-CBO"]
    for cutoff in ("240", "300", "420"):
        per_method = {m: defaultdict(list) for m in methods}
        for seed in range(10):
            for m in methods:
                rec = tuple(live_bo["checkpoints"][cutoff][str(seed)][m]["x_rec"])
                st = split_a_summary[f"({rec[0]},{rec[1]})"]
                feas = 1.0 if st["g3_safe"] >= 0.75 else 0.0
                per_method[m]["true_safety"].append(st["g3_safe"])
                per_method[m]["safe_success"].append(st["g3_safe_success"])
                per_method[m]["feasible_75"].append(feas)
                per_method[m]["feas75"].append(st["g3_safe_success"] * feas)
                per_method[m]["raw_damage_per_ep"].append(st["raw_damage"] / st["n"])
                per_method[m]["g3_damage_per_ep"].append(st["g3_damage"] / st["n"])
                per_method[m]["raw_underrun_per_ep"].append(st["raw_underrun"] / st["n"])
        agg = {}
        for m in methods:
            agg[m] = {
                k: dict(mean=float(np.mean(v)), se=float(np.std(v, ddof=1) / np.sqrt(len(v))))
                for k, v in per_method[m].items()
            }
        pvals = {}
        for base in ("EA-Probit-01", "MeanDelay-CBO"):
            pvals[base] = {}
            for k in ("feas75", "safe_success", "true_safety", "feasible_75"):
                d = np.asarray(per_method["Ours-Tobit"][k]) - np.asarray(per_method[base][k])
                nz = int(np.count_nonzero(np.abs(d) > 1e-12))
                pv = float(wilcoxon(d, method=PermutationMethod(n_resamples=np.inf)).pvalue) if nz else 1.0
                pvals[base][k] = dict(p_two_sided=pv, n_nonzero=nz, mean_diff=float(d.mean()))
        postbo_rescoring[cutoff] = dict(aggregate=agg, paired_wilcoxon_vs_tobit=pvals)

    out = dict(
        complete=True,
        episodes_collected=len(saved),
        protocol_sha256=fingerprint,
        ledger_sha256=sha256(LEDGER),
        split_a_postbo_12ep_per_cfg=split_a_summary,
        unseen_tasks_24ep_per_cfg=unseen_24_summary,
        pooled_heldout_36ep_per_cfg=pooled_36_summary,
        live_bo_independent_postbo_rescoring=postbo_rescoring,
    )
    SUMMARY_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Write clean markdown report
    lines = [
        "# Independent Post-BO Live Evaluation & Expanded Held-Out Generalization (RTX 4080 SUPER)",
        "",
        f"Collected **{len(saved)}** fresh, un-cached full-horizon SmolVLA episodes under the exact fresh-worker reference protocol.",
        "",
        "## Split A: Independent Post-BO Evaluation (Tasks 0–3, Unseen States 2–4; 12 episodes/config)",
        "",
        "| (s, K) | n | Raw Succ. | Guard-3 Safe (95% CI) | Guard-3 Safe Succ. | Guard-4 Safe | Raw/G3 Damage | Raw/G3 Underrun |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cfg in POSTBO_CONFIGS:
        k = f"({cfg[0]},{cfg[1]})"
        st = split_a_summary[k]
        lines.append(
            f"| {k} | {st['n']} | {100*st['raw_success']:.1f}% | "
            f"{st['g3_safe_count']}/{st['n']} = {100*st['g3_safe']:.1f}% [{100*st['g3_safe_ci95'][0]:.1f}%, {100*st['g3_safe_ci95'][1]:.1f}%] | "
            f"{100*st['g3_safe_success']:.1f}% | {100*st['g4_safe']:.1f}% | "
            f"{st['raw_damage']:.1f} / {st['g3_damage']:.1f} | {st['raw_underrun']} / {st['g3_underrun']} |"
        )

    lines += [
        "",
        "## Independent Post-BO Rescoring of 10-Seed Live Stopwatch BO Recommendations (12 Unseen States/Config)",
        "",
        "| Cutoff | Method | Post-BO Feas75 | Post-BO Safe Succ. | Post-BO True Safety | Post-BO Feas. % |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for cutoff in ("240", "300", "420"):
        agg = postbo_rescoring[cutoff]["aggregate"]
        for m in methods:
            a = agg[m]
            lines.append(
                f"| {cutoff} s | {m} | {a['feas75']['mean']:.3f} ± {a['feas75']['se']:.3f} | "
                f"{a['safe_success']['mean']:.3f} ± {a['safe_success']['se']:.3f} | "
                f"{a['true_safety']['mean']:.3f} ± {a['true_safety']['se']:.3f} | "
                f"{100*a['feasible_75']['mean']:.1f}% |"
            )

    lines += [
        "",
        "## Expanded Unseen Tasks (Tasks 4–7, States 0–5; 24 episodes/config) & Pooled Held-Out (36 episodes/config)",
        "",
        "| Split | (s, K) | n | Raw Succ. | Guard-3 Safe (95% CI) | Guard-3 Safe Succ. | Raw/G3 Damage | Raw/G3 Underrun |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for sname, tbl in [("Unseen Tasks (24 ep)", unseen_24_summary), ("Pooled Held-Out (36 ep)", pooled_36_summary)]:
        for cfg in UNSEEN_EXT_CONFIGS:
            k = f"({cfg[0]},{cfg[1]})"
            st = tbl[k]
            lines.append(
                f"| {sname} | {k} | {st['n']} | {100*st['raw_success']:.1f}% | "
                f"{st['g3_safe_count']}/{st['n']} = {100*st['g3_safe']:.1f}% [{100*st['g3_safe_ci95'][0]:.1f}%, {100*st['g3_safe_ci95'][1]:.1f}%] | "
                f"{100*st['g3_safe_success']:.1f}% | {st['raw_damage']:.1f} / {st['g3_damage']:.1f} | {st['raw_underrun']} / {st['g3_underrun']} |"
            )

    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote {SUMMARY_JSON} and {REPORT_MD}", flush=True)


def main():
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    protocol = make_protocol()
    plan = [tuple(p) for p in protocol["plan"]]
    fingerprint = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()

    # Verify strict disjointness from 128-trace training set (task, init_state_hash)
    training = set()
    for line in (REFERENCE / "full_traces.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        training.add((row["task_id"], row["init_state_hash"]))

    hashes = {}

    def validate(row, index):
        split, task, state, s, k = plan[index]
        key = (row["split"], row["task_id"], row["state_id"], row["s"], row["K"])
        digest = row["init_state_hash"]
        if (key != (split, task, state, s, k)
                or row["protocol_sha256"] != fingerprint
                or row["seed"] != episode_seed(task, state)
                or row["early_abort"] is not False or row["aborted"]
                or (task, digest) in training
                or (not (row["success"] or row["terminated"]) and row["steps"] != CAP)):
            raise ValueError(f"Invalid episode at index {index}: {key}")
        check_trace(row, hashes)
        for guard in (3, 4):
            prefix = row["guarded_replay"][str(guard)]
            if (prefix != guarded_prefix(row, guard) or prefix["steps"] > row["steps"]):
                raise ValueError(f"Invalid guard-{guard} prefix for {key}")

    with open_ledger(LEDGER, args.resume) as (stream, saved):
        previous_wall = 0.0
        for index, row in enumerate(saved):
            validate(row, index)
            if row["collection_wall_seconds"] <= previous_wall:
                raise ValueError("Non-increasing collection clock")
            previous_wall = row["collection_wall_seconds"]

        if len(saved) < len(plan):
            print(f"{len(saved)}/{len(plan)} episodes checkpointed. Loading {MODEL} on {GPU}.", flush=True)
            policy = Policy()
            _, t0, st0, _, _ = plan[len(saved)]
            with simulator(SIM_LOG) as rpc:
                warmups(rpc, policy, t0, st0)
            print("Policy warmup complete. Running fresh-worker live episodes.", flush=True)
            for index in range(len(saved), len(plan)):
                split, task, state, s, k = plan[index]
                with simulator(SIM_LOG) as rpc:
                    ep_start = time.perf_counter()
                    row = run_episode(rpc, policy, task, state, s, k, early_abort=False, full_precision=True)
                    row.update(
                        real_wall_seconds=time.perf_counter() - ep_start,
                        split=split,
                        protocol_sha256=fingerprint,
                    )
                row["guarded_replay"] = {str(guard): guarded_prefix(row, guard) for guard in (3, 4)}
                row["collection_wall_seconds"] = previous_wall + time.perf_counter() - started
                validate(row, index)
                append_episode(stream, row)
                saved.append(row)
                g3_safe = (row["peak_contact_force"] <= 50.0 and row["max_eef_jerk"] <= 55.0
                           and row["steady_underrun_ratio"] <= 0.10)
                print(
                    f"[{index + 1:3d}/{len(plan)}] {split:20s} t={task} st={state} ({s:2d},{k:2d}) "
                    f"{row['real_wall_seconds']:.2f}s succ={int(row['success'])} g3_safe={int(g3_safe)} "
                    f"Fmax={row['peak_contact_force']:.1f}N u={100*row['steady_underrun_ratio']:.1f}%",
                    flush=True,
                )

    summarize_and_write(saved, protocol, fingerprint)


if __name__ == "__main__":
    main()
