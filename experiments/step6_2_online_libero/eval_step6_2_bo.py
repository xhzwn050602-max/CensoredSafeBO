"""Exact per-step LIBERO replay and shared finite-grid BO evaluation."""

import argparse
import hashlib
import itertools
import json
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "step6_1_prototype"))

import numpy as np
from scipy.special import ndtr

import bo as prototype
from bo import Episode, bo_run, score, summarize, timing_profile
from censored_gp import CensoredLaplaceGP, ExactGaussianGP, ProbitLaplaceGP, estimate_timing_feasibility

CONFIGS = tuple(itertools.product((4, 8, 14, 22), (2, 4, 7, 10)))
SCENARIOS = tuple(itertools.product(range(4), range(2)))
ANCHOR = (14, 4)
BUDGETS = (120, 180, 240, 300)
PROFILE_COST = {10: 15.78, 30: 47.50}
SEEDS = tuple(range(30))
ESBO, DEFAULT = "ESBO-TR", "Default-(4,10)"
METHODS = (*prototype.METHODS, ESBO)
FORCE_LIMIT, JERK_LIMIT, GRASP_LIMIT, T = 50.0, 55.0, 15.0, 160
METRICS = ("safe_success", "true_safety", "recommendation_accuracy", "damage", "severe",
           "underrun", "violation_rate", "episodes", "auroc", "brier", "wall_seconds")
PROFILE = (ROOT.parents[2] / "idea_A_endogenous_dro_mfbo" / "experiments"
           / "libero_endodro_pilot" / "latency_profiles.json")


@dataclass
class ReplayEpisode(Episode):
    cum_excess_jerk: float = 0.0
    peak_f_gt50: int = 0
    peak_force_obs: float = 0.0


def timing_abort_step(row):
    used_steps = steady = 0
    for j, call in enumerate(row["calls"], 1):
        used_steps += call["delay_executed"]
        if j > 1:
            steady += call["underrun_steps"]
            if steady > 16 or (j >= 3 and steady / max(1, used_steps - row["cold_delay"]) > 0.15):
                return used_steps if used_steps < row["steps"] else None
        used_steps += call["fresh_executed"]
    return None


def replay_full_trace(row, guard_metrics, early, abort_recovery_s=1.5):
    if guard_metrics not in (3, 4):
        raise ValueError("guard_metrics must be 3 or 4")
    steps = row["steps"]
    forces, jerks = row["step_forces"], row["step_jerks"]

    def ratio_at(i):
        ratio = max(forces[i] / FORCE_LIMIT, jerks[i] / JERK_LIMIT)
        return max(ratio, row["step_grasp_forces"][i] / GRASP_LIMIT) if guard_metrics == 4 else ratio

    if early:
        t_phys = next((i + 1 for i in range(steps) if ratio_at(i) > 1.0), None)
        t_time = timing_abort_step(row)
        if t_phys is not None or t_time is not None:
            physical = t_phys is not None and (t_time is None or t_phys <= t_time)
            tau = t_phys if physical else t_time
            peak = max(forces[:tau])
            phys = float(np.log(max(ratio_at(tau - 1), 1.0))) if physical else None
            return ReplayEpisode(
                wall=min(float(row["step_cum_wall_s"][tau - 1]), row["wall_seconds"]) + abort_recovery_s,
                steps=tau, safe=False, reward=0, phys=phys, censored=True,
                combined=phys if physical else 0.0, combined_censored=True,
                survival=float(np.log(tau / T)), survival_censored=False,
                binary_phys=0 if physical else None,
                damage=sum(max(0.0, f - FORCE_LIMIT) for f in forces[:tau]),
                severe=int(peak > 100.0), underrun=sum(row["step_is_underrun"][row["cold_delay"]:tau]),
                abort="physical" if physical else "timing",
                cum_excess_jerk=sum(max(0.0, j - JERK_LIMIT) for j in jerks[:tau]),
                peak_f_gt50=int(peak > FORCE_LIMIT), peak_force_obs=peak,
            )

    peak = row["peak_contact_force"]
    phys_ratio = max(peak / FORCE_LIMIT, row["max_eef_jerk"] / JERK_LIMIT)
    if guard_metrics == 4:
        phys_ratio = max(phys_ratio, row["peak_gripper_object_force"] / GRASP_LIMIT)
    u = row["steady_underrun_ratio"]
    safe = phys_ratio <= 1.0 and u <= 0.10
    return ReplayEpisode(
        wall=row["wall_seconds"], steps=steps, safe=safe, reward=int(safe and row["success"]),
        phys=float(np.log(max(phys_ratio, 1e-9))), censored=False,
        combined=float(np.log(max(phys_ratio, u / 0.10, 1e-9))), combined_censored=False,
        survival=0.0, survival_censored=True, binary_phys=int(phys_ratio <= 1.0),
        damage=row["cum_excess_force"], severe=int(peak > 100.0), underrun=row["steady_underrun_steps"],
        cum_excess_jerk=row["cum_excess_jerk"], peak_f_gt50=int(peak > FORCE_LIMIT), peak_force_obs=peak,
    )


def load_ledger(path):
    raw = path.read_bytes()
    lines = raw.splitlines()
    expected = {(*scenario, *config) for scenario in SCENARIOS for config in CONFIGS}
    if len(lines) != len(expected) or not raw.endswith(b"\n"):
        raise ValueError(f"Expected 128 complete ledger lines, found {len(lines)}")
    ledger, hashes = {}, {}
    for line in lines:
        row = json.loads(line)
        json.dumps(row, allow_nan=False)
        key = tuple(row[field] for field in ("task_id", "state_id", "s", "K"))
        if key not in expected or key in ledger or row["early_abort"] is not False or row["aborted"]:
            raise ValueError(f"Invalid full-trace key or episode: {key}")
        state_hash = row["init_state_hash"]
        if not state_hash or state_hash != hashes.setdefault(key[:2], state_hash):
            raise ValueError(f"Mismatched initial state: {key}")
        n = row["steps"]
        if not 1 <= n <= T or any(len(row[field]) != n for field in (
                "step_forces", "step_grasp_forces", "step_jerks", "step_cum_wall_s", "step_is_underrun")):
            raise ValueError(f"Invalid step array length: {key}")
        calls = row["calls"]
        if (not calls or sum(c["delay_executed"] + c["fresh_executed"] for c in calls) != n
                or calls[0]["delay_executed"] != row["cold_delay"]
                or sum(c["underrun_steps"] for c in calls[1:]) != row["steady_underrun_steps"]
                or sum(row["step_is_underrun"][row["cold_delay"]:]) != row["steady_underrun_steps"]):
            raise ValueError(f"Inconsistent call accounting: {key}")
        ledger[key] = row
    if set(ledger) != expected:
        raise ValueError("Incomplete Cartesian coverage")
    return ledger, hashlib.sha256(raw).hexdigest()


def load_profile(path, m):
    data = json.loads(path.read_text(encoding="utf-8"))
    burst = data["burst_probability"]
    profile, cost = {}, 0.0
    for name, row in data["profiles"].items():
        if min(len(row[field]) for field in ("infer_ms", "d_base", "d_burst")) < m:
            raise ValueError(f"Not enough latency samples for K={name}, m={m}")
        profile[int(name)] = (row["d_base"][:m] + row["d_burst"][:m],
                              [(1 - burst) / m] * m + [burst / m] * m)
        cost += sum(row["infer_ms"][:m]) / 1000
    if round(cost, 2) != PROFILE_COST[m]:
        raise ValueError(f"Profiling cost mismatch for m={m}: {cost}")
    return profile, cost


@contextmanager
def extend_prototype():
    # bo_run resolves these hooks in the shared module; restore them after evaluation.
    original = prototype.safety_prediction
    early = prototype.EARLY

    def predict(method, X, indices, rows, timing):
        if method != ESBO:
            return original(method, X, indices, rows, timing)
        gp = ExactGaussianGP().fit(X[indices], [row.survival for row in rows])
        mu, var = gp.predict(X)
        return ndtr(mu / np.sqrt(var + gp.noise**2)) * timing, None

    prototype.safety_prediction = predict
    prototype.EARLY = early | {ESBO}
    try:
        yield
    finally:
        prototype.safety_prediction = original
        prototype.EARLY = early


def summarize_metrics(rows):
    result = summarize(rows)
    return {field: result.get(field) for field in METRICS}


def evaluate(ledger, digest, profile_path, seeds):
    results = dict(trace_sha256=digest, episode_count=len(ledger), seeds=list(seeds),
                   methods=list(METHODS), anchor=ANCHOR, configs=CONFIGS, scenarios=SCENARIOS,
                   verification=dict(unique_keys=len(ledger), paired_init_hashes=8,
                                     finite_and_aligned_step_arrays=True), guards={})
    with extend_prototype():
        for guard in (3, 4):
            replay = {early: [[replay_full_trace(ledger[(*scenario, *config)], guard, early)
                               for scenario in SCENARIOS] for config in CONFIGS]
                      for early in (False, True)}
            safety = np.mean([[row.safe for row in rows] for rows in replay[False]], axis=1)
            reward = np.mean([[row.reward for row in rows] for rows in replay[False]], axis=1)
            guard_result = dict(true_safety=safety.tolist(), safe_success=reward.tolist(), profiles={})
            results["guards"][str(guard)] = guard_result
            for m in (10, 30):
                profile, raw_cost = load_profile(profile_path, m)
                budgets = {"rollout": {b: b for b in BUDGETS},
                           "end_to_end": {b: round(b - PROFILE_COST[m], 2) for b in (240, 300)}}
                checkpoints = [actual for mode in budgets.values() for actual in mode.values()]
                samples = {mode: {b: {method: [] for method in METHODS} for b in values}
                           for mode, values in budgets.items()}
                for seed in seeds:
                    timing = timing_profile(CONFIGS, profile, np.random.default_rng(seed),
                                            estimate_timing_feasibility)[:, 1]
                    order = np.random.default_rng(seed).permutation(len(SCENARIOS))

                    def get_episode(candidate, repeat, early):
                        return replay[early][candidate][order[repeat % len(SCENARIOS)]]

                    for method in METHODS:
                        snapshots, _ = bo_run(CONFIGS, method, CONFIGS.index(ANCHOR), timing, get_episode,
                                              seed, checkpoints, None if method == DEFAULT else len(SCENARIOS))
                        for mode, values in budgets.items():
                            for b, actual in values.items():
                                row = snapshots[str(actual)]
                                score(row, safety, reward)
                                samples[mode][b][method].append(
                                    {field: row[field] for field in (*METRICS, "recommendation")})
                guard_result["profiles"][str(m)] = dict(
                    profiling_seconds=PROFILE_COST[m], measured_profiling_seconds=raw_cost,
                    rollout_allowance=budgets,
                    summary={mode: {b: {method: summarize_metrics(rows) for method, rows in methods.items()}
                                    for b, methods in blocks.items()} for mode, blocks in samples.items()},
                    per_seed=samples,
                )
                print(f"guard={guard}, m={m}: {len(seeds)} seeds complete", flush=True)
    return results


def ground_truth(ledger):
    table = []
    for s, k in CONFIGS:
        rows = [ledger[(*scenario, s, k)] for scenario in SCENARIOS]
        full = [replay_full_trace(row, 3, False) for row in rows]
        data = dict(s=s, K=k, success=sum(row["success"] for row in rows),
                    peak_force=float(np.mean([r.peak_force_obs for r in full])),
                    damage=float(np.mean([r.damage for r in full])),
                    wall_seconds=float(np.mean([r.wall for r in full])), guards={})
        for guard in (3, 4):
            guarded = [replay_full_trace(row, guard, True) for row in rows]
            wall = float(np.mean([r.wall for r in guarded]))
            aborts = [r.steps for r in guarded if r.abort]
            data["guards"][str(guard)] = dict(
                safe=sum(replay_full_trace(row, guard, False).safe for row in rows),
                damage=float(np.mean([r.damage for r in guarded])), wall_seconds=wall,
                savings_pct=100 * (1 - wall / data["wall_seconds"]),
                abort_step=float(np.mean(aborts)) if aborts else None,
                physical=sum(r.abort == "physical" for r in guarded),
                timing=sum(r.abort == "timing" for r in guarded),
                slowdowns=sum(a.wall > b.wall for a, b in zip(guarded, full)),
                final_physical=sum(a.abort == "physical" and a.steps == b.steps for a, b in zip(guarded, full)),
                unsafe_not_aborted=sum(not r.safe and not r.abort for r in guarded),
                lost_safe_success=sum(replay_full_trace(row, guard, False).reward > r.reward
                                      for row, r in zip(rows, guarded)),
            )
        table.append(data)
    return table


def cell(value, digits=3):
    return "n/a" if value is None else f'{value["mean"]:.{digits}f} +/- {value["se"]:.{digits}f}'


def paired_contrast(ours, other):
    fields = ("safe_success", "damage", "wall_seconds", "episodes")
    return summarize([{f: a[f] - b[f] for f in fields} for a, b in zip(ours, other)])


def occam_note(profile):
    rows = profile["per_seed"]["end_to_end"][300]
    ours, tobit = rows["Ours-DualCensored"], rows["Ours-Tobit"]
    wins = sum(a["safe_success"] > b["safe_success"] for a, b in zip(ours, tobit))
    losses = sum(a["safe_success"] < b["safe_success"] for a, b in zip(ours, tobit))
    delta = paired_contrast(ours, tobit)
    verdict = ("The added survival model did not improve mean safe success at this checkpoint."
               if delta["safe_success"]["mean"] <= 0 else
               "The added survival model improved mean safe success at this checkpoint; this does not establish a benefit on new tasks.")
    return (f'At the guard-3, m=10, 300 s end-to-end checkpoint, DualCensored beat, tied, and lost to Tobit '
            f'on recommended safe success in {wins}, {len(ours) - wins - losses}, and {losses} seeds, respectively. '
            f'The paired safe-success difference was {cell(delta["safe_success"])} and the damage difference '
            f'was {cell(delta["damage"], 2)} N\u00b7steps. {verdict}')


def report(results):
    table = results["ground_truth"]
    lines = [
        "# Step 6.2-C: Real-clock LIBERO-Spatial collection and BO replay", "",
        "Verified 128 full traces: four tasks, two initial states per task, and 16 configurations. "
        "All keys are unique, initial-state hashes agree within each of the eight pairs, and all recorded numbers and step arrays passed validation.",
        "", f'Ledger SHA-256: `{results["trace_sha256"]}`.', "",
        "## Paired ground truth", "",
        "Guarded values are counterfactual prefixes of unguarded RTX 4080 SUPER rollouts, not separately timed guarded rollouts. "
        "Guarded costs use the stored per-step clock plus 1.5 s recovery on aborts. "
        "Damage is excess contact force in N\u00b7steps, not a time-integrated physical impulse. "
        "Means are across eight scenarios except abort step, which is conditional on aborting. "
        "Triples are full / guard 3 / guard 4; pairs are guard 3 / guard 4.", "",
        "| (s, K) | Success | Safe 3 | Safe 4 | Mean peak N (full) | Mean damage | Mean wall s | Wall saved % | Mean abort step |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in table:
        g3, g4 = r["guards"]["3"], r["guards"]["4"]
        tau = " / ".join("n/a" if g["abort_step"] is None else f'{g["abort_step"]:.2f}' for g in (g3, g4))
        lines.append(f'| ({r["s"]}, {r["K"]}) | {r["success"]}/8 | {g3["safe"]}/8 | {g4["safe"]}/8 | '
                     f'{r["peak_force"]:.2f} | {r["damage"]:.2f} / {g3["damage"]:.2f} / {g4["damage"]:.2f} | '
                     f'{r["wall_seconds"]:.2f} / {g3["wall_seconds"]:.2f} / {g4["wall_seconds"]:.2f} | '
                     f'{g3["savings_pct"]:.2f} / {g4["savings_pct"]:.2f} | {tau} |')
    lines += ["", "## BO: 30 seeds, m = 10", "",
              "Mean +/- standard error across seeds; seeds rerun BO on one fixed paired ledger, not on independently collected data. "
              "End-to-end deducts 15.78 s for every method as a common accounting rule (47.50 s for m = 30 in the JSON). "
              "The shared `(14, 4)` anchor is queried before the Default baseline cycles through its fixed configuration. "
              "A checkpoint includes only completed episodes. Exact recommendation hits credit ties at the top safe-success rate. "
              "Unavailable probability metrics are n/a. All budgets, both profile sizes, and seed-level metrics are in the JSON.", ""]
    contrasts = ("Ours-Tobit", "MeanDelay-CBO", "Unsafe-EI-BO", "ESBO-TR", "EA-Probit-01",
                 "EA-Clipped-Naive", "EA-Drop-Aborted", "Ablation-No-M1")
    for guard in ("3", "4"):
        profile = results["guards"][guard]["profiles"]["10"]
        summary = profile["summary"]
        for mode, budgets in summary.items():
            for budget in (240, 300):
                m = budgets[budget]
                lines += [f'### Guard {guard}, {budget} s {mode.replace("_", " ")}', "",
                          "| Method | Safe success | True safety | Exact hit | Damage | Severe | Underrun | Violation rate | Episodes | AUROC | Brier | Wall s |",
                          "|-|-:|-:|-:|-:|-:|-:|-:|-:|-:|-:|-:|"]
                for method, metrics in m.items():
                    lines.append(f"| {method} | " + " | ".join(cell(metrics[f]) for f in METRICS) + " |")
                lines.append("")
                if guard == "3":
                    rows = profile["per_seed"][mode][budget]
                    lines += ["Paired mean differences +/- SE (DualCensored minus each baseline):", ""]
                    for method in contrasts:
                        delta = paired_contrast(rows["Ours-DualCensored"], rows[method])
                        reduction = ""
                        baseline_damage = m[method]["damage"]["mean"]
                        if method in ("MeanDelay-CBO", "Unsafe-EI-BO") and baseline_damage:
                            reduction = f' ({-100 * delta["damage"]["mean"] / baseline_damage:+.1f}% damage reduction)'
                        lines.append(f'- {method}: safe success {cell(delta["safe_success"])}, '
                                     f'damage {cell(delta["damage"], 2)} N\u00b7steps{reduction}, completed-episode wall '
                                     f'{cell(delta["wall_seconds"], 2)} s, episodes {cell(delta["episodes"], 2)}.')
                    lines.append("")

    lines += ["## Interpretation and failure cases", "", occam_note(results["guards"]["3"]["profiles"]["10"]), "",
              "Wall differences between BO methods are differences in completed-episode time under a shared cap, not time to the same outcome. "
              "Use the paired ground-truth table for per-trace wall savings. The DualCensored vs Tobit contrasts are descriptive, not a test of equivalence; "
              "ESBO-TR is the specified time-regression ablation, not a replication of its original application.", ""]
    for guard in ("3", "4"):
        counts = {name: sum(r["guards"][guard][name] for r in table) for name in (
            "physical", "timing", "slowdowns", "final_physical", "unsafe_not_aborted", "lost_safe_success")}
        full_wall = np.mean([r["wall_seconds"] for r in table])
        guarded_wall = np.mean([r["guards"][guard]["wall_seconds"] for r in table])
        full_damage = np.mean([r["damage"] for r in table])
        guarded_damage = np.mean([r["guards"][guard]["damage"] for r in table])
        lines.append(f'- Guard {guard}, across all 128 paired traces: mean wall {full_wall:.3f} to '
                     f'{guarded_wall:.3f} s ({100 * (1 - guarded_wall / full_wall):.2f}% saved); '
                     f'mean damage {full_damage:.3f} to {guarded_damage:.3f} N\u00b7steps.')
        lines.append(f'- Guard {guard}: {counts["physical"]} physical and {counts["timing"]} timing aborts; '
                     f'{counts["final_physical"]} physical stops at the final step; '
                     f'{counts["slowdowns"]} guarded replays took longer after recovery; '
                     f'{counts["unsafe_not_aborted"]} unsafe replays did not abort; '
                     f'{counts["lost_safe_success"]} full-trace safe successes were lost to early stopping.')
    lines += ["", "Censoring uses the 160-step reference horizon even for shorter natural completions, per protocol. "
              "Abort thresholds and final timing safety thresholds differ. Collected per-step values have four decimal places; "
              "full-episode aggregates retain collector precision.", ""]
    return "\n".join(lines)


def write_outputs(ledger, results):
    results["ground_truth"] = ground_truth(ledger)
    outputs = {
        "step6_2_bo_results.json": json.dumps(results, indent=2, allow_nan=False) + "\n",
        "step6_2_collection_and_bo_report.md": report(results),
    }
    for name, contents in outputs.items():
        path = ROOT / name
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(contents, encoding="utf-8")
        temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    ledger, digest = load_ledger(ROOT / "full_traces.jsonl")
    print(f"Verified {len(ledger)} complete episodes, SHA-256 {digest}", flush=True)
    if not args.verify_only:
        write_outputs(ledger, evaluate(ledger, digest, PROFILE, SEEDS))


if __name__ == "__main__":
    main()
