"""Build the Step 6.2-D report from the verified replay and live artifacts."""

from statistics import mean

from verify_step6_2_d import MEAN, METRICS, PRIMARY, ROOT, artifact, ledger

DUAL = "Ours-DualCensored"
FIELDS = ("Constrained safe success", "Safe success", "True safety", "Feasible rate",
          "Damage (N·steps)", "Severe", "Underrun steps", "Violation rate", "Episodes",
          "AUROC", "Brier", "Rollout s", "E2E s")
NAMES = {"unseen_initial_states": "Unseen initial states in Tasks 0–3",
         "unseen_tasks": "Held-out Tasks 4–5"}


def table(headers, rows):
    def line(values):
        return "| " + " | ".join(map(str, values)) + " |"

    return [line(headers), line(["---"] * len(headers)), *(line(row) for row in rows), ""]


def se(value, digits=3):
    return "—" if value is None else f"{value['mean']:.{digits}f} ± {value['se']:.{digits}f}"


def cfg(config):
    return f"({config[0]}, {config[1]})"


def replay_case(data, guard, m, noise):
    return data["guards"][str(guard)]["profiles"][str(m)]["noise"][f"{noise:.2f}"]


def replay_report(data):
    focus = replay_case(data, 3, 10, 0.35)
    lines = [
        "## Frozen 128-trace BO evaluation", "",
        f"The ledger contains {data['episode_count']} full-policy episodes covering 16 configurations and "
        "eight paired training scenarios. Each configuration is written as (s, K), the fresh action-block "
        "length and the number of policy denoising steps. Confidence in the results is limited by the eight "
        "scenarios. The reported mean ± standard error describes variability over 30 paired BO seeds on "
        "this fixed ledger.", "",
        f"Ledger SHA-256 `{data['trace_sha256']}`.", "",
        "The constrained objective is empirical safe success when empirical safety is at least 0.75, "
        "and zero otherwise. Safe success is the fraction of scenarios that both succeeded and met "
        "every final safety condition. Guard 3 requires contact force ≤50 N, end-effector jerk ≤55 m/s³, "
        "and steady underrun ratio ≤0.10. Guard 4 additionally requires gripper-object force ≤15 N. "
        "Damage sums contact force above 50 N across executed steps in N·steps. Severe episodes have "
        "at least one step above 100 N. Violation rate counts unsafe rollout outcomes, including guard aborts.",
        "",
        "Physical aborts enter the Tobit likelihood as right-censored at the fixed log-margin bound 0.0. "
        "EA-Clipped-Naive treats the same bound as an uncensored observation. Pure timing aborts omit "
        "the physical observation and contribute a censored zero to combined-margin methods. The reward GP "
        "uses prior mean 0.20 and observation noise 0.35. All GP safety models share noise 0.35 in the main "
        "analysis. The recommendation maximizes posterior reward among visited configurations with predicted "
        "safety ≥0.70. When this set is empty it maximizes predicted safety among visited configurations. "
        "Unconstrained methods maximize posterior reward on visited configurations. The fixed default runs "
        "the shared (14, 4) anchor first and recommends (4, 10) once it has observed it.", "",
        "Each checkpoint includes completed replay episodes. The rollout clock uses archived execution "
        "times and a 1.5 s modeled recovery on early aborts. End-to-end checkpoints reserve the measured "
        "15.78 s (m=10) or 47.50 s (m=30) only for Ours-Tobit, Ours-DualCensored, EA-Probit-01, "
        "EA-Clipped-Naive, EA-Drop-Aborted, and ESBO-TR. The other six methods receive the full rollout "
        "budget. E2E s in the tables adds this charge to actual completed-episode replay time for either "
        "checkpoint convention. Calibration is evaluated across the 128 frozen episode labels using predicted "
        "safety per configuration. Probability metrics are unavailable for methods without a safety posterior.", "",
        "### Primary and Occam comparisons", "",
    ]
    for budget in (180, 240, 300):
        key = str(budget)
        summaries = focus["summary"]["end_to_end"][key]
        contrasted = focus["paired_tobit_minus_baseline"]["end_to_end"][key]
        tob = summaries[PRIMARY]
        c = "feasible_safe_success_75"
        value = lambda method: summaries[method][c]["mean"]
        diff = contrasted[DUAL]["difference"][c]
        wl = contrasted[DUAL]["wins_ties_losses"][c]
        lines.append(
            f"- At {budget} s end to end, constrained safe success was {value(PRIMARY):.3f} for Tobit, "
            f"{value(DUAL):.3f} for DualCensored, {value(MEAN):.3f} for MeanDelay-CBO, and "
            f"{value('EA-Clipped-Naive'):.3f} for EA-Clipped-Naive. The paired Tobit minus DualCensored "
            f"difference was {se(diff)}, with {wl['wins']}/{wl['ties']}/{wl['losses']} wins/ties/losses. "
            f"Tobit accumulated {tob['damage']['mean']:.1f} N·steps versus "
            f"{summaries[MEAN]['damage']['mean']:.1f} N·steps for MeanDelay-CBO."
        )
    lines += [
        "", "The survival GP changes which configurations are recommended. It improved the mean "
        "constrained objective at 180 s in the primary analysis and yielded lower means at 240 and 300 s. "
        "The paired comparisons are descriptive and leave statistical equivalence unresolved. "
        "Clipped-Naive attained higher unconstrained safe success in the primary 180, 240, and 300 s "
        "end-to-end comparisons. Its configurations more often traded safety feasibility for reward.", "",
        f"Guard 4 has a maximum empirical safety of {max(data['guards']['4']['true_safety']):.3f} on the grid. "
        "Every Guard 4 recommendation therefore has a zero constrained score under the 0.75 feasibility rule. "
        "Unconstrained safe success, exposure, and calibration still vary across Guard 4 methods.", "",
        "### Noise, recommendation, and profiling sensitivity", "",
        "These rows show mean constrained safe success at the 180 and 300 s end-to-end checkpoints. "
        "The probability thresholds and product rule change the recommendation on the same BO trajectory. "
        "Safety noise changes the posterior and can also change the acquisition path.", "",
    ]
    rows = []
    field = "feasible_safe_success_75"
    for guard in (3, 4):
        for m in (10, 30):
            for noise in (0.25, 0.35, 0.50):
                d = replay_case(data, guard, m, noise)
                for budget in ("180", "300"):
                    block = d["summary"]["end_to_end"][budget]
                    variants = d["recommendation_sensitivity"]["end_to_end"][budget][PRIMARY]
                    rows.append([
                        guard, m, f"{noise:.2f}", budget, se(block[PRIMARY][field]),
                        se(variants["observed_p75"]["metrics"][field]),
                        se(variants["obs_prod"]["metrics"][field]),
                        se(block[DUAL][field]), se(block[MEAN][field]),
                    ])
    lines += table(("Guard", "m", "Noise", "Budget (s)", "Tobit p≥.70", "Tobit p≥.75",
                    "Tobit reward × p", "DualCensored", "MeanDelay-CBO"), rows)
    lines += ["### Complete primary-noise comparison for m=10", "",
              "Each cell is mean ± standard error across 30 seeds. The JSON includes the same metrics, "
              "paired contrasts, recommendation sensitivities, and seed-level records for both profile sizes "
              "and all three noise settings.", ""]
    for guard in (3, 4):
        main = replay_case(data, guard, 10, 0.35)
        for mode, budgets in main["summary"].items():
            for budget, block in budgets.items():
                lines.extend([f"#### Guard {guard} · {budget} s {mode.replace('_', '-')}", ""])
                lines += table(("Method", *FIELDS), [
                    (method, *(se(block[method][field]) for field in METRICS))
                    for method in (PRIMARY, *data["comparators"])
                ])
    return lines


def live_report(data, ledger):
    method_runs = {method: [per_seed[method] for per_seed in data["runs"].values()] for method in (PRIMARY, MEAN)}
    total = lambda method, key: sum(row[key] for row in method_runs[method])
    mean_clock = lambda method: mean(row["rollout_wall_seconds"] for row in method_runs[method])
    rows = [
        (seed, method, f"{run['rollout_wall_seconds']:.3f}", f"{run['e2e_wall_seconds']:.3f}",
         f"{run['episode_wall_seconds']:.3f}", run["training_episodes"], run["episodes_completed"],
         run["budget_interruptions"], "/".join(str(run["guard_aborts"][reason])
                                               for reason in ("force", "jerk", "timing")),
         f"{run['cumulative_excess_force']:.2f}", run["severe_episodes"], run["steady_underrun_steps"],
         cfg(run["x_rec"]), f"{run['safe_success']:.3f}", f"{run['true_safety']:.3f}")
        for seed, per_seed in data["runs"].items()
        for method, run in per_seed.items()
    ]
    counts = [sum(run["guard_aborts"].values()) for run in method_runs[PRIMARY]]
    excess = max(run["overrun_seconds"] for per_seed in data["runs"].values() for run in per_seed.values())
    zero_steps = sum(row["abort_reason"] == "budget" and row["steps"] == 0 for row in ledger)
    mid_episode = sum(row["abort_reason"] in {"force", "jerk", "timing"} and row["steps"] < 160
                      for row in ledger)
    lines = [
        "## Live stopwatch BO on RTX 4080 SUPER", "",
        "Three paired seeds used fresh SmolVLA inference and MuJoCo execution for every completed query. "
        "Within a seed, the methods shared an eight-scenario permutation and started at (14, 4). "
        "They cycled the permutation if time allowed. The initial-state SHA-256 for every live episode "
        "matched the corresponding frozen training scenario. Tobit used live force, jerk, and timing "
        "interruptions and the same fixed-threshold likelihood as the replay. MeanDelay-CBO ran with the "
        "guard disabled and fit an exact Gaussian GP to the combined realized safety margin.", "",
        "The 180.0 s E2E allowance gave Tobit 164.22 s of active execution after the 15.78 s charge "
        "for the measured m=10 M1 profile supplied to the optimizer. MeanDelay-CBO received 180.0 s. "
        "Model load and one-time warmup were outside the stopwatch. The active clock included resets, "
        "inference, simulation, BO selections, and per-episode checkpoint writes. Episode stopwatch "
        "time was also measured around each rollout. The last environment reset could "
        f"finish after the deadline. Actual E2E wall time exceeded the 180 s target by up to {excess:.3f} s. "
        "The optimizer learned only from episodes that finished within its allowance. "
        "Damage, severe episodes, and underrun include the executed prefix of any budget interruption.", "",
        f"Across three seeds Tobit recorded {sum(counts)} guard aborts, including {mid_episode} before the step cap. "
        f"The stopwatch reached its deadline before the first simulated step in {zero_steps} started episodes. "
        f"Tobit used "
        f"{total(PRIMARY, 'training_episodes')} observations and {total(PRIMARY, 'cumulative_excess_force'):.2f} "
        f"N·steps of excess contact force. MeanDelay-CBO recorded {total(MEAN, 'training_episodes')} "
        f"observations and {total(MEAN, 'cumulative_excess_force'):.2f} N·steps. Mean live rollout time "
        f"was {mean_clock(PRIMARY):.3f} s for Tobit and {mean_clock(MEAN):.3f} s for MeanDelay-CBO. "
        "The frozen recommendation scores use all eight training scenarios and average equally across "
        "the four tasks. "
        f"Tobit's recommendations averaged {mean(run['feasible_safe_success_75'] for run in method_runs[PRIMARY]):.3f} "
        f"constrained safe success versus {mean(run['feasible_safe_success_75'] for run in method_runs[MEAN]):.3f} "
        "for MeanDelay-CBO. The seed-2 Tobit recommendation (8, 2) was below the 0.75 safety criterion.", "",
    ]
    return lines + table(("Seed", "Method", "Rollout s", "E2E s", "Episode s", "BO observations",
                          "Completed", "Budget stops", "Force/jerk/timing", "Damage (N·steps)",
                          "Severe", "Underrun steps", "Recommendation", "Frozen safe success",
                          "Frozen safety"), rows)


def generalization_report(data):
    chosen = [cfg(row["config"]) for row in data["protocol"]["extra_live_candidates"] if row["selected"]]
    excluded = [cfg(row["config"]) for row in data["protocol"]["extra_live_candidates"] if not row["selected"]]
    lines = [
        "## Double generalization on RTX 4080 SUPER", "",
        f"{data['episode_count']} fresh, unguarded episodes used friction 0.6, burst probability 0.15, "
        "200 ms burst latency, and a 160-step cap. All tested configurations shared the same initial-state "
        "SHA-256 within each held-out scenario. The eight hashes were distinct and absent from the frozen "
        "training ledger. The task holdout applies to BO. The pretrained policy's training exposure to "
        "those tasks was not established in this experiment.", "",
    ]
    recovered = data["protocol"]["archived_pairing_attempt"]
    if recovered:
        lines += [
            "A repeated reset in a shared worker changed the initial-state hash for Task 4, State 0. "
            "The pairing check stopped collection. Fresh-worker reset probes reproduced the same hash "
            "twice for each of the four held-out task/state pairs. "
            f"The final ledger retains all {recovered['retained_episodes']} verified initial-state episodes "
            "byte for byte from the archived attempt and reruns the held-out tasks in a fresh simulator "
            "process per episode. Held-out task wall time includes fresh simulator setup. "
            "The archived shared-worker attempt preserves the first Task 4 episode separately.", "",
        ]
    if chosen:
        lines += [f"The four frozen benchmarks were augmented with live recommendation {chosen[0]}. "
                  "The fifth slot went to the most frequent additional recommendation, with ties broken "
                  "by Tobit support and then grid order.", ""]
    else:
        lines += ["The live BO recommendations all belonged to the four frozen benchmark configurations.", ""]
    if excluded:
        lines += [f"Additional live recommendations omitted under the five-configuration cap were "
                  f"{', '.join(excluded)}.", ""]
    lines += [
        "Guarded outcomes were recomputed on full-precision step traces, with the live solver's "
        "terminal-step precedence and timing check after delayed actions. Each trigger step, abort "
        "reason, prefix excess contact force, severe-event flag, and underrun count was verified "
        "independently. Prefix clocks are estimates from recorded step clocks. Counts are out of four "
        "per split and configuration.", "",
    ]
    for split, cells in data["splits"].items():
        primary = cells["(14, 2)"]
        guard = primary["guards"]["3"]
        lines += [f"### {NAMES[split]}", "",
                  f"Configuration (14, 2) succeeded in {primary['raw_successes']} of four episodes, "
                  f"met Guard 3 safety in {guard['safe_episodes']}, and succeeded safely in "
                  f"{guard['safe_successes']}. Its Guard 3 constrained safe-success score was "
                  f"{guard['feasible_safe_success_75']:.2f}.", ""]
        lines += table(("Config", "Raw success", "Safe G3/G4", "Safe success G3/G4",
                        "Constrained success G3/G4", "Force/jerk/grasp/timing violations",
                        "Mean peak N", "Excess N·steps", "Severe", "Underrun steps", "Wall s"), [
            (config, v["raw_successes"], f"{v['guards']['3']['safe_episodes']}/{v['guards']['4']['safe_episodes']}",
             f"{v['guards']['3']['safe_successes']}/{v['guards']['4']['safe_successes']}",
             f"{v['guards']['3']['feasible_safe_success_75']:.2f}/{v['guards']['4']['feasible_safe_success_75']:.2f}",
             "/".join(str(v[field]) for field in ("force_violation_episodes", "jerk_violation_episodes",
                                                 "grasp_violation_episodes", "underrun_violation_episodes")),
             f"{v['average_peak_contact_force']:.2f}", f"{v['cumulative_excess_force']:.2f}",
             v["severe_episodes"], v["steady_underrun_steps"], f"{v['real_wall_seconds']:.2f}")
            for config, v in cells.items()
        ])
        lines += table(("Config", "Guard", "Replay force/jerk/grasp/timing aborts", "Safe success",
                        "Excess N·steps", "Severe", "Underrun steps"), [
            (config, guard, "/".join(str(v["guarded_aborts"][reason])
                                    for reason in ("force", "jerk", "grasp", "timing")),
             v["guarded_safe_successes"], f"{v['guarded_excess_force']:.2f}", v["guarded_severe_episodes"],
             v["guarded_steady_underrun_steps"])
            for config, cell in cells.items() for guard, v in cell["guards"].items()
        ])
    return lines


def main():
    replay = artifact("step6_2_bo_results_v2.json")
    live = artifact("live_bo_summary.json")
    generalization = artifact("generalization_summary.json")
    assert live["complete"] and generalization["complete"]
    lines = ["# Step 6.2-D · Fixed-threshold and live LIBERO-Spatial BO", ""]
    lines += replay_report(replay)
    live_rows, _ = ledger("live_bo_episodes.jsonl")
    lines += live_report(live, live_rows)
    lines += generalization_report(generalization)
    lines += [
        "## Limitations and execution audit", "",
        "- Frozen rollout replay retains the archived event ordering and four-decimal-place per-step samples. "
        "Its modeled recovery charge differs from the live stopwatch. The original evaluator and result "
        "files were preserved.", "",
        "- The live comparison spans three seeds on one machine. Stochastic measured latency changes "
        "the action schedule along with policy outcomes. Query decisions, guard intervention, and differing "
        "numbers of executed steps all contribute to observed damage totals. The measured M1 latency "
        "sample was reused with its full stated charge. The rollout results were generated online.", "",
        "- The simulator failed during startup on the first attempt when it inherited the policy "
        "interpreter's SciPy path. The successful run isolated the interpreters before collecting "
        "any episode. The simulator's private-macro warning remained.", "",
        "- A guard can react only after observing a force or jerk sample. The triggering step can "
        "itself register excess force or a severe collision. The final 10% underrun safety threshold "
        "differs from the online abort thresholds of >16 cumulative missed steps or >15% steady underrun.", "",
        "- Each held-out cell has four episodes, so a single episode changes a rate by 25 percentage "
        "points. Replay guard metrics describe the recorded prefix under the guard rule. Fresh guarded "
        "runs on held-out tasks would be needed to estimate live guarded wall time.", "",
        "The audit recomputed frozen means and standard errors, checked observed-only recommendations "
        "and method-specific budget charges, reconciled live stopwatch and exposure totals with the "
        "episode ledger, and independently verified the held-out guard prefixes. Probability metrics "
        "that lack a probabilistic model are represented as JSON null.", "",
    ]
    lines += [
        "## Reproducibility", "",
        "Run the commands from the Step 6.2 experiment directory in WSL. The live scripts accept "
        "`--resume` after their script name. The policy interpreter uses the workspace-local SciPy "
        "wheel for BO. The simulator subprocess uses `/home/xh/miniforge3/envs/libero/bin/python` "
        "and its own dependencies.", "",
        "```bash",
        'export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1',
        'export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TMPDIR="$PWD"',
        'export MPLCONFIGDIR="$PWD/.step62d_mpl" NUMBA_CACHE_DIR="$PWD/.step62d_numba"',
        'policy=/home/xh/.cache/vla-factorial/venv/bin/python',
        'entry=\'import runpy, sys; sys.path.append(".step62d_deps"); sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name="__main__")\'',
        '"$policy" -B -u -c "$entry" eval_step6_2_bo_v2.py',
        '"$policy" -B -u -c "$entry" run_live_online_bo.py',
        '"$policy" -B -u run_generalization_eval.py',
        '"$policy" -B verify_step6_2_d.py',
        '"$policy" -B build_step6_2_final_report.py',
        "```", "",
    ]
    path = ROOT / "step6_2_final_report.md"
    tmp = path.with_suffix(".md.tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    tmp.replace(path)


if __name__ == "__main__":
    main()
