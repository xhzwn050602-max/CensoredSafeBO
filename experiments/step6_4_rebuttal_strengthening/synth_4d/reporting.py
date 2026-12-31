"""Format a reproducible Markdown report from the saved benchmark data."""
import numpy as np

from policies import (BANDIT, COST, GUARDED_SAFEOPT, MEAN, OVERSHOOT, PROBIT, ROUND_ROBIN, SAFEOPT, TOBIT)


CONTRASTS = (PROBIT, ROUND_ROBIN, BANDIT, SAFEOPT, GUARDED_SAFEOPT, MEAN, OVERSHOOT, COST)


def value(stat, scale=1):
    return f"{stat['mean'] * scale:.4f} ± {stat['se'] * scale:.4f}"


def pvalue(p):
    return f"{p:.4g}"


def table(lines, headers, rows):
    lines.extend(["", "| " + " | ".join(headers) + " |",
                  "| " + " | ".join("---" for _ in headers) + " |"])
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    lines.append("")


def write_report(result, path):
    config = result["config"]
    budget = config["primary_budget"]
    metric_labels = result["metric_labels"]
    world = result["world"]
    profile = result["profiling"]["cost_s"]
    optimum = world["truth"]["4"]
    feasible = optimum["feasible_count"] / optimum["cells"]
    anchor = world["cells"][world["known_safe_seed_id"]]
    primary = result["tables"]["4"][str(budget)]
    base = primary[TOBIT]
    lines = [
        "# 4D synthetic early-abort VLA deployment benchmark", "",
        f"**{optimum['cells']} configurations, {config['seeds']} paired seeds, "
        f"{budget} s primary end-to-end budget.** The constrained optimum is "
        f"`{tuple(optimum['optimum'])}`, with true safety {optimum['optimum_safety']:.4f} "
        f"and safe success {optimum['optimum_success']:.4f}. "
        f"{optimum['feasible_count']} cells ({feasible:.2%}) meet the 0.75 safety constraint. "
        f"The common first configuration is `{tuple(anchor[0])}` and has true safety {anchor[6]:.4f}.",
        "",
        f"Fixed-threshold Tobit completed {value(base['metrics']['episodes'])} episodes and visited "
        f"{value(base['diagnostics']['coverage'])} distinct cells on average "
        f"({base['diagnostics']['coverage']['mean'] / optimum['cells']:.2%} of the grid). "
        f"Ten M1 passes and their bootstrap cost {value(profile)} s. The CPU-only benchmark ran in "
        f"{result['cpu_runtime_s']:.1f} s of host time.", "",
        "## Primary results at 300 s", "",
        "Values are paired-seed means ± sample SE. Feas75 equals the recommended cell's true "
        "safe success multiplied by its true feasibility indicator. Safe success is the joint "
        "probability of completing safely and succeeding. Feas % is the fraction of recommendations "
        "meeting the 0.75 constraint.", "",
        f"Tobit's Feas75 was {value(base['metrics']['feas75'])}. The difference versus round-robin "
        f"was +{primary[ROUND_ROBIN]['metrics']['feas75']['delta']:.4f}, "
        f"compared with {primary[PROBIT]['metrics']['feas75']['delta']:+.4f} versus Probit and "
        f"{primary[BANDIT]['metrics']['feas75']['delta']:+.4f} versus the independent-arm bandit. "
        f"SafeOpt and Guarded-SafeOpt recommended the known-safe anchor in every 4D seed. "
        f"MeanDelay-CBO accumulated {primary[MEAN]['metrics']['damage']['mean'] / base['metrics']['damage']['mean']:.1f}× "
        "the excess contact damage of fixed-threshold Tobit.",
    ]
    groups = [
        ("feas75", "safe_success", "true_safety", "feasible", "auroc", "brier"),
        ("damage", "severe", "underrun", "episodes", "bo_cpu_ms"),
    ]
    for fields in groups:
        table(lines, ["Method"] + [metric_labels[k] for k in fields],
              [[m] + [value(v["metrics"][k], 100 if k == "feasible" else 1) for k in fields]
               for m, v in primary.items()])

    lines.extend(["### Exact two-sided paired p-values against fixed-threshold Tobit", "",
                  "Within each contrast, zero paired differences are omitted. Ties receive average ranks. "
                  "The p-value enumerates the sign-permutation distribution by dynamic programming. "
                  "All-zero contrasts have p = 1. P-values are unadjusted."])
    for fields in groups:
        table(lines, ["Method"] + [metric_labels[k] for k in fields],
              [[m] + [pvalue(v["metrics"][k]["p"]) for k in fields]
               for m, v in primary.items() if m != TOBIT])

    cost = primary[COST]["diagnostics"]
    lines.extend(["## Mechanism checks", "",
                  f"Cost normalization changed the CEI choice to a shorter and less safe candidate "
                  f"{value(cost['cost_inversions'])} times per seed at 300 s. "
                  f"Accumulated violations averaged {value(cost['violations'])} for EI per unit time "
                  f"and {value(base['diagnostics']['violations'])} for Tobit CEI.", ""])
    guard = [d["guard_counterfactual"] for d in result["matched_observation_per_seed"]["4"]]
    total = {k: sum(g[k] for g in guard) for k in ("guarded_damage", "full_damage", "guarded_wall", "full_wall")}
    overshoots = [item for g in guard for item in g["overshoots"]]
    preserved = all(g["safe_successes_retained"] for g in guard)
    lines.append(
        f"Across {len(guard) * config['diagnostic_episodes']} shared 4D rollouts, early abort saved "
        f"{1 - total['guarded_wall'] / total['full_wall']:.1%} of deployment time and "
        f"{1 - total['guarded_damage'] / total['full_damage']:.1%} of excess contact damage. "
        f"{len(overshoots)} physical stops had a median log overshoot of {np.median(overshoots):.3f}. "
        f"Identical safe-success outcomes for all matched rollouts: **{preserved}**."
    )
    lines.extend(["", "## Nested-grid scaling at 300 s", "",
                  "The 2D slice holds pruning at 0.45 and stiffness at 0.9. The 3D slice holds stiffness "
                  "at 0.9. Every slice uses the same simulator, first configuration and random streams, "
                  "with the same four-mask M1 cost where applicable. Positive Δ favors fixed-threshold Tobit."])
    scale_methods = (TOBIT, PROBIT, ROUND_ROBIN, BANDIT)
    sizes = list(result["tables"])
    for metric in ("feas75", "auroc", "brier"):
        lines.append(f"**{metric_labels[metric]}**")
        table(lines, ["Method"] + [f"{d}D ({world['truth'][d]['cells']} cells)" for d in sizes],
              [[m] + [scale_entry(result["tables"][d][str(budget)][m]["metrics"][metric],
                                  m == TOBIT, metric) for d in sizes] for m in scale_methods])
    lines.append("**Delta convention:** Δ is Tobit minus baseline for Feas75 and AUROC, and baseline minus Tobit for Brier.")
    growth = result["scaling_gap_4d_minus_2d"]
    lines.append("The paired change in the Tobit advantage from 16 to 256 cells is shown below.")
    table(lines, ["Method", "Feas75 gap change", "AUROC gap change"],
          [[m] + [diagnostic_entry(growth[m][k], False) for k in ("feas75", "auroc")]
           for m in (PROBIT, ROUND_ROBIN, BANDIT)])
    lines.extend(["", "### Identical-observation diagnostic", "",
                  f"Each seed supplies {config['diagnostic_episodes']} guarded rollouts in a shared order "
                  "to both safety models. The 2D design revisits eight cells, while the 3D and 4D designs "
                  "visit 24 distinct cells. Scores are evaluated on unqueried cells against exact "
                  "physical safety. Timing-truncated physical labels are omitted in both models."])
    for metric, title in (("brier", "Held-out physical Brier"),
                          ("mse", "Held-out physical probability MSE"),
                          ("safety_bias", "Mean predicted minus true physical safety")):
        lines.append(f"**{title}**")
        table(lines, ["Method"] + [f"{d}D" for d in sizes],
              [[m] + [diagnostic_entry(result["matched_observation_diagnostic"][d][metric][m], m == TOBIT)
                       for d in sizes] for m in (TOBIT, PROBIT, OVERSHOOT)])
    lines.extend([
        "**Held-out local Fisher variance**", "",
        "This uses oracle Fisher curvature at the queried latent risks and propagates it through "
        "the shared GP kernel. Lower values indicate greater expected local uncertainty reduction. "
        "The adaptive BO policies do not use this oracle diagnostic.",
    ])
    table(lines, ["Method"] + [f"{d}D" for d in sizes],
          [[m] + [diagnostic_entry(result["matched_observation_diagnostic"][d]["fisher_variance"][m], m == TOBIT)
                   for d in sizes] for m in (TOBIT, PROBIT)])
    lines.extend(["## 4D checkpoint trajectories", "",
                  "Plot-ready paired records and all metric-level statistics for every method and "
                  "checkpoint are in `synth_4d_results.json`."])
    budgets = result["tables"]["4"]
    table(lines, ["Method"] + [f"{b} s Feas75" for b in budgets],
          [[m] + [value(v[m]["metrics"]["feas75"]) for v in budgets.values()]
           for m in (TOBIT, *CONTRASTS)])

    lines.extend([
        "## Simulator and policy details", "",
        "- The edge decoder's latency rises with depth and retained-token fraction. Gaussian latency "
        "jitter is clipped at three standard deviations and an independent 200 ms burst occurs with "
        "probability 0.15. Latency rounds up to a 90 ms control tick. A bounded double buffer "
        "executes a chunk of length s while the next chunk decodes. A renewal has duration delay + s "
        "and incurs max(delay − s, 0) stalled ticks. Timing failure occurs on the first tick above "
        "the 16-tick budget. The truth calculation uses a discrete renewal recursion for the exact timing "
        "probability, with a partial final cycle.",
        "- Underflow shock uses the configuration's steady renewal rate as a load proxy. "
        "Realized stalls delay contact onset. The full-horizon log peak has independent Gaussian "
        "noise with sigma 0.35. Contact rises at discrete load updates, can jump above 50 N and "
        "then unloads. Timing and physical failures are independent at a fixed configuration under "
        "this construction. The exact true safe-success probability is their joint survival "
        "probability times the configured goal success probability.",
        "- Early abort retains the trigger tick and stops at the first timing or force crossing, "
        "with 1.5 s recovery. Full horizons take 160 control ticks, a 1.5 s reset and one decoder "
        "startup. Damage sums positive force excess above 50 N in N·steps. A severe episode "
        "exceeds 100 N within executed steps. Underrun totals executed stalled ticks. Episodes "
        "are paired by seed, physical grid cell and visit number. Each checkpoint reads the latest "
        "completed episode and excludes in-flight observations.",
        "- M1 independently resamples ten raw open-loop prefix timestamps per mask and depth. "
        "The profiler charges each deepest pass across all four masks and shares depth-prefix "
        "measurements. The bootstrap uses the timestamps and queue geometry alone. The E2E clock "
        "adds profiling and bootstrap time where used, modeled deployment time and measured policy wall time. "
        "BO CPU ms/step means ms per completed BO query and includes fitting, prediction and query selection.",
        "- Tobit, Probit, clipped and drop variants share the Matérn-5/2 ARD kernel, safety prior "
        "and noise scale, guard, M1, reward surrogate, CEI and recommendation rule. A timing-first "
        "abort leaves the physical label unobserved. The dual variant fuses physical and survival "
        "probabilities by their geometric mean. The cost-divided variant uses the same Tobit "
        "safety posterior as the primary policy and divides CEI by modeled time to either guard stop. "
        "Cost inversions count queries that cost division changes to a shorter and less safe candidate.",
        "- MeanDelay-CBO uses full horizons and a Gaussian GP on the maximum of the physical and "
        "mean-delay log margins. Both SafeOpt variants receive the common anchor's feasibility "
        "certificate and use finite-grid lower confidence bounds with Lipschitz reachability, "
        "potential maximizers and expanders. Their GP uses unit-scale binary safety observations. "
        "The certificate applies to the anchor only. This is a finite-grid Lipschitz SafeOpt implementation (Sui et al., ICML 2015).",
        "- Guarded-RoundRobin cycles through M1-eligible arms. Safe-UCB-Bandit selects by "
        "the 90th posterior reward percentile among arms whose M1-weighted 90th safety percentile clears 0.75. "
        "Both use identical independent Beta posteriors for physical safety and safe success. "
        "Random samples uniformly after the common first episode and completes full horizons. "
        "Its independent Beta safety estimates support AUROC and Brier. Each method deploys "
        "a previously observed arm. CEI and no-GP guarded methods maximize estimated safe success "
        "among arms with predicted safety ≥0.75, falling back to the safest predicted observed arm.",
        "- AUROC uses fractional positive and negative masses per configuration and half-credit "
        "ties. Brier is the expected Bernoulli Brier loss under exact oracle probabilities. "
        "The JSON includes coverage, guardrail counts and recommendation IDs by seed.",
        "",
        "Theorem 1 establishes a local information ordering under its Gaussian censoring model. "
        "The identical-observation diagnostic assesses prediction under that observation design, "
        "while the adaptive study measures the combined effect of model fit, acquisition, "
        "sampling and recommendation. The nested slices vary both dimension and the feasible "
        "fraction, so they characterize this simulator's scaling behavior.",
        "",
        "Reproduce from this directory with `python -B run_benchmark.py` using NumPy, SciPy and PyYAML.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def diagnostic_entry(stat, reference):
    return value(stat) if reference else f"{value(stat)} (p={pvalue(stat['p'])})"


def scale_entry(stat, reference, metric):
    if reference:
        return value(stat)
    delta = -stat["delta"] if metric == "brier" else stat["delta"]
    return f"{value(stat)} (Δ {delta:+.4f}, p={pvalue(stat['p'])})"
