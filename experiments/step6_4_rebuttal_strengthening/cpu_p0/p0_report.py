
"""Render tables from the complete P0 run."""
FEAS = "feasible_safe_success_75"
SMOL = "SmolVLA / Guard 3"
ANCHOR = "A Burst-aware m=10"
FIELDS = {
    FEAS: "Feas75", "safe_success": "Safe Succ.", "true_safety": "True Safety",
    "damage": "Damage", "underrun": "Underrun", "violation_rate": "Viol. Rate",
    "brier": "Brier", "episodes": "Eps",
}
CORE = (FEAS, "safe_success", "true_safety", "damage", "underrun", "brier")
PLACES = {"damage": 1, "underrun": 1, "episodes": 2, "brier": 4, "pearson_r": 6, "mae_pp": 4}


def table(lines, header, rows):
    lines.extend(["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"])
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    lines.append("")


def values(row, keys):
    result = []
    for k in keys:
        if k not in row:
            result.append("—")
            continue
        stats, dp = row[k], PLACES.get(k, 3)
        result.append(f"{stats['mean']:.{dp}f} ± {stats['se']:.{dp}f}")
    return result


def pvalue(test):
    return "—" if test is None else repr(test["p_value"])


def takeaways(result, lines):
    lines.extend(["## Findings", ""])
    for name in result["summary"]:
        normal = result["summary"][name][300]
        shift = result["shifted_30pct_summary"][name][300]
        blind = "B Burst-blind m=10"
        methods = (ANCHOR, blind, "D Pure M2 (combined Tobit)", "D Adaptive M1+M2 (idle)")
        normal_f = ", ".join(f"{normal[k][FEAS]['mean']:.3f}" for k in methods)
        shifted_f = ", ".join(f"{shift[k][FEAS]['mean']:.3f}" for k in methods)
        shifted_und = ", ".join(f"{shift[k]['underrun']['mean']:.1f}" for k in methods)
        switches = sum(bool(r["adaptive_fallback_cells"])
                       for r in result["shifted_30pct_per_seed"][name][300][methods[-1]])
        lines.append(
            f"- **{name}** had cell underrun MAE {normal[ANCHOR]['mae_pp']['mean']:.3f} pp with the known "
            f"burst profile and {normal[blind]['mae_pp']['mean']:.3f} pp from idle samples. Feas75 "
            f"(burst-aware, blind, pure M2, adaptive idle) was {normal_f} at 15% and {shifted_f} at 30%. "
            f"The corresponding 30% underrun totals were {shifted_und}. Adaptive idle switched at least "
            f"one cell in {switches}/30 heavy-shift runs.")
    for name, scans in result["discrete_dro"].items():
        counts = ", ".join(str(row["exact_feasible_count"]) for row in scans.values())
        baseline = result["summary"][name][300]
        best, row = max(
            ((key, row) for key, row in baseline.items() if key.startswith(("M1-Wasserstein", "Guarded-", "Safe"))),
            key=lambda pair: pair[1][FEAS]["mean"],
        )
        lines.append(f"- **{name}** certified {counts} of 16 cells at the four increasing DRO radii. "
                     f"{best} reached Feas75 {row[FEAS]['mean']:.3f}, among the added baselines with the highest score.")
    a = result["no_m1_cei_minus_eipu"][300]
    diffs = ", ".join(f"{FIELDS[k]} {r['mean_diff']:+.4g} (p = {pvalue(r)})" for k, r in a.items())
    underrun_180 = result["no_m1_cei_minus_eipu"][180]["underrun"]
    lines.append(f"- **No-M1 CEI** reduced underrun by {-underrun_180['mean_diff']:.2f} steps at 180 s "
                 f"(p = {pvalue(underrun_180)}). CEI minus EIpu at 300 s gave {diffs}.")
    ard = [r[FEAS]["mean"] for name, r in result["summary"][SMOL][300].items() if name.startswith("ARD ")]
    lines.append(f"- **Fixed ARD** gave Feas75 {min(ard):.3f}–{max(ard):.3f} across the four scales.")
    lines.append("")


def build_report(result):
    n = len(result["frozen_sha256_before"])
    lines = [
        "# P0 zero-GPU rebuttal results", "",
        "Each table uses 30 paired seeds (0–29), with the same seeded scenario permutation per cell. "
        "Each seed visits a frozen scenario at most once per cell. E2E budgets debit profiling and replayed "
        "episode wall time, including 1.5 s recovery after early abort. BO compute is measured separately "
        "to preserve the archived E2E convention.", "",
        "Feas75 is safe success gated by full-trace cell safety ≥ 0.75. True Safety and Safe Succ. are "
        "full-trace frequencies for the recommended cell. Damage is cumulative excess-force N·steps. "
        "Underrun counts steady missed steps. Brier scores full-trace binary safety labels. All policy "
        "metrics are means ± standard error. Pearson r and MAE use mean underrun per cell. The JSON also "
        "includes trace-level correlations and errors.", "",
        "SmolVLA Guard 3 and OpenVLA-OFT transferred Guard 3 use force 50 N, jerk 55 m/s³, and "
        "final underrun 10%. The calibrated L1-Jerk variant uses jerk 80 m/s³ and final underrun 15%. "
        "OpenVLA uses the 64-trace JIT-causal ledger and its archived renewal predictor.", "",
        f"All {n} frozen input SHA-256 values matched before and after. All nine guard/budget checkpoints "
        "matched archived Ours-Tobit. SmolVLA and transferred OpenVLA also matched the available per-seed checkpoints.", "",
    ]
    table(lines, ["Guard setting", "E2E (s)", "Feas75", "Damage", "Underrun"],
          ([name, b, f"{r[FEAS]:.6g}", f"{r['damage']:.8g}", f"{r['underrun']:.8g}"]
           for name, rows in result["parity"].items() for b, r in rows.items()))
    takeaways(result, lines)
    lines += [
        "## 1. M1 leakage audit and shift", "",
        "Archived SmolVLA load_profile reads the 0.15 burst probability and reweights measured base delays "
        "and their precomputed +200 ms counterparts by 0.85 and 0.15. JIT-causal OpenVLA constructs the "
        "same mixture from its measured pass times. This is the known-SLA reference.", "",
        "B and the idle D profile are the same run. The estimator receives the first 10 unburst delays per "
        "knob. For C and light D, the environment samples base latencies with replacement and adds "
        "independent Bernoulli stalls for each seed and knob. The predictor receives only the resulting "
        "delay values with equal weight. OpenVLA has 10 measured base latencies per knob, so the m=20 "
        "profile simulates additional observations from that finite pool. The budget charges sampled pass "
        "time and stalls, plus the archived OpenVLA session overhead where applicable.", "",
        "Adaptive M1+M2 updates cell timing probabilities with a beta prior and observed timing outcomes. "
        "It omits physical aborts from that update, then switches cells to the combined physical/timing "
        "Tobit posterior after a prespecified one-sided binomial contradiction check. Pure M2 fits combined risk.", "",
        "The synthetic 30% shift adds conditional Bernoulli bursts to archived nonburst calls and reconstructs "
        "queue timing. All methods share a shifted ledger within each seed. Extra calls needed to reach the "
        "frozen horizon resample base latencies from their trace. Scoring uses shifted timing labels and "
        "recorded physical trajectories, success events, and elapsed step clocks.", "",
    ]
    m1_keys = ("pearson_r", "mae_pp", *CORE, "timing_aborts")
    for group, label in (("summary", "Frozen 15% deployment"),
                         ("shifted_30pct_summary", "Synthetic 30% deployment")):
        for name, budgets in result[group].items():
            lines += [f"### {name} · {label} · 300 s", ""]
            table(lines, ["Regime", "Pearson r", "MAE (pp)", *[FIELDS[k] for k in CORE], "Timing aborts"],
                  ([method, *values(row, m1_keys)] for method, row in budgets[300].items()
                   if method[:2] in ("A ", "B ", "C ", "D ")))
    lines += [
        "## 2. Missing baselines", "",
        "DRO uses the burst-aware profile and common observed delay support across the knobs of each backbone. "
        "The exact optimizer transports an α-mass submeasure under the W₁ budget using the loss max(d − s, 0)/s "
        "and tail mass α = 0.10. We also report Theorem 2(2)'s capped Lipschitz expression. It is an upper "
        "bound, with strict inequality possible when transport must cross the zero-loss region. Each BO variant "
        "is restricted to cells whose selected CVaR criterion meets the final underrun threshold. Rows marked "
        "(bound) use the theorem's expression. An empty feasible set triggers a least-risk singleton fallback.", "",
        "RoundRobin cycles through arms in seeded order, starting at the replay anchor. The independent-arm "
        "bandit uses Beta(1,1) priors and 95th-percentile safety and reward indices for optimistic exploration. "
        "Both recommend by empirical safe success among visited arms with empirical safety ≥ 0.70, with a "
        "safest-observed fallback. Their Brier scores use beta posterior means.", "",
        "SafeOpt uses the supplied seeds (22,2) and (8,0.50) and the GP-based expander formulation of "
        "Berkenkamp, Krause & Schoellig (2023), following Sui et al. (2015). Separate Matérn-5/2 GPs model "
        "safe success and safety outcomes with Gaussian observation noise. The supplied seed is trusted. "
        "Other cells enter the safe set at safety LCB ≥ 0.70. Maximizers can improve on the best safe "
        "objective LCB. Expanders can certify a new cell after an optimistic hypothetical observation. "
        "The largest confidence width across both outputs determines selection within their union. "
        "SafeOpt uses full archived episodes. Guarded-SafeOpt uses the named replay guard.", "",
    ]
    table(lines, ["Guard", "Support (steps)", "ε (steps)", "Empirical feasible / 16",
                  "Exact DRO feasible / 16", "Theorem bound feasible / 16"],
          ([name, f"[{row['support'][0]}, {row['support'][1]}]", f"{r:.2f}",
            row["empirical_feasible_count"], row["exact_feasible_count"], row["theorem_feasible_count"]]
           for name, scans in result["discrete_dro"].items() for r, row in scans.items()))
    table(lines, ["SafeOpt supplied seed", "Guard", "Frozen full-trace safety"],
          ([seed, name, f"{d['true_safety'][d['configs'].index(tuple(seed))]:.3f}"]
           for name, d in result["inputs"].items()
           for seed in [result["protocol"]["safeopt"]["smol_seed" if name == SMOL else "open_seed"]]))
    transferred = "OpenVLA-OFT / Transferred Guard 3"
    data = result["inputs"][transferred]
    seed_safety = data["true_safety"][data["configs"].index(tuple(result["protocol"]["safeopt"]["open_seed"]))]
    lines += [f"The supplied OpenVLA seed has frozen safety {seed_safety:.2f} under the transferred guard, "
              "below the SafeOpt admission threshold. The SafeOpt run for this guard therefore measures "
              "the supplied-seed protocol with a violated known-safe assumption.", ""]
    baseline_keys = (*CORE, "episodes")
    for name, budgets in result["summary"].items():
        lines += [f"### {name} · 300 s", ""]
        table(lines, ["Policy", *[FIELDS[k] for k in baseline_keys]],
              ([method, *values(row, baseline_keys)] for method, row in budgets[300].items()
               if method == ANCHOR or not method.startswith(("B ", "C ", "D ", "No-M1", "ARD"))))
    lines += [
        "## 3. No-M1 CEI versus EIpu", "",
        "Both variants reuse the archived Ablation-No-M1 combined-risk and survival posterior and pay no "
        "M1 profiling cost. EIpu divides the same CEI by the archived GP duration prediction with a 1.5 s floor. "
        "Before the first safe observation, both use the archived safety-only acquisition.", "",
    ]
    smol = result["summary"][SMOL]
    no_m1_keys = (FEAS, "safe_success", "true_safety", "damage", "underrun", "violation_rate", "episodes")
    table(lines, ["E2E (s)", "Acquisition", *[FIELDS[k] for k in no_m1_keys]],
          ([b, name, *values(budget[name], no_m1_keys)] for b, budget in smol.items()
           for name in ("No-M1 CEI", "No-M1 EIpu")))
    table(lines, ["E2E (s)", "Metric", "Mean CEI − EIpu", "Positive / ties / negative", "Exact p"],
          ([b, FIELDS[k], f"{r['mean_diff']:+.8g}", f"{r['positive']} / {r['tied']} / {r['negative']}", pvalue(r)]
           for b, tests in result["no_m1_cei_minus_eipu"].items() for k, r in tests.items()))
    bench = result["cpu_compute"]
    lines += [
        "## 4. CPU overhead and ARD", "",
        f"Measured {bench['steps']} model-and-acquisition decisions over 30 SmolVLA runs with one BLAS thread. "
        "Wall time uses a monotonic high-resolution timer. The final decision at the budget boundary is included. "
        "The initial fixed-anchor decision bypasses the GPs. The total includes posterior prediction and acquisition.", "",
    ]
    table(lines, ["Component", "Mean (ms)", "Median (ms)", "p95 (ms)"],
          ([name.replace("_", " "), *[f"{r[k]:.6f}" for k in ("mean", "median", "p95")]]
           for name, r in bench["per_step_ms"].items()))
    table(lines, ["300 s run metric", "Mean", "Median", "p95"],
          ([label, *[f"{bench[name][k]:.6f}" for k in ("mean", "median", "p95")]]
           for name, label in (("per_run_fit_plus_cei_ms", "Fits + CEI (ms)"),
                               ("per_run_total_ms", "Total BO compute (ms)"),
                               ("per_run_pct_300s", "% of budget"))))
    lines += ["ARD scales multiply both normalized default lengthscales (0.28, 0.35).", ""]
    table(lines, ["Scale", *[FIELDS[k] for k in baseline_keys]],
          ([name, *values(row, baseline_keys)] for name, row in smol[300].items() if name.startswith("ARD ")))
    lines += [
        "## Exact paired tests versus Ours-Tobit", "",
        "The two-sided signed-rank test enumerates the conditional sign distribution of nonzero differences "
        "with average ranks for ties. Differences are rounded to 12 decimal places for ranking, matching the "
        "archived FastVLA evaluator. Differences are Ours-Tobit (bᵢ = 0) minus the comparator. Under 30% "
        "deployment the reference is replayed under that same shift, using its frozen 15% profile. The JSON "
        "includes test statistics, differences, and tie counts. P-values are unadjusted.", "",
    ]
    for group, label in (("wilcoxon_tobit_minus_method", "frozen 15%"),
                         ("shifted_30pct_wilcoxon_tobit_minus_method", "synthetic 30%")):
        for env, budgets in result[group].items():
            lines += [f"### {env} · {label}", ""]
            table(lines, ["E2E (s)", "Method", *FIELDS.values()],
                  ([b, method, *[pvalue(row[k]) for k in FIELDS]]
                   for b, methods in budgets.items() for method, row in methods.items()))
    lines += ["## Frozen ledger SHA-256", ""]
    for path, sha in result["frozen_sha256_before"].items():
        if path.endswith(("/full_traces.jsonl", "/fastvla_jit10hz_traces.jsonl", "/fastvla_4bit_full_traces.jsonl")):
            lines.append(f"- {path} · {sha}")
    lines += ["", "Run python -B run_p0.py from this directory. Add --parity-only for the reference sanity checks.", ""]
    return "\n".join(lines)
