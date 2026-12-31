"""Zero-GPU CPU Gap-3 ablations and paired Wilcoxon significance tests.

Strictly read-only with respect to archived experiment ledgers and results:
  - experiments/step6_2_online_libero/full_traces.jsonl
  - experiments/step6_2_online_libero/step6_2_bo_results_v2.json
  - experiments/step6_1_prototype/synth_step6_1_results.json
  - idea_A_endogenous_dro_mfbo/experiments/libero_endodro_pilot/latency_profiles.json

Executes:
  - Gap 3a: Direct BO ablation of b_i = 0 vs b_i = log(r_trig) (Prop. 3) + 128-trace static GP check
  - Gap 3b: M1 profiling sample size sensitivity m in {5, 10, 20, 30} (Thm. 2)
  - Gap 3c: Empirical EIpu cost-denominator trap check (Prop. 2) on LIBERO + Synth CostDiv-Trap
  - Gap 3d: Paired two-sided Wilcoxon signed-rank tests (ESBO IEEE CDC 2024 standard)

Writes only inside paper_assets/:
  - paper_assets/gap3_ablations_results.json
  - paper_assets/gap3_ablations_report.md
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from scipy.stats import pearsonr, wilcoxon

sys.dont_write_bytecode = True

ASSET_DIR = Path(__file__).resolve().parent
MAIN_ROOT = ASSET_DIR.parent
STEP6_2_DIR = MAIN_ROOT / "experiments" / "step6_2_online_libero"
STEP6_1_DIR = MAIN_ROOT / "experiments" / "step6_1_prototype"

sys.path.insert(0, str(STEP6_2_DIR))
sys.path.insert(0, str(STEP6_1_DIR))

from bo import score, summarize, timing_profile  # noqa: E402
from censored_gp import CensoredLaplaceGP, ExactGaussianGP, estimate_timing_feasibility  # noqa: E402
from eval_step6_2_bo import (  # noqa: E402
    ANCHOR, CONFIGS, DEFAULT, PROFILE, SCENARIOS, SEEDS, load_ledger, replay_full_trace,
)
from step62d_bo import (  # noqa: E402
    BO, EARLY, M1, REWARD_NOISE, REWARD_PRIOR, RULES, SAFETY_NOISE, TOBIT, X,
)

NOISE = SAFETY_NOISE  # 0.35
GUARD = 3
E2E_BUDGETS = (180, 240, 300)
WILCOXON_COMPARATORS = (
    "MeanDelay-CBO",
    "EA-Probit-01",
    "EA-Clipped-Naive",
    "EA-Drop-Aborted",
    "ESBO-TR",
    "Ablation-No-M1",
    "Ours-DualCensored",
    "Unsafe-EI-BO",
)
METRICS = (
    "feasible_safe_success_75",
    "safe_success",
    "true_safety",
    "feasible_rate_75",
    "damage",
    "severe",
    "underrun",
    "violation_rate",
    "episodes",
    "auroc",
    "brier",
    "wall_seconds",
    "end_to_end_seconds",
)


def load_profile_any_m(path: Path, m: int) -> tuple[dict, float, float]:
    """Load first m open-loop latency samples per K from latency_profiles.json."""
    data = json.loads(path.read_text(encoding="utf-8"))
    burst = data["burst_probability"]
    profile: dict[int, tuple[list, list]] = {}
    raw_cost = 0.0
    for name, row in data["profiles"].items():
        if min(len(row[f]) for f in ("infer_ms", "d_base", "d_burst")) < m:
            raise ValueError(f"Insufficient samples for K={name}, m={m}")
        profile[int(name)] = (
            row["d_base"][:m] + row["d_burst"][:m],
            [(1.0 - burst) / m] * m + [burst / m] * m,
        )
        raw_cost += sum(row["infer_ms"][:m]) / 1000.0
    return profile, raw_cost, round(raw_cost, 2)


class AblationBO(BO):
    """Variant of step62d_bo.BO supporting overshoot thresholds (b_i = log r_trig) and EIpu."""

    def __init__(
        self,
        method: str,
        seed: int,
        timing: np.ndarray,
        safety_noise: float = NOISE,
        max_repeats: int | None = None,
        overshoot_threshold: bool = False,
        use_eipu: bool = False,
    ) -> None:
        super().__init__(method, seed, timing, safety_noise=safety_noise, max_repeats=max_repeats)
        self.overshoot_threshold = overshoot_threshold
        self.use_eipu = use_eipu

    def observe(self, query: int, row) -> None:
        if self.overshoot_threshold:
            # Keep raw post-trigger log(r_trig) as censored threshold b_i = log(r_trig)
            self.counts[query] += 1
            self.ids.append(query)
            self.rows.append(row)
            self._posterior = None
        else:
            super().observe(query, row)

    def _duration_prediction(self) -> np.ndarray:
        """Standard GP over observed episode durations w_hat(x) (in seconds)."""
        ids = np.asarray(self.ids, int)
        walls = np.asarray([row.wall for row in self.rows], float)
        mean_w = float(np.mean(walls))
        var_w = max(float(np.var(walls)), 1.0)
        noise_w = max(0.5, 0.05 * mean_w)
        gp_w = ExactGaussianGP(variance=var_w, noise=noise_w, mean=mean_w).fit(X[ids], walls)
        mu_w, _ = gp_w.predict(X)
        return np.maximum(mu_w, 1.5)

    def query(self) -> int | None:
        if not self.use_eipu:
            return super().query()
        if not self.rows:
            return self.anchor
        available = self.order
        if self.max_repeats is not None:
            available = available[self.counts[available] < self.max_repeats]
        if not len(available):
            return None
        mu, var, p = self.posterior()
        ids = np.asarray(self.ids, int)
        good = np.array([row.safe for row in self.rows], bool)
        if p is not None and not good.any():
            acquisition = p
        else:
            incumbent = np.max(mu[ids if p is None else ids[good]])
            sd = np.sqrt(np.maximum(var, 1e-15))
            delta = mu - incumbent
            z = delta / sd
            ei = delta * ndtr(z) + sd * np.exp(-z**2 / 2) / math.sqrt(2 * math.pi)
            cei = ei if p is None else ei * p
            w_hat = self._duration_prediction()
            acquisition = cei / w_hat
        return int(available[np.argmax(acquisition[available])])


def run_variant(
    replay: dict,
    safety: np.ndarray,
    reward: np.ndarray,
    profile: dict,
    profile_cost_s: float,
    budgets: tuple[int, ...] = E2E_BUDGETS,
    overshoot_threshold: bool = False,
    use_eipu: bool = False,
) -> dict:
    """Run 30 paired seeds under exact eval_step6_2_bo_v2 accounting."""
    allowances = {b: round(b - profile_cost_s, 2) for b in budgets}
    per_seed = {b: [] for b in budgets}
    for seed in SEEDS:
        order = np.random.default_rng(seed).permutation(len(SCENARIOS))
        timing = timing_profile(CONFIGS, profile, np.random.default_rng(seed), estimate_timing_feasibility)[:, 1]
        bo = AblationBO(
            TOBIT,
            seed,
            timing,
            safety_noise=NOISE,
            max_repeats=len(SCENARIOS),
            overshoot_threshold=overshoot_threshold,
            use_eipu=use_eipu,
        )
        total = 0.0
        next_query = bo.query()
        snapshots = {}
        for b in sorted(allowances):
            cap = allowances[b]
            while next_query is not None:
                repeat = bo.counts[next_query]
                row = replay[True][next_query][order[repeat % len(order)]]
                if total + row.wall > cap + 1e-10:
                    break
                bo.observe(next_query, row)
                total += row.wall
                next_query = bo.query()
            _, _, p = bo.posterior()
            snap = dict(
                predicted_safety=None if p is None else p.tolist(),
                recommendations={rule: bo.recommend(rule) for rule in RULES},
                observed_counts=bo.counts.tolist(),
                damage=sum(r.damage for r in bo.rows),
                severe=sum(r.severe for r in bo.rows),
                underrun=sum(r.underrun for r in bo.rows),
                violation_rate=sum(not r.safe for r in bo.rows) / len(bo.rows),
                episodes=len(bo.rows),
                wall_seconds=total,
            )
            rec = snap["recommendations"][RULES[0]]
            snap["seed"] = seed
            snap["recommendation"] = rec
            snap["end_to_end_seconds"] = total + profile_cost_s
            score(snap, safety, reward)
            snap["feasible_rate_75"] = int(safety[rec] >= 0.75)
            snap["feasible_safe_success_75"] = snap["safe_success"] * snap["feasible_rate_75"]
            per_seed[b].append(snap)

    summary = {
        b: {m: summarize(per_seed[b]).get(m) for m in METRICS}
        for b in budgets
    }
    return {"allowances": allowances, "summary": summary, "per_seed": per_seed}


def paired_wilcoxon(x: np.ndarray, y: np.ndarray) -> dict:
    """Two-sided Wilcoxon signed-rank test handling exact zero differences."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    diff = x - y
    n = len(diff)
    n_pos = int(np.sum(diff > 1e-12))
    n_neg = int(np.sum(diff < -1e-12))
    n_zero = int(n - n_pos - n_neg)
    mean_diff = float(np.mean(diff))
    se_diff = float(np.std(diff, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    if n_pos == 0 and n_neg == 0:
        stat, p_val = 0.0, 1.0
    else:
        res = wilcoxon(x, y, zero_method="wilcox", alternative="two-sided")
        stat, p_val = float(res.statistic), float(res.pvalue)
    return {
        "n": n,
        "wins": n_pos,
        "ties": n_zero,
        "losses": n_neg,
        "mean_diff": mean_diff,
        "se_diff": se_diff,
        "statistic": stat,
        "p_value": p_val,
    }


def run_gap3a(ledger, replay, safety, reward, v2_data) -> dict:
    print("=== Gap 3a: b_i = 0 vs b_i = log(r_trig) ===")
    profile_10, raw_cost_10, cost_10 = load_profile_any_m(PROFILE, 10)
    res_b0 = run_variant(replay, safety, reward, profile_10, cost_10, overshoot_threshold=False)
    res_br = run_variant(replay, safety, reward, profile_10, cost_10, overshoot_threshold=True)

    # Parity check against archived step6_2_bo_results_v2.json
    v2_e2e = v2_data["guards"]["3"]["profiles"]["10"]["noise"]["0.35"]["summary"]["end_to_end"]
    for b in E2E_BUDGETS:
        ref = v2_e2e[str(b)]["Ours-Tobit"]["feasible_safe_success_75"]["mean"]
        got = res_b0["summary"][b]["feasible_safe_success_75"]["mean"]
        assert abs(ref - got) < 1e-12, f"Parity mismatch at {b}s: {ref} vs {got}"
    print("  Parity check: Ours-Tobit (b_i=0) matches step6_2_bo_results_v2.json to <1e-12.")

    # Static 128-trace GP calibration check (full ledger)
    p_phys_emp = np.array([np.mean([r.binary_phys for r in rows]) for rows in replay[False]])
    ids, y_fix, y_ov, cens = [], [], [], []
    for idx, rows in enumerate(replay[True]):
        for r in rows:
            if r.phys is not None:
                ids.append(idx)
                y_ov.append(r.phys)
                y_fix.append(0.0 if r.abort == "physical" else r.phys)
                cens.append(r.censored)
    ids, y_fix, y_ov, cens = np.array(ids, int), np.array(y_fix, float), np.array(y_ov, float), np.array(cens, bool)
    timing_0 = timing_profile(CONFIGS, profile_10, np.random.default_rng(0), estimate_timing_feasibility)[:, 1]
    gp_fix = CensoredLaplaceGP(noise=NOISE).fit(X[ids], y_fix, cens)
    gp_ov = CensoredLaplaceGP(noise=NOISE).fit(X[ids], y_ov, cens)
    pf = gp_fix.predict_prob_below(X)
    po = gp_ov.predict_prob_below(X)
    static_calib = {
        "phys_only_mse_b0": float(np.mean((pf - p_phys_emp) ** 2)),
        "phys_only_mse_bR": float(np.mean((po - p_phys_emp) ** 2)),
        "combined_safety_mse_b0": float(np.mean((pf * timing_0 - safety) ** 2)),
        "combined_safety_mse_bR": float(np.mean((po * timing_0 - safety) ** 2)),
    }
    static_calib["phys_ratio"] = static_calib["phys_only_mse_bR"] / static_calib["phys_only_mse_b0"]
    static_calib["combined_ratio"] = static_calib["combined_safety_mse_bR"] / static_calib["combined_safety_mse_b0"]

    contrasts = {}
    compare_fields = (
        "feasible_safe_success_75", "safe_success", "true_safety",
        "feasible_rate_75", "damage", "auroc", "brier",
    )
    for b in E2E_BUDGETS:
        contrasts[str(b)] = {}
        r0 = res_b0["per_seed"][b]
        rr = res_br["per_seed"][b]
        for f in compare_fields:
            x0 = np.array([row[f] for row in r0], float)
            xr = np.array([row[f] for row in rr], float)
            contrasts[str(b)][f] = paired_wilcoxon(x0, xr)

    return {
        "b0_summary": {str(b): res_b0["summary"][b] for b in E2E_BUDGETS},
        "bR_summary": {str(b): res_br["summary"][b] for b in E2E_BUDGETS},
        "paired_b0_minus_bR": contrasts,
        "static_128_trace_calib": static_calib,
        "per_seed_b0": {str(b): [{k: r[k] for k in METRICS} for r in res_b0["per_seed"][b]] for b in E2E_BUDGETS},
        "per_seed_bR": {str(b): [{k: r[k] for k in METRICS} for r in res_br["per_seed"][b]] for b in E2E_BUDGETS},
    }


def run_gap3b(ledger, replay, safety, reward, v2_data) -> dict:
    print("=== Gap 3b: M1 Profiling Sample Size Sensitivity m in {5, 10, 20, 30} ===")
    realized_underrun = np.array([
        np.mean([ledger[(*sc, s, k)]["steady_underrun_ratio"] for sc in SCENARIOS])
        for s, k in CONFIGS
    ])
    m_results = {}
    for m in (5, 10, 20, 30):
        profile, raw_cost, cost = load_profile_any_m(PROFILE, m)
        # M1 steady underrun estimate (deterministic given profile)
        tp = timing_profile(CONFIGS, profile, np.random.default_rng(0), estimate_timing_feasibility)
        est_underrun = tp[:, 0]
        r_val, _ = pearsonr(est_underrun, realized_underrun)
        mae_val = float(np.mean(np.abs(est_underrun - realized_underrun)))
        max_ae = float(np.max(np.abs(est_underrun - realized_underrun)))

        bo_res = run_variant(replay, safety, reward, profile, cost, overshoot_threshold=False)
        if m in (10, 30):
            v2_e2e = v2_data["guards"]["3"]["profiles"][str(m)]["noise"]["0.35"]["summary"]["end_to_end"]
            for b in E2E_BUDGETS:
                ref = v2_e2e[str(b)]["Ours-Tobit"]["feasible_safe_success_75"]["mean"]
                got = bo_res["summary"][b]["feasible_safe_success_75"]["mean"]
                assert abs(ref - got) < 1e-12, f"m={m} parity mismatch at {b}s: {ref} vs {got}"

        m_results[str(m)] = {
            "m": m,
            "raw_profiling_seconds": raw_cost,
            "charged_profiling_seconds": cost,
            "m1_pearson_r": float(r_val),
            "m1_mae_ratio": mae_val,
            "m1_mae_pct": mae_val * 100.0,
            "m1_max_ae_pct": max_ae * 100.0,
            "summary": {str(b): bo_res["summary"][b] for b in E2E_BUDGETS},
        }
        print(
            f"  m={m:2d} (cost={cost:5.2f}s): r={r_val:.6f}, MAE={mae_val*100:.2f}%, "
            f"180s Feas75={bo_res['summary'][180]['feasible_safe_success_75']['mean']:.3f}, "
            f"240s Feas75={bo_res['summary'][240]['feasible_safe_success_75']['mean']:.3f}, "
            f"300s Feas75={bo_res['summary'][300]['feasible_safe_success_75']['mean']:.3f}"
        )
    return m_results


def run_gap3c(replay, safety, reward, synth_data) -> dict:
    print("=== Gap 3c: Empirical EIpu Cost-Denominator Trap ===")
    profile_10, _, cost_10 = load_profile_any_m(PROFILE, 10)
    res_cei = run_variant(replay, safety, reward, profile_10, cost_10, use_eipu=False)
    res_eipu = run_variant(replay, safety, reward, profile_10, cost_10, use_eipu=True)

    contrasts = {}
    fields = ("feasible_safe_success_75", "safe_success", "true_safety", "feasible_rate_75", "damage", "violation_rate", "underrun", "episodes", "brier")
    for b in E2E_BUDGETS:
        contrasts[str(b)] = {}
        r_c = res_cei["per_seed"][b]
        r_e = res_eipu["per_seed"][b]
        for f in fields:
            xc = np.array([row[f] for row in r_c], float)
            xe = np.array([row[f] for row in r_e], float)
            contrasts[str(b)][f] = paired_wilcoxon(xc, xe)

    # Synthetic benchmark CostDiv-Trap vs Ours-DualCensored & Ours-Tobit
    synth_summary = {}
    for meth in ("Ours-DualCensored", "Ours-Tobit", "CostDiv-Trap"):
        synth_summary[meth] = {
            "rollout_240": synth_data["tables"][meth]["rollout"]["240"],
            "e2e_240": synth_data["tables"][meth]["e2e"],
        }
    # Paired Wilcoxon between Ours-DualCensored and CostDiv-Trap on synthetic
    synth_runs = synth_data["runs"]
    synth_wilcoxon = {}
    for mode_key in ("rollout", "e2e"):
        synth_wilcoxon[mode_key] = {}
        get_row = (lambda r: r["rollout"]["240"]) if mode_key == "rollout" else (lambda r: r["e2e"])
        for f in ("safe_success", "damage", "violations", "violation_rate", "brier"):
            x_dual = np.array([get_row(r)[f] for r in synth_runs["Ours-DualCensored"]], float)
            x_trap = np.array([get_row(r)[f] for r in synth_runs["CostDiv-Trap"]], float)
            synth_wilcoxon[mode_key][f] = paired_wilcoxon(x_dual, x_trap)

    return {
        "libero_cei_summary": {str(b): res_cei["summary"][b] for b in E2E_BUDGETS},
        "libero_eipu_summary": {str(b): res_eipu["summary"][b] for b in E2E_BUDGETS},
        "libero_paired_cei_minus_eipu": contrasts,
        "synth_summary": synth_summary,
        "synth_paired_dual_minus_costdiv": synth_wilcoxon,
    }


def run_gap3d(v2_data, synth_data) -> dict:
    print("=== Gap 3d: Paired Wilcoxon Signed-Rank Significance Tests ===")
    libero_tests = {}
    n35 = v2_data["guards"]["3"]["profiles"]["10"]["noise"]["0.35"]["per_seed"]["end_to_end"]
    for b in ("240", "300"):
        libero_tests[b] = {}
        ours = n35[b]["Ours-Tobit"]
        for comp in WILCOXON_COMPARATORS:
            base = n35[b][comp]
            libero_tests[b][comp] = {}
            for field in ("feasible_safe_success_75", "damage", "underrun", "brier"):
                if base[0][field] is None:
                    libero_tests[b][comp][field] = None
                    continue
                x = np.array([r[field] for r in ours], float)
                y = np.array([r[field] for r in base], float)
                libero_tests[b][comp][field] = paired_wilcoxon(x, y)

    synth_tests = {}
    s_runs = synth_data["runs"]
    for mode in ("rollout", "e2e"):
        synth_tests[mode] = {}
        get_row = (lambda r: r["rollout"]["240"]) if mode == "rollout" else (lambda r: r["e2e"])
        ours_s = s_runs["Ours-Tobit"]
        dual_s = s_runs["Ours-DualCensored"]
        for anchor_name, anchor_rows in (("Ours-Tobit", ours_s), ("Ours-DualCensored", dual_s)):
            synth_tests[mode][anchor_name] = {}
            for comp in ("MeanDelay-CBO", "EA-Probit-01", "EA-Clipped-Naive", "EA-Drop-Aborted", "Ablation-No-M1", "Ours-DualCensored", "Ours-Tobit", "Unsafe-EI-BO"):
                if comp == anchor_name:
                    continue
                base_rows = s_runs[comp]
                synth_tests[mode][anchor_name][comp] = {}
                for field in ("safe_success", "damage", "underrun", "brier"):
                    if get_row(base_rows[0]).get(field) is None:
                        synth_tests[mode][anchor_name][comp][field] = None
                        continue
                    x = np.array([get_row(r)[field] for r in anchor_rows], float)
                    y = np.array([get_row(r)[field] for r in base_rows], float)
                    synth_tests[mode][anchor_name][comp][field] = paired_wilcoxon(x, y)

    return {"libero_e2e": libero_tests, "synth": synth_tests}


def fmt_mean_se(d: dict, digits: int = 3) -> str:
    if d is None:
        return "—"
    return f"{d['mean']:.{digits}f} ± {d['se']:.{digits}f}"


def fmt_p(p: float | None) -> str:
    if p is None:
        return "—"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def build_report(results: dict) -> str:
    lines = [
        "# Gap 3 Zero-GPU CPU Theory-to-BO Ablations & Wilcoxon Significance Report",
        "",
        f"Trace SHA-256: `{results['trace_sha256']}` | Guard: `3` | Noise: `{NOISE}` | Seeds: `30` | Rule: `observed_p70`.",
        "",
        "## Gap 3a: Fixed-Threshold ($b_i = 0$) vs. Overshoot ($b_i = \\log r_{\\mathrm{trig}}$) (`Proposition 3`)",
        "",
        f"- **Static 128-Trace GP Calibration MSE**: Physical-only MSE `{results['gap3a']['static_128_trace_calib']['phys_only_mse_b0']:.5f}` ($b_i=0$) vs `{results['gap3a']['static_128_trace_calib']['phys_only_mse_bR']:.5f}` ($b_i=R$, `{results['gap3a']['static_128_trace_calib']['phys_ratio']:.2f}×`); Combined-with-M1 MSE vs `true_safety`: `{results['gap3a']['static_128_trace_calib']['combined_safety_mse_b0']:.5f}` vs `{results['gap3a']['static_128_trace_calib']['combined_safety_mse_bR']:.5f}` (`{results['gap3a']['static_128_trace_calib']['combined_ratio']:.2f}×`).",
        "",
        "| Budget (E2E) | Variant | Feas75 | Safe Success | True Safety | Feasible Rate | Damage (N·steps) | AUROC | Brier |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    g3a = results["gap3a"]
    for b in ("180", "240", "300"):
        for label, src in (("Ours-Tobit (b_i=0)", g3a["b0_summary"][b]), ("Ours-Tobit-Overshoot (b_i=log r_trig)", g3a["bR_summary"][b])):
            lines.append(
                f"| {b}s | {label} | {fmt_mean_se(src['feasible_safe_success_75'])} | {fmt_mean_se(src['safe_success'])} | "
                f"{fmt_mean_se(src['true_safety'])} | {fmt_mean_se(src['feasible_rate_75'])} | {fmt_mean_se(src['damage'], 1)} | "
                f"{fmt_mean_se(src['auroc'])} | {fmt_mean_se(src['brier'])} |"
            )
    lines += ["", "Paired differences ($b_i=0$ minus $b_i=\\log r_{\\mathrm{trig}}$, Wilcoxon two-sided):", ""]
    for b in ("180", "240", "300"):
        c = g3a["paired_b0_minus_bR"][b]
        lines.append(
            f"- **{b}s E2E**: Feas75 `{c['feasible_safe_success_75']['mean_diff']:+.3f} ± {c['feasible_safe_success_75']['se_diff']:.3f}` "
            f"(p={fmt_p(c['feasible_safe_success_75']['p_value'])}, W/T/L={c['feasible_safe_success_75']['wins']}/{c['feasible_safe_success_75']['ties']}/{c['feasible_safe_success_75']['losses']}), "
            f"Feasible Rate `{c['feasible_rate_75']['mean_diff']:+.3f}` (p={fmt_p(c['feasible_rate_75']['p_value'])}), "
            f"Brier `{c['brier']['mean_diff']:+.4f}` (p={fmt_p(c['brier']['p_value'])}), "
            f"AUROC `{c['auroc']['mean_diff']:+.3f}` (p={fmt_p(c['auroc']['p_value'])})."
        )

    lines += [
        "",
        "## Gap 3b: M1 Profiling Sample Size Sensitivity $m \\in \\{5, 10, 20, 30\\}$ (`Theorem 2`)",
        "",
        "| m | Profile Cost (s) | M1 Pearson r | M1 MAE (%) | 180s Feas75 | 240s Feas75 | 300s Feas75 | 300s Damage | 300s Underrun | 300s Episodes |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    g3b = results["gap3b"]
    for m in ("5", "10", "20", "30"):
        row = g3b[m]
        s180, s240, s300 = row["summary"]["180"], row["summary"]["240"], row["summary"]["300"]
        lines.append(
            f"| {m} | {row['charged_profiling_seconds']:.2f} | {row['m1_pearson_r']:.6f} | {row['m1_mae_pct']:.2f}% | "
            f"{fmt_mean_se(s180['feasible_safe_success_75'])} | {fmt_mean_se(s240['feasible_safe_success_75'])} | {fmt_mean_se(s300['feasible_safe_success_75'])} | "
            f"{fmt_mean_se(s300['damage'], 1)} | {fmt_mean_se(s300['underrun'], 1)} | {fmt_mean_se(s300['episodes'], 2)} |"
        )

    lines += [
        "",
        "## Gap 3c: Empirical `EIpu` Cost-Denominator Trap (`Proposition 2`)",
        "",
        "### LIBERO-Spatial 128-Trace Replay (`Ours-Tobit-CEI` vs `Ours-Tobit-EIpu`)",
        "",
        "| Budget (E2E) | Acquisition | Feas75 | Safe Success | True Safety | Damage (N·steps) | Violation Rate | Underrun | Episodes |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    g3c = results["gap3c"]
    for b in ("180", "240", "300"):
        for label, src in (("Ours-Tobit-CEI", g3c["libero_cei_summary"][b]), ("Ours-Tobit-EIpu", g3c["libero_eipu_summary"][b])):
            lines.append(
                f"| {b}s | {label} | {fmt_mean_se(src['feasible_safe_success_75'])} | {fmt_mean_se(src['safe_success'])} | "
                f"{fmt_mean_se(src['true_safety'])} | {fmt_mean_se(src['damage'], 1)} | {fmt_mean_se(src['violation_rate'])} | "
                f"{fmt_mean_se(src['underrun'], 1)} | {fmt_mean_se(src['episodes'], 2)} |"
            )
    lines += ["", "Paired differences (`CEI` minus `EIpu` on LIBERO):", ""]
    for b in ("240", "300"):
        c = g3c["libero_paired_cei_minus_eipu"][b]
        lines.append(
            f"- **{b}s E2E**: Feas75 `{c['feasible_safe_success_75']['mean_diff']:+.3f}` (p={fmt_p(c['feasible_safe_success_75']['p_value'])}), "
            f"Damage `{c['damage']['mean_diff']:+.1f}` (p={fmt_p(c['damage']['p_value'])}), "
            f"Violation Rate `{c['violation_rate']['mean_diff']:+.3f}` (p={fmt_p(c['violation_rate']['p_value'])})."
        )
    lines += [
        "",
        "### Step 6.1 Synthetic Benchmark (`CostDiv-Trap` vs `Ours-DualCensored` / `Ours-Tobit`)",
        "",
        "| Mode | Method | Safe Success | Damage | Violations | Violation Rate | Brier |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for mode_label, mode_key in (("240s Rollout", "rollout_240"), ("240s E2E", "e2e_240")):
        for meth in ("Ours-DualCensored", "Ours-Tobit", "CostDiv-Trap"):
            s = g3c["synth_summary"][meth][mode_key]
            lines.append(
                f"| {mode_label} | {meth} | {fmt_mean_se(s['safe_success'], 4)} | {fmt_mean_se(s['damage'], 2)} | "
                f"{fmt_mean_se(s['violations'], 2)} | {fmt_mean_se(s['violation_rate'], 3)} | {fmt_mean_se(s['brier'], 4)} |"
            )

    lines += [
        "",
        "## Gap 3d: Paired Two-Sided Wilcoxon Signed-Rank Significance Tests (`Ours-Tobit` vs Comparators)",
        "",
        "### Real 128-Trace LIBERO (Guard 3, m=10, noise=0.35, 30 seeds)",
        "",
        "| Budget | Comparator | Feas75 diff (p) | Damage diff (p) | Underrun diff (p) | Brier diff (p) |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    g3d = results["gap3d"]
    for b in ("240", "300"):
        for comp in WILCOXON_COMPARATORS:
            row = g3d["libero_e2e"][b][comp]
            f_s = f"{row['feasible_safe_success_75']['mean_diff']:+.3f} ({fmt_p(row['feasible_safe_success_75']['p_value'])})"
            d_s = f"{row['damage']['mean_diff']:+.1f} ({fmt_p(row['damage']['p_value'])})"
            u_s = f"{row['underrun']['mean_diff']:+.1f} ({fmt_p(row['underrun']['p_value'])})"
            b_s = "—" if row["brier"] is None else f"{row['brier']['mean_diff']:+.4f} ({fmt_p(row['brier']['p_value'])})"
            lines.append(f"| {b}s E2E | {comp} | {f_s} | {d_s} | {u_s} | {b_s} |")

    lines += [
        "",
        "### Step 6.1 Synthetic Benchmark (240s Rollout & E2E, 30 seeds)",
        "",
        "| Mode | Anchor | Comparator | Safe Success diff (p) | Damage diff (p) | Underrun diff (p) | Brier diff (p) |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for mode in ("rollout", "e2e"):
        for anchor_name in ("Ours-Tobit", "Ours-DualCensored"):
            for comp, row in g3d["synth"][mode][anchor_name].items():
                f_s = f"{row['safe_success']['mean_diff']:+.4f} ({fmt_p(row['safe_success']['p_value'])})"
                d_s = f"{row['damage']['mean_diff']:+.2f} ({fmt_p(row['damage']['p_value'])})"
                u_s = f"{row['underrun']['mean_diff']:+.2f} ({fmt_p(row['underrun']['p_value'])})"
                b_s = "—" if row["brier"] is None else f"{row['brier']['mean_diff']:+.4f} ({fmt_p(row['brier']['p_value'])})"
                lines.append(f"| {mode} | {anchor_name} | {comp} | {f_s} | {d_s} | {u_s} | {b_s} |")

    return "\n".join(lines) + "\n"


def main() -> None:
    ledger, digest = load_ledger(STEP6_2_DIR / "full_traces.jsonl")
    v2_data = json.loads((STEP6_2_DIR / "step6_2_bo_results_v2.json").read_text(encoding="utf-8"))
    synth_data = json.loads((STEP6_1_DIR / "synth_step6_1_results.json").read_text(encoding="utf-8"))

    replay = {
        early: [
            [replay_full_trace(ledger[(*scenario, *config)], GUARD, early) for scenario in SCENARIOS]
            for config in CONFIGS
        ]
        for early in (False, True)
    }
    safety = np.array([np.mean([row.safe for row in rows]) for rows in replay[False]])
    reward = np.array([np.mean([row.reward for row in rows]) for rows in replay[False]])

    results = {
        "trace_sha256": digest,
        "profile_sha256": hashlib.sha256(PROFILE.read_bytes()).hexdigest(),
        "guard": GUARD,
        "noise": NOISE,
        "seeds": list(SEEDS),
        "gap3a": run_gap3a(ledger, replay, safety, reward, v2_data),
        "gap3b": run_gap3b(ledger, replay, safety, reward, v2_data),
        "gap3c": run_gap3c(replay, safety, reward, synth_data),
        "gap3d": run_gap3d(v2_data, synth_data),
    }

    json_path = ASSET_DIR / "gap3_ablations_results.json"
    md_path = ASSET_DIR / "gap3_ablations_report.md"
    json_path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    md_path.write_text(build_report(results), encoding="utf-8")
    print(f"Wrote {json_path} and {md_path}")


if __name__ == "__main__":
    main()
