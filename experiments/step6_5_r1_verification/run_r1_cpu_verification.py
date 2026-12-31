"""Zero-GPU comprehensive verification suite answering Reviewer #1 CRITICAL & MAJOR items.

All archived/frozen experiment directories are opened strictly read-only.
Outputs are written exclusively to experiments/step6_5_r1_verification/.
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
for var in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import yaml
from scipy.special import ndtr
from scipy.stats import binomtest, wilcoxon, PermutationMethod

HERE = Path(__file__).resolve().parent
EXP_ROOT = HERE.parent
CPU_P0 = EXP_ROOT / "step6_4_rebuttal_strengthening" / "cpu_p0"
GPU_P1 = EXP_ROOT / "step6_4_rebuttal_strengthening" / "gpu_p1"
SYNTH_4D = EXP_ROOT / "step6_4_rebuttal_strengthening" / "synth_4d"
SMOL_DIR = EXP_ROOT / "step6_2_online_libero"
OPEN_DIR = EXP_ROOT / "step6_3_fastvla"
PROTO_DIR = EXP_ROOT / "step6_1_prototype"

for p in (CPU_P0, SMOL_DIR, OPEN_DIR, PROTO_DIR, EXP_ROOT.parent / "paper_assets"):
    sys.path.insert(0, str(p))

import eval_step6_2_bo as smol
import eval_step6_3_jit10hz_bo as jit
from eval_step6_3_jit10hz_sensitivity import replay_calibrated_trace
from censored_gp import CensoredLaplaceGP, ExactGaussianGP, ProbitLaplaceGP, LENGTHSCALES
from replay_inputs import (
    CALIBRATED, SMOL_NAME, TRANSFER, Environment, correlation,
    empirical_distribution, hash_inputs, heavy_traces, read_architectures,
    read_json, simulate_profile,
)
from policies import (
    AdaptiveBO, DROBO, IndependentArms, ReplayBO, TOBIT, cvar_bounds, reference,
)
import run_p0


def exact_wilcoxon_pair(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    d = a - b
    nz = int(np.count_nonzero(np.abs(d) > 1e-12))
    if nz == 0:
        return dict(mean_diff=0.0, median_diff=0.0, ci95_low=0.0, ci95_high=0.0, p_value=1.0, n_nonzero=0)
    res = wilcoxon(d, method=PermutationMethod(n_resamples=np.inf) if len(d) <= 20 else "exact")
    # Bootstrap 95% CI of mean paired difference (deterministic)
    rng = np.random.default_rng(20261211)
    idx = rng.integers(0, len(d), size=(5000, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return dict(
        mean_diff=float(d.mean()),
        median_diff=float(np.median(d)),
        ci95_low=float(lo),
        ci95_high=float(hi),
        p_value=float(res.pvalue),
        n_nonzero=nz,
    )


def auroc_binary(scores, labels):
    scores = np.asarray(scores, float)
    labels = np.asarray(labels, int)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def log_loss(probs, labels):
    p = np.clip(np.asarray(probs, float), 1e-6, 1.0 - 1e-6)
    y = np.asarray(labels, float)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def smol_timing_abort_detail(row):
    used_steps = steady = 0
    for j, call in enumerate(row["calls"], 1):
        used_steps += call["delay_executed"]
        if j > 1:
            steady += call["underrun_steps"]
            cap_hit = steady > 16
            rate_hit = (j >= 3 and steady / max(1, used_steps - row["cold_delay"]) > 0.15)
            if cap_hit or rate_hit:
                if used_steps < row["steps"]:
                    if cap_hit and rate_hit:
                        reason = "timing_both"
                    elif cap_hit:
                        reason = "timing_cap16"
                    else:
                        reason = "timing_prefix_rate"
                    return used_steps, reason
        used_steps += call["fresh_executed"]
    return None, None


def jit_timing_abort_detail(row, underrun_limit=0.10):
    used = steady = 0
    cap_steps = underrun_limit * 160.0
    rate_limit = underrun_limit + 0.05
    cold = row["cold_delay"]
    for j, call in enumerate(row["calls"], 1):
        used += call["cycle_steps"]
        if j > 1:
            steady = sum(row["step_is_underrun"][cold:used])
            cap_hit = steady > cap_steps
            rate_hit = (j >= 3 and steady / max(1, used - cold) > rate_limit)
            if cap_hit or rate_hit:
                if used < row["steps"]:
                    if cap_hit and rate_hit:
                        reason = "timing_both"
                    elif cap_hit:
                        reason = "timing_cap"
                    else:
                        reason = "timing_prefix_rate"
                    return used, reason
    return None, None


def audit_1_competing_risks(smol_arch, open_arch, smol_env):
    print("\n=== AUDIT 1: Competing Risks & Prefix Timing-Abort Cross-Tab ===")
    out = {}

    # 1A. SmolVLA 128 traces
    smol_counts = Counter()
    smol_false_timing = []
    smol_competing_phys_then_time = []
    smol_timing_hides_phys = []
    smol_by_m1_feasible = Counter()
    # Identify 8 timing-feasible cells under SLA M1 (true mean underrun <= 10%)
    cell_u = {cfg: np.mean([smol_arch.traces[(*sc, *cfg)]["steady_underrun_ratio"] for sc in smol_arch.scenarios])
              for cfg in smol_arch.configs}
    timing_feas_cells = {cfg for cfg, u in cell_u.items() if u <= 0.10}

    for key, row in sorted(smol_arch.traces.items()):
        task, state, s, k = key
        steps = row["steps"]
        forces, jerks = row["step_forces"], row["step_jerks"]
        t_phys = next((i + 1 for i in range(steps) if max(forces[i] / 50.0, jerks[i] / 55.0) > 1.0), None)
        t_time, t_reason = smol_timing_abort_detail(row)
        if t_phys is None and t_time is None:
            first = "none"
        elif t_phys is not None and (t_time is None or t_phys <= t_time):
            first = "physical"
        else:
            first = t_reason

        term_time_safe = row["steady_underrun_ratio"] <= 0.10
        term_phys_safe = (row["peak_contact_force"] <= 50.0 and row["max_eef_jerk"] <= 55.0)
        term_joint_safe = term_time_safe and term_phys_safe
        term_succ = bool(row["success"])
        term_safe_succ = term_joint_safe and term_succ

        smol_counts[(first, term_time_safe, term_phys_safe, term_succ)] += 1
        in_feas = (s, k) in timing_feas_cells
        smol_by_m1_feasible[(in_feas, first)] += 1

        if first.startswith("timing") and term_time_safe:
            smol_false_timing.append(dict(
                key=list(key), first=first, t_time=t_time, t_phys=t_phys, steps=steps,
                term_u=row["steady_underrun_ratio"], term_phys_safe=term_phys_safe,
                term_joint_safe=term_joint_safe, term_succ=term_succ, term_safe_succ=term_safe_succ,
            ))
        if first == "physical" and not term_time_safe:
            smol_competing_phys_then_time.append(dict(
                key=list(key), t_phys=t_phys, t_time=t_time, term_u=row["steady_underrun_ratio"],
                in_timing_feas=in_feas,
            ))
        if first.startswith("timing") and not term_phys_safe:
            smol_timing_hides_phys.append(dict(
                key=list(key), first=first, t_time=t_time, t_phys=t_phys,
                peak_force=row["peak_contact_force"], max_jerk=row["max_eef_jerk"],
                in_timing_feas=in_feas,
            ))

    # Summarize clean marginal stats
    first_totals = Counter()
    for (first, tt, tp, ts), cnt in smol_counts.items():
        first_totals[first] += cnt
    out["smolvla_128"] = dict(
        total_traces=len(smol_arch.traces),
        timing_feasible_cells=sorted(list(timing_feas_cells)),
        first_trigger_totals=dict(first_totals),
        by_timing_feasible_region={f"feas={k[0]}|{k[1]}": v for k, v in sorted(smol_by_m1_feasible.items())},
        crosstab={f"first={k[0]}|term_time={k[1]}|term_phys={k[2]}|succ={k[3]}": v
                  for k, v in sorted(smol_counts.items())},
        false_timing_aborts_count=len(smol_false_timing),
        false_timing_aborts_on_joint_safe=sum(1 for r in smol_false_timing if r["term_joint_safe"]),
        false_timing_aborts_on_safe_succ=sum(1 for r in smol_false_timing if r["term_safe_succ"]),
        false_timing_aborts_detail=smol_false_timing,
        phys_abort_with_term_timing_fail_count=len(smol_competing_phys_then_time),
        phys_abort_with_term_timing_fail_in_feas=sum(1 for r in smol_competing_phys_then_time if r["in_timing_feas"]),
        timing_abort_hiding_later_phys_fail_count=len(smol_timing_hides_phys),
        timing_abort_hiding_later_phys_fail_in_feas=sum(1 for r in smol_timing_hides_phys if r["in_timing_feas"]),
    )
    print("SmolVLA 128 first triggers:", dict(first_totals))
    print("SmolVLA false timing aborts (terminal timing safe):", len(smol_false_timing),
          "of which joint_safe:", out["smolvla_128"]["false_timing_aborts_on_joint_safe"],
          "safe_succ:", out["smolvla_128"]["false_timing_aborts_on_safe_succ"])
    print("SmolVLA phys-abort but term_timing_fail:", len(smol_competing_phys_then_time),
          "(in timing-feas cells:", out["smolvla_128"]["phys_abort_with_term_timing_fail_in_feas"], ")")
    print("SmolVLA timing-abort hiding later phys fail:", len(smol_timing_hides_phys),
          "(in timing-feas cells:", out["smolvla_128"]["timing_abort_hiding_later_phys_fail_in_feas"], ")")

    # 1B. Check competing-risk prevalence inside actual 30-seed 300s Ours-Tobit BO runs
    p0_res = read_json(CPU_P0 / "p0_rebuttal_results.json")
    bo_total_eps = 0
    bo_outcomes = Counter()
    bo_phys_but_term_time_fail = 0
    bo_time_but_term_time_safe = 0
    bo_time_hiding_phys_fail = 0
    for seed_row in p0_res["per_seed"][SMOL_NAME]["300"]["A Burst-aware m=10"]:
        for q_idx, sc_idx, abort_tag in seed_row["history"]:
            bo_total_eps += 1
            bo_outcomes[abort_tag] += 1
            cfg = smol_arch.configs[q_idx]
            sc = smol_arch.scenarios[sc_idx]
            tr = smol_arch.traces[(*sc, *cfg)]
            term_time_safe = tr["steady_underrun_ratio"] <= 0.10
            term_phys_safe = (tr["peak_contact_force"] <= 50.0 and tr["max_eef_jerk"] <= 55.0)
            if abort_tag == "physical" and not term_time_safe:
                bo_phys_but_term_time_fail += 1
            if abort_tag == "timing" and term_time_safe:
                bo_time_but_term_time_safe += 1
            if abort_tag == "timing" and not term_phys_safe:
                bo_time_hiding_phys_fail += 1

    out["smolvla_bo_30seed_300s_ours_tobit"] = dict(
        total_episodes=bo_total_eps,
        outcome_counts=dict(bo_outcomes),
        timing_abort_fraction=bo_outcomes["timing"] / bo_total_eps,
        phys_abort_with_term_timing_fail=bo_phys_but_term_time_fail,
        phys_abort_with_term_timing_fail_frac=bo_phys_but_term_time_fail / bo_total_eps,
        false_timing_aborts=bo_time_but_term_time_safe,
        timing_aborts_hiding_phys_fail=bo_time_hiding_phys_fail,
        timing_aborts_hiding_phys_fail_frac=bo_time_hiding_phys_fail / bo_total_eps,
    )
    print("30-seed 300s Ours-Tobit BO episodes:", bo_total_eps, dict(bo_outcomes),
          "phys&term_time_fail:", bo_phys_but_term_time_fail,
          "false_timing:", bo_time_but_term_time_safe,
          "time_hiding_phys:", bo_time_hiding_phys_fail)

    # 1C. OpenVLA-OFT 64 traces under Transferred Guard-3 and Calibrated L1-Jerk
    for mode_name, j_lim, u_lim in [("transferred_g3", 55.0, 0.10), ("calibrated_j80_u15", 80.0, 0.15)]:
        oc = Counter()
        false_t = []
        phys_then_time = 0
        time_hides_phys = 0
        for key, row in sorted(open_arch.traces.items()):
            # Use the exact production replay function for zero discrepancy
            if mode_name == "calibrated_j80_u15":
                ep_ea = replay_calibrated_trace(row, True, jerk_limit=j_lim, underrun_ratio_limit=u_lim)
                ep_full = replay_calibrated_trace(row, False, jerk_limit=j_lim, underrun_ratio_limit=u_lim)
            else:
                with patch.object(smol, "timing_abort_step", jit.timing_abort_step):
                    ep_ea = smol.replay_full_trace(row, 3, True)
                    ep_full = smol.replay_full_trace(row, 3, False)
            first = ep_ea.abort if ep_ea.abort is not None else "none"
            term_time_safe = row["steady_underrun_ratio"] <= u_lim
            term_phys_safe = (row["peak_contact_force"] <= 50.0 and row["max_eef_jerk"] <= j_lim)
            term_joint_safe = term_time_safe and term_phys_safe
            term_succ = bool(row["success"])
            oc[(first, term_time_safe, term_phys_safe, term_succ)] += 1
            if first == "timing" and term_time_safe:
                false_t.append(dict(key=list(key), first=first, abort_step=ep_ea.steps, full_steps=row["steps"],
                                    term_u=row["steady_underrun_ratio"],
                                    term_joint_safe=term_joint_safe, term_succ=term_succ))
            if first == "physical" and not term_time_safe:
                phys_then_time += 1
            if first == "timing" and not term_phys_safe:
                time_hides_phys += 1
        ftot = Counter()
        for (first, *_), cnt in oc.items():
            ftot[first] += cnt
        out[f"openvla_64_{mode_name}"] = dict(
            first_trigger_totals=dict(ftot),
            false_timing_aborts_count=len(false_t),
            false_timing_aborts_on_joint_safe=sum(1 for r in false_t if r["term_joint_safe"]),
            false_timing_aborts_on_safe_succ=sum(1 for r in false_t if r["term_joint_safe"] and r["term_succ"]),
            phys_abort_with_term_timing_fail_count=phys_then_time,
            timing_abort_hiding_later_phys_fail_count=time_hides_phys,
        )
        print(f"OpenVLA 64 ({mode_name}): {dict(ftot)} | false_timing={len(false_t)} "
              f"(joint_safe={out[f'openvla_64_{mode_name}']['false_timing_aborts_on_joint_safe']}) "
              f"| phys&term_time_fail={phys_then_time} | time_hiding_phys={time_hides_phys}")
    return out


class M1Bandit(ReplayBO):
    """Independent-arm Beta-UCB bandit that shares M1 open-loop timing probabilities."""

    def __init__(self, seed, timing, repeats, config):
        super().__init__(TOBIT, seed, timing, repeats=repeats)
        self.threshold = config["recommendation_p"]
        self.prior = config["bandit"]["beta_prior"]
        self.confidence = config["bandit"]["confidence"]
        self.phys_safe = np.zeros(len(timing), int)
        self.phys_n = np.zeros(len(timing), int)
        self.safe_count = np.zeros(len(timing), int)
        self.reward_count = np.zeros(len(timing), int)

    def observe(self, query, row):
        super().observe(query, row)
        self.safe_count[query] += row.safe
        self.reward_count[query] += row.reward
        if row.abort != "timing":
            self.phys_n[query] += 1
            self.phys_safe[query] += int(row.abort != "physical")

    def posterior(self):
        from scipy.stats import beta as beta_dist
        a, b = self.prior
        p_phys = (self.phys_safe + a) / (self.phys_n + a + b)
        p = self.timing * p_phys
        reward = (self.reward_count + a) / (self.counts + a + b)
        return reward, None, p

    def query(self):
        from scipy.stats import beta as beta_dist
        if not self.rows:
            return self.anchor
        available = self.order[self.counts[self.order] < self.max_repeats]
        if not len(available):
            return None
        a, b = self.prior
        n = self.phys_n[available]
        k = self.phys_safe[available]
        phys_ucb = beta_dist.ppf(self.confidence, a + k, b + n - k)
        safe_ucb = self.timing[available] * phys_ucb
        viable = available[safe_ucb >= self.threshold]
        if not len(viable):
            return int(available[np.argmax(safe_ucb)])
        nr = self.counts[viable]
        kr = self.reward_count[viable]
        reward_ucb = beta_dist.ppf(self.confidence, a + kr, b + nr - kr)
        return int(viable[np.argmax(reward_ucb)])

    def recommend(self, rule="observed_p70"):
        obs = self.order[self.counts[self.order] > 0]
        _, _, p = self.posterior()
        eligible = obs[p[obs] >= self.threshold]
        if len(eligible):
            return int(eligible[np.argmax(self.reward_count[eligible] / self.counts[eligible])])
        return int(obs[np.argmax(p[obs])])


def audit_2_dro_sweep_and_matched_empirical_m1(smol_arch, smol_env, config):
    print("\n=== AUDIT 2: Full W1-DRO Radius Sweep (Nominal + Shift) & Matched Empirical-M1 Baselines ===")
    budgets = (180, 240, 300)
    seeds = range(30)
    repeats = len(smol_arch.scenarios)
    x = np.asarray(smol_arch.configs)
    x = (x - x.min(axis=0)) / np.ptp(x, axis=0)

    radii = [0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30, 0.50]
    support = np.concatenate([d for d, _ in smol_arch.reference_distribution.values()])
    d_min, d_max = int(support.min()), int(support.max())

    dro_scans = {}
    for r in radii:
        cells = []
        for s, knob in smol_arch.configs:
            d, w = smol_arch.reference_distribution[knob]
            ex, bd, emp = cvar_bounds(np.asarray(d), np.asarray(w), s, r, 0.10, d_min, d_max)
            cells.append(dict(config=(s, knob), exact=ex, bound=bd, empirical=emp))
        dro_scans[r] = dict(
            exact_feasible=[c["config"] for c in cells if c["exact"] <= smol_env.limit],
            bound_feasible=[c["config"] for c in cells if c["bound"] <= smol_env.limit],
            cells=cells,
        )

    # Also compute DRO on idle (burst-blind) profile!
    blind_base = {int(k): np.asarray(row["d_base"][:10]) for k, row in smol_arch.profile["profiles"].items()}
    blind_dist = empirical_distribution(blind_base)
    blind_sup = np.concatenate([d for d, _ in blind_dist.values()])
    bd_min, bd_max = int(blind_sup.min()), int(blind_sup.max())
    blind_scans = {}
    for r in [0.05, 0.15, 0.30]:
        cells = []
        for s, knob in smol_arch.configs:
            d, w = blind_dist[knob]
            ex, bd, emp = cvar_bounds(np.asarray(d), np.asarray(w), s, r, 0.10, bd_min, bd_max)
            cells.append(dict(config=(s, knob), exact=ex, bound=bd, empirical=emp))
        blind_scans[r] = cells

    res_nom = {b: defaultdict(list) for b in budgets}
    res_shift30 = {b: defaultdict(list) for b in budgets}

    emp_methods = [
        ("Ours-Tobit (b_i=0)", "Ours-Tobit"),
        ("EA-Probit-01", "EA-Probit-01"),
        ("EA-Clipped-Naive", "EA-Clipped-Naive"),
        ("EA-Drop-Aborted", "EA-Drop-Aborted"),
        ("Ours-Tobit (b_i=R)", "Ours-Tobit-Overshoot"),
        ("Ours-DualCensored", "Ours-DualCensored"),
    ]
    # Verify method names in reference.BO
    import bo as proto_bo
    print("Available prototype methods:", proto_bo.METHODS)

    with patch.multiple(reference, X=x, CONFIGS=smol_arch.configs, ANCHOR=smol_arch.configs[smol_arch.anchor]):
        for seed in seeds:
            profiles = run_p0.profile_instances(smol_arch, seed, config)
            # SLA M1
            _, ref_p = smol_arch.timings(smol_arch.reference_distribution, seed, smol_env.limit)
            run_p0.register(res_nom, "Ours-Tobit (SLA M1)",
                            run_p0.run(smol_env, ReplayBO(TOBIT, seed, ref_p, repeats), seed, budgets, smol_arch.cost))
            run_p0.register(res_nom, "EA-Probit-01 (SLA M1)",
                            run_p0.run(smol_env, ReplayBO("EA-Probit-01", seed, ref_p, repeats), seed, budgets, smol_arch.cost))
            run_p0.register(res_nom, "M1+Safe-UCB-Bandit (SLA M1)",
                            run_p0.run(smol_env, M1Bandit(seed, ref_p, repeats, config), seed, budgets, smol_arch.cost))

            # Empirical Bootstrap m=10 matched across all early-abort surrogates!
            emp_dist, emp_cost = profiles["C Empirical bootstrap m=10"]
            _, emp_p = smol_arch.timings(emp_dist, seed, smol_env.limit)
            for label, mkey in [
                ("Ours-Tobit (Emp M1)", TOBIT),
                ("EA-Probit-01 (Emp M1)", "EA-Probit-01"),
                ("EA-Clipped-Naive (Emp M1)", "EA-Clipped-Naive"),
                ("EA-Drop-Aborted (Emp M1)", "EA-Drop-Aborted"),
                ("Ours-Tobit b_i=R (Emp M1)", "Ours-Tobit-R"),
                ("Ours-DualCensored (Emp M1)", "Ours-DualCensored"),
            ]:
                if mkey in proto_bo.METHODS:
                    run_p0.register(res_nom, label,
                                    run_p0.run(smol_env, ReplayBO(mkey, seed, emp_p, repeats), seed, budgets, emp_cost))
            run_p0.register(res_nom, "M1+Safe-UCB-Bandit (Emp M1)",
                            run_p0.run(smol_env, M1Bandit(seed, emp_p, repeats, config), seed, budgets, emp_cost))

            # Full DRO sweep (nominal)
            for r in radii:
                for field, tag in (("exact", "exact"), ("bound", "bound")):
                    risk = np.array([c[field] for c in dro_scans[r]["cells"]])
                    bo = DROBO(seed, repeats, risk, smol_env.limit)
                    run_p0.register(res_nom, f"W1-DRO {tag} eps={r:.2f}",
                                    run_p0.run(smol_env, bo, seed, budgets, smol_arch.cost))

            # Idle-profile W1-DRO under 15% nominal and 30% heavy shift
            shifted, _ = heavy_traces(smol_arch, seed, config)
            shift_env = Environment(SMOL_NAME, smol_arch, shifted, smol_env.limit)
            blind_p = smol_arch.timings(blind_dist, seed, smol_env.limit)[1]
            run_p0.register(res_shift30, "Adaptive M1+M2 (idle->30%)",
                            run_p0.run(shift_env, AdaptiveBO(seed, blind_p, repeats, config["adaptive"]),
                                       seed, budgets, smol_arch.cost))
            run_p0.register(res_shift30, "Ours-Tobit (Emp M1 @30%)",
                            run_p0.run(shift_env, ReplayBO(TOBIT, seed, emp_p, repeats), seed, budgets, emp_cost))
            for r in [0.05, 0.15, 0.30]:
                risk_b = np.array([c["exact"] for c in blind_scans[r]])
                run_p0.register(res_nom, f"W1-DRO idle->15% exact eps={r:.2f}",
                                run_p0.run(smol_env, DROBO(seed, repeats, risk_b, smol_env.limit),
                                           seed, budgets, smol_arch.cost))
                run_p0.register(res_shift30, f"W1-DRO idle->30% exact eps={r:.2f}",
                                run_p0.run(shift_env, DROBO(seed, repeats, risk_b, smol_env.limit),
                                           seed, budgets, smol_arch.cost))

    def summarize_group(group, budget, ref_name):
        ref_rows = group[budget][ref_name]
        rows_out = {}
        for name, rows in group[budget].items():
            entry = {}
            for m in ("feasible_safe_success_75", "safe_success", "true_safety", "damage", "underrun", "brier", "auroc", "episodes"):
                vals = [r[m] for r in rows]
                entry[m] = dict(mean=float(np.mean(vals)), se=float(np.std(vals, ddof=1) / np.sqrt(len(vals))))
            if name != ref_name:
                entry["vs_ref"] = {
                    m: exact_wilcoxon_pair([r[m] for r in rows], [r[m] for r in ref_rows])
                    for m in ("feasible_safe_success_75", "damage", "underrun", "brier", "auroc")
                }
            rows_out[name] = entry
        return rows_out

    summary_300_sla = summarize_group(res_nom, 300, "Ours-Tobit (SLA M1)")
    summary_300_emp = summarize_group(res_nom, 300, "Ours-Tobit (Emp M1)")
    summary_shift30 = summarize_group(res_shift30, 300, "Adaptive M1+M2 (idle->30%)")

    print("\n--- Full W1-DRO Radius Sweep (SmolVLA 300s) ---")
    for r in radii:
        ex_s = summary_300_sla[f"W1-DRO exact eps={r:.2f}"]
        bd_s = summary_300_sla[f"W1-DRO bound eps={r:.2f}"]
        print(f"eps={r:.2f} | exact({len(dro_scans[r]['exact_feasible']):2d}/16 {dro_scans[r]['exact_feasible']}): "
              f"Feas75={ex_s['feasible_safe_success_75']['mean']:.3f} (p={ex_s['vs_ref']['feasible_safe_success_75']['p_value']:.4f}), "
              f"Dmg={ex_s['damage']['mean']:.1f}, Und={ex_s['underrun']['mean']:.1f}, Brier={ex_s['brier']['mean']:.4f} | "
              f"bound({len(dro_scans[r]['bound_feasible']):2d}/16): Feas75={bd_s['feasible_safe_success_75']['mean']:.3f}")

    print("\n--- Matched Empirical M1 (m=10) Surrogates (SmolVLA 300s) ---")
    for name in sorted(summary_300_emp):
        if "(Emp M1)" in name or "(SLA M1)" in name:
            s = summary_300_emp[name]
            p_f = s.get("vs_ref", {}).get("feasible_safe_success_75", {}).get("p_value", float("nan"))
            p_b = s.get("vs_ref", {}).get("brier", {}).get("p_value", float("nan"))
            print(f"{name:32s} | Feas75={s['feasible_safe_success_75']['mean']:.3f}±{s['feasible_safe_success_75']['se']:.3f} "
                  f"(p_vs_EmpTobit={p_f:.4f}) | Dmg={s['damage']['mean']:.1f} | Und={s['underrun']['mean']:.1f} | "
                  f"Brier={s['brier']['mean']:.4f} (p={p_b:.2e}) | AUROC={s['auroc']['mean']:.3f}")

    print("\n--- Idle-Profile W1-DRO under Distribution Shift (0% -> 15% and 0% -> 30%) ---")
    for r in [0.05, 0.15, 0.30]:
        s15 = summary_300_sla[f"W1-DRO idle->15% exact eps={r:.2f}"]
        s30 = summary_shift30[f"W1-DRO idle->30% exact eps={r:.2f}"]
        print(f"idle W1-DRO exact eps={r:.2f} | @15%: Feas75={s15['feasible_safe_success_75']['mean']:.3f}, Und={s15['underrun']['mean']:.1f} "
              f"| @30%: Feas75={s30['feasible_safe_success_75']['mean']:.3f}, Und={s30['underrun']['mean']:.1f}, Brier={s30['brier']['mean']:.4f}")
    ad30 = summary_shift30["Adaptive M1+M2 (idle->30%)"]
    print(f"Adaptive M1+M2 idle->30%       | @30%: Feas75={ad30['feasible_safe_success_75']['mean']:.3f}, Und={ad30['underrun']['mean']:.1f}, Brier={ad30['brier']['mean']:.4f}")

    return dict(
        dro_feasible_cells={f"{r:.2f}": dict(exact=dro_scans[r]["exact_feasible"], bound=dro_scans[r]["bound_feasible"]) for r in radii},
        smol_300_vs_sla=summary_300_sla,
        smol_300_vs_emp=summary_300_emp,
        shift30_300=summary_shift30,
    )


def audit_3_matched_data_oos_calibration(smol_arch, smol_env):
    print("\n=== AUDIT 3: Matched-Data Out-of-Sample Surrogate Calibration (SmolVLA + 4D) ===")
    out = {}

    # 3A. SmolVLA 128-trace matched-data out-of-sample physical safety calibration
    # Hold out random subsets of scenarios or cells; test physical surrogate on identical early-abort observations!
    x = np.asarray(smol_arch.configs)
    x_norm = (x - x.min(axis=0)) / np.ptp(x, axis=0)
    # Collect all non-timing-aborted physical episodes in the 128-trace ledger
    phys_pool = []
    cell_phys_safe = []
    for ci, cfg in enumerate(smol_arch.configs):
        safe_flags = []
        for si, sc in enumerate(smol_arch.scenarios):
            row_full = smol_env.replay[False][ci][si]
            row_ea = smol_env.replay[True][ci][si]
            tr = smol_arch.traces[(*sc, *cfg)]
            p_safe = int(tr["peak_contact_force"] <= 50.0 and tr["max_eef_jerk"] <= 55.0)
            safe_flags.append(p_safe)
            if row_ea.abort != "timing":
                phys_pool.append(dict(
                    ci=ci, si=si, x=x_norm[ci],
                    z_true_ea=float(row_ea.phys),  # <=0 if safe, log(r_trig) > 0 if physical abort
                    censored=bool(row_ea.censored),
                    binary=int(row_ea.binary_phys),
                ))
        cell_phys_safe.append(float(np.mean(safe_flags)))
    cell_phys_safe = np.asarray(cell_phys_safe)
    cell_phys_bin75 = (cell_phys_safe >= 0.75).astype(int)

    # Out-of-sample cell-level test: sample n_cells training cells (or n_obs episodes from K_train cells), evaluate on HELD-OUT cells!
    # Also sample n_obs random episodes from the pool and evaluate on HELD-OUT episodes (disjoint scenarios)!
    smol_oos = {}
    for n_obs in (8, 12, 16, 20, 24):
        rng = np.random.default_rng(1000 + n_obs)
        metrics = {m: defaultdict(list) for m in ("Tobit_b0", "Probit_01", "Tobit_bR", "Clipped_Naive", "Drop_Aborted")}
        n_trials = 200
        for _ in range(n_trials):
            # Sample n_obs episodes without replacement from phys_pool; evaluate on remaining held-out episodes
            idx = rng.choice(len(phys_pool), size=n_obs, replace=False)
            train_set = set(idx.tolist())
            train = [phys_pool[i] for i in idx]
            test = [phys_pool[i] for i in range(len(phys_pool)) if i not in train_set]
            # Require at least one safe and one unsafe in train so all models are well-posed
            if len({r["binary"] for r in train}) < 2:
                continue
            Xtr = np.array([r["x"] for r in train])
            Xte = np.array([r["x"] for r in test])
            yte = np.array([r["binary"] for r in test], int)

            z_b0 = [0.0 if r["censored"] else r["z_true_ea"] for r in train]
            z_bR = [r["z_true_ea"] for r in train]
            c_arr = [r["censored"] for r in train]
            b_arr = [r["binary"] for r in train]

            preds = {}
            preds["Tobit_b0"] = CensoredLaplaceGP(noise=0.35).fit(Xtr, z_b0, c_arr).predict_prob_below(Xte)
            preds["Probit_01"] = ProbitLaplaceGP(noise=0.35).fit(Xtr, b_arr).predict_proba(Xte)
            preds["Tobit_bR"] = CensoredLaplaceGP(noise=0.35).fit(Xtr, z_bR, c_arr).predict_prob_below(Xte)
            mu_c, var_c = ExactGaussianGP(noise=0.35, mean=0.0).fit(Xtr, z_b0).predict(Xte)
            preds["Clipped_Naive"] = ndtr(-mu_c / np.sqrt(var_c + 0.35**2))
            safe_idx = [i for i, r in enumerate(train) if not r["censored"]]
            mu_d, var_d = ExactGaussianGP(noise=0.35, mean=0.0).fit(Xtr[safe_idx], [z_b0[i] for i in safe_idx]).predict(Xte)
            preds["Drop_Aborted"] = ndtr(-mu_d / np.sqrt(var_d + 0.35**2))

            # Also cell-level probability predictions across all 16 cells for threshold misclassification vs cell_phys_bin75
            cell_preds = {}
            cell_preds["Tobit_b0"] = CensoredLaplaceGP(noise=0.35).fit(Xtr, z_b0, c_arr).predict_prob_below(x_norm)
            cell_preds["Probit_01"] = ProbitLaplaceGP(noise=0.35).fit(Xtr, b_arr).predict_proba(x_norm)
            cell_preds["Tobit_bR"] = CensoredLaplaceGP(noise=0.35).fit(Xtr, z_bR, c_arr).predict_prob_below(x_norm)
            mc, vc = ExactGaussianGP(noise=0.35, mean=0.0).fit(Xtr, z_b0).predict(x_norm)
            cell_preds["Clipped_Naive"] = ndtr(-mc / np.sqrt(vc + 0.35**2))
            md, vd = ExactGaussianGP(noise=0.35, mean=0.0).fit(Xtr[safe_idx], [z_b0[i] for i in safe_idx]).predict(x_norm)
            cell_preds["Drop_Aborted"] = ndtr(-md / np.sqrt(vd + 0.35**2))

            for m, p in preds.items():
                metrics[m]["brier"].append(float(np.mean((p - yte) ** 2)))
                metrics[m]["logloss"].append(log_loss(p, yte))
                metrics[m]["auroc"].append(auroc_binary(p, yte))
                cp = cell_preds[m]
                metrics[m]["cell_mse"].append(float(np.mean((cp - cell_phys_safe) ** 2)))
                metrics[m]["thresh75_err"].append(float(np.mean((cp >= 0.75).astype(int) != cell_phys_bin75)))

        row_sum = {}
        for m in metrics:
            row_sum[m] = {k: float(np.mean(v)) for k, v in metrics[m].items()}
            if m != "Tobit_b0":
                row_sum[m]["p_vs_tobit"] = {
                    k: float(wilcoxon(np.array(metrics[m][k]) - np.array(metrics["Tobit_b0"][k])).pvalue)
                    for k in ("brier", "logloss", "auroc", "cell_mse", "thresh75_err")
                }
        smol_oos[str(n_obs)] = row_sum
        print(f"SmolVLA OOS n={n_obs:2d} | Brier: Tobit={row_sum['Tobit_b0']['brier']:.4f}, Probit={row_sum['Probit_01']['brier']:.4f} "
              f"(p={row_sum['Probit_01']['p_vs_tobit']['brier']:.2e}), bR={row_sum['Tobit_bR']['brier']:.4f}, Clipped={row_sum['Clipped_Naive']['brier']:.4f} | "
              f"LogLoss: Tobit={row_sum['Tobit_b0']['logloss']:.4f}, Probit={row_sum['Probit_01']['logloss']:.4f} "
              f"(p={row_sum['Probit_01']['p_vs_tobit']['logloss']:.2e}) | Thresh75Err: Tobit={row_sum['Tobit_b0']['thresh75_err']:.3f}, Probit={row_sum['Probit_01']['thresh75_err']:.3f}")
    out["smolvla_oos"] = smol_oos

    # 3B. 4D 256-cell matched-data out-of-sample calibration using actual CompliantDeployment episodes!
    import importlib.util
    for p4_dir in (SYNTH_4D, SYNTH_4D / "v2"):
        if str(p4_dir) not in sys.path:
            sys.path.insert(0, str(p4_dir))
    def load_mod(name, path):
        spec = importlib.util.spec_from_file_location(name, str(path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    # Ensure synth_4d/censored_gp and synth_4d/policies are loaded without clashing with step6_1 / cpu_p0
    saved_cg = sys.modules.pop("censored_gp", None)
    saved_pol = sys.modules.pop("policies", None)
    try:
        p4_cg = load_mod("censored_gp", SYNTH_4D / "censored_gp.py")
        sys.modules["censored_gp"] = p4_cg
        p4_env = load_mod("environment", SYNTH_4D / "environment.py")
        sys.modules["environment"] = p4_env
        p4 = load_mod("policies", SYNTH_4D / "policies.py")
        sys.modules["policies"] = p4
        b4v2 = load_mod("run_benchmark_v2", SYNTH_4D / "v2" / "run_benchmark_v2.py")
    finally:
        if saved_cg is not None:
            sys.modules["censored_gp"] = saved_cg
        if saved_pol is not None:
            sys.modules["policies"] = saved_pol

    cfg4 = yaml.safe_load((SYNTH_4D / "v2" / "configs" / "benchmark.yaml").read_text(encoding="utf-8"))
    dep4 = b4v2.CompliantDeployment(cfg4)
    v2_res = read_json(SYNTH_4D / "v2" / "synth_4d_v2_results.json")
    gp4 = dict(cfg4["gp"], lengthscales=v2_res["kernel_calibration"]["selected"])
    X4 = dep4.normalized
    true_p4 = dep4.physical_safety
    true_bin75_4 = (true_p4 >= 0.75).astype(int)

    synth4_oos = {}
    for n_obs in (12, 16, 20, 24, 32):
        rng = np.random.default_rng(2000 + n_obs)
        metrics = {m: defaultdict(list) for m in ("Tobit_b0", "Probit_01", "Tobit_bR", "Clipped_Naive", "Drop_Aborted")}
        method_map = {
            "Tobit_b0": p4.TOBIT,
            "Probit_01": p4.PROBIT,
            "Tobit_bR": p4.OVERSHOOT,
            "Clipped_Naive": p4.CLIPPED,
            "Drop_Aborted": p4.DROP,
        }
        for trial in range(120):
            cells = rng.choice(len(X4), size=n_obs, replace=False)
            held_mask = np.ones(len(X4), dtype=bool)
            held_mask[cells] = False
            held = np.flatnonzero(held_mask)
            eps = [dep4.episode(int(c), 5000 + trial, 1, True) for c in cells]
            # Filter out timing aborts just like D_phys, require at least 1 safe and 1 physical abort
            phys_eps = [(int(c), e) for c, e in zip(cells, eps) if e.physical is not None]
            if len(phys_eps) < 4:
                continue
            flags = [e.physical_event for _, e in phys_eps]
            if all(flags) or not any(flags):
                continue
            obs_ids = np.asarray([c for c, _ in phys_eps], int)
            obs_rows = [e for _, e in phys_eps]
            p_true = true_p4[held]
            y_bin = true_bin75_4[held]
            for m, pkey in method_map.items():
                p_all = p4.posterior_physical(pkey, X4, obs_ids, obs_rows, gp4)
                p = p_all[held]
                metrics[m]["mse_true_p"].append(float(np.mean((p - p_true) ** 2)))
                metrics[m]["exp_brier"].append(float(np.mean(p_true * (1 - p) ** 2 + (1 - p_true) * p ** 2)))
                pc = np.clip(p, 1e-6, 1 - 1e-6)
                metrics[m]["exp_logloss"].append(float(-np.mean(p_true * np.log(pc) + (1 - p_true) * np.log(1 - pc))))
                metrics[m]["auroc75"].append(auroc_binary(p, y_bin))
                metrics[m]["thresh75_err"].append(float(np.mean((p >= 0.75).astype(int) != y_bin)))

        row_sum = {}
        for m in metrics:
            row_sum[m] = {k: float(np.mean(v)) for k, v in metrics[m].items()}
            if m != "Tobit_b0":
                row_sum[m]["p_vs_tobit"] = {
                    k: float(wilcoxon(np.array(metrics[m][k]) - np.array(metrics["Tobit_b0"][k])).pvalue)
                    for k in ("mse_true_p", "exp_brier", "exp_logloss", "auroc75", "thresh75_err")
                }
        synth4_oos[str(n_obs)] = row_sum
        print(f"4D OOS n={n_obs:2d} | True-p MSE: Tobit={row_sum['Tobit_b0']['mse_true_p']:.4f}, Probit={row_sum['Probit_01']['mse_true_p']:.4f} "
              f"(p={row_sum['Probit_01']['p_vs_tobit']['mse_true_p']:.2e}), bR={row_sum['Tobit_bR']['mse_true_p']:.4f} | "
              f"ExpLogLoss: Tobit={row_sum['Tobit_b0']['exp_logloss']:.4f}, Probit={row_sum['Probit_01']['exp_logloss']:.4f} "
              f"(p={row_sum['Probit_01']['p_vs_tobit']['exp_logloss']:.2e}) | "
              f"AUROC75: Tobit={row_sum['Tobit_b0']['auroc75']:.4f}, Probit={row_sum['Probit_01']['auroc75']:.4f} "
              f"(p={row_sum['Probit_01']['p_vs_tobit']['auroc75']:.2e}) | Thresh75Err: Tobit={row_sum['Tobit_b0']['thresh75_err']:.4f}, Probit={row_sum['Probit_01']['thresh75_err']:.4f}")
    out["synth4d_oos"] = synth4_oos

    # 3C. 4D 256-cell unified summary check from saved v2 tables
    v2_tables = v2_res["tables"]["4"]
    print("\n--- 4D v2 Saved Summary (including M1+Safe-UCB-Bandit) ---")
    for budget_key in ("240", "300", "450"):
        print(f"  [4D {budget_key}s]")
        for mname in ("Ours-Tobit (b_i=0)", "EA-Probit-01", "Safe-UCB-Bandit (No-GP, No-M1)", "M1+Safe-UCB-Bandit (No-GP)", "MeanDelay-CBO"):
            row = v2_tables[budget_key][mname]["metrics"]
            print(f"    {mname:32s}: Feas75={row['feas75']['mean']:.3f}, "
                  f"TrueSafe={row['true_safety']['mean']:.3f}, Feas%={100*row['feasible']['mean']:.1f}%, "
                  f"AUROC={row['auroc']['mean']:.3f}, Brier={row['brier']['mean']:.3f}, Dmg={row['damage']['mean']:.1f}")
    out["synth4d_v2_summary_check"] = {
        bk: {m: v2_tables[bk][m]["metrics"] for m in ("Ours-Tobit (b_i=0)", "EA-Probit-01", "Safe-UCB-Bandit (No-GP, No-M1)", "M1+Safe-UCB-Bandit (No-GP)", "MeanDelay-CBO")}
        for bk in ("240", "300", "450")
    }
    return out


def audit_4_live_420s_reconciliation():
    print("\n=== AUDIT 4: Live 420s Ledger Exact Accounting & Held-Out Clopper-Pearson CIs ===")
    summary = read_json(GPU_P1 / "live_bo_420s_10seed_summary.json")
    eps_rows = [json.loads(line) for line in (GPU_P1 / "live_bo_420s_10seed_episodes.jsonl").read_text(encoding="utf-8").splitlines()]
    by_cfg = defaultdict(lambda: dict(total=0, completed=0, budget_trunc=0, completed_safe=0, completed_safe_succ=0, total_safe=0, total_safe_succ=0))
    for r in eps_rows:
        cfg = f"({r['s']},{r['K']})"
        d = by_cfg[cfg]
        d["total"] += 1
        is_trunc = (r["abort_reason"] == "budget")
        is_safe = (not r["aborted"]) and (r["peak_contact_force"] <= 50.0) and (r["max_eef_jerk"] <= 55.0) and (r["steady_underrun_ratio"] <= 0.10)
        if is_trunc:
            d["budget_trunc"] += 1
        else:
            d["completed"] += 1
            if is_safe:
                d["completed_safe"] += 1
            if is_safe and r["success"]:
                d["completed_safe_succ"] += 1
        if is_safe:
            d["total_safe"] += 1
        if is_safe and r["success"]:
            d["total_safe_succ"] += 1

    for cfg in ["(8,2)", "(14,2)", "(22,2)", "(22,4)", "(14,4)"]:
        d = by_cfg[cfg]
        if d["total"]:
            print(f"Live {cfg}: completed={d['completed']} (safe={d['completed_safe']}/{d['completed']}={d['completed_safe']/d['completed']:.3f}, "
                  f"safe_succ={d['completed_safe_succ']}/{d['completed']}={d['completed_safe_succ']/d['completed']:.3f}) | "
                  f"budget_trunc={d['budget_trunc']} | total={d['total']} (safe={d['total_safe']}/{d['total']}={d['total_safe']/d['total']:.3f})")

    # Full-run vs 420s checkpoint exact paired Wilcoxon
    full_runs = summary["runs"]
    ckpt_420 = summary["checkpoints"]["420"]
    rec = dict(by_config=dict(by_cfg), full_run_vs_420s={})
    for m in ("Ours-Tobit", "EA-Probit-01", "MeanDelay-CBO"):
        c_dmg = [ckpt_420[str(s)][m]["cumulative_excess_force"] for s in range(10)]
        f_dmg = [full_runs[str(s)][m]["cumulative_excess_force"] for s in range(10)]
        c_und = [ckpt_420[str(s)][m]["steady_underrun_steps"] for s in range(10)]
        f_und = [full_runs[str(s)][m]["steady_underrun_steps"] for s in range(10)]
        c_wall = [ckpt_420[str(s)][m]["e2e_wall_seconds"] for s in range(10)]
        f_wall = [full_runs[str(s)][m]["e2e_wall_seconds"] for s in range(10)]
        rec["full_run_vs_420s"][m] = dict(
            ckpt420_dmg=float(np.mean(c_dmg)), full_dmg=float(np.mean(f_dmg)),
            ckpt420_und=float(np.mean(c_und)), full_und=float(np.mean(f_und)),
            ckpt420_wall=float(np.mean(c_wall)), full_wall=float(np.mean(f_wall)),
        )
        print(f"420s {m:14s}: ckpt_obs Dmg={np.mean(c_dmg):.1f} Und={np.mean(c_und):.1f} Wall={np.mean(c_wall):.1f}s | "
              f"full_incl_trunc Dmg={np.mean(f_dmg):.1f} Und={np.mean(f_und):.1f} Wall={np.mean(f_wall):.1f}s")

    # Exact Clopper-Pearson 95% CIs for held-out splits
    cis = {}
    for label, k, n in [("unseen_states_14_2", 3, 4), ("unseen_tasks_14_2", 9, 12), ("pooled_14_2", 12, 16)]:
        ci = binomtest(k, n).proportion_ci(confidence_level=0.95, method="exact")
        cis[label] = dict(k=k, n=n, rate=k/n, ci95=[float(ci.low), float(ci.high)])
        print(f"CI {label}: {k}/{n} = {k/n:.3f}, 95% exact CI = [{ci.low:.3f}, {ci.high:.3f}]")
    rec["heldout_cis"] = cis
    return rec


def main():
    before = hash_inputs()
    print(f"Verified {len(before)} frozen input files before run.")
    config = yaml.safe_load((CPU_P0 / "p0_config.yaml").read_text(encoding="utf-8"))
    smol_arch, open_arch = read_architectures(config["profile"]["base_samples"])
    smol_env = Environment(SMOL_NAME, smol_arch, smol_arch.traces, 0.10)

    results = dict(
        audit_1_competing_risks=audit_1_competing_risks(smol_arch, open_arch, smol_env),
        audit_2_dro_and_emp_m1=audit_2_dro_sweep_and_matched_empirical_m1(smol_arch, smol_env, config),
        audit_3_matched_oos=audit_3_matched_data_oos_calibration(smol_arch, smol_env),
        audit_4_live_reconciliation=audit_4_live_420s_reconciliation(),
    )

    after = hash_inputs()
    assert before == after, "FROZEN INPUT MUTATION DETECTED!"
    results["frozen_sha256_verified"] = len(after)
    out_path = HERE / "r1_cpu_verification_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nALL CPU AUDITS COMPLETE. Saved to {out_path} ({len(after)} frozen hashes unchanged).")


if __name__ == "__main__":
    main()
