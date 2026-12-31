"""CPU-only Guard-threshold sensitivity on the frozen 64-trace OpenVLA-OFT 10Hz JIT-Causal ledger.

Evaluates the exact same SHA-256-verified ledger (`fastvla_jit10hz_traces.jsonl`) under an
architecture-calibrated L1-action-head kinematic guardrail (force <= 50 N, jerk <= 80 m/s^3,
steady underrun <= 15%) alongside the primary transferred Guard-3 (50 N, 55 m/s^3, 10%) reported
in `step6_3_jit10hz_report.md`. Zero GPU usage; zero modification of existing artifacts.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "step6_2_online_libero"))

import eval_step6_3_jit10hz_bo as base_eval  # noqa: E402
import eval_step6_2_bo as ref_replay  # noqa: E402
import step62d_bo as ref_bo  # noqa: E402
from fastvla_jit10hz_adapter import CONFIGS, FORCE_LIMIT, sha256_file, write_json  # noqa: E402


def replay_calibrated_trace(row: dict, early_abort: bool, jerk_limit: float = 80.0,
                            underrun_ratio_limit: float = 0.15, recovery_s: float = 1.5):
    """Exact counterfactual replay under (force<=50, jerk<=jerk_limit, underrun<=underrun_ratio_limit)."""
    forces = np.asarray(row["step_forces"], dtype=float)
    jerks = np.asarray(row["step_jerks"], dtype=float)
    wall = np.asarray(row["step_cum_wall_s"], dtype=float)
    und = np.asarray(row["step_is_underrun"], dtype=bool)
    n = len(forces)
    cold = int(row["cold_delay"])

    phys_abort_step = None
    for t in range(n):
        if forces[t] > FORCE_LIMIT or jerks[t] > jerk_limit:
            phys_abort_step = t + 1
            break

    # Online timing abort check using exact +5 pp headroom above final underrun limit (same as Guard-3 10% -> 15%)
    time_abort_step = None
    abort_ratio = underrun_ratio_limit + 0.05
    abort_steps = int(round(160 * underrun_ratio_limit))
    step = steady = 0
    lengths = [call["cycle_steps"] for call in row["calls"]] + [row["terminal_pre_steps"]]
    for cycle, length in enumerate(lengths, start=1):
        for _ in range(length):
            step += 1
            steady += int(und[step - 1])
            if cycle >= 2 and step < n:
                eff = max(1, step - cold)
                if steady > abort_steps or (cycle >= 3 and steady / eff > abort_ratio):
                    time_abort_step = step
                    break
        if time_abort_step is not None:
            break

    full_phys_ratio = max(float(forces.max()) / FORCE_LIMIT, float(jerks.max()) / jerk_limit)
    full_und_ratio = float(row["steady_underrun_ratio"])
    full_safe = (forces.max() <= FORCE_LIMIT) and (jerks.max() <= jerk_limit) and (full_und_ratio <= underrun_ratio_limit)
    full_reward = 1 if (full_safe and row["success"]) else 0

    if not early_abort or (phys_abort_step is None and time_abort_step is None):
        eff_steps = n
        abort = None
        censored = False
        phys_log = float(np.log(max(full_phys_ratio, 1e-6)))
        comb_ratio = max(full_phys_ratio, full_und_ratio / underrun_ratio_limit)
        comb_log = float(np.log(max(comb_ratio, 1e-6)))
        eff_wall = float(row["wall_seconds"])
        safe = full_safe
        reward = full_reward
        binary_phys = int(forces.max() <= FORCE_LIMIT and jerks.max() <= jerk_limit)
    else:
        if phys_abort_step is not None and (time_abort_step is None or phys_abort_step <= time_abort_step):
            eff_steps = phys_abort_step
            abort = "physical"
            censored = True
            trig_ratio = max(forces[eff_steps - 1] / FORCE_LIMIT, jerks[eff_steps - 1] / jerk_limit)
            phys_log = float(np.log(max(trig_ratio, 1.0 + 1e-6)))
            comb_log = phys_log
            binary_phys = 0
        else:
            eff_steps = time_abort_step
            abort = "timing"
            censored = True
            phys_log = None
            comb_log = 0.0
            binary_phys = None
        eff_wall = float(wall[eff_steps - 1]) + recovery_s
        safe = False
        reward = 0

    ex_force = float(np.sum(np.maximum(0.0, forces[:eff_steps] - FORCE_LIMIT)))
    ex_jerk = float(np.sum(np.maximum(0.0, jerks[:eff_steps] - jerk_limit)))
    return ref_replay.ReplayEpisode(
        safe=safe,
        reward=reward,
        wall=eff_wall,
        damage=ex_force,
        severe=int(np.max(forces[:eff_steps]) > 100.0),
        underrun=int(np.sum(und[cold:eff_steps])),
        steps=eff_steps,
        abort=abort,
        phys=phys_log,
        censored=censored,
        combined=comb_log,
        combined_censored=censored,
        survival=float(np.log(eff_steps / 160.0)) if abort is not None else 0.0,
        survival_censored=(abort is None),
        binary_phys=binary_phys,
        peak_force_obs=float(np.max(forces[:eff_steps])),
        peak_f_gt50=int(np.max(forces[:eff_steps]) > FORCE_LIMIT),
        cum_excess_jerk=ex_jerk,
    )


def main() -> None:
    trace_path = ROOT / "fastvla_jit10hz_traces.jsonl"
    profile_path = ROOT / "rho_latency_profiles_jit10hz.json"
    ledger, scenarios, profile, completion, distributions, m1 = base_eval.read_inputs()

    jerk_limit = 80.0
    und_limit = 0.15
    replay = {
        early: [
            [replay_calibrated_trace(ledger[(*pair, *cfg)], early, jerk_limit=jerk_limit, underrun_ratio_limit=und_limit)
             for pair in scenarios]
            for cfg in CONFIGS
        ]
        for early in (False, True)
    }

    # Check Guard counterfactual reduction
    full_eps = [r for cell in replay[False] for r in cell]
    guard_eps = [r for cell in replay[True] for r in cell]
    full_wall = sum(r.wall for r in full_eps)
    guard_wall = sum(r.wall for r in guard_eps)
    full_ej = sum(r.cum_excess_jerk for r in full_eps)
    guard_ej = sum(r.cum_excess_jerk for r in guard_eps)
    lost_ss = sum(f.reward > g.reward for f, g in zip(full_eps, guard_eps))
    print(f"Calibrated Guard (F<=50N, J<={jerk_limit}, U<={und_limit*100:.0f}%):")
    print(f"  Wall: {full_wall:.1f}s -> {guard_wall:.1f}s ({100*(1-guard_wall/full_wall):.1f}% saved)")
    print(f"  Excess jerk: {full_ej:.1f} -> {guard_ej:.1f} ({100*(1-guard_ej/full_ej):.1f}% saved), lost_ss={lost_ss}")

    safety = np.asarray([np.mean([r.safe for r in cell]) for cell in replay[False]])
    reward = np.asarray([np.mean([r.reward for r in cell]) for cell in replay[False]])

    # Patch timing safety limit to 0.15 inside base_eval for consistent M1 P_time!
    with patch.object(base_eval, "TIMING_SAFETY_LIMIT", und_limit):
        results, summaries, paired, _ = base_eval.run_bo(
            replay, scenarios, distributions, profile["profile_wall_seconds"], safety, reward
        )

    out_path = ROOT / "step6_3_jit10hz_sensitivity_j80.json"
    write_json(
        out_path,
        {
            "trace_sha256": sha256_file(trace_path),
            "profile_sha256": sha256_file(profile_path),
            "guard": {"force_limit": FORCE_LIMIT, "jerk_limit": jerk_limit, "underrun_ratio_limit": und_limit},
            "counterfactual": {
                "full_wall_s": full_wall, "guarded_wall_s": guard_wall,
                "wall_reduction_pct": 100.0 * (1.0 - guard_wall / full_wall),
                "full_excess_jerk": full_ej, "guarded_excess_jerk": guard_ej,
                "excess_jerk_reduction_pct": 100.0 * (1.0 - guard_ej / full_ej),
                "full_safe_successes": sum(r.reward for r in full_eps),
                "lost_safe_successes": lost_ss,
            },
            "cell_safety": {str(c): float(s) for c, s in zip(CONFIGS, safety)},
            "cell_safe_success": {str(c): float(r) for c, r in zip(CONFIGS, reward)},
            "summaries": summaries,
            "paired_wilcoxon_vs_tobit": paired,
        },
    )

    print("\n=== 300 s E2E (Calibrated L1-Jerk Guard: F<=50N, J<=80, U<=15%, 30 seeds) ===")
    s300 = summaries[300]
    p300 = paired[300]
    for m in (*base_eval.METHODS, base_eval.OVERSHOOT):
        r = s300[m]
        pw = p300.get(m, {})
        pf = pw.get("feasible_safe_success_75", {}).get("p_value") if pw else None
        pu = pw.get("underrun", {}).get("p_value") if pw else None
        pb = pw.get("brier", {}).get("p_value") if pw and pw.get("brier") else None
        br_str = f"{r['brier']['mean']:.4f}" if r.get("brier") else "  —   "
        pf_str = f"{pf:.4g}" if isinstance(pf, float) else "  —   "
        pu_str = f"{pu:.2e}" if isinstance(pu, float) else "   —    "
        pb_str = f"{pb:.2e}" if isinstance(pb, float) else "   —    "
        print(
            f"{m:24s} Feas75={r['feasible_safe_success_75']['mean']:.3f}±{r['feasible_safe_success_75']['se']:.3f} "
            f"SafeSucc={r['safe_success']['mean']:.3f} TrueSafe={r['true_safety']['mean']:.3f} "
            f"Und={r['underrun']['mean']:5.1f} Brier={br_str} | pF75={pf_str} pUnd={pu_str} pBr={pb_str}"
        )


if __name__ == "__main__":
    main()
