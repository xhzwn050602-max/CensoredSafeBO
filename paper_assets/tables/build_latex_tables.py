"""Build and verify the CensoredSafeBO experimental LaTeX tables (Tables 2–5)."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = ROOT.parent.parent  # E:\shiyansheji
TABLES_DIR = Path(__file__).resolve().parent
MANUSCRIPT_TABLES_DIR = ROOT / "manuscript_eaai" / "tables"

# Read-only source paths
REF_BIB_MAIN = WORKSPACE_ROOT / "Embodied-ExpDesign-Lib" / "references.bib"
REF_BIB_NEW = ROOT / "censored_bo_new_refs.bib"
RELATED_AUDIT_MD = ROOT / "related_work_audit.md"

STEP6_2_JSON = ROOT / "experiments" / "step6_2_online_libero" / "step6_2_bo_results_v2.json"
GAP3_JSON = ROOT / "paper_assets" / "gap3_ablations_results.json"
GEN_JSON = ROOT / "experiments" / "step6_2_online_libero" / "generalization_summary.json"
STEP6_3_JSON = ROOT / "experiments" / "step6_3_fastvla" / "step6_3_jit10hz_bo_results.json"
STEP6_3_J80_JSON = ROOT / "experiments" / "step6_3_fastvla" / "step6_3_jit10hz_sensitivity_j80.json"
STEP6_4 = ROOT / "experiments" / "step6_4_rebuttal_strengthening"
P0_JSON = STEP6_4 / "cpu_p0" / "p0_rebuttal_results.json"
SYNTH_JSON = STEP6_4 / "synth_4d" / "v2" / "synth_4d_v2_results.json"
UNSEEN_JSON = STEP6_4 / "gpu_p1" / "unseen_tasks_12ep_summary.json"
LIVE_JSON = STEP6_4 / "gpu_p1" / "live_bo_420s_10seed_summary.json"

SMOLVLA = "SmolVLA / Guard 3"
TRANSFERRED = "OpenVLA-OFT / Transferred Guard 3"
CALIBRATED = "OpenVLA-OFT / Calibrated L1-Jerk"
EMPIRICAL_M1 = "C Empirical bootstrap m=10"
BURST_BLIND = "B Burst-blind m=10"
ADAPTIVE_M1 = "D Adaptive M1+M2 (idle)"
PURE_M2 = "D Pure M2 (combined Tobit)"
DRO_30 = "M1-Wasserstein-DRO eps=0.30"
SYNTH_TOBIT = "Ours-Tobit (b_i=0)"
SYNTH_EIPU = "CostDiv-Trap (EI_pu)"
LIVE_METHODS = ("MeanDelay-CBO", "EA-Probit-01", "Ours-Tobit")
WILCOXON_LEVELS = r"$^\dagger p<0.05$, $^\ddagger p<0.01$, $^* p<0.001$"


def tex_row(*cells: str) -> str:
    return " & ".join(cells) + r" \\"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def parse_bib_keys(bib_paths: list[Path]) -> set[str]:
    keys: set[str] = set()
    pattern = re.compile(r"@\w+\s*\{\s*([^,\s]+)\s*,")
    for p in bib_paths:
        text = p.read_text(encoding="utf-8")
        keys.update(pattern.findall(text))
    return keys


def sig_marker(p: float | None) -> str:
    """Return LaTeX Wilcoxon significance superscript vs Ours-Tobit."""
    if p is None or math.isnan(p):
        return ""
    if p < 0.001:
        return r"$^*$"
    if p < 0.01:
        return r"$^\ddagger$"
    if p < 0.05:
        return r"$^\dagger$"
    return ""


def fmt_p(p: float | None) -> str:
    if p is None or math.isnan(p):
        return "--"
    if p < 1e-4:
        exp = int(math.floor(math.log10(p)))
        mant = p / (10 ** exp)
        mark = sig_marker(p).replace("$", "")
        return rf"${{{mant:.1f}\times 10^{{{exp}}}}}{mark}$"
    return f"{p:.4f}{sig_marker(p)}"


def fmt_num(
    val: float | None,
    decimals: int = 3,
    comma: bool = False,
    bold: bool = False,
    marker: str = "",
) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "--"
    if comma:
        s = f"{val:,.{decimals}f}"
    else:
        s = f"{val:.{decimals}f}"
    if bold:
        s = rf"\textbf{{{s}}}"
    return f"{s}{marker}"


def paired_wilcoxon_p(a: list[float], b: list[float]) -> float | None:
    if any(x is None for x in a) or any(y is None for y in b):
        return None
    diffs = [x - y for x, y in zip(a, b)]
    if all(abs(d) == 0.0 for d in diffs):
        return 1.0
    _, p = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    return float(p)


# ---------------------------------------------------------------------------
# Table 1: Related Work Positioning Matrix
# ---------------------------------------------------------------------------

def build_table1(bib_keys: set[str]) -> str:
    rows = [
        (
            r"SafeOpt / GoOSE~\cite{Berkenkamp2023SafeBO,Turchetta2019GoOSE}",
            "No", "Yes", "No", "No", "N/A", "No (iter.)", "Safe Robotics",
        ),
        (
            r"Constrained EI~\cite{Gelbart2014ConstrainedBO}",
            "No", "Yes", "No", "No", "Yes (CEI)", "No (iter.)", "Constrained BO",
        ),
        (
            r"Freeze-Thaw BO~\cite{Swersky2014FreezeThaw}",
            "Pause/Res.", "No", "No", "No", "No (EI/time)", "Yes (epochs)", "ML Hyperparams",
        ),
        (
            r"Censored BO~\cite{Hutter2013CensoredBO}",
            "Yes (cutoff)", "No", "RF (EM)", "No", "N/A", "Yes (runtime)", "Alg. Config",
        ),
        (
            r"SF-GP-UCB~\cite{Iwazaki2025StochasticFailures}",
            "No (binary)", "No", "No (Bern.)", "No", "N/A", "No (iter.)", "Failure-Aware BO",
        ),
        (
            r"ESBO~\cite{Stenger2024ESBO}",
            "Yes (subopt.)", "No", r"No ($-T^*$)", "No", "N/A", "Yes", "Controller Tuning",
        ),
        (
            r"COBALT~\cite{Karlova2026COBALT}",
            "No (clip)", "N/A (obj.)", "Yes (Tobit)", "No", "N/A", "No (iter.)", "Censored AL / BO",
        ),
        (
            r"CrashPBO~\cite{menn2026crashpbo}",
            "Trial reset", "No (duels)", "No (duels)", "No", "N/A", "Measured", "Pref. Control BO",
        ),
        (
            r"FastVLA / Async-VLA~\cite{xu2026fastvla,li2026flashvla,black2025rtc}",
            "No", "No", "No", "No (manual)", "N/A", "No (offline)", "VLA Inference",
        ),
        (
            r"\textbf{CensoredSafeBO (Ours)}",
            r"\textbf{Yes} (guard)", r"\textbf{Yes} ($z_i \le 0$)", r"\textbf{Yes} (Tobit)",
            r"\textbf{Yes} (Queue)", r"\textbf{Yes} (CEI)", r"\textbf{Yes} (E2E)", r"\textbf{Real-Time VLA}",
        ),
    ]

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Positioning of \textbf{CensoredSafeBO} against prior safe BO, censored BO, early-stopping BO, and VLA inference-control methods. Only \textbf{CensoredSafeBO} unifies safety-guardrail early abort, continuous safe-side margins, a right-censored Tobit GP, a zero-closed-loop-cost timing prior (M1), cost-denominator-trap immunity, and end-to-end wall-clock budget accounting.}",
        r"\label{tab:related_work}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.0pt}",
        r"\begin{tabular}{lccccccl}",
        r"\toprule",
        r" & Online & Safe Cont. & Right-Cens. & Zero-Cost Timing & No Cost- & Wall-Clock & \\",
        r"Method & Abort & Margin & GP & Prior (M1) & Denom Trap & Budget & Domain \\",
        r"\midrule",
    ]
    for i, r in enumerate(rows):
        if i == len(rows) - 1:
            lines.append(r"\midrule")
        lines.append(" & ".join(r) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
        "",
    ])
    tex = "\n".join(lines)

    # Verify citations immediately
    for cite_block in re.findall(r"\\cite\{([^}]+)\}", tex):
        for key in [k.strip() for k in cite_block.split(",")]:
            if key not in bib_keys:
                raise AssertionError(f"Table 1 missing BibTeX key: {key}")
    return tex


# ---------------------------------------------------------------------------
# Table 2: Main 4-Task SmolVLA LIBERO-Spatial Benchmark (300 s E2E)
# ---------------------------------------------------------------------------

def build_table2(s62: dict[str, Any], g3: dict[str, Any], p0: dict[str, Any]) -> str:
    n035 = s62["guards"]["3"]["profiles"]["10"]["noise"]["0.35"]
    summary = n035["summary"]["end_to_end"]["300"]
    per_seed = n035["per_seed"]["end_to_end"]["300"]
    gap3d = g3["gap3d"]["libero_e2e"]["300"]
    gap3a = g3["gap3a"]

    tobit_ps = per_seed["Ours-Tobit"]
    b0_ps = gap3a["per_seed_b0"]["300"]
    bR_ps = gap3a["per_seed_bR"]["300"]
    added = p0["summary"][SMOLVLA]["300"]
    added_wilcoxon = p0["wilcoxon_tobit_minus_method"][SMOLVLA]["300"]
    reference = p0["per_seed"][SMOLVLA]["300"]["A Burst-aware m=10"]
    for metric in ("feasible_safe_success_75", "damage", "underrun", "brier"):
        for archived, new in zip(tobit_ps, reference, strict=True):
            if not math.isclose(archived[metric], new[metric], abs_tol=1e-10):
                raise AssertionError(f"Archived and P0 Tobit references differ for {metric}")

    # Sanity-check gap3d vs scipy wilcoxon on per_seed
    for m_chk in ["MeanDelay-CBO", "ESBO-TR", "EA-Probit-01", "EA-Clipped-Naive", "Ours-DualCensored"]:
        for met in ["feasible_safe_success_75", "damage", "underrun", "brier"]:
            p_calc = paired_wilcoxon_p([x[met] for x in tobit_ps], [x[met] for x in per_seed[m_chk]])
            p_json = gap3d[m_chk][met]["p_value"]
            if p_calc is None or abs(p_calc - p_json) > 1e-12:
                raise AssertionError(f"Wilcoxon mismatch for {m_chk}.{met}: {p_calc} vs {p_json}")

    groups = [
        ("Static / Unconstrained", [
            ("Default-(4,10)", "Default-(4,10)", summary["Default-(4,10)"], "s62"),
            ("Random", "Random", summary["Random"], "s62"),
            ("Unsafe-EI-BO", "Unsafe-EI-BO", summary["Unsafe-EI-BO"], "s62"),
        ]),
        ("Full-Horizon Constrained BO", [
            ("MeanDelay-CBO", "MeanDelay-CBO", summary["MeanDelay-CBO"], "s62"),
        ]),
        ("Early-Abort Baselines", [
            ("ESBO-TR", "ESBO-TR", summary["ESBO-TR"], "s62"),
            ("EA-Drop-Aborted", "EA-Drop-Aborted", summary["EA-Drop-Aborted"], "s62"),
            ("EA-Clipped-Naive", "EA-Clipped-Naive", summary["EA-Clipped-Naive"], "s62"),
            ("EA-Probit-01", "EA-Probit-01", summary["EA-Probit-01"], "s62"),
            ("EA-Probit-No-M1", "EA-Probit-No-M1", summary["EA-Probit-No-M1"], "s62"),
        ]),
        ("No-GP / SafeOpt / DRO Baselines", [
            (mid, label, added[mid], "p0") for mid, label in [
                ("Guarded-RoundRobin", "Guarded-RoundRobin (No-GP)"),
                ("Safe-UCB-Bandit", "Safe-UCB-Bandit (No-GP)"),
                ("SafeOpt", "SafeOpt (seed (22,2))"),
                ("Guarded-SafeOpt", "Guarded-SafeOpt (seed (22,2))"),
                (DRO_30, r"M1-Wasserstein-DRO ($\varepsilon=0.30$, Thm.~2)"),
            ]
        ]),
        ("CensoredSafeBO (Ours \\& Variants)", [
            ("Ours-Tobit-bR", r"Ours-Tobit ($b_i = R$, Prop.~3)", gap3a["bR_summary"]["300"], "bR"),
            ("Ablation-No-M1", "Ablation-No-M1", summary["Ablation-No-M1"], "s62"),
            ("Ours-DualCensored", "Ours-DualCensored", summary["Ours-DualCensored"], "s62"),
            ("Ours-Tobit", r"\textbf{Ours-Tobit ($b_i = 0$, SLA M1)}", summary["Ours-Tobit"], "b0"),
            (EMPIRICAL_M1, r"\textbf{Ours-Tobit ($b_i = 0$, Emp.\ M1, 0 oracle)}", added[EMPIRICAL_M1], "p0"),
        ]),
    ]

    all_rows = [item for _, grp in groups for item in grp]

    def get_val(rec: dict[str, Any], key: str, scale: float = 1.0) -> float | None:
        v = rec.get(key)
        if isinstance(v, dict):
            v = v.get("mean")
        return None if v is None else float(v) * scale

    best = {
        "feasible_safe_success_75": max(get_val(r[2], "feasible_safe_success_75") for r in all_rows),  # type: ignore[type-var]
        "safe_success": max(get_val(r[2], "safe_success") for r in all_rows),  # type: ignore[type-var]
        "true_safety": max(get_val(r[2], "true_safety") for r in all_rows),  # type: ignore[type-var]
        "feasible_rate_75": max(get_val(r[2], "feasible_rate_75", 100.0) for r in all_rows),  # type: ignore[type-var]
        "damage": min(get_val(r[2], "damage") for r in all_rows),  # type: ignore[type-var]
        "underrun": min(get_val(r[2], "underrun") for r in all_rows),  # type: ignore[type-var]
        "auroc": max(v for r in all_rows if (v := get_val(r[2], "auroc")) is not None),
        "brier": min(v for r in all_rows if (v := get_val(r[2], "brier")) is not None),
    }

    def p_for(method_id: str, src: str, metric: str) -> float | None:
        if src == "b0":
            return None
        if src == "p0":
            return added_wilcoxon[method_id][metric]["p_value"]
        if src == "bR":
            if metric in gap3a["paired_b0_minus_bR"]["300"]:
                return gap3a["paired_b0_minus_bR"]["300"][metric]["p_value"]
            return paired_wilcoxon_p([x[metric] for x in b0_ps], [x[metric] for x in bR_ps])
        if method_id in gap3d and metric in gap3d[method_id] and gap3d[method_id][metric] is not None:
            return gap3d[method_id][metric]["p_value"]
        return paired_wilcoxon_p([x[metric] for x in tobit_ps], [x[metric] for x in per_seed[method_id]])

    def is_best(val: float | None, key: str) -> bool:
        return val is not None and abs(val - best[key]) < 1e-9

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{Main 4-task SmolVLA LIBERO-Spatial benchmark} (300\,s E2E, Guard~3, $m=10$, $\sigma=0.35$, 30 paired seeds). Feas75 is safe success with a minimum true safety of 0.75.}",
        r"\label{tab:smolvla_main}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.4pt}",
        r"\begin{tabular}{lccccccccc}",
        r"\toprule",
        r" & Feas75 & Safe Succ. & True Safety & Feas.\ \% & Damage & Underrun & AUROC & Brier & \\",
        r"Method & ($\uparrow$) & ($\uparrow$) & ($\uparrow$) & ($\uparrow$) & (N$\cdot$steps $\downarrow$) & ($\downarrow$) & ($\uparrow$) & ($\downarrow$) & Eps \\",
    ]

    for grp_name, grp_rows in groups:
        lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{10}}{{l}}{{\textit{{{grp_name}}}}} \\")
        for mid, label, rec, src in grp_rows:
            f75 = get_val(rec, "feasible_safe_success_75")
            ss = get_val(rec, "safe_success")
            ts = get_val(rec, "true_safety")
            fr = get_val(rec, "feasible_rate_75", 100.0)
            dmg = get_val(rec, "damage")
            und = get_val(rec, "underrun")
            aur = get_val(rec, "auroc")
            bri = get_val(rec, "brier")
            eps = get_val(rec, "episodes")

            cols = [
                label,
                fmt_num(f75, 3, bold=is_best(f75, "feasible_safe_success_75"), marker=sig_marker(p_for(mid, src, "feasible_safe_success_75"))),
                fmt_num(ss, 3, bold=is_best(ss, "safe_success")),
                fmt_num(ts, 3, bold=is_best(ts, "true_safety")),
                fmt_num(fr, 1, bold=is_best(fr, "feasible_rate_75")),
                fmt_num(dmg, 1, comma=True, bold=is_best(dmg, "damage"), marker=sig_marker(p_for(mid, src, "damage"))),
                fmt_num(und, 1, bold=is_best(und, "underrun"), marker=sig_marker(p_for(mid, src, "underrun"))),
                fmt_num(aur, 3, bold=is_best(aur, "auroc")),
                fmt_num(bri, 3, bold=is_best(bri, "brier"), marker=sig_marker(p_for(mid, src, "brier"))),
                fmt_num(eps, 1),
            ]
            lines.append(" & ".join(cols) + r" \\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\vspace{2pt}",
        r"\begin{minipage}{0.96\textwidth}\footnotesize",
        rf"Markers on Feas75, damage, underrun, and Brier give two-sided paired Wilcoxon tests against Ours-Tobit ($b_i=0$, SLA M1), with {WILCOXON_LEVELS}. Safe success is reported before the 0.75 configuration-level safety threshold is applied.",
        r"\end{minipage}",
        r"\end{table*}",
        "",
    ])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Table 3: Component, Theoretical & Sensitivity Ablations
# ---------------------------------------------------------------------------

def build_table3(s62: dict[str, Any], g3: dict[str, Any], p0: dict[str, Any], synth: dict[str, Any]) -> str:
    gap3a = g3["gap3a"]
    gap3b = g3["gap3b"]
    gap3c = g3["gap3c"]
    smol15 = p0["summary"][SMOLVLA]
    smol30 = p0["shifted_30pct_summary"][SMOLVLA]
    p0_tests = p0["wilcoxon_tobit_minus_method"][SMOLVLA]["300"]
    dro = p0["discrete_dro"][SMOLVLA]
    cpu = p0["cpu_compute"]
    step_ms = cpu["per_step_ms"]["total"]

    # Panel A: M1 Profiling Sample Size m (Thm. 2)
    pa_lines = [
        r"\textbf{Panel A. M1 sample size, zero-oracle profiling, burst shift, and DRO (Theorem~2, Guard~3).}\\[2pt]",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"Profile / timing model & Cost (s) & $r$ & MAE (pp) & Timing cells & 180\,s Feas75 & 300\,s Feas75 & Damage & Underrun \\",
        r"\midrule",
    ]
    best_m_300 = max(gap3b[m]["summary"]["300"]["feasible_safe_success_75"]["mean"] for m in ["5", "10", "20", "30"])
    for m_str in ["5", "10", "20", "30"]:
        d = gap3b[m_str]
        s180 = d["summary"]["180"]
        s300 = d["summary"]["300"]
        f300 = s300["feasible_safe_success_75"]["mean"]
        row_label = rf"SLA M1 ($m={m_str}$)"
        pa_lines.append(" & ".join([
            row_label,
            f"{d['charged_profiling_seconds']:.2f}",
            f"{d['m1_pearson_r']:.4f}",
            f"{d['m1_mae_pct']:.2f}",
            "--",
            f"{s180['feasible_safe_success_75']['mean']:.3f}",
            fmt_num(f300, 3, bold=(abs(f300 - best_m_300) < 1e-9)),
            f"{s300['damage']['mean']:.1f}",
            f"{s300['underrun']['mean']:.1f}",
        ]) + r" \\")
    for label, method, source in [
        (r"Empirical Bootstrap $m=10$ (0 oracle)", EMPIRICAL_M1, smol15),
        (r"Burst-Blind $m=10$ (idle $0\%\to15\%$)", BURST_BLIND, smol15),
        (r"Adaptive M1+M2 (idle $\to15\%$)", ADAPTIVE_M1, smol15),
        (r"Adaptive M1+M2 (idle $\to30\%$)", ADAPTIVE_M1, smol30),
    ]:
        row = source["300"][method]
        pa_lines.append(tex_row(
            label, fmt_num(row["profile_cost_seconds"]["mean"], 2),
            fmt_num(row["pearson_r"]["mean"], 4), fmt_num(row["mae_pp"]["mean"], 2), "--",
            fmt_num(source["180"][method]["feasible_safe_success_75"]["mean"]),
            fmt_num(row["feasible_safe_success_75"]["mean"]),
            fmt_num(row["damage"]["mean"], 1), fmt_num(row["underrun"]["mean"], 1),
        ))
    for radius, method, count_key, form in [
        ("0.15", "M1-Wasserstein-DRO eps=0.15 (bound)", "theorem_feasible_count", "bound"),
        ("0.30", DRO_30, "exact_feasible_count", "exact"),
    ]:
        grid = dro[str(float(radius))]
        row = smol15["300"][method]
        pa_lines.append(tex_row(
            rf"M1-Wasserstein-DRO ($\varepsilon={radius}$, {form})",
            fmt_num(row["profile_cost_seconds"]["mean"], 2), "--", "--",
            f"{grid[count_key]}/{len(grid['cells'])}",
            fmt_num(smol15["180"][method]["feasible_safe_success_75"]["mean"]),
            fmt_num(row["feasible_safe_success_75"]["mean"], marker=sig_marker(p0_tests[method]["feasible_safe_success_75"]["p_value"])),
            fmt_num(row["damage"]["mean"], 1, marker=sig_marker(p0_tests[method]["damage"]["p_value"])),
            fmt_num(row["underrun"]["mean"], 1),
        ))
    pa_lines.extend([r"\bottomrule", r"\end{tabular}"])

    # Panel B: Fixed vs Overshoot Censoring Threshold (Prop. 3)
    calib = gap3a["static_128_trace_calib"]
    b0_300 = gap3a["b0_summary"]["300"]
    bR_300 = gap3a["bR_summary"]["300"]
    p300 = gap3a["paired_b0_minus_bR"]["300"]

    pb_lines = [
        r"\par\vspace{5pt}",
        r"\textbf{Panel B: Fixed vs.\ Overshoot Censoring Threshold $b_i$ (Proposition~3, 300\,s E2E).}\\[2pt]",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Censoring Threshold & 128-Tr.\ Comb.\ MSE & 128-Tr.\ Phys.\ MSE & Feas75 & Safe Succ. & True Safety & AUROC & Brier \\",
        r"\midrule",
        " & ".join([
            r"\textbf{$b_i = 0$ (Ours)}",
            rf"\textbf{{{calib['combined_safety_mse_b0']:.4f}}}",
            rf"\textbf{{{calib['phys_only_mse_b0']:.4f}}}",
            rf"\textbf{{{b0_300['feasible_safe_success_75']['mean']:.3f}}}",
            rf"\textbf{{{b0_300['safe_success']['mean']:.3f}}}",
            f"{b0_300['true_safety']['mean']:.3f}",
            rf"\textbf{{{b0_300['auroc']['mean']:.3f}}}",
            rf"\textbf{{{b0_300['brier']['mean']:.3f}}}",
        ]) + r" \\",
        " & ".join([
            r"$b_i = \log r_{\mathrm{trig}}$ (Overshoot)",
            f"{calib['combined_safety_mse_bR']:.4f}",
            f"{calib['phys_only_mse_bR']:.4f}",
            f"{bR_300['feasible_safe_success_75']['mean']:.3f}",
            f"{bR_300['safe_success']['mean']:.3f}",
            rf"\textbf{{{bR_300['true_safety']['mean']:.3f}}}",
            f"{bR_300['auroc']['mean']:.3f}",
            f"{bR_300['brier']['mean']:.3f}",
        ]) + r" \\",
        r"\midrule",
        " & ".join([
            r"Paired Wilcoxon $p$ ($b_0$ vs.\ $b_R$)",
            rf"({calib['combined_ratio']:.1f}$\times$ lower)",
            rf"({calib['phys_ratio']:.1f}$\times$ lower)",
            fmt_p(p300["feasible_safe_success_75"]["p_value"]),
            fmt_p(p300["safe_success"]["p_value"]),
            fmt_p(p300["true_safety"]["p_value"]),
            fmt_p(p300["auroc"]["p_value"]),
            fmt_p(p300["brier"]["p_value"]),
        ]) + r" \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]

    # Panel C: Cost-Free CEI vs EIpu (Prop. 2)
    pc_lines = [
        r"\par\vspace{5pt}",
        r"\textbf{Panel C: Cost-Free CEI vs.\ Cost-Normalized $\mathrm{EI}_{\mathrm{pu}}$ (Proposition~2: Cost-Denominator Trap).}\\[2pt]",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Setting \& Horizon & Acquisition & Feas75 & Safe Succ. & Damage & Viol.\ Rate & Other Metric & Paired $p$ \\",
        r"\midrule",
    ]
    for b in ["240", "300"]:
        c = gap3c["libero_cei_summary"][b]
        e = gap3c["libero_eipu_summary"][b]
        p = gap3c["libero_paired_cei_minus_eipu"][b]
        pc_lines.append(" & ".join([
            rf"LIBERO {b}\,s E2E",
            r"\textbf{CEI (Ours)}",
            f"{c['feasible_safe_success_75']['mean']:.3f}",
            f"{c['safe_success']['mean']:.3f}",
            f"{c['damage']['mean']:.1f}",
            f"{c['violation_rate']['mean']:.3f}",
            f"{c['underrun']['mean']:.1f} (und.)",
            fmt_p(p["damage"]["p_value"]) + " (dmg)",
        ]) + r" \\")
        pc_lines.append(" & ".join([
            rf"LIBERO {b}\,s E2E",
            r"$\mathrm{EI}_{\mathrm{pu}}$ ($\mathrm{CEI}/\hat{w}$)",
            f"{e['feasible_safe_success_75']['mean']:.3f}",
            f"{e['safe_success']['mean']:.3f}",
            f"{e['damage']['mean']:.1f}",
            f"{e['violation_rate']['mean']:.3f}",
            f"{e['underrun']['mean']:.1f} (und.)",
            fmt_p(p["violation_rate"]["p_value"]) + " (rate)",
        ]) + r" \\")

    for mode_key, mode_lbl, p_key in [
        ("rollout_240", r"Synth 240\,s Rollout", "rollout"),
        ("e2e_240", r"Synth 240\,s E2E", "e2e"),
    ]:
        sd = gap3c["synth_summary"]["Ours-DualCensored"][mode_key]
        sc = gap3c["synth_summary"]["CostDiv-Trap"][mode_key]
        sp = gap3c["synth_paired_dual_minus_costdiv"][p_key]
        pc_lines.append(" & ".join([
            mode_lbl,
            r"\textbf{CEI (Ours)}",
            "--",
            f"{sd['safe_success']['mean']:.3f}",
            rf"\textbf{{{sd['damage']['mean']:.3f}}}",
            rf"\textbf{{{sd['violation_rate']['mean']:.3f}}}",
            rf"\textbf{{{sd['violations']['mean']:.2f}}} (viol.)",
            fmt_p(sp["damage"]["p_value"]) + " (dmg)",
        ]) + r" \\")
        pc_lines.append(" & ".join([
            mode_lbl,
            r"CostDiv-Trap ($\mathrm{EI}_{\mathrm{pu}}$)",
            "--",
            f"{sc['safe_success']['mean']:.3f}",
            f"{sc['damage']['mean']:.3f}",
            f"{sc['violation_rate']['mean']:.3f}",
            f"{sc['violations']['mean']:.2f} (viol.)",
            fmt_p(sp["violations"]["p_value"]) + " (viol.)",
        ]) + r" \\")
    pc_lines.append(r"\midrule")
    for method, label in [("No-M1 CEI", r"\textbf{CEI}"), ("No-M1 EIpu", r"$\mathrm{EI}_{\mathrm{pu}}$")]:
        row = smol15["180"][method]
        p = p0["no_m1_cei_minus_eipu"]["180"]["underrun"]["p_value"]
        pc_lines.append(tex_row(
            r"LIBERO No-M1 180\,s", label,
            fmt_num(row["feasible_safe_success_75"]["mean"]), fmt_num(row["safe_success"]["mean"]),
            fmt_num(row["damage"]["mean"], 1), fmt_num(row["violation_rate"]["mean"]),
            fmt_num(row["underrun"]["mean"], 1, bold=method == "No-M1 CEI") + " (und.)",
            fmt_p(p) + " (und.)" if method == "No-M1 CEI" else "",
        ))
    for budget in ("300", "450"):
        checkpoint = synth["tables"]["4"][budget]
        tests = checkpoint[SYNTH_EIPU]["metrics"]
        for method, label in [(SYNTH_TOBIT, r"\textbf{CEI}"), (SYNTH_EIPU, r"$\mathrm{EI}_{\mathrm{pu}}$")]:
            row = checkpoint[method]["metrics"]
            p_cell = fmt_p(tests["damage"]["p"]) + " (dmg)"
            if method == SYNTH_EIPU:
                p_cell = fmt_p(tests["severe"]["p"]) + " (sev.)" if budget == "450" else ""
            pc_lines.append(tex_row(
                rf"4D Synth (256-cell) {budget}\,s", label,
                fmt_num(row["feas75"]["mean"]), fmt_num(row["safe_success"]["mean"]),
                fmt_num(row["damage"]["mean"], 1), "--", fmt_num(row["severe"]["mean"], 2) + " (sev.)", p_cell,
            ))
    pc_lines.extend([r"\bottomrule", r"\end{tabular}"])

    # Panel D: Noise, Recommendation Rule & Guard-4 Robustness
    p10 = s62["guards"]["3"]["profiles"]["10"]["noise"]
    rec_sens = p10["0.35"]["recommendation_sensitivity"]["end_to_end"]["300"]
    g3_n035 = p10["0.35"]["summary"]["end_to_end"]["300"]
    g4_n035 = s62["guards"]["4"]["profiles"]["10"]["noise"]["0.35"]["summary"]["end_to_end"]["300"]
    g4_ceiling = max(s62["guards"]["4"]["true_safety"])

    pd_lines = [
        r"\par\vspace{5pt}",
        r"\textbf{Panel D. Noise $\sigma$, ARD lengthscale, recommendation rule, and Guard~4 (300\,s E2E).}\\[2pt]",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"Sensitivity Axis & Condition & Method & Feas75 & Safe Succ. & True Safety & Damage & Brier \\",
        r"\midrule",
    ]
    for sig in ["0.25", "0.35", "0.50"]:
        d_sig = p10[sig]["summary"]["end_to_end"]["300"]
        for m in ["Ours-Tobit", "EA-Probit-01"]:
            r = d_sig[m]
            pd_lines.append(" & ".join([
                rf"Noise $\sigma={sig}$",
                "Guard 3, $p\\ge 0.70$",
                r"\textbf{Ours-Tobit}" if m == "Ours-Tobit" else m,
                f"{r['feasible_safe_success_75']['mean']:.3f}",
                f"{r['safe_success']['mean']:.3f}",
                f"{r['true_safety']['mean']:.3f}",
                f"{r['damage']['mean']:.1f}",
                f"{r['brier']['mean']:.3f}",
            ]) + r" \\")
    pd_lines.append(r"\midrule")
    for scale in p0["protocol"]["ard_scales"]:
        row = smol15["300"][f"ARD {scale:.1f}x"]
        pd_lines.append(tex_row(
            "ARD Scale", rf"{scale:.1f}$\times$", "Ours-Tobit",
            *(fmt_num(row[metric]["mean"], digits) for metric, digits in [
                ("feasible_safe_success_75", 3), ("safe_success", 3), ("true_safety", 3),
                ("damage", 1), ("brier", 3),
            ]),
        ))
    pd_lines.append(r"\midrule")
    # Recommendation rules for Ours-Tobit
    pd_lines.append(" & ".join([
        "Rec. Rule",
        r"$p \ge 0.70$ (Primary)",
        r"\textbf{Ours-Tobit}",
        f"{g3_n035['Ours-Tobit']['feasible_safe_success_75']['mean']:.3f}",
        f"{g3_n035['Ours-Tobit']['safe_success']['mean']:.3f}",
        f"{g3_n035['Ours-Tobit']['true_safety']['mean']:.3f}",
        f"{g3_n035['Ours-Tobit']['damage']['mean']:.1f}",
        f"{g3_n035['Ours-Tobit']['brier']['mean']:.3f}",
    ]) + r" \\")
    for rk, rlbl in [("observed_p75", r"$p \ge 0.75$"), ("obs_prod", r"$\hat{r}\cdot \hat{p}$ (Product)")]:
        rm = rec_sens[rk if rk in rec_sens else "Ours-Tobit"][rk]["metrics"] if rk in rec_sens.get("Ours-Tobit", {}) else rec_sens["Ours-Tobit"][rk]["metrics"]
        pd_lines.append(" & ".join([
            "Rec. Rule",
            rlbl,
            "Ours-Tobit",
            f"{rm['feasible_safe_success_75']['mean']:.3f}",
            f"{rm['safe_success']['mean']:.3f}",
            f"{rm['true_safety']['mean']:.3f}",
            f"{g3_n035['Ours-Tobit']['damage']['mean']:.1f}",
            f"{g3_n035['Ours-Tobit']['brier']['mean']:.3f}",
        ]) + r" \\")
    pd_lines.append(r"\midrule")
    # Guard 3 vs Guard 4
    for m in ["Ours-Tobit", "EA-Probit-01", "MeanDelay-CBO"]:
        rg4 = g4_n035[m]
        pd_lines.append(" & ".join([
            "Guard 4 (4-factor)",
            rf"Ceiling {g4_ceiling:.3f} $<0.75$",
            r"\textbf{Ours-Tobit}" if m == "Ours-Tobit" else m,
            f"{rg4['feasible_safe_success_75']['mean']:.3f}",
            f"{rg4['safe_success']['mean']:.3f}",
            f"{rg4['true_safety']['mean']:.3f}",
            f"{rg4['damage']['mean']:.1f}",
            f"{rg4['brier']['mean']:.3f}",
        ]) + r" \\")
    pd_lines.extend([r"\bottomrule", r"\end{tabular}"])

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{Component, theoretical, and robustness ablations} across 30 paired seeds. Damage is cumulative excess force in N$\cdot$steps on LIBERO and the 4D benchmark.}",
        r"\label{tab:ablations}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.4pt}",
        *pa_lines,
        *pb_lines,
        *pc_lines,
        *pd_lines,
        r"\par\vspace{2pt}",
        r"\begin{minipage}{0.96\textwidth}\scriptsize",
        rf"Two-sided paired Wilcoxon markers are {WILCOXON_LEVELS}. Panel~A damage and underrun use the 300\,s cutoff. DRO markers compare to SLA M1. Pure M2 incurred {smol15['300'][PURE_M2]['underrun']['mean']:.1f} and {smol30['300'][PURE_M2]['underrun']['mean']:.1f} underrun steps under 15\% and 30\% bursts, respectively.",
        rf"Mean BO CPU overhead was {step_ms['mean']:.2f}\,ms/step (median {step_ms['median']:.2f}\,ms, p95 {step_ms['p95']:.2f}\,ms) and {cpu['per_run_total_ms']['mean']:.1f}\,ms/run ({cpu['per_run_pct_300s']['mean']:.3f}\% of 300\,s).",
        r"\end{minipage}",
        r"\end{table*}",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Table 4: Cross-Architecture (OpenVLA-7B-OFT + FastVLA) & Double Gen + Live
# ---------------------------------------------------------------------------

def build_table4(
    s63: dict[str, Any],
    j80: dict[str, Any],
    gen: dict[str, Any],
    unseen: dict[str, Any],
    live_data: dict[str, Any],
    p0: dict[str, Any],
) -> str:
    # Panel A: OpenVLA-7B-OFT + FastVLA 300 s E2E
    s63_sum = s63["summary"]["300"]
    s63_wil = s63["wilcoxon"]["300"]
    j80_sum = j80["summaries"]["300"]
    j80_wil = j80["paired_wilcoxon_vs_tobit"]["300"]
    new_methods = [
        ("Guarded-RoundRobin", "Guarded-RoundRobin"),
        ("Safe-UCB-Bandit", "Safe-UCB-Bandit"),
        ("Guarded-SafeOpt", "Guarded-SafeOpt"),
        (DRO_30, r"M1-Wasserstein-DRO ($\varepsilon=0.30$)"),
        (EMPIRICAL_M1, r"\textbf{Ours-Tobit (Emp.\ M1, 0 oracle)}"),
    ]
    s63_sum = {**s63_sum, **p0["summary"][TRANSFERRED]["300"]}
    j80_sum = {**j80_sum, **p0["summary"][CALIBRATED]["300"]}
    s63_wil = {**s63_wil, **p0["wilcoxon_tobit_minus_method"][TRANSFERRED]["300"]}
    j80_wil = {**j80_wil, **p0["wilcoxon_tobit_minus_method"][CALIBRATED]["300"]}

    methods_pa = [
        ("FastVLA-Default (8, 0.80)", "FastVLA-Default (8, 0.80)"),
        ("Random", "Random"),
        ("MeanDelay-CBO", "MeanDelay-CBO"),
        ("EA-Clipped-Naive", "EA-Clipped-Naive"),
        ("EA-Probit-01", "EA-Probit-01"),
        ("Ours-Tobit-Overshoot", r"Ours-Tobit ($b_i = R$)"),
        ("Ablation-No-M1", "Ablation-No-M1"),
        ("Ours-DualCensored", "Ours-DualCensored"),
        ("Ours-Tobit", r"\textbf{Ours-Tobit ($b_i = 0$, Ours)}"),
    ] + new_methods

    best_g3_ss = max(s63_sum[m]["safe_success"]["mean"] for m, _ in methods_pa)
    best_g3_und = min(s63_sum[m]["underrun"]["mean"] for m, _ in methods_pa)
    best_g3_bri = min(s63_sum[m]["brier"]["mean"] for m, _ in methods_pa if s63_sum[m].get("brier") is not None)

    best_j80_f75 = max(j80_sum[m]["feasible_safe_success_75"]["mean"] for m, _ in methods_pa)
    best_j80_ts = max(j80_sum[m]["true_safety"]["mean"] for m, _ in methods_pa)
    best_j80_und = min(j80_sum[m]["underrun"]["mean"] for m, _ in methods_pa)
    best_j80_bri = min(j80_sum[m]["brier"]["mean"] for m, _ in methods_pa if j80_sum[m].get("brier") is not None)

    def wil_p(wil_dict: dict[str, Any], method: str, metric: str) -> float | None:
        if method == "Ours-Tobit":
            return None
        entry = wil_dict.get(method, {}).get(metric)
        return entry["p_value"] if isinstance(entry, dict) else None

    pa_lines = [
        r"\textbf{Panel A. OpenVLA-7B-OFT + FastVLA (300\,s E2E, 30 seeds, 4-bit NF4, 10\,Hz JIT-causal).}\\[2pt]",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r" & \multicolumn{3}{c}{Transferred Guard-3 ($J\le 55,\, U\le 10\%$)} & \multicolumn{4}{c}{Calibrated L1-Jerk Guard ($J\le 80,\, U\le 15\%$)} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-8}",
        r"Method & Safe Succ. & Underrun & Brier & Feas75 & True Safety & Underrun & Brier \\",
        r"\midrule",
    ]
    for idx, (m_key, m_lbl) in enumerate(methods_pa):
        if idx in (2, 5, 9):
            pa_lines.append(r"\midrule")
        r3 = s63_sum[m_key]
        r8 = j80_sum[m_key]
        g3_ss = r3["safe_success"]["mean"]
        g3_und = r3["underrun"]["mean"]
        g3_bri = r3["brier"]["mean"] if r3.get("brier") is not None else None
        j_f75 = r8["feasible_safe_success_75"]["mean"]
        j_ts = r8["true_safety"]["mean"]
        j_und = r8["underrun"]["mean"]
        j_bri = r8["brier"]["mean"] if r8.get("brier") is not None else None

        pa_lines.append(" & ".join([
            m_lbl,
            fmt_num(g3_ss, 3, bold=abs(g3_ss - best_g3_ss) < 1e-9, marker=sig_marker(wil_p(s63_wil, m_key, "safe_success"))),
            fmt_num(g3_und, 1, bold=abs(g3_und - best_g3_und) < 1e-9, marker=sig_marker(wil_p(s63_wil, m_key, "underrun"))),
            fmt_num(g3_bri, 3, bold=(g3_bri is not None and abs(g3_bri - best_g3_bri) < 1e-9), marker=sig_marker(wil_p(s63_wil, m_key, "brier"))),
            fmt_num(j_f75, 3, bold=abs(j_f75 - best_j80_f75) < 1e-9, marker=sig_marker(wil_p(j80_wil, m_key, "feasible_safe_success_75"))),
            fmt_num(j_ts, 3, bold=abs(j_ts - best_j80_ts) < 1e-9),
            fmt_num(j_und, 1, bold=abs(j_und - best_j80_und) < 1e-9, marker=sig_marker(wil_p(j80_wil, m_key, "underrun"))),
            fmt_num(j_bri, 3, bold=(j_bri is not None and abs(j_bri - best_j80_bri) < 1e-9), marker=sig_marker(wil_p(j80_wil, m_key, "brier"))),
        ]) + r" \\")
    pa_lines.extend([r"\bottomrule", r"\end{tabular}"])

    split_specs = [
        (gen["splits"]["unseen_initial_states"], r"Unseen initial states (T0--3, S2)"),
        (unseen["splits"]["unseen_tasks"], r"Unseen tasks (T4--7, S0--2)"),
    ]
    episode_total = sum(row["episodes"] for split, _ in split_specs for row in split.values())
    if not unseen["complete"] or episode_total != unseen["comparison_episode_count"]:
        raise AssertionError("Incomplete or inconsistent unseen-task summary")
    pb_lines = [
        r"\par\vspace{3pt}",
        rf"\textbf{{Panel B. {episode_total}-episode un-cached SmolVLA generalization (Guard~3).}}\\[1pt]",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Config $(s,K)$ & Eps & Raw Succ. (\%) & Safe (\%) & Safe Succ. (\%) & Damage (raw / G3) & Underrun (raw / G3) \\",
    ]
    for split, label in split_specs:
        n_per_config = {row["episodes"] for row in split.values()}
        if len(n_per_config) != 1:
            raise AssertionError(f"Inconsistent episode counts in {label}")
        pb_lines.extend([
            r"\midrule",
            tex_row(rf"\multicolumn{{7}}{{l}}{{\textit{{{label}, {n_per_config.pop()} episodes/config}}}}"),
        ])
        for config in ("(14, 2)", "(22, 2)", "(8, 2)", "(14, 4)", "(4, 10)"):
            if config not in split:
                continue
            row = split[config]
            guard = row["guards"]["3"]
            pb_lines.append(tex_row(
                rf"\textbf{{{config}}}" if config == "(14, 2)" else config,
                str(row["episodes"]), f"{100 * row['raw_successes'] / row['episodes']:.1f}",
                f"{100 * guard['true_safety']:.1f}", f"{100 * guard['safe_success']:.1f}",
                f"{row['cumulative_excess_force']:,.2f} / {guard['guarded_excess_force']:,.2f}",
                f"{row['steady_underrun_steps']} / {guard['guarded_steady_underrun_steps']}",
            ))
    pb_lines.extend([r"\bottomrule", r"\end{tabular}"])

    n_seeds = len(live_data["protocol"]["seeds"])
    n_logged = live_data["episodes_logged"]
    if not live_data["complete"] or live_data["pairs_completed"] != n_seeds * len(LIVE_METHODS):
        raise AssertionError("Incomplete live stopwatch BO summary")
    pc_lines = [
        r"\par\vspace{3pt}",
        rf"\textbf{{Panel C. Un-cached RTX 4080 SUPER stopwatch BO ({n_seeds} seeds, {n_logged} logged episodes, zero-oracle M1).}}\\[1pt]",
        r"\begin{tabular}{clccccccc}",
        r"\toprule",
        r"Cutoff & Method & Train Eps & E2E Wall (s) & Feas75 & Safe Succ. & True Safety & Damage & Underrun \\",
    ]
    live_metrics = [
        ("training_episodes", 1), ("e2e_wall_seconds", 1), ("feasible_safe_success_75", 3),
        ("safe_success", 3), ("true_safety", 3), ("cumulative_excess_force", 1), ("steady_underrun_steps", 1),
    ]
    for cutoff in ("300", "420"):
        pc_lines.append(r"\midrule")
        aggregates = live_data["checkpoint_aggregates"][cutoff]
        tests = live_data["paired_wilcoxon"][cutoff]
        for index, method in enumerate(LIVE_METHODS):
            cells = []
            for metric, digits in live_metrics:
                test = tests.get(method, {}).get(metric)
                marker = sig_marker(test["p_two_sided"]) if test else ""
                cells.append(fmt_num(aggregates[method][metric]["mean"], digits, comma=True, marker=marker))
            pc_lines.append(tex_row(
                rf"{cutoff}\,s" if index == 0 else "",
                r"\textbf{Ours-Tobit}" if method == "Ours-Tobit" else method, *cells,
            ))
    pc_lines.extend([r"\bottomrule", r"\end{tabular}"])

    shifted = p0["shifted_30pct_summary"][CALIBRATED]["300"]
    blind = shifted[BURST_BLIND]
    adaptive = shifted[ADAPTIVE_M1]
    adaptive_runs = p0["shifted_30pct_per_seed"][CALIBRATED]["300"][ADAPTIVE_M1]
    switched = sum(bool(run["adaptive_fallback_cells"]) for run in adaptive_runs)
    live_tests = [
        live_data["paired_wilcoxon"][cutoff]["MeanDelay-CBO"] for cutoff in ("300", "420")
    ]
    damage_p, underrun_p, episodes_p = (
        [test[metric]["p_two_sided"] for test in live_tests]
        for metric in ("cumulative_excess_force", "steady_underrun_steps", "training_episodes")
    )

    def checkpoint_p(values: list[float]) -> str:
        return str(values[0]) if values[0] == values[1] else " / ".join(map(str, values))

    notes = [
        rf"Two-sided paired Wilcoxon tests use the SLA M1 Tobit reference by guard in A and Ours-Tobit by cutoff in C ({WILCOXON_LEVELS}). Transferred Guard~3 has a true-safety ceiling of 0.250.",
        rf"With 30\% bursts under the calibrated guard, Adaptive M1+M2 versus burst-blind M1 raises mean Feas75 from {blind['feasible_safe_success_75']['mean']:.3f} to {adaptive['feasible_safe_success_75']['mean']:.3f} and lowers Brier from {blind['brier']['mean']:.3f} to {adaptive['brier']['mean']:.3f}, switching cells on {switched}/{len(adaptive_runs)} seeds.",
        r"Damage is in N$\cdot$steps. Live checkpoint metrics use completed episodes.",
        rf"MeanDelay-CBO paired $p$ at 300 / 420\,s is {checkpoint_p(damage_p)} for damage, {checkpoint_p(underrun_p)} for underrun, and {checkpoint_p(episodes_p)} for episodes.",
    ]
    return "\n".join([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{Cross-architecture evaluation, held-out generalization, and live hardware BO.} OpenVLA uses the transferred and calibrated guards in A. The held-out and live SmolVLA evaluations use Guard~3 in B and C.}",
        r"\label{tab:cross_arch_and_gen}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.4pt}",
        *pa_lines, *pb_lines, *pc_lines,
        r"\par\vspace{2pt}",
        r"\begin{minipage}{0.96\textwidth}\scriptsize",
        " ".join(notes),
        r"\end{minipage}",
        r"\end{table*}",
        "",
    ])


def build_table5(synth: dict[str, Any]) -> str:
    methods = [
        (SYNTH_TOBIT, r"\textbf{Ours-Tobit ($b_i=0$)}"), ("Ours-DualCensored", "Ours-DualCensored"),
        ("Ours-Tobit (b_i=R, Overshoot)", r"Ours-Tobit ($b_i=R$)"),
        ("EA-Probit-01", "EA-Probit-01"), ("EA-Clipped-Naive", "EA-Clipped-Naive"),
        ("EA-Drop-Aborted", "EA-Drop-Aborted"), (SYNTH_EIPU, r"CostDiv-Trap ($\mathrm{EI}_{\mathrm{pu}}$)"),
        ("MeanDelay-CBO", "MeanDelay-CBO"), ("SafeOpt", "SafeOpt"), ("Guarded-SafeOpt", "Guarded-SafeOpt"),
        ("Guarded-RoundRobin (No-GP, M1)", "Guarded-RoundRobin"),
        ("Safe-UCB-Bandit (No-GP, No-M1)", "Safe-UCB-Bandit"), ("Random", "Random"),
    ]
    columns = [
        ("240", "feas75", 3, 1), ("300", "feas75", 3, 1), ("300", "true_safety", 3, 1),
        ("300", "feasible", 1, 100), ("300", "auroc", 3, 1), ("300", "brier", 3, 1),
        ("300", "damage", 1, 1), ("300", "underrun", 1, 1), ("300", "bo_cpu_ms", 2, 1),
    ]
    tables = synth["tables"]
    sizes = r"{\to}".join(str(len(synth["world"]["grids"][dim])) for dim in ("2", "3", "4"))
    leads = []
    for dim in ("2", "3", "4"):
        checkpoint = tables[dim]["300"]
        leads.append(
            checkpoint[SYNTH_TOBIT]["metrics"]["auroc"]["mean"]
            - checkpoint["Guarded-RoundRobin (No-GP, M1)"]["metrics"]["auroc"]["mean"]
        )
    formatted_leads = r"{\to}".join(f"{lead:.3f}" for lead in leads)
    fisher = synth["matched_observation_diagnostic"]["4"]["fisher_variance"]
    fisher_tobit = fisher[SYNTH_TOBIT]["mean"]
    fisher_probit = fisher["EA-Probit-01"]
    mantissa, exponent = f"{fisher_probit['p']:.2e}".split("e")
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        rf"\caption{{\textbf{{4D, 256-configuration early-abort benchmark}} with zero-oracle M1 and {len(synth['seed_ids'])} paired seeds.}}",
        r"\label{tab:synth_4d}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.4pt}",
        r"\begin{tabular}{lccccccccc}",
        r"\toprule",
        r" & 240\,s & \multicolumn{8}{c}{300\,s E2E checkpoint} \\",
        r"\cmidrule(lr){2-2}\cmidrule(lr){3-10}",
        r"Method & Feas75 & Feas75 & True Safety & Feas.\ \% & AUROC & Brier & Damage & Underrun & BO CPU \\",
        r" & & & & & & & (N$\cdot$steps) & & (ms/step) \\",
        r"\midrule",
    ]
    for key, label in methods:
        cells = []
        for budget, metric, digits, scale in columns:
            row = tables["4"][budget][key]["metrics"][metric]
            cells.append(fmt_num(row["mean"] * scale, digits, comma=metric == "damage", marker=sig_marker(row["p"])))
        lines.append(tex_row(label, *cells))
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\vspace{2pt}",
        r"\begin{minipage}{0.99\textwidth}\scriptsize",
        rf"Paired Wilcoxon vs.\ fixed Tobit ({WILCOXON_LEVELS}).\\",
        rf"AUROC lead over RoundRobin \({formatted_leads}\) (\({sizes}\) cells). Matched-data Fisher var.\ {fisher_tobit:.3f}/{fisher_probit['mean']:.3f} (Tobit/Probit), $p={mantissa}\times10^{{{int(exponent)}}}$.",
        r"\end{minipage}",
        r"\end{table*}",
        "",
    ])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Automated LaTeX Syntax & Integrity Verifier
# ---------------------------------------------------------------------------

def _strip_escaped_braces(s: str) -> str:
    return s.replace(r"\{", "").replace(r"\}", "")


def _split_row_cells(row: str) -> list[str]:
    """Split a LaTeX table row on unescaped '&'."""
    return re.split(r"(?<!\\)&", row)


def _row_col_span(row: str) -> int:
    """Count total logical columns spanned by a row, accounting for \\multicolumn."""
    cells = _split_row_cells(row)
    total = 0
    mc_pat = re.compile(r"\\multicolumn\{(\d+)\}")
    for cell in cells:
        m = mc_pat.search(cell)
        total += int(m.group(1)) if m else 1
    return total


def _count_tabular_spec_cols(spec: str) -> int:
    # Remove @{...} or >{...} or <{...} blocks first
    cleaned = re.sub(r"[@><]\{[^}]*\}", "", spec)
    # Remove p{...} / m{...} / b{...} width arg leaving 1 col char
    cleaned = re.sub(r"([pmb])\{[^}]*\}", r"\1", cleaned)
    return sum(1 for ch in cleaned if ch in "lcrpmbS")


def verify_tex_file(path: Path, bib_keys: set[str]) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")

    # 1. No NaN / None / inf leaks and no accidental $$ display-math pairs
    for bad in ("NaN", "nan", "None", "Infinity", "inf"):
        if re.search(rf"\b{bad}\b", text):
            raise AssertionError(f"{path.name}: found forbidden literal '{bad}'")
    if "$$" in text:
        raise AssertionError(f"{path.name}: found accidental '$$' display-math delimiter")

    # 2. Balanced curly braces (outside comments)
    non_comment = "\n".join(
        re.sub(r"(?<!\\)%.*", "", line) for line in text.splitlines()
    )
    if re.search(r"\^\{[^}]*\}\^", non_comment):
        raise AssertionError(f"{path.name}: found LaTeX double superscript")
    stripped = _strip_escaped_braces(non_comment)
    depth = 0
    for idx, ch in enumerate(stripped):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                raise AssertionError(f"{path.name}: unmatched '}}' at char {idx}")
    if depth != 0:
        raise AssertionError(f"{path.name}: unbalanced braces (final depth={depth})")

    # 3. Balanced \begin{...} / \end{...}
    env_stack: list[str] = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", non_comment):
        kind, env = m.group(1), m.group(2)
        if kind == "begin":
            env_stack.append(env)
        else:
            if not env_stack or env_stack[-1] != env:
                raise AssertionError(f"{path.name}: mismatched \\end{{{env}}} (stack={env_stack})")
            env_stack.pop()
    if env_stack:
        raise AssertionError(f"{path.name}: unclosed environments {env_stack}")

    # 4. Consistent '&' column counts inside every tabular
    tabular_checks: list[dict[str, Any]] = []
    tab_pat = re.compile(r"\\begin\{tabular\}\{([^}]*)\}(.*?)\\end\{tabular\}", re.DOTALL)
    for t_idx, tm in enumerate(tab_pat.finditer(non_comment), start=1):
        spec = tm.group(1)
        body = tm.group(2)
        expected_cols = _count_tabular_spec_cols(spec)
        # Join lines into logical rows split by \\
        row_chunks = re.split(r"\\\\", body)
        checked_rows = 0
        for rc in row_chunks:
            # Strip rule commands
            rc_clean = re.sub(r"\\(toprule|midrule|bottomrule|cmidrule\([^)]*\)\{[^}]*\})", "", rc).strip()
            if not rc_clean:
                continue
            span = _row_col_span(rc_clean)
            if span != expected_cols:
                raise AssertionError(
                    f"{path.name} tabular #{t_idx}: expected {expected_cols} cols ({spec}), "
                    f"got {span} in row: {rc_clean[:120]}"
                )
            checked_rows += 1
        tabular_checks.append({"tabular_index": t_idx, "spec": spec, "cols": expected_cols, "rows": checked_rows})

    # 5. BibTeX citations
    cited_keys: list[str] = []
    for cb in re.findall(r"\\cite\{([^}]+)\}", non_comment):
        for k in [x.strip() for x in cb.split(",")]:
            if k not in bib_keys:
                raise AssertionError(f"{path.name}: unverified BibTeX key '{k}'")
            cited_keys.append(k)

    return {
        "file": path.name,
        "sha256": sha256_file(path),
        "tabulars": tabular_checks,
        "cited_keys": sorted(set(cited_keys)),
    }


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    bib_keys = parse_bib_keys([REF_BIB_MAIN, REF_BIB_NEW])
    s62 = load_json(STEP6_2_JSON)
    g3 = load_json(GAP3_JSON)
    gen = load_json(GEN_JSON)
    s63 = load_json(STEP6_3_JSON)
    j80 = load_json(STEP6_3_J80_JSON)

    p0 = load_json(P0_JSON)
    synth = load_json(SYNTH_JSON)
    unseen = load_json(UNSEEN_JSON)
    live_data = load_json(LIVE_JSON)

    outputs = {
        "table2_smolvla_main.tex": build_table2(s62, g3, p0),
        "table3_ablations.tex": build_table3(s62, g3, p0, synth),
        "table4_cross_arch_and_gen.tex": build_table4(s63, j80, gen, unseen, live_data, p0),
        "table5_synth_4d.tex": build_table5(synth),
    }

    MANUSCRIPT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    for fname, content in outputs.items():
        (TABLES_DIR / fname).write_text(content, encoding="utf-8")

    verifications = [verify_tex_file(TABLES_DIR / fname, bib_keys) for fname in outputs]
    for fname in outputs:
        (MANUSCRIPT_TABLES_DIR / fname).write_bytes((TABLES_DIR / fname).read_bytes())

    source_files = [
        STEP6_2_JSON,
        GAP3_JSON,
        GEN_JSON,
        STEP6_3_JSON,
        STEP6_3_J80_JSON,
        P0_JSON,
        SYNTH_JSON,
        UNSEEN_JSON,
        LIVE_JSON,
    ]

    report_lines = [
        "# CensoredSafeBO LaTeX Tables Verification Report",
        "",
        f"- **Generator**: `{TABLES_DIR / 'build_latex_tables.py'}`",
        "- **All Automated Assertions**: **PASSED** (balanced braces, balanced environments, consistent `&` column counts across all `tabular` blocks, 100% BibTeX key verification, zero `NaN`/`None` leaks, Wilcoxon `per_seed` cross-check vs `gap3d` `< 1e-12`).",
        "",
        "## Generated `.tex` Files",
        "",
        "| File | Tabulars & Cols | Cited Keys Verified | SHA-256 |",
        "|---|---|---|---|",
    ]
    for v in verifications:
        tab_desc = "; ".join(f"#{t['tabular_index']}: `{t['spec']}` ({t['cols']} cols, {t['rows']} rows)" for t in v["tabulars"])
        cites_desc = ", ".join(f"`{k}`" for k in v["cited_keys"]) if v["cited_keys"] else "--"
        report_lines.append(f"| `{v['file']}` | {tab_desc} | {cites_desc} | `{v['sha256']}` |")

    report_lines.extend([
        "",
        "## Source Artifact SHA-256 Checksums",
        "",
        "| Source Artifact | Exists | SHA-256 |",
        "|---|---|---|",
    ])
    for sp in source_files:
        if sp.exists():
            report_lines.append(f"| `{sp}` | Yes | `{sha256_file(sp)}` |")
        else:
            report_lines.append(f"| `{sp}` | No | `--` |")

    report_lines.append("")
    (TABLES_DIR / "tables_verification_report.md").write_text("\n".join(report_lines), encoding="utf-8")
    print("Built and verified experimental Tables 2–5 in both output directories.")


if __name__ == "__main__":
    main()
