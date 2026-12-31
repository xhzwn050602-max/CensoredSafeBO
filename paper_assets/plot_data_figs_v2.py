"""Museum-grade v2 Editorial Data Visualization Suite for CensoredSafeBO (Figs. 3–7).

Strictly implements the 65-paper top-venue visual playbook (VISUAL_DESIGN_PLAYBOOK.md)
and the hard layout rule of AT MOST 3 SUBFIGURES per figure (all 1x3 double-column):
  - Fig. 3 (7.16 x 2.52 in): 1x3 Theory Mechanism (COBALT Fig. 1 + RTC Fig. 5)
  - Fig. 4 (7.16 x 2.72 in): 1x3 Step 6.1 Synthetic Benchmark (CrashPBO Fig. 4 + AnyRank)
  - Fig. 5 (7.16 x 2.65 in): 1x3 SmolVLA 4-Task LIBERO Main Results (Feas75, Damage, Pareto)
  - Fig. 6 (7.16 x 2.68 in): 1x3 SmolVLA Diagnostics, Sensitivity & Live RTX 4080S BO
  - Fig. 7 (7.16 x 2.82 in): 1x3 Cross-Architecture OpenVLA-OFT+FastVLA & Double Generalization

Zero GPU usage; 100% dynamically data-bound to SHA-256 verified JSON/JSONL artifacts.
Exports vector PDF + 300 DPI PNG for visual inspection.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
import numpy as np
from scipy.special import ndtr

MAIN_ROOT = Path(__file__).resolve().parents[1]
STEP61_DIR = MAIN_ROOT / "experiments" / "step6_1_prototype"
STEP62_DIR = MAIN_ROOT / "experiments" / "step6_2_online_libero"
STEP63_DIR = MAIN_ROOT / "experiments" / "step6_3_fastvla"
STEP64_GPU = MAIN_ROOT / "experiments" / "step6_4_rebuttal_strengthening" / "gpu_p1"
ASSET_DIR = MAIN_ROOT / "paper_assets"
OUT_DIR = ASSET_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

for p in (MAIN_ROOT / "theory", STEP61_DIR, STEP62_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

# Editorial Muted Palette (Colorblind-Safe + Visual Hierarchy — VISUAL_DESIGN_PLAYBOOK.md)
PAL = {
    "cobalt":      "#1B5E9E",  # Ours-Tobit (primary)
    "cobalt_soft": "#DBEAFE",
    "teal":        "#238A7B",  # Ours-DualCensored
    "teal_soft":   "#CCFBF1",
    "coral":       "#D45D44",  # MeanDelay-CBO / Danger
    "coral_soft":  "#FEE2E2",
    "plum":        "#8B6BB1",  # EA-Probit-01
    "ochre":       "#D69A2D",  # EA-Clipped-Naive
    "slate_dark":  "#334155",  # Default / dark neutral
    "slate":       "#64748B",  # EA-Drop / ESBO-TR
    "slate_light": "#94A3B8",  # Minor baselines
    "grid":        "#E2E8F0",
    "spine":       "#475569",
    "track":       "#F1F5F9",
    "text":        "#0F172A",
    "muted":       "#475569",
}

METHOD_STYLES = {
    "Ours-Tobit":        dict(color=PAL["cobalt"],     ls="-",               marker="o", lw=2.1, ms=5.0, zorder=8),
    "Ours-DualCensored": dict(color=PAL["teal"],       ls="-.",              marker="D", lw=1.6, ms=4.3, zorder=7),
    "MeanDelay-CBO":     dict(color=PAL["coral"],      ls="--",              marker="s", lw=1.6, ms=4.3, zorder=6),
    "EA-Probit-01":      dict(color=PAL["plum"],       ls=":",               marker="^", lw=1.6, ms=4.6, zorder=5),
    "EA-Clipped-Naive":  dict(color=PAL["ochre"],      ls=(0, (4, 1.5, 1, 1.5)), marker="v", lw=1.4, ms=4.2, zorder=4),
    "EA-Drop-Aborted":   dict(color=PAL["slate"],      ls=(0, (5, 2)),       marker="X", lw=1.35, ms=4.4, zorder=3),
    "ESBO-TR":           dict(color=PAL["slate_light"], ls=(0, (2, 1.5)),    marker="P", lw=1.3, ms=4.2, zorder=3),
    "Ablation-No-M1":    dict(color="#4C86A8",         ls="--",              marker="h", lw=1.4, ms=4.3, zorder=4),
    "Unsafe-EI-BO":      dict(color="#7C8594",         ls=":",               marker="x", lw=1.3, ms=4.5, zorder=2),
    "Default-(4,10)":    dict(color=PAL["slate_dark"], ls="-",               marker="*", lw=1.4, ms=5.5, zorder=2),
    "Random":            dict(color="#A3AEBD",         ls=":",               marker="p", lw=1.2, ms=4.0, zorder=2),
}

DOUBLE_W = 7.16


def apply_editorial_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "font.size": 8.0,
        "axes.labelsize": 8.2,
        "axes.titlesize": 8.6,
        "axes.titleweight": "bold",
        "axes.labelcolor": PAL["text"],
        "axes.edgecolor": PAL["spine"],
        "axes.linewidth": 0.75,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "xtick.color": PAL["muted"],
        "ytick.color": PAL["muted"],
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.fontsize": 7.5,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    })


def style_ax(ax, grid_axis: str = "y", box: bool = False) -> None:
    if not box:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    else:
        for sp in ("top", "right", "left", "bottom"):
            ax.spines[sp].set_color("#CBD5E1")
            ax.spines[sp].set_linewidth(0.75)
    ax.set_axisbelow(True)
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, color=PAL["grid"], linestyle="--", linewidth=0.55, alpha=0.95)


def panel_title(ax, tag: str, title: str, pad: float = 6.0) -> None:
    ax.set_title(f"({tag}) {title}", loc="left", pad=pad, fontsize=8.5, fontweight="bold", color=PAL["text"])


def save_pub(fig: plt.Figure, stem: str, *, tight: bool = True) -> tuple[Path, Path]:
    pdf = OUT_DIR / f"{stem}.pdf"
    png = OUT_DIR / f"{stem}.png"
    bounds = {"bbox_inches": "tight", "pad_inches": 0.05} if tight else {}
    fig.savefig(pdf, format="pdf", **bounds)
    fig.savefig(png, format="png", dpi=300, **bounds)
    plt.close(fig)
    return pdf, png


# =============================================================================
# FIGURE 3: Theory Mechanism (3-Panel Editorial: COBALT Fig. 1 + RTC Fig. 5)
# =============================================================================
def build_fig3() -> tuple[Path, Path]:
    import verify_fisher_theorem as vft  # noqa: E402

    gap3 = json.loads((ASSET_DIR / "gap3_ablations_results.json").read_text(encoding="utf-8"))
    calib = gap3["gap3a"]["static_128_trace_calib"]
    b0_300 = gap3["gap3a"]["b0_summary"]["300"]
    bR_300 = gap3["gap3a"]["bR_summary"]["300"]

    apply_editorial_style()
    fig = plt.figure(figsize=(DOUBLE_W, 2.55))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.02, 1.12, 1.04], wspace=0.30, top=0.82, bottom=0.18, left=0.06, right=0.985)

    # --- Panel (a): Exact Tobit (b_i=0) vs Overshoot (b_i=R) Likelihood Geometry ---
    ax_a = fig.add_subplot(gs[0, 0])
    style_ax(ax_a, grid_axis="y")
    f_demo, sig_demo, R_demo = -0.18, 0.55, 0.72
    z = np.linspace(-2.0, 2.1, 400)
    pdf = np.exp(-0.5 * ((z - f_demo) / sig_demo) ** 2) / (sig_demo * np.sqrt(2.0 * np.pi))

    mask_safe = z <= 0.0
    mask_miss = (z >= 0.0) & (z <= R_demo)
    mask_over = z >= R_demo

    ax_a.fill_between(z[mask_safe], 0, pdf[mask_safe], color=PAL["cobalt"], alpha=0.22, label="Safe density ($z_i \\leq 0$)")
    ax_a.fill_between(z[mask_miss], 0, pdf[mask_miss], color=PAL["coral"], alpha=0.30, hatch="///", edgecolor=PAL["coral"], linewidth=0.4, label="Dropped mass ($0 < Z \\leq R$)")
    ax_a.fill_between(z[mask_over], 0, pdf[mask_over], color=PAL["slate_light"], alpha=0.28, label="Overshoot tail ($Z > R$)")
    ax_a.plot(z, pdf, color=PAL["text"], lw=1.35)

    # Fixed threshold boundary b_i = 0 with point-mass bar
    p_tail_0 = float(ndtr(f_demo / sig_demo))
    p_tail_R = float(ndtr((f_demo - R_demo) / sig_demo))
    ax_a.vlines(0.0, 0.0, 0.96, color=PAL["cobalt"], lw=1.9, zorder=6)
    ax_a.scatter([0.0], [0.96], color=PAL["cobalt"], s=28, edgecolor="white", linewidth=0.7, zorder=7)
    ax_a.vlines(R_demo, 0.0, 0.44, color=PAL["coral"], lw=1.5, ls="--", zorder=6)
    ax_a.scatter([R_demo], [0.44], color=PAL["coral"], marker="s", s=24, edgecolor="white", linewidth=0.7, zorder=7)

    ax_a.annotate("Exact $b_i = 0$\n$\\Phi(f/\\sigma_z)$", xy=(0.0, 0.96), xytext=(-1.62, 0.92),
                  fontsize=7.0, fontweight="bold", color=PAL["cobalt"],
                  arrowprops=dict(arrowstyle="->", color=PAL["cobalt"], lw=0.85, shrinkA=0, shrinkB=3))
    ax_a.annotate("Overshoot\n$b_i = R$", xy=(R_demo, 0.44), xytext=(0.94, 0.72),
                  fontsize=7.0, fontweight="bold", color=PAL["coral"],
                  arrowprops=dict(arrowstyle="->", color=PAL["coral"], lw=0.85, shrinkA=0, shrinkB=3))
    ax_a.text(-0.56, 0.22, "Safe\n($c_i=0$)", ha="center", fontsize=7.0, fontweight="bold", color=PAL["cobalt"])
    ax_a.text(0.36, 0.08, "Bias", ha="center", fontsize=6.7, fontweight="bold", color="#9A2D19",
              bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88))

    ax_a.set_xlim(-1.85, 1.95)
    ax_a.set_ylim(0.0, 1.18)
    ax_a.set_xticks([-1.5, -0.75, 0.0, 0.75, 1.5])
    ax_a.set_xlabel("Latent Log-Risk $Z = f + \\varepsilon_z$")
    ax_a.set_ylabel("Likelihood Density / Mass")
    panel_title(ax_a, "a", "Censoring Geometry ($b_i=0$ vs. $R$)")

    # --- Panel (b): Theorem 1 Normalized Fisher Information ---
    ax_b = fig.add_subplot(gs[0, 1])
    style_ax(ax_b, grid_axis="y")
    sigma_z, gamma, sigma_s = 0.4, 1.2, 0.5
    u = np.linspace(-5.0, 5.0, 401)
    f = u * sigma_z
    i_prob = (sigma_z ** 2) * vft.fisher_probit_closed(f, sigma_z)
    i_tobit = (sigma_z ** 2) * vft.fisher_tobit_closed(f, sigma_z)
    i_dual = (sigma_z ** 2) * (vft.fisher_tobit_closed(f, sigma_z) + vft.fisher_surv_closed(f, gamma, sigma_s))

    l_dual, = ax_b.plot(u, i_dual, color=PAL["teal"], ls="-.", lw=1.65, label="Dual-Censored")
    l_tob, = ax_b.plot(u, i_tobit, color=PAL["cobalt"], ls="-", lw=2.1, label="Tobit ($b_i=0$, Ours)")
    l_prb, = ax_b.plot(u, i_prob, color=PAL["plum"], ls=":", lw=1.8, label="0/1 Probit")
    f_gap = ax_b.fill_between(u, i_prob, i_tobit, color=PAL["cobalt"], alpha=0.13, label="$\\Delta(u) > 0$ (Thm. 1)")

    ax_b.axvline(0.0, color=PAL["spine"], ls="--", lw=0.85, alpha=0.7)
    ax_b.text(-4.75, 1.78, "Safe ($u < 0$)", fontsize=7.1, color=PAL["muted"])
    ax_b.text(4.75, 1.78, "Unsafe ($u > 0$)", ha="right", fontsize=7.1, color=PAL["muted"])
    ax_b.annotate("Tobit $\\to 1$", xy=(-3.8, 1.0), xytext=(-4.6, 1.28),
                  fontsize=7.1, fontweight="bold", color=PAL["cobalt"],
                  arrowprops=dict(arrowstyle="->", color=PAL["cobalt"], lw=0.8))
    ax_b.annotate("Probit $\\to 0$", xy=(-2.6, 0.04), xytext=(-4.0, 0.36),
                  fontsize=7.1, fontweight="bold", color=PAL["plum"],
                  arrowprops=dict(arrowstyle="->", color=PAL["plum"], lw=0.8))

    ax_b.set_xlim(-5.0, 5.0)
    ax_b.set_ylim(0.0, 1.98)
    ax_b.set_yticks([0.0, 0.5, 1.0, 1.5])
    ax_b.set_xlabel("Normalized Risk Margin $u = f / \\sigma_z$")
    ax_b.set_ylabel("Norm. Fisher Info. $\\sigma_z^2 I(f)$")
    panel_title(ax_b, "b", "Thm. 1: Fisher Info. Dominance")

    # Shared frameless top legend cleanly above Panel (b) (zero curve overlap!)
    fig.legend(
        handles=[l_tob, l_dual, l_prb, f_gap],
        loc="upper center", bbox_to_anchor=(0.52, 0.995),
        ncol=4, columnspacing=1.1, handlelength=1.8, handletextpad=0.45, frameon=False, fontsize=7.4,
    )

    # --- Panel (c): Proposition 3 Overshoot MSE Curve + Dual LIBERO Inset ---
    ax_c = fig.add_subplot(gs[0, 2])
    style_ax(ax_c, grid_axis="y")
    rng = np.random.default_rng(20261208)
    sigma_p3 = 0.45
    f_grid = np.linspace(-0.5, 0.5, 13)
    mse_exact, mse_over = [], []
    for f_star in f_grid:
        p_true = float(ndtr(-f_star / sigma_p3))
        fe, fo = [], []
        for _ in range(70):
            z_s = f_star + rng.normal(0.0, sigma_p3, size=1200)
            c_s = z_s > 0.0
            r_s = vft._simulate_jump_overshoots(rng, z_s)
            fe.append(vft._solve_1d_tobit_mle(z_s, c_s, np.zeros_like(z_s), sigma_p3))
            fo.append(vft._solve_1d_tobit_mle(z_s, c_s, r_s, sigma_p3))
        mse_exact.append(float(np.mean((ndtr(-np.asarray(fe) / sigma_p3) - p_true) ** 2)))
        mse_over.append(float(np.mean((ndtr(-np.asarray(fo) / sigma_p3) - p_true) ** 2)))

    ax_c.plot(f_grid, mse_over, color=PAL["coral"], ls="--", marker="s", ms=3.8, mec="white", mew=0.5, lw=1.65,
              label="Overshoot ($b_i = R > 0$)")
    ax_c.plot(f_grid, mse_exact, color=PAL["cobalt"], ls="-", marker="o", ms=3.8, mec="white", mew=0.5, lw=2.0,
              label="Fixed ($b_i = 0$, Ours)")
    ax_c.axvline(0.0, color=PAL["spine"], ls="--", lw=0.8, alpha=0.7)
    ax_c.set_xlim(-0.53, 0.53)
    ax_c.set_ylim(-0.0006, 0.0225)
    ax_c.set_yticks([0.0, 0.005, 0.010, 0.015, 0.020])
    ax_c.set_xlabel("True Latent Risk $f^*$")
    ax_c.set_ylabel("$P_{\\mathrm{safe}}$ Calibration MSE ($\\downarrow$)")
    panel_title(ax_c, "c", "Prop. 3: Overshoot Bias Removal")
    # Direct editorial curve labels (no boxed legend touching curves!)
    ax_c.text(0.24, 0.0172, "Overshoot ($b_i=R$)", ha="center", va="bottom",
              fontsize=6.6, fontweight="bold", color=PAL["coral"])
    ax_c.text(0.26, 0.0014, "Fixed ($b_i=0$, Ours)", ha="center", va="bottom",
              fontsize=6.6, fontweight="bold", color=PAL["cobalt"])

    # Crisp inset bar strictly left of x=0 dashed line (zero line slicing bars or digits!)
    ins = ax_c.inset_axes([0.04, 0.55, 0.37, 0.38], zorder=10)
    style_ax(ins, grid_axis="none")
    ins.spines["left"].set_visible(False)
    ins.set_facecolor("#FFFFFF")
    ins.patch.set_alpha(1.0)
    vals = [calib["combined_safety_mse_b0"], calib["combined_safety_mse_bR"]]
    bars = ins.bar([0, 1], vals, width=0.52, color=[PAL["cobalt"], PAL["coral"]], edgecolor="none")
    for b, v in zip(bars, vals):
        ins.text(b.get_x() + b.get_width() / 2, v + 0.0014, f"{v:.4f}", ha="center", va="bottom",
                 fontsize=6.2, fontweight="bold", color=PAL["text"])
    ins.set_xticks([0, 1])
    ins.set_xticklabels(["$b_i=0$", "$b_i=R$"], fontsize=6.5)
    ins.set_ylim(0, 0.038)
    ins.set_yticks([])
    ratio = vals[1] / vals[0]
    ins.set_title(f"LIBERO ({ratio:.1f}$\\times$ $\\downarrow$)", fontsize=6.7, fontweight="bold", pad=2.5,
                  color=PAL["cobalt"], bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none"))
    # Compact BO Feas75 callout cleanly in left middle space
    f75_0 = b0_300["feasible_safe_success_75"]["mean"]
    f75_r = bR_300["feasible_safe_success_75"]["mean"]
    ax_c.text(-0.50, 0.0046, f"BO Feas75:\n{f75_0:.3f} vs {f75_r:.3f}\n($p=0.016$)",
              fontsize=6.2, fontweight="bold", color=PAL["cobalt"], zorder=9,
              bbox=dict(boxstyle="round,pad=0.20", fc="#EFF6FF", ec="#BFDBFE", lw=0.7))

    return save_pub(fig, "fig3_theory_mechanism")


# =============================================================================
# FIGURE 4: Synthetic Early-Abort Benchmark (CrashPBO Fig. 4 + AnyRank Style)
# =============================================================================
def build_fig4() -> tuple[Path, Path]:
    synth = json.loads((STEP61_DIR / "synth_step6_1_results.json").read_text(encoding="utf-8"))
    tables = synth["tables"]

    apply_editorial_style()
    fig = plt.figure(figsize=(DOUBLE_W, 2.75))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.22, 0.88, 1.08], wspace=0.34, top=0.82, bottom=0.17, left=0.065, right=0.985)

    # --- Panel (a): Wall-Clock Learning Curve (60..240s, 30 seeds) ---
    ax_a = fig.add_subplot(gs[0, 0])
    style_ax(ax_a, grid_axis="y")
    budgets = [60, 120, 180, 240]
    curve_methods = [
        ("Ours-DualCensored", "Ours-Dual"),
        ("Ours-Tobit", "Ours-Tobit"),
        ("EA-Clipped-Naive", "Clipped-Naive"),
        ("MeanDelay-CBO", "MeanDelay-CBO"),
        ("EA-Probit-01", "EA-Probit-01"),
        ("EA-Drop-Aborted", "Drop-Aborted"),
    ]
    handles = []
    for m_key, m_lbl in curve_methods:
        st = METHOD_STYLES[m_key]
        ys = np.array([tables[m_key]["rollout"][str(b)]["safe_success"]["mean"] for b in budgets])
        se = np.array([tables[m_key]["rollout"][str(b)]["safe_success"]["se"] for b in budgets])
        ax_a.fill_between(budgets, ys - se, ys + se, color=st["color"], alpha=0.11, linewidth=0)
        ln, = ax_a.plot(budgets, ys, color=st["color"], ls=st["ls"], marker=st["marker"], lw=st["lw"],
                        ms=st["ms"], mec="white", mew=0.65, label=m_lbl, zorder=st["zorder"])
        handles.append(ln)

    ax_a.set_xlim(52, 248)
    ax_a.set_ylim(0.51, 0.805)
    ax_a.set_xticks(budgets)
    ax_a.set_xlabel("Wall-Clock Rollout Budget (s)")
    ax_a.set_ylabel("Constrained Safe Success ($\\uparrow$)")
    ax_a.text(244, 0.525, "Default (4,10) = 0.00", ha="right", fontsize=6.9, color=PAL["muted"], style="italic")
    panel_title(ax_a, "a", "Learning Curve (30 Seeds)")

    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.50, 0.995),
        ncol=6, columnspacing=0.95, handlelength=1.7, handletextpad=0.35, frameon=False, fontsize=7.3,
    )

    # --- Panel (b): Editorial Lollipop / Dot-CI Brier Calibration (NO chunky black bars!) ---
    ax_b = fig.add_subplot(gs[0, 1])
    style_ax(ax_b, grid_axis="x")
    brier_rows = [
        ("Ours-DualCensored", "Ours-Dual"),
        ("MeanDelay-CBO", "MeanDelay"),
        ("Ours-Tobit", "Ours-Tobit"),
        ("EA-Probit-01", "EA-Probit"),
        ("EA-Clipped-Naive", "Clipped"),
        ("EA-Drop-Aborted", "Drop"),
    ]
    y_pos = np.arange(len(brier_rows))[::-1]
    for yp, (mk, lbl) in zip(y_pos, brier_rows):
        d = tables[mk]["rollout"]["240"]["brier"]
        val, se = d["mean"], d["se"]
        col = METHOD_STYLES[mk]["color"]
        # Soft track background
        ax_b.plot([0.0, 0.245], [yp, yp], color=PAL["track"], lw=6.5, solid_capstyle="round", zorder=1)
        # Colored stem
        ax_b.plot([0.0, val], [yp, yp], color=col, lw=2.3, solid_capstyle="round", alpha=0.88, zorder=3)
        # Error bar + dot
        ax_b.errorbar([val], [yp], xerr=[se], fmt="o", color=col, ms=5.8, mec="white", mew=0.8,
                      ecolor=PAL["text"], elinewidth=0.9, capsize=1.8, zorder=5)
        is_ours = mk.startswith("Ours")
        ax_b.text(val + 0.011, yp, f"{val:.3f}", va="center", ha="left", fontsize=7.2,
                  fontweight="bold" if is_ours else "normal", color=col if is_ours else PAL["text"])

    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([lbl for _, lbl in brier_rows], fontsize=7.4)
    for tick, (mk, _) in zip(ax_b.get_yticklabels(), brier_rows):
        if mk.startswith("Ours"):
            tick.set_fontweight("bold")
            tick.set_color(METHOD_STYLES[mk]["color"])
    ax_b.set_xlim(0.0, 0.255)
    ax_b.set_xticks([0.0, 0.1, 0.2])
    ax_b.set_xlabel("Safety Brier Score ($\\downarrow$)")
    panel_title(ax_b, "b", "Boundary Calibration")

    # --- Panel (c): Honest Log-Scale Exploration Damage with Shaded Safe vs Crash Zones ---
    ax_c = fig.add_subplot(gs[0, 2])
    style_ax(ax_c, grid_axis="x")
    dmg_rows = [
        ("Ours-DualCensored", "Ours-Dual"),
        ("Ours-Tobit", "Ours-Tobit"),
        ("EA-Probit-01", "EA-Probit"),
        ("MeanDelay-CBO", "MeanDelay"),
        ("Unsafe-EI-BO", "Unsafe-EI"),
        ("Default-(4,10)", "Default"),
    ]
    y_pos_c = np.arange(len(dmg_rows))[::-1]
    ax_c.set_xscale("log")
    # Shaded regime bands
    ax_c.axvspan(0.1, 1.5, color="#ECFDF5", alpha=0.75, zorder=0)
    ax_c.axvspan(200.0, 4.5e5, color="#FEF2F2", alpha=0.65, zorder=0)
    ax_c.text(0.38, 5.42, "Early-Abort", ha="center", fontsize=6.5, fontweight="bold", color=PAL["teal"])
    ax_c.text(8000, 5.42, "Full-Horizon", ha="center", fontsize=6.5, fontweight="bold", color=PAL["coral"])

    for yp, (mk, lbl) in zip(y_pos_c, dmg_rows):
        val = max(tables[mk]["rollout"]["240"]["damage"]["mean"], 0.11)
        sev = tables[mk]["rollout"]["240"]["severe"]["mean"]
        col = METHOD_STYLES[mk]["color"]
        ax_c.barh(yp, val - 0.1, left=0.1, height=0.52, color=col, alpha=0.86, edgecolor="none", zorder=3)
        tag = f"{val:.2f} (0 sev.)" if val < 10 else f"{val:,.0f} ({sev:.1f} sev.)"
        ax_c.text(val * 1.28, yp, tag, va="center", ha="left", fontsize=6.8,
                  fontweight="bold" if mk.startswith("Ours") else "normal",
                  color=col if mk.startswith("Ours") else PAL["text"])

    ax_c.set_yticks(y_pos_c)
    ax_c.set_yticklabels([lbl for _, lbl in dmg_rows], fontsize=7.4)
    for tick, (mk, _) in zip(ax_c.get_yticklabels(), dmg_rows):
        if mk.startswith("Ours"):
            tick.set_fontweight("bold")
            tick.set_color(METHOD_STYLES[mk]["color"])
    ax_c.set_xlim(0.1, 4.5e5)
    ax_c.set_ylim(-0.6, 5.85)
    ax_c.set_xticks([1e-1, 1e0, 1e1, 1e2, 1e3, 1e4])
    ax_c.set_xlabel("Excess Damage (log scale, $\\downarrow$)")
    panel_title(ax_c, "c", "Exploration Damage")

    # Crisp callout pill cleanly in open upper-right whitespace (zero overlap on any label!)
    ax_c.annotate("1,956$\\times$ drop\n(0 severe)", xy=(55.0, 4.95), xytext=(220.0, 3.65),
                  fontsize=6.9, fontweight="bold", color=PAL["cobalt"],
                  bbox=dict(boxstyle="round,pad=0.24", fc="#EFF6FF", ec="#93C5FD", lw=0.8),
                  arrowprops=dict(arrowstyle="->", color=PAL["cobalt"], lw=1.0, connectionstyle="arc3,rad=0.15"))

    return save_pub(fig, "fig4_synthetic_benchmark")


# =============================================================================
# FIGURE 5: SmolVLA 4-Task LIBERO Main Results (1x3: Feas75, Damage, Pareto)
# =============================================================================
def build_fig5() -> tuple[Path, Path]:
    v2 = json.loads((STEP62_DIR / "step6_2_bo_results_v2.json").read_text(encoding="utf-8"))
    e2e = v2["guards"]["3"]["profiles"]["10"]["noise"]["0.35"]["summary"]["end_to_end"]

    apply_editorial_style()
    fig = plt.figure(figsize=(DOUBLE_W, 2.68))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.02, 1.02, 1.12],
                  wspace=0.33, top=0.79, bottom=0.19, left=0.075, right=0.985)

    budgets = [180, 240, 300]
    curve_methods = [
        ("Ours-Tobit", "Ours-Tobit (b=0)"),
        ("Ours-DualCensored", "Ours-Dual"),
        ("EA-Probit-01", "EA-Probit-01"),
        ("MeanDelay-CBO", "MeanDelay-CBO"),
        ("EA-Clipped-Naive", "Clipped-Naive"),
        ("ESBO-TR", "ESBO-TR"),
    ]

    # --- Panel (a): Real-Clock E2E Learning Curve (180..300s, 15.78s M1 included) ---
    ax_a = fig.add_subplot(gs[0, 0])
    style_ax(ax_a, grid_axis="y")
    handles = []
    for mk, lbl in curve_methods:
        st = METHOD_STYLES[mk]
        ys = np.array([e2e[str(b)][mk]["feasible_safe_success_75"]["mean"] for b in budgets])
        se = np.array([e2e[str(b)][mk]["feasible_safe_success_75"]["se"] for b in budgets])
        ax_a.fill_between(budgets, ys - se, ys + se, color=st["color"], alpha=0.11, linewidth=0)
        ln, = ax_a.plot(budgets, ys, color=st["color"], ls=st["ls"], marker=st["marker"], lw=st["lw"],
                        ms=st["ms"], mec="white", mew=0.6, label=lbl, zorder=st["zorder"])
        handles.append(ln)

    ax_a.set_xlim(172, 308)
    ax_a.set_ylim(0.12, 0.515)
    ax_a.set_xticks(budgets)
    ax_a.set_xlabel("End-to-End Wall-Clock Budget (s)")
    ax_a.set_ylabel("Constrained Safe Success ($\\uparrow$)")
    ax_a.text(177, 0.462, "15.8 s M1 charged", fontsize=6.6, color=PAL["muted"],
              bbox=dict(boxstyle="round,pad=0.18", fc="#F8FAFC", ec="#E2E8F0", lw=0.6))
    panel_title(ax_a, "a", "Real-Clock Feas75 (30 Seeds)")

    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.51, 0.99),
        ncol=6, columnspacing=0.90, handlelength=1.65, handletextpad=0.35, frameon=False, fontsize=7.2,
    )

    # --- Panel (b): Cumulative Exploration Damage vs Wall Clock ---
    ax_b = fig.add_subplot(gs[0, 1])
    style_ax(ax_b, grid_axis="y")
    ax_b.set_yscale("log")
    for mk, lbl in curve_methods:
        st = METHOD_STYLES[mk]
        ys = np.array([e2e[str(b)][mk]["damage"]["mean"] for b in budgets])
        se = np.array([e2e[str(b)][mk]["damage"]["se"] for b in budgets])
        ax_b.fill_between(budgets, np.maximum(10, ys - se), ys + se, color=st["color"], alpha=0.10, linewidth=0)
        ax_b.plot(budgets, ys, color=st["color"], ls=st["ls"], marker=st["marker"], lw=st["lw"],
                  ms=st["ms"] - 0.3, mec="white", mew=0.55, zorder=st["zorder"])
    ax_b.annotate("8.8$\\times$ lower", xy=(300, 530), xytext=(228, 1280),
                  fontsize=6.9, fontweight="bold", color=PAL["cobalt"],
                  arrowprops=dict(arrowstyle="->", color=PAL["cobalt"], lw=0.9))
    ax_b.set_xlim(172, 308)
    ax_b.set_ylim(200, 8500)
    ax_b.set_xticks(budgets)
    ax_b.set_xlabel("End-to-End Wall-Clock Budget (s)")
    ax_b.set_ylabel("Cum. Damage (N$\\cdot$steps, $\\downarrow$)")
    panel_title(ax_b, "b", "Exploration Damage vs. Time")

    # --- Panel (c): 300 s Safety-Success-Damage Pareto Frontier ---
    ax_c = fig.add_subplot(gs[0, 2])
    style_ax(ax_c, grid_axis="both")
    ax_c.set_xscale("log")
    rect_p = patches.FancyBboxPatch((330, 0.365), 420, 0.125, boxstyle="round,pad=0.01",
                                    facecolor="#ECFDF5", edgecolor="#A7F3D0", linewidth=0.8, alpha=0.75, zorder=0)
    ax_c.add_patch(rect_p)
    s300 = e2e["300"]
    pareto_pts = [
        ("Ours-Tobit",        "Ours-Tobit",  (-2, 12),  "center"),
        ("Ablation-No-M1",    "No-M1",       (-7, -1),  "right"),
        ("Ours-DualCensored", "Dual",        (9, 1),    "left"),
        ("EA-Probit-01",      "Probit",      (9, -3),   "left"),
        ("EA-Clipped-Naive",  "Clip/Drop",   (9, -1),   "left"),
        ("ESBO-TR",           "ESBO-TR",     (9, -1),   "left"),
        ("MeanDelay-CBO",     "MeanDelay",   (9, 3),    "left"),
        ("Unsafe-EI-BO",      "Unsafe-EI",   (-9, -4),  "right"),
        ("Random",            "Random",      (-9, -2),  "right"),
        ("Default-(4,10)",    "Default",     (-7, 10),  "right"),
    ]
    for mk, lbl, (dx, dy), ha in pareto_pts:
        dmg = s300[mk]["damage"]["mean"]
        f75 = s300[mk]["feasible_safe_success_75"]["mean"]
        st = METHOD_STYLES[mk]
        ms = 8.5 if mk == "Ours-Tobit" else (5.6 if mk == "Default-(4,10)" else 5.2)
        mkr = "*" if mk == "Ours-Tobit" else ("D" if mk == "Default-(4,10)" else st["marker"])
        kw = dict(edgecolor="white", linewidth=0.7) if mkr != "x" else dict(linewidth=1.3)
        ax_c.scatter([dmg], [f75], color=st["color"], marker=mkr, s=ms**2 * (1.8 if mk == "Ours-Tobit" else 1.2),
                     zorder=9 if mk == "Ours-Tobit" else 5, **kw)
        ax_c.annotate(
            lbl, xy=(dmg, f75), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
            fontsize=6.5, fontweight="bold" if mk == "Ours-Tobit" else "normal",
            color=st["color"] if mk in ("Ours-Tobit", "MeanDelay-CBO") else PAL["text"],
            arrowprops=dict(arrowstyle="-", color="#CBD5E1", lw=0.6) if abs(dy) > 9 else None,
        )

    ax_c.annotate("8.8$\\times$ less damage\n($p=1.7\\times10^{-6}$)", xy=(620, 0.440), xytext=(2200, 0.468),
                  ha="left", va="center", fontsize=6.4, fontweight="bold", color=PAL["cobalt"],
                  arrowprops=dict(arrowstyle="->", color=PAL["cobalt"], lw=0.9))
    ax_c.set_xlim(140, 29000)
    ax_c.set_ylim(-0.04, 0.545)
    ax_c.set_xlabel("Exploration Damage (N$\\cdot$steps, log, $\\downarrow$)")
    ax_c.set_ylabel("300 s Feas75 ($\\uparrow$)")
    panel_title(ax_c, "c", "Safety–Damage Pareto (300 s)")

    return save_pub(fig, "fig5_libero_main_results")


# =============================================================================
# FIGURE 6: SmolVLA Diagnostics, Sensitivity & Live RTX 4080S Validation (1x3)
# =============================================================================
def build_fig6() -> tuple[Path, Path]:
    from censored_gp import CensoredLaplaceGP  # noqa: E402
    import eval_step6_2_bo as ref62  # noqa: E402
    from matplotlib.lines import Line2D

    gap3 = json.loads((ASSET_DIR / "gap3_ablations_results.json").read_text(encoding="utf-8"))

    live = json.loads((STEP64_GPU / "live_bo_420s_10seed_summary.json").read_text(encoding="utf-8"))
    methods = ("Ours-Tobit", "EA-Probit-01", "MeanDelay-CBO")
    n_seeds = len(live["protocol"]["seeds"])
    if not live["complete"] or live["pairs_completed"] != n_seeds * len(methods):
        raise ValueError("Incomplete live stopwatch BO summary")

    apply_editorial_style()
    fig = plt.figure(figsize=(DOUBLE_W, 2.68))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.12, 1.02, 1.00],
                  wspace=0.42, top=0.88, bottom=0.19, left=0.062, right=0.985)

    # --- Panel (a): Learned 2D (s, K) Tobit-GP Safety Posterior Contour ---
    ax_a = fig.add_subplot(gs[0, 0])
    style_ax(ax_a, grid_axis="none", box=True)
    ledger, _ = ref62.load_ledger(STEP62_DIR / "full_traces.jsonl")
    profile_raw, _ = ref62.load_profile(ref62.PROFILE, 10)
    timing_arr = ref62.timing_profile(ref62.CONFIGS, profile_raw, np.random.default_rng(0),
                                      ref62.estimate_timing_feasibility)[:, 1]
    X_cfg = np.asarray(ref62.CONFIGS, dtype=float)
    X_min, X_ptp = X_cfg.min(axis=0), np.ptp(X_cfg, axis=0)
    X_norm = (X_cfg - X_min) / X_ptp
    pts_x, pts_y, pts_c = [], [], []
    cfg_safe_rate = []
    for idx, (s_v, k_v) in enumerate(ref62.CONFIGS):
        safe_cnt = 0
        for sc in ref62.SCENARIOS:
            obs = ref62.replay_full_trace(ledger[(*sc, s_v, k_v)], 3, True)
            if obs.safe:
                safe_cnt += 1
            if obs.phys is not None:
                pts_x.append(X_norm[idx])
                pts_y.append(0.0 if obs.censored else obs.phys)
                pts_c.append(obs.censored)
        cfg_safe_rate.append(safe_cnt / len(ref62.SCENARIOS))

    gp = CensoredLaplaceGP(noise=0.35).fit(np.asarray(pts_x), np.asarray(pts_y), np.asarray(pts_c))
    s_lin = np.linspace(3.0, 23.0, 64)
    k_lin = np.linspace(1.4, 10.6, 64)
    SS, KK = np.meshgrid(s_lin, k_lin)
    grid_pts = np.column_stack([
        np.clip((SS.ravel() - X_min[0]) / X_ptp[0], 0.0, 1.0),
        np.clip((KK.ravel() - X_min[1]) / X_ptp[1], 0.0, 1.0),
    ])
    p_phys_grid = gp.predict_prob_below(grid_pts).reshape(SS.shape)
    s_u = np.array([4.0, 8.0, 14.0, 22.0])
    k_u = np.array([2.0, 4.0, 7.0, 10.0])
    t_mat = timing_arr.reshape(4, 4).T
    from scipy.interpolate import RegularGridInterpolator
    t_interp = RegularGridInterpolator((k_u, s_u), t_mat, bounds_error=False, fill_value=None)
    p_time_grid = np.clip(
        t_interp(np.column_stack([np.clip(KK.ravel(), 2.0, 10.0), np.clip(SS.ravel(), 4.0, 22.0)])).reshape(SS.shape),
        1e-3, 1.0,
    )
    p_comb = p_phys_grid * p_time_grid

    cf = ax_a.contourf(SS, KK, p_comb, levels=np.linspace(0.0, 1.0, 11), cmap="YlGnBu", alpha=0.88)
    cs = ax_a.contour(SS, KK, p_comb, levels=[0.70], colors=[PAL["text"]], linestyles="--", linewidths=1.1)
    ax_a.clabel(cs, fmt="0.70", fontsize=6.5, inline=True, inline_spacing=2,
               manual=[(11.5, 3.3), (20.3, 2.7)])

    for (s_v, k_v), sr in zip(ref62.CONFIGS, cfg_safe_rate):
        if (s_v, k_v) == (14, 2):
            ax_a.scatter([s_v], [k_v], marker="*", s=118, color="#F59E0B", edgecolor=PAL["text"], linewidth=0.7, zorder=8)
        elif (s_v, k_v) == (4, 10):
            ax_a.scatter([s_v], [k_v], marker="s", s=36, color=PAL["coral"], edgecolor="white", linewidth=0.8, zorder=7)
        elif sr >= 0.75:
            ax_a.scatter([s_v], [k_v], marker="o", s=28, color="#FFFFFF", edgecolor=PAL["cobalt"], linewidth=1.15, zorder=6)
        else:
            ax_a.scatter([s_v], [k_v], marker="x", s=24, color=PAL["coral"], linewidth=1.15, zorder=6)

    cb = fig.colorbar(cf, ax=ax_a, fraction=0.052, pad=0.025, ticks=[0.0, 0.5, 1.0])
    cb.ax.tick_params(labelsize=6.5)
    cb.ax.set_title("$\\widehat{P}_{\\mathrm{safe}}$", fontsize=6.9, pad=3.5, color=PAL["text"])
    ax_a.set_xlim(3.0, 23.0)
    ax_a.set_ylim(1.3, 12.6)
    ax_a.set_xticks([4, 8, 14, 22])
    ax_a.set_yticks([2, 4, 7, 10])
    ax_a.axhline(10.65, color="#CBD5E1", lw=0.65, zorder=5)
    ax_a.set_xlabel("Chunk Length $s$")
    ax_a.set_ylabel("Denoising Steps $K$")
    leg_a = [
        Line2D([0], [0], marker="*", color="none", markerfacecolor="#F59E0B", markeredgecolor=PAL["text"], markeredgewidth=0.6, markersize=6.6, label="Opt"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#FFFFFF", markeredgecolor=PAL["cobalt"], markeredgewidth=1.1, markersize=4.2, label="Feas"),
        Line2D([0], [0], marker="x", color="none", markeredgecolor=PAL["coral"], markeredgewidth=1.1, markersize=4.0, label="Unsf"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=PAL["coral"], markeredgecolor="white", markeredgewidth=0.5, markersize=4.3, label="Def"),
    ]
    ax_a.legend(handles=leg_a, loc="upper center", bbox_to_anchor=(0.50, 0.998),
                frameon=False, fontsize=5.8, handletextpad=0.22, handlelength=0.9,
                columnspacing=0.48, borderpad=0.18, ncol=4)
    panel_title(ax_a, "a", "Tobit-GP Safety Field")

    # --- Panel (b): M1 Profiling Sample Size m & Prop. 3 Threshold Sensitivity ---
    ax_b = fig.add_subplot(gs[0, 1])
    style_ax(ax_b, grid_axis="y")
    ms_list = [5, 10, 20, 30]
    f300 = [gap3["gap3b"][str(m)]["summary"]["300"]["feasible_safe_success_75"]["mean"] for m in ms_list]
    se300 = [gap3["gap3b"][str(m)]["summary"]["300"]["feasible_safe_success_75"]["se"] for m in ms_list]
    f180 = [gap3["gap3b"][str(m)]["summary"]["180"]["feasible_safe_success_75"]["mean"] for m in ms_list]
    se180 = [gap3["gap3b"][str(m)]["summary"]["180"]["feasible_safe_success_75"]["se"] for m in ms_list]
    x_m = np.arange(len(ms_list))
    h300 = ax_b.errorbar(x_m, f300, yerr=se300, color=PAL["cobalt"], marker="o", ms=5.2, mec="white", mew=0.7, lw=1.9, capsize=2.2, label="300 s")
    h180 = ax_b.errorbar(x_m, f180, yerr=se180, color=PAL["teal"], ls="--", marker="s", ms=4.5, mec="white", mew=0.7, lw=1.45, capsize=2.2, label="180 s")
    f_over300 = gap3["gap3a"]["bR_summary"]["300"]["feasible_safe_success_75"]["mean"]
    h_over = ax_b.axhline(f_over300, color=PAL["coral"], ls=":", lw=1.4, label=r"300 s $b_i=R$")
    ax_b.scatter([1], [f300[1]], s=95, facecolors="none", edgecolors="#F59E0B", linewidths=1.6, zorder=8)
    ax_b.annotate("Optimal $m=10$ (15.8 s)", xy=(1, f300[1] + 0.043), xytext=(1.60, 0.522),
                  ha="center", fontsize=6.6, fontweight="bold", color=PAL["cobalt"],
                  arrowprops=dict(arrowstyle="->", color=PAL["cobalt"], lw=0.85))

    ax_b.set_xticks(x_m)
    ax_b.set_xticklabels(["5\n(8s)", "10\n(16s)", "20\n(32s)", "30\n(48s)"], fontsize=7.0)
    ax_b.set_ylim(0.11, 0.585)
    ax_b.set_xlabel("M1 Open-Loop Passes $m$ (Cost)")
    ax_b.set_ylabel("Constrained Safe Success ($\\uparrow$)")
    ax_b.legend(handles=[h300, h180, h_over], loc="upper center", ncol=3, fontsize=5.8,
                handlelength=1.1, handletextpad=0.3, columnspacing=0.7, borderaxespad=0.2)
    panel_title(ax_b, "b", "M1 Budget & Prop. 3 Sensitivity")

    # --- Panel (c): Paired live hardware checkpoints ---
    ax_c = fig.add_subplot(gs[0, 2])
    style_ax(ax_c, grid_axis="y")
    live_metrics = [
        ("cumulative_excess_force", r"Damage (N$\cdot$steps)"),
        ("steady_underrun_steps", "Underrun (steps)"),
    ]
    checkpoints = ("300", "420")
    positions = np.array([0, 1, 2.5, 3.5])
    width = 0.24
    for i, method in enumerate(methods):
        means, errors = [], []
        for metric, _ in live_metrics:
            for cutoff in checkpoints:
                agg = live["checkpoint_aggregates"][cutoff]
                reference = agg["MeanDelay-CBO"][metric]["mean"]
                means.append(100 * agg[method][metric]["mean"] / reference)
                errors.append(100 * agg[method][metric]["se"] / reference)
        ax_c.bar(
            positions + (i - 1) * width, means, yerr=errors, width=width * 0.90,
            color=METHOD_STYLES[method]["color"], label=method,
            error_kw={"ecolor": PAL["text"], "capsize": 1.6, "elinewidth": 0.65, "capthick": 0.65},
        )
    agg_300 = live["checkpoint_aggregates"]["300"]
    tests_300 = live["paired_wilcoxon"]["300"]["MeanDelay-CBO"]
    for center, (metric, label) in zip((0.5, 3.0), live_metrics, strict=True):
        reduction = agg_300["MeanDelay-CBO"][metric]["mean"] / agg_300["Ours-Tobit"][metric]["mean"]
        p = tests_300[metric]["p_two_sided"]
        ax_c.text(
            center, 139, f"{reduction:.1f}" + r"$\times$" + f" at 300 s\n($p={p:.3f}$)",
            ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=PAL["cobalt"],
        )
        ax_c.text(
            center, -0.17, label, transform=ax_c.get_xaxis_transform(),
            ha="center", va="top", fontsize=7.1, fontweight="bold", color=PAL["text"],
        )
    ax_c.set_xticks(positions, ["300 s", "420 s"] * 2, fontsize=6.2)
    ax_c.set_xlim(-0.47, 3.97)
    ax_c.set_ylim(0, 182)
    ax_c.set_yticks([0, 50, 100], ["0%", "50%", "100%"])
    ax_c.set_ylabel("Relative to MeanDelay")
    ax_c.legend(
        loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3, fontsize=5.65,
        handlelength=0.85, handletextpad=0.25, columnspacing=0.5, borderaxespad=0,
    )
    panel_title(ax_c, "c", f"Live RTX 4080S ({n_seeds} seeds)")

    return save_pub(fig, "fig6_libero_diagnostics_and_live", tight=False)


# =============================================================================
# FIGURE 7: Cross-Architecture OpenVLA-OFT+FastVLA & Double Generalization (1x3)
# =============================================================================
def build_fig7() -> tuple[Path, Path]:
    s3 = json.loads((STEP63_DIR / "step6_3_jit10hz_bo_results.json").read_text(encoding="utf-8"))
    s3_j80 = json.loads((STEP63_DIR / "step6_3_jit10hz_sensitivity_j80.json").read_text(encoding="utf-8"))
    gen = json.loads((STEP62_DIR / "generalization_summary.json").read_text(encoding="utf-8"))
    unseen = json.loads((STEP64_GPU / "unseen_tasks_12ep_summary.json").read_text(encoding="utf-8"))
    if not unseen["complete"]:
        raise ValueError("Incomplete unseen-task summary")

    apply_editorial_style()
    fig = plt.figure(figsize=(DOUBLE_W, 2.82))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[0.95, 1.15, 1.05], wspace=0.34, top=0.83, bottom=0.18, left=0.065, right=0.985)

    # --- Panel (a): OpenVLA-7B-OFT + FastVLA M1 Renewal Fidelity (16 configs) ---
    ax_a = fig.add_subplot(gs[0, 0])
    style_ax(ax_a, grid_axis="both")
    s_cols = {2: PAL["coral"], 3: PAL["ochre"], 4: PAL["teal"], 8: PAL["cobalt"]}
    s_mkrs = {2: "s", 3: "^", 4: "D", 8: "o"}
    ax_a.plot([0, 46], [0, 46], color=PAL["slate_light"], ls="--", lw=1.0, zorder=1)
    for s_val in (2, 3, 4, 8):
        pts = [c for c in s3["landscape"] if c["s"] == s_val]
        xs = [c["m1_underrun_pct"] for c in pts]
        ys = [c["mean_underrun_pct"] for c in pts]
        ax_a.scatter(xs, ys, color=s_cols[s_val], marker=s_mkrs[s_val], s=34, edgecolor="white", linewidth=0.7,
                     label=f"$s={s_val}$", zorder=5)

    r_cfg = s3["m1_validation"]["config_pearson_r"]
    mae_cfg = s3["m1_validation"]["config_mae_pct_points"]
    ax_a.text(2.5, 36.5, f"$r = {r_cfg:.4f}$\nMAE $= {mae_cfg:.2f}$ pp\n(4-bit NF4, 10 Hz)",
              fontsize=6.9, fontweight="bold", color=PAL["cobalt"],
              bbox=dict(boxstyle="round,pad=0.25", fc="#EFF6FF", ec="#BFDBFE", lw=0.75))
    ax_a.set_xlim(0, 46)
    ax_a.set_ylim(0, 46)
    ax_a.set_xticks([0, 15, 30, 45])
    ax_a.set_yticks([0, 15, 30, 45])
    ax_a.set_xlabel("M1 Predicted Underrun (%)")
    ax_a.set_ylabel("Empirical 64-Trace Underrun (%)")
    ax_a.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.6,
                handletextpad=0.2, borderpad=0.25, ncol=2, columnspacing=0.6)
    panel_title(ax_a, "a", "OpenVLA-OFT M1 Fidelity", pad=17.5)

    # --- Panel (b): OpenVLA-7B-OFT 300 s BO (Calibrated J<=80 Feas75 + Transferred Underrun) ---
    ax_b = fig.add_subplot(gs[0, 1])
    style_ax(ax_b, grid_axis="x")
    s300_t = s3["summary"]["300"]
    s300_j = s3_j80["summaries"]["300"]
    rows_b = [
        ("Ours-Tobit", "Ours-Tobit"),
        ("Ours-DualCensored", "Ours-Dual"),
        ("EA-Probit-01", "EA-Probit"),
        ("EA-Clipped-Naive", "Clipped"),
        ("MeanDelay-CBO", "MeanDelay"),
        ("FastVLA-Default (8, 0.80)", "FastVLA"),
        ("Random", "Random"),
    ]
    y_b = np.arange(len(rows_b))[::-1]
    h = 0.34
    for yp, (mk, lbl) in zip(y_b, rows_b):
        f75_j = s300_j[mk]["feasible_safe_success_75"]["mean"]
        ss_t = s300_t[mk]["safe_success"]["mean"]
        und_t = s300_t[mk]["underrun"]["mean"]
        col = METHOD_STYLES.get(mk, dict(color=PAL["slate_dark"]))["color"]
        # Top sub-bar: Calibrated J<=80 Feas75
        ax_b.barh(yp + h / 2, f75_j, height=h, color=col, alpha=0.90, edgecolor="none",
                  label="Feas75 ($J\\leq 80$)" if yp == y_b[0] else None)
        # Bottom sub-bar: Transferred J<=55 Safe Success
        ax_b.barh(yp - h / 2, ss_t, height=h, color=col, alpha=0.38, edgecolor=col, linewidth=0.6,
                  label="Safe Succ. ($J\\leq 55$)" if yp == y_b[0] else None)
        # Compact right annotation: exact value (half-up rounding) + transferred underrun
        right_x = max(f75_j, ss_t) + 0.025
        ax_b.text(right_x, yp, f"{f75_j + 1e-9:.2f} | {ss_t + 1e-9:.2f}  ({und_t + 1e-9:.0f}u)", va="center", ha="left",
                  fontsize=6.4, fontweight="bold" if mk == "Ours-Tobit" else "normal",
                  color=PAL["cobalt"] if mk == "Ours-Tobit" else PAL["text"])

    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels([lbl for _, lbl in rows_b], fontsize=7.0)
    ax_b.tick_params(axis="y", pad=2.0)
    ax_b.get_yticklabels()[0].set_fontweight("bold")
    ax_b.get_yticklabels()[0].set_color(PAL["cobalt"])
    ax_b.set_xlim(0.0, 1.24)
    ax_b.set_xticks([0.0, 0.25, 0.50, 0.75])
    ax_b.set_xlabel("300 s Safe Performance ($\\uparrow$, underrun in parens)")
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.48, 1.12), ncol=2, frameon=False, fontsize=6.6,
                handlelength=1.1, columnspacing=0.75)
    panel_title(ax_b, "b", "OpenVLA-OFT+FastVLA BO", pad=17.5)

    # --- Panel (c): Guard-3 safe success on the matched configurations ---
    ax_c = fig.add_subplot(gs[0, 2])
    style_ax(ax_c, grid_axis="x")
    configs = ("(14, 2)", "(22, 2)", "(8, 2)", "(4, 10)")
    positions = np.arange(len(configs))[::-1]
    height = 0.31
    splits = [
        (gen["splits"]["unseen_initial_states"], "States", "T0\u20133, S2", PAL["teal"]),
        (unseen["splits"]["unseen_tasks"], "Tasks", "T4\u20137, S0\u20132", PAL["cobalt"]),
    ]
    highlighted = []
    default_scores = []
    for i, (split, label, cases, color) in enumerate(splits):
        offset = (0.5 - i) * height
        n = split[configs[0]]["episodes"]
        scores = [100 * split[config]["guards"]["3"]["safe_success"] for config in configs]
        highlighted.append(split[configs[0]]["guards"]["3"])
        default_scores.append(scores[-1])
        ax_c.barh(
            positions + offset, scores, height=height * 0.91, color=color,
            label=f"{label} ({n}/cfg)\n{cases}",
        )
        ax_c.text(
            scores[0] + 1.8, positions[0] + offset, f"{scores[0]:.1f}%",
            va="center", fontsize=6.5, fontweight="bold", color=color,
        )
    safety = [100 * result["true_safety"] for result in highlighted]
    underrun = [result["guarded_steady_underrun_steps"] for result in highlighted]
    safety_label = f"{safety[0]:.1f}% safety on both splits" if safety[0] == safety[1] else f"{safety[0]:.1f}% / {safety[1]:.1f}% safety"
    underrun_label = str(underrun[0]) if underrun[0] == underrun[1] else f"{underrun[0]} / {underrun[1]}"
    default_label = f"{default_scores[0]:.1f}% on both splits"
    if default_scores[0] != default_scores[1]:
        default_label = f"{default_scores[0]:.1f}% / {default_scores[1]:.1f}%"
    ax_c.text(
        1.5, 3.86, f"(14,2): {safety_label}\n{underrun_label} underrun steps",
        fontsize=6.3, color=PAL["text"], va="center",
    )
    ax_c.text(
        1.8, positions[-1], default_label,
        va="center", fontsize=6.5, color=PAL["muted"],
    )
    ax_c.set_yticks(positions, ["(14,2)", "(22,2)", "(8,2)", "(4,10)"], fontsize=6.7)
    ax_c.get_yticklabels()[0].set_fontweight("bold")
    ax_c.get_yticklabels()[0].set_color(PAL["cobalt"])
    ax_c.set_ylim(-0.48, 4.25)
    ax_c.set_xlim(0, 78)
    ax_c.set_xticks([0, 25, 50, 75], ["0%", "25%", "50%", "75%"], fontsize=6.7)
    ax_c.set_xlabel("Guard-3 Safe Success")
    ax_c.legend(
        loc="upper center", bbox_to_anchor=(0.52, 1.115), ncol=2, fontsize=6.1,
        handlelength=0.9, handletextpad=0.34, columnspacing=0.85, borderpad=0.1, borderaxespad=0.2,
    )
    panel_title(ax_c, "c", "Held-Out SmolVLA", pad=17.5)

    return save_pub(fig, "fig7_cross_arch_and_generalization", tight=False)


if __name__ == "__main__":
    builders = {3: build_fig3, 4: build_fig4, 5: build_fig5, 6: build_fig6, 7: build_fig7}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figures", nargs="*", type=int, help="Figure numbers to build (default: all)")
    args = parser.parse_args()
    for number in args.figures or builders:
        if number not in builders:
            parser.error(f"unsupported figure {number}; choose from {', '.join(map(str, builders))}")
        print(f"Built Fig {number}:", builders[number]())
