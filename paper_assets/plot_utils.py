"""Reusable IEEE T-RO / T-ASE vector PDF plotting toolkit for CensoredSafeBO.

Design standards (figure-designer + EXPERIMENT_AND_FIGURE_BLUEPRINT.md):
  - Exact IEEE double-column width (7.16 in) and single-column width (3.50 in)
  - Serif typography (STIX / DejaVu Serif), >= 8.0 pt post-scaling everywhere
  - TrueType vector fonts embedded (pdf.fonttype=42), zero raster bitmaps
  - Okabe-Ito colorblind-safe palette with dual line/marker encodings (grayscale legible)
  - Zero chartjunk: no top suptitles, clean top/right spine removal, subtle gridlines
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patches
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

DOUBLE_COL_W = 7.16
SINGLE_COL_W = 3.50

# Okabe-Ito colorblind-safe palette
OKABE_ITO = {
    "blue": "#0072B2",
    "bluish_green": "#009E73",
    "vermilion": "#D55E00",
    "reddish_purple": "#CC79A7",
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "yellow": "#F0E442",
    "black": "#222222",
    "slate": "#555555",
    "grey": "#888888",
    "light_grey": "#BBBBBB",
}

# Dual-encoded method styling (color + linestyle + marker + linewidth)
METHOD_STYLES = {
    "Ours-Tobit": {
        "label": "Ours-Tobit",
        "color": OKABE_ITO["blue"],
        "ls": "-",
        "marker": "o",
        "lw": 2.0,
        "ms": 4.8,
        "zorder": 6,
    },
    "Ours-DualCensored": {
        "label": "Ours-DualCensored",
        "color": OKABE_ITO["bluish_green"],
        "ls": "-.",
        "marker": "D",
        "lw": 1.7,
        "ms": 4.4,
        "zorder": 5,
    },
    "MeanDelay-CBO": {
        "label": "MeanDelay-CBO",
        "color": OKABE_ITO["vermilion"],
        "ls": "--",
        "marker": "s",
        "lw": 1.5,
        "ms": 4.4,
        "zorder": 4,
    },
    "EA-Probit-01": {
        "label": "EA-Probit-01",
        "color": OKABE_ITO["reddish_purple"],
        "ls": ":",
        "marker": "^",
        "lw": 1.6,
        "ms": 4.8,
        "zorder": 4,
    },
    "EA-Clipped-Naive": {
        "label": "EA-Clipped-Naive",
        "color": OKABE_ITO["orange"],
        "ls": (0, (3, 1, 1, 1)),
        "marker": "v",
        "lw": 1.35,
        "ms": 4.5,
        "zorder": 3,
    },
    "EA-Drop-Aborted": {
        "label": "EA-Drop-Aborted",
        "color": OKABE_ITO["slate"],
        "ls": (0, (5, 2)),
        "marker": "X",
        "lw": 1.35,
        "ms": 4.5,
        "zorder": 3,
    },
    "ESBO-TR": {
        "label": "ESBO-TR",
        "color": OKABE_ITO["sky_blue"],
        "ls": (0, (2, 1)),
        "marker": "P",
        "lw": 1.35,
        "ms": 4.5,
        "zorder": 3,
    },
    "Unsafe-EI-BO": {
        "label": "Unsafe-EI-BO",
        "color": OKABE_ITO["grey"],
        "ls": (0, (1, 1)),
        "marker": "*",
        "lw": 1.3,
        "ms": 5.0,
        "zorder": 2,
    },
    "Default-(4,10)": {
        "label": "Default (4,10)",
        "color": OKABE_ITO["black"],
        "ls": "-",
        "marker": "x",
        "lw": 1.2,
        "ms": 4.5,
        "zorder": 2,
    },
}


def apply_ieee_style() -> None:
    """Configure Matplotlib globally for IEEE T-RO / T-ASE vector PDF output."""
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.titlesize": 8.8,
        "axes.titlepad": 5.0,
        "axes.labelsize": 8.5,
        "axes.labelpad": 3.0,
        "axes.linewidth": 0.75,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "legend.fontsize": 8.0,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#CCCCCC",
        "legend.borderpad": 0.3,
        "legend.handlelength": 1.8,
        "legend.columnspacing": 0.9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 220,
    })


def clean_ax(ax: plt.Axes, grid_axis: str = "y") -> plt.Axes:
    """Apply clean IEEE axes styling: remove top/right spines and add subtle grid."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, linestyle=":", linewidth=0.55, color="#B0B0B0", alpha=0.55)
        ax.set_axisbelow(True)
    return ax


def save_fig(fig: plt.Figure, out_dir: Path, stem: str, png_dpi: int = 220) -> tuple[Path, Path]:
    """Export publication vector PDF and PNG preview."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(png_path, format="png", dpi=png_dpi, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return pdf_path, png_path


def make_figure(width: float = DOUBLE_COL_W, height: float = 2.40, nrows: int = 1, ncols: int = 1, **kwargs):
    """Create a styled IEEE figure and axes grid."""
    apply_ieee_style()
    return plt.subplots(nrows=nrows, ncols=ncols, figsize=(width, height), **kwargs)


def plot_curve_with_se(
    ax: plt.Axes,
    x: np.ndarray | list,
    mean: np.ndarray | list,
    se: np.ndarray | list,
    method: str,
    label_override: str | None = None,
    alpha_band: float = 0.14,
) -> None:
    """Plot mean curve with +-1 SE shaded band using dual-encoded method styling."""
    st = METHOD_STYLES[method]
    x_arr = np.asarray(x, float)
    m_arr = np.asarray(mean, float)
    s_arr = np.asarray(se, float)
    ax.plot(
        x_arr,
        m_arr,
        label=label_override or st["label"],
        color=st["color"],
        linestyle=st["ls"],
        marker=st["marker"],
        linewidth=st["lw"],
        markersize=st["ms"],
        markeredgewidth=0.6,
        markeredgecolor="white" if st["marker"] in {"o", "D", "s", "^", "v", "P"} else st["color"],
        zorder=st["zorder"],
    )
    if np.any(s_arr > 0):
        ax.fill_between(
            x_arr,
            m_arr - s_arr,
            m_arr + s_arr,
            color=st["color"],
            alpha=alpha_band,
            linewidth=0.0,
            zorder=st["zorder"] - 1,
        )


def add_panel_label(ax: plt.Axes, title: str) -> None:
    """Set concise panel subtitle (no top figure suptitle)."""
    ax.set_title(title, loc="left", fontsize=8.6, fontweight="bold", pad=5.0)


def _paths() -> tuple[Path, Path]:
    asset_dir = Path(__file__).resolve().parent
    return asset_dir, asset_dir.parent


def build_fig1(out_dir: Path | None = None) -> tuple[Path, Path]:
    """Figure 1: Motivated Example — Latency Inversion & Real Early-Abort Traces."""
    import json
    import sys

    asset_dir, main_root = _paths()
    if out_dir is None:
        out_dir = asset_dir / "figures"

    step6_2_dir = main_root / "experiments" / "step6_2_online_libero"
    if str(step6_2_dir) not in sys.path:
        sys.path.insert(0, str(step6_2_dir))
    if str(main_root / "experiments" / "step6_1_prototype") not in sys.path:
        sys.path.insert(0, str(main_root / "experiments" / "step6_1_prototype"))

    from eval_step6_2_bo import CONFIGS, SCENARIOS, load_ledger, replay_full_trace  # noqa: E402

    ledger, _ = load_ledger(step6_2_dir / "full_traces.jsonl")
    smoke = json.loads((step6_2_dir / "smoke_results.json").read_text(encoding="utf-8"))

    s_vals = [4, 8, 14, 22]
    k_vals = [2, 4, 7, 10]
    rew_mat = np.zeros((len(k_vals), len(s_vals)), dtype=int)
    safe_mat = np.zeros((len(k_vals), len(s_vals)), dtype=int)
    und_mat = np.zeros((len(k_vals), len(s_vals)), dtype=float)
    for r_i, k in enumerate(k_vals):
        for c_i, s in enumerate(s_vals):
            rows = [ledger[(*sc, s, k)] for sc in SCENARIOS]
            full = [replay_full_trace(row, 3, False) for row in rows]
            rew_mat[r_i, c_i] = sum(f.reward for f in full)
            safe_mat[r_i, c_i] = sum(f.safe for f in full)
            und_mat[r_i, c_i] = float(np.mean([row["steady_underrun_ratio"] for row in rows]))

    apply_ieee_style()
    fig = plt.figure(figsize=(DOUBLE_COL_W, 2.55))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.02, 1.08, 1.08], wspace=0.30)

    # Panel (a): 4x4 (s, K) heatmap
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.imshow(rew_mat, cmap="YlGnBu", vmin=0.0, vmax=6.8, origin="lower", aspect="auto")
    ax_a.set_xticks(range(len(s_vals)))
    ax_a.set_xticklabels([str(v) for v in s_vals])
    ax_a.set_yticks(range(len(k_vals)))
    ax_a.set_yticklabels([str(v) for v in k_vals])
    ax_a.set_xlabel("Chunk Length $s$")
    ax_a.set_ylabel("Denoising Steps $K$")
    add_panel_label(ax_a, "(a) Latency Inversion (LIBERO)")

    for r_i, k in enumerate(k_vals):
        for c_i, s in enumerate(s_vals):
            val = rew_mat[r_i, c_i]
            txt_col = "white" if val >= 5 else "#1B1B1B"
            is_tagged = (s, k) in {(4, 10), (22, 2), (14, 2)}
            ax_a.text(
                c_i,
                r_i - (0.09 if is_tagged else 0.0),
                f"{val}/8\n({safe_mat[r_i, c_i]}/8)",
                ha="center",
                va="center",
                fontsize=8.0,
                fontweight="bold" if (s, k) == (14, 2) else "normal",
                color=txt_col,
            )

    # Highlight (4,10) Default, (22,2) Drift, (14,2) Interior Sweet Spot
    highlights = [
        ((0, 3), OKABE_ITO["vermilion"], "--", 1.7, "Default"),
        ((3, 0), OKABE_ITO["orange"], ":", 1.6, "Drift"),
        ((2, 0), OKABE_ITO["blue"], "-", 2.1, "#1 Opt"),
    ]
    for (cx, cy), col, ls, lw, tag in highlights:
        rect = patches.Rectangle(
            (cx - 0.48, cy - 0.48), 0.96, 0.96,
            fill=False, edgecolor=col, linestyle=ls, linewidth=lw, zorder=5,
        )
        ax_a.add_patch(rect)
        ax_a.text(
            cx, cy + 0.34, tag, ha="center", va="center",
            fontsize=8.0, fontweight="bold",
            color="white" if (cx, cy) == (2, 0) else col,
        )

    # Panel (b): Unguarded Full-Horizon traces
    ax_b = fig.add_subplot(gs[0, 1])
    clean_ax(ax_b, grid_axis="y")
    ep_410_full = smoke["episodes"][0]
    ep_147_full = smoke["episodes"][2]
    t_410 = np.arange(1, len(ep_410_full["step_forces"]) + 1)
    t_147 = np.arange(1, len(ep_147_full["step_forces"]) + 1)
    ax_b.plot(t_410, ep_410_full["step_forces"], color=OKABE_ITO["vermilion"], lw=1.35, ls="-", label="(4,10) Full")
    ax_b.plot(t_147, ep_147_full["step_forces"], color=OKABE_ITO["orange"], lw=1.25, ls="--", label="(14,7) Full")
    ax_b.axhline(50.0, color=OKABE_ITO["slate"], ls=":", lw=1.0)
    ax_b.text(4, 64, "50 N Guard-3", fontsize=8.0, color=OKABE_ITO["slate"])

    ax_b.annotate(
        "487.5 N\n(1,673 N$\\cdot$steps, 20.6 s)",
        xy=(121, 487.5), xytext=(6, 350),
        fontsize=7.6, color=OKABE_ITO["vermilion"], fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=OKABE_ITO["vermilion"], lw=0.9),
    )
    ax_b.annotate(
        "236.7 N\n(499 N$\\cdot$steps,\n16.3 s)",
        xy=(41, 236.7), xytext=(50, 252),
        fontsize=7.6, color="#A86D00",
        arrowprops=dict(arrowstyle="->", color="#A86D00", lw=0.9),
    )
    ax_b.set_xlim(0, 166)
    ax_b.set_ylim(0, 540)
    ax_b.set_xticks([0, 40, 80, 120, 160])
    ax_b.set_xlabel("Control Step $t$")
    ax_b.set_ylabel("Contact Force (N)")
    add_panel_label(ax_b, "(b) Full-Horizon BO (Fails)")
    ax_b.legend(loc="upper left", frameon=True, fontsize=8.0, handlelength=1.4)

    # Panel (c): Guarded Early-Abort CensoredSafeBO traces
    ax_c = fig.add_subplot(gs[0, 2], sharey=ax_b)
    clean_ax(ax_c, grid_axis="y")
    ep_410_ea = smoke["episodes"][1]
    ep_147_ea = smoke["episodes"][3]
    ep_142_ea = smoke["episodes"][4]

    for ep, col, ls, lbl, mkr in (
        (ep_410_ea, OKABE_ITO["vermilion"], "-", "(4,10) Timing", "X"),
        (ep_147_ea, OKABE_ITO["orange"], "--", "(14,7) Force", "X"),
        (ep_142_ea, OKABE_ITO["blue"], "-", "(14,2) Safe", "o"),
    ):
        f = np.asarray(ep["step_forces"], float)
        t = np.arange(1, len(f) + 1)
        ax_c.plot(t, f, color=col, ls=ls, lw=1.5, label=lbl)
        ax_c.scatter([t[-1]], [f[-1]], color=col, marker=mkr, s=34, zorder=6, edgecolor="white", linewidth=0.5)

    ax_c.axhline(50.0, color=OKABE_ITO["slate"], ls=":", lw=1.0)
    ax_c.annotate(
        "Force Abort @41\n(196 N$\\cdot$steps, -46% $t$)",
        xy=(41, 246.0), xytext=(46, 290),
        fontsize=7.6, color="#A86D00",
        arrowprops=dict(arrowstyle="->", color="#A86D00", lw=0.9),
    )
    ax_c.annotate(
        "Timing Abort @47\n(0.02 N, -48% $t$)",
        xy=(47, 3.0), xytext=(54, 155),
        fontsize=8.0, color=OKABE_ITO["vermilion"],
        arrowprops=dict(arrowstyle="->", color=OKABE_ITO["vermilion"], lw=0.9),
    )
    ax_c.annotate(
        "(14,2) Safe @80\n(6.1 N, 0 underrun)",
        xy=(80, 6.1), xytext=(64, 68),
        fontsize=8.0, color=OKABE_ITO["blue"], fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=OKABE_ITO["blue"], lw=0.9),
    )
    ax_c.set_xlim(0, 166)
    ax_c.set_xticks([0, 40, 80, 120, 160])
    ax_c.set_xlabel("Control Step $t$")
    plt.setp(ax_c.get_yticklabels(), visible=False)
    add_panel_label(ax_c, "(c) CensoredSafeBO (M1+M2)")
    ax_c.legend(loc="upper right", frameon=True, fontsize=8.0, handlelength=1.4)

    return save_fig(fig, out_dir, "fig1_motivated_example")


def build_fig3(out_dir: Path | None = None) -> tuple[Path, Path]:
    """Figure 3: Theorem 1 Fisher Information & Proposition 3 Overshoot Bias."""
    import json
    import sys

    asset_dir, main_root = _paths()
    if out_dir is None:
        out_dir = asset_dir / "figures"

    theory_dir = main_root / "theory"
    if str(theory_dir) not in sys.path:
        sys.path.insert(0, str(theory_dir))
    import verify_fisher_theorem as vft  # noqa: E402
    from scipy.special import ndtr  # noqa: E402

    gap3_data = json.loads((asset_dir / "gap3_ablations_results.json").read_text(encoding="utf-8"))
    calib = gap3_data["gap3a"]["static_128_trace_calib"]

    apply_ieee_style()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(DOUBLE_COL_W, 2.40), gridspec_kw={"wspace": 0.26})

    # Panel (a): Theorem 1 normalized Fisher information
    clean_ax(ax_a, grid_axis="y")
    sigma_z, gamma, sigma_s = 0.4, 1.2, 0.5
    u = np.linspace(-5.0, 5.0, 401)
    f = u * sigma_z
    i_prob = (sigma_z**2) * vft.fisher_probit_closed(f, sigma_z)
    i_tobit = (sigma_z**2) * vft.fisher_tobit_closed(f, sigma_z)
    i_dual = (sigma_z**2) * (vft.fisher_tobit_closed(f, sigma_z) + vft.fisher_surv_closed(f, gamma, sigma_s))

    ax_a.plot(u, i_dual, color=OKABE_ITO["bluish_green"], ls="-.", lw=1.7, label="Dual-Censored")
    ax_a.plot(u, i_tobit, color=OKABE_ITO["blue"], ls="-", lw=2.0, label="Tobit ($b_i=0$, Ours)")
    ax_a.plot(u, i_prob, color=OKABE_ITO["reddish_purple"], ls=":", lw=1.8, label="0/1 Probit (SF-GP-UCB)")
    ax_a.fill_between(u, i_prob, i_tobit, color=OKABE_ITO["blue"], alpha=0.14, label="$\\Delta(u) > 0$ (Thm. 1)")

    ax_a.axvline(0.0, color=OKABE_ITO["slate"], ls="--", lw=0.9)
    ax_a.text(-4.75, 2.52, "Safe ($u < 0$)", fontsize=8.0, color=OKABE_ITO["slate"])
    ax_a.text(2.15, 0.52, "Unsafe\n($u > 0$)", fontsize=8.0, color=OKABE_ITO["slate"])
    ax_a.annotate("Tobit $\\to 1$", xy=(-4.1, 1.0), xytext=(-4.7, 1.26),
                  fontsize=8.0, color=OKABE_ITO["blue"],
                  arrowprops=dict(arrowstyle="->", color=OKABE_ITO["blue"], lw=0.8))
    ax_a.annotate("Probit $\\to 0$", xy=(-2.6, 0.04), xytext=(-3.6, 0.35),
                  fontsize=8.0, color=OKABE_ITO["reddish_purple"],
                  arrowprops=dict(arrowstyle="->", color=OKABE_ITO["reddish_purple"], lw=0.8))

    ax_a.set_xlim(-5.0, 5.0)
    ax_a.set_ylim(0.0, 2.85)
    ax_a.set_xlabel("Normalized Latent Risk Margin $u = f / \\sigma_z$")
    ax_a.set_ylabel("Normalized Fisher Info. $\\sigma_z^2 I(f)$")
    add_panel_label(ax_a, "(a) Theorem 1: Fisher Information Dominance")
    ax_a.legend(loc="upper right", fontsize=8.0, framealpha=0.95, handlelength=1.5)

    # Panel (b): Proposition 3 P_safe calibration MSE (b_i=0 vs b_i=R) + LIBERO 128-trace inset
    clean_ax(ax_b, grid_axis="y")
    rng = np.random.default_rng(20261208)
    sigma_p3 = 0.45
    f_grid = np.linspace(-0.5, 0.5, 15)
    mse_exact_curve = []
    mse_over_curve = []
    for f_star in f_grid:
        p_true = float(ndtr(-f_star / sigma_p3))
        fe, fo = [], []
        for _ in range(80):
            z = f_star + rng.normal(0.0, sigma_p3, size=1500)
            c = z > 0.0
            r = vft._simulate_jump_overshoots(rng, z)
            fe.append(vft._solve_1d_tobit_mle(z, c, np.zeros_like(z), sigma_p3))
            fo.append(vft._solve_1d_tobit_mle(z, c, r, sigma_p3))
        pe = ndtr(-np.asarray(fe) / sigma_p3)
        po = ndtr(-np.asarray(fo) / sigma_p3)
        mse_exact_curve.append(float(np.mean((pe - p_true) ** 2)))
        mse_over_curve.append(float(np.mean((po - p_true) ** 2)))

    ax_b.plot(f_grid, mse_over_curve, color=OKABE_ITO["vermilion"], ls="--", marker="s", ms=3.8, lw=1.7,
              label="Overshoot ($b_i = R > 0$)")
    ax_b.plot(f_grid, mse_exact_curve, color=OKABE_ITO["blue"], ls="-", marker="o", ms=3.8, lw=2.0,
              label="Fixed ($b_i = 0$, Ours)")
    ax_b.axvline(0.0, color=OKABE_ITO["slate"], ls="--", lw=0.9)
    ax_b.set_xlim(-0.52, 0.52)
    ax_b.set_ylim(-0.0008, 0.021)
    ax_b.set_xlabel("True Latent Risk $f^*$")
    ax_b.set_ylabel("$P_{\\mathrm{safe}}$ Calibration MSE ($\\downarrow$)")
    add_panel_label(ax_b, "(b) Proposition 3: Overshoot Bias Removal")
    ax_b.legend(loc="lower right", fontsize=8.0, framealpha=0.94, handlelength=1.5)

    # Inset: Real 128-trace LIBERO calibration MSE shifted cleanly away from outer Y ticks
    ax_in = ax_b.inset_axes([0.16, 0.50, 0.34, 0.43])
    clean_ax(ax_in, grid_axis="y")
    mse_b0 = calib["combined_safety_mse_b0"]
    mse_bR = calib["combined_safety_mse_bR"]
    ratio = calib["combined_ratio"]
    bars = ax_in.bar(
        [0, 1], [mse_b0, mse_bR], width=0.54,
        color=[OKABE_ITO["blue"], OKABE_ITO["vermilion"]],
        edgecolor="#222222", linewidth=0.6,
    )
    ax_in.set_xticks([0, 1])
    ax_in.set_xticklabels(["$b_i=0$", "$b_i=R$"], fontsize=8.0)
    ax_in.set_ylim(0.0, mse_bR * 1.35)
    ax_in.set_yticks([0.0, 0.015, 0.030])
    ax_in.set_yticklabels(["0", ".015", ".030"], fontsize=8.0)
    ax_in.set_title(f"LIBERO ({ratio:.1f}$\\times$)", fontsize=8.0, pad=2.5)
    for rect, val in zip(bars, (mse_b0, mse_bR)):
        ax_in.text(rect.get_x() + rect.get_width() / 2.0, val + 0.001, f"{val:.4f}",
                   ha="center", va="bottom", fontsize=8.0)

    return save_fig(fig, out_dir, "fig3_theory_mechanism")


def build_fig4(out_dir: Path | None = None) -> tuple[Path, Path]:
    """Figure 4: Step 6.1 Synthetic Early-Abort Benchmark (90 configs, 30 seeds)."""
    import json

    asset_dir, main_root = _paths()
    if out_dir is None:
        out_dir = asset_dir / "figures"

    synth = json.loads((main_root / "experiments" / "step6_1_prototype" / "synth_step6_1_results.json").read_text(encoding="utf-8"))
    tables = synth["tables"]
    budgets = [60, 120, 180, 240]

    apply_ieee_style()
    fig = plt.figure(figsize=(DOUBLE_COL_W, 2.35))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.18, 0.90, 0.98], wspace=0.40)

    # Panel (a): Wall-clock learning curve
    ax_a = fig.add_subplot(gs[0, 0])
    clean_ax(ax_a, grid_axis="y")
    curve_methods = [
        "Ours-DualCensored",
        "Ours-Tobit",
        "EA-Clipped-Naive",
        "MeanDelay-CBO",
        "EA-Probit-01",
        "EA-Drop-Aborted",
    ]
    for m in curve_methods:
        means = [tables[m]["rollout"][str(b)]["safe_success"]["mean"] for b in budgets]
        ses = [tables[m]["rollout"][str(b)]["safe_success"]["se"] for b in budgets]
        plot_curve_with_se(ax_a, budgets, means, ses, m)

    ax_a.set_xticks(budgets)
    ax_a.set_xlim(52, 248)
    ax_a.set_ylim(0.50, 0.82)
    ax_a.set_xlabel("Rollout Budget (s)")
    ax_a.set_ylabel("Constrained Safe Success ($\\uparrow$)")
    ax_a.text(145, 0.515, "Default (4,10) = 0.00", fontsize=8.0, color=OKABE_ITO["slate"])
    add_panel_label(ax_a, "(a) Learning Curve (30 Seeds)")

    # Panel (b): Safety Brier calibration bars (240s rollout)
    ax_b = fig.add_subplot(gs[0, 1])
    clean_ax(ax_b, grid_axis="x")
    brier_methods = [
        ("Ours-DualCensored", "Ours-Dual"),
        ("MeanDelay-CBO", "MeanDelay"),
        ("Ours-Tobit", "Ours-Tobit"),
        ("EA-Probit-01", "EA-Probit"),
        ("EA-Clipped-Naive", "Clipped"),
        ("EA-Drop-Aborted", "Drop"),
    ]
    y_pos = np.arange(len(brier_methods))
    b_means = [tables[m]["rollout"]["240"]["brier"]["mean"] for m, _ in brier_methods]
    b_ses = [tables[m]["rollout"]["240"]["brier"]["se"] for m, _ in brier_methods]
    b_cols = [METHOD_STYLES[m]["color"] for m, _ in brier_methods]
    ax_b.barh(
        y_pos, b_means, xerr=b_ses, height=0.60,
        color=b_cols, edgecolor="#222222", linewidth=0.6,
        error_kw=dict(ecolor="#222222", lw=0.8, capsize=2.0),
    )
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([lbl for _, lbl in brier_methods], fontsize=8.0)
    ax_b.invert_yaxis()
    ax_b.set_xlim(0.0, 0.255)
    ax_b.set_xlabel("Safety Brier Score ($\\downarrow$)")
    add_panel_label(ax_b, "(b) Boundary Calibration")
    for y, val, se in zip(y_pos, b_means, b_ses):
        ax_b.text(val + se + 0.005, y, f"{val:.3f}", va="center", ha="left", fontsize=8.0)

    # Panel (c): Log-scale exploration excess damage + severe crashes
    ax_c = fig.add_subplot(gs[0, 2])
    clean_ax(ax_c, grid_axis="x")
    dmg_methods = [
        ("Ours-DualCensored", "Ours-Dual"),
        ("Ours-Tobit", "Ours-Tobit"),
        ("EA-Probit-01", "EA-Probit"),
        ("MeanDelay-CBO", "MeanDelay"),
        ("Unsafe-EI-BO", "Unsafe-EI"),
        ("Default-(4,10)", "Default"),
    ]
    y_d = np.arange(len(dmg_methods))
    d_means = [tables[m]["rollout"]["240"]["damage"]["mean"] for m, _ in dmg_methods]
    d_sevs = [tables[m]["rollout"]["240"]["severe"]["mean"] for m, _ in dmg_methods]
    d_cols = [METHOD_STYLES[m]["color"] for m, _ in dmg_methods]
    ax_c.barh(y_d, d_means, height=0.60, color=d_cols, edgecolor="#222222", linewidth=0.6)
    ax_c.set_xscale("log")
    ax_c.set_xlim(0.15, 2.5e5)
    ax_c.set_xticks([1e0, 1e1, 1e2, 1e3, 1e4])
    ax_c.set_yticks(y_d)
    ax_c.set_yticklabels([lbl for _, lbl in dmg_methods], fontsize=8.0)
    ax_c.invert_yaxis()
    ax_c.set_xlabel("Excess Damage (log scale, $\\downarrow$)")
    add_panel_label(ax_c, "(c) Exploration Damage")
    for y, dmg, sev in zip(y_d, d_means, d_sevs):
        sev_str = f"{sev:.0f}" if sev >= 10 else f"{sev:.1f}"
        dmg_str = f"{dmg:.2f}" if dmg < 10 else f"{dmg:,.0f}"
        ax_c.text(dmg * 1.30, y, f"{dmg_str} ({sev_str} sev.)", va="center", ha="left", fontsize=8.0)

    # Callout for 1,956x reduction placed cleanly in open upper-right whitespace
    ax_c.annotate(
        "1,956$\\times$ drop\n(587 $\\to$ 0.30)",
        xy=(150.0, 0.15), xytext=(650.0, 1.55),
        fontsize=8.0, fontweight="bold", color=OKABE_ITO["blue"],
        arrowprops=dict(arrowstyle="->", color=OKABE_ITO["blue"], lw=1.0),
    )

    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07),
        ncol=6, frameon=True, fontsize=8.0, handlelength=1.4, columnspacing=0.65, handletextpad=0.4,
    )

    return save_fig(fig, out_dir, "fig4_synthetic_benchmark")


if __name__ == "__main__":
    p1 = build_fig1()
    p3 = build_fig3()
    p4 = build_fig4()
    print("Generated:", p1, p3, p4)
