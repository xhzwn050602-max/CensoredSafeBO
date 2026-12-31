"""Programmatic builder for Figure 2 (vector architecture) and LaTeX Tables 1–3.

Strict zero-GPU CPU-only script for CensoredSafeBO.
Reads ground-truth data directly from:
  - experiments/step6_2_online_libero/step6_2_bo_results_v2.json
  - paper_assets/gap3_ablations_results.json
Reuses OKABE_ITO and apply_ieee_style() from paper_assets/plot_utils.py.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
import numpy as np
from scipy.stats import wilcoxon

from plot_utils import DOUBLE_COL_W, OKABE_ITO, apply_ieee_style


ROOT = Path(__file__).resolve().parent.parent
ASSET_DIR = Path(__file__).resolve().parent
FIG_DIR = ASSET_DIR / "figures"
TAB_DIR = ASSET_DIR / "tables"

STEP6_2_JSON = ROOT / "experiments" / "step6_2_online_libero" / "step6_2_bo_results_v2.json"
GAP3_JSON = ASSET_DIR / "gap3_ablations_results.json"


# ---------------------------------------------------------------------------
# Figure 2: Two-Stage CensoredSafeBO Architecture Schematic (Paradigm C)
# ---------------------------------------------------------------------------

def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    lines: list[tuple[str, dict[str, Any]]],
    facecolor: str = "#FFFFFF",
    edgecolor: str = "#333333",
    lw: float = 0.9,
    ls: str = "-",
    rounding: float = 0.04,
    zorder: int = 3,
) -> None:
    """Draw a rounded box with vertically centered styled text lines."""
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(box)
    n = len(lines)
    if n == 0:
        return
    # Distribute line centers cleanly inside box height
    if n == 1:
        ys = [y + 0.5 * h]
    elif n == 2:
        ys = [y + 0.64 * h, y + 0.32 * h]
    elif n == 3:
        ys = [y + 0.76 * h, y + 0.49 * h, y + 0.22 * h]
    else:
        ys = np.linspace(y + 0.80 * h, y + 0.18 * h, n)

    cx = x + 0.5 * w
    for cy, (txt, kw) in zip(ys, lines):
        ax.text(
            cx,
            cy,
            txt,
            ha="center",
            va="center",
            zorder=zorder + 1,
            **kw,
        )


def _draw_arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str = "#333333",
    lw: float = 0.95,
    ls: str = "-",
    rad: float = 0.0,
    zorder: int = 4,
    mutation_scale: float = 8.5,
) -> None:
    """Draw a crisp vector arrow between two coordinates."""
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>,head_length=4.0,head_width=2.4",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        mutation_scale=mutation_scale,
        zorder=zorder,
    )
    ax.add_patch(arr)


def build_fig2(out_dir: Path = FIG_DIR) -> tuple[Path, Path, Path]:
    """Generate vector PDF, SVG, and 220-DPI PNG for Figure 2."""
    apply_ieee_style()
    W, H = DOUBLE_COL_W, 3.00
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, W)
    ax.set_ylim(0.0, H)
    ax.axis("off")

    blue = OKABE_ITO["blue"]        # #0072B2
    green = OKABE_ITO["bluish_green"]  # #009E73
    vermilion = OKABE_ITO["vermilion"]  # #D55E00
    dark = "#222222"
    slate = "#4D4D4D"

    # Font specs (>= 8.0 pt everywhere)
    f_band = dict(fontsize=8.5, fontweight="bold")
    f_title = dict(fontsize=8.0, fontweight="bold", color=dark)
    f_sub = dict(fontsize=8.0, color="#333333")
    f_note = dict(fontsize=8.0, style="italic", color=slate)

    # -----------------------------------------------------------------------
    # TOP BAND — Stage 1: Offline Timing Prior (M1, ~15.8 s, 0 Physical Risk)
    # -----------------------------------------------------------------------
    s1_x, s1_y, s1_w, s1_h = 0.04, 2.02, W - 0.08, 0.94
    s1_bg = FancyBboxPatch(
        (s1_x, s1_y),
        s1_w,
        s1_h,
        boxstyle="round,pad=0.0,rounding_size=0.06",
        facecolor="#F2F7FB",
        edgecolor=blue,
        linewidth=0.95,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(s1_bg)
    ax.text(
        s1_x + 0.10,
        s1_y + s1_h - 0.11,
        "Stage 1: Offline Timing Prior (M1, ~15.8 s, 0 Physical Risk)",
        ha="left",
        va="center",
        color=blue,
        zorder=2,
        **f_band,
    )

    by1, bh1 = 2.10, 0.62
    # Box 1
    b1_x, b1_w = 0.14, 1.56
    _draw_box(
        ax, b1_x, by1, b1_w, bh1,
        [
            ("Frozen Pretrained VLA", f_title),
            (r"SmolVLA $(s, K)$ /", f_sub),
            (r"OpenVLA-OFT $(s, \rho)$", f_sub),
        ],
        facecolor="#FFFFFF", edgecolor="#6B9AC4", lw=0.85,
    )
    # Box 2
    b2_x, b2_w = 1.88, 1.48
    _draw_box(
        ax, b2_x, by1, b2_w, bh1,
        [
            (r"$m = 10$ Open-Loop", f_title),
            ("Forward Passes", f_title),
            ("Zero closed-loop contact", f_sub),
        ],
        facecolor="#FFFFFF", edgecolor="#6B9AC4", lw=0.85,
    )
    # Box 3
    b3_x, b3_w = 3.54, 1.56
    _draw_box(
        ax, b3_x, by1, b3_w, bh1,
        [
            ("Empirical Latency", f_title),
            (r"$\hat{P}_m(d \mid x)$", f_sub),
            ("Real GPU clock", f_sub),
        ],
        facecolor="#FFFFFF", edgecolor="#6B9AC4", lw=0.85,
    )
    # Box 4
    b4_x, b4_w = 5.28, 1.74
    _draw_box(
        ax, b4_x, by1, b4_w, bh1,
        [
            ("M1: Queueing-Renewal", dict(fontsize=8.0, fontweight="bold", color=blue)),
            ("Prior", dict(fontsize=8.0, fontweight="bold", color=blue)),
            (r"$\hat{u}_{\mathrm{emp}}(x) \rightarrow P_{\mathrm{time}}(x)$", f_sub),
        ],
        facecolor="#E8F2FA", edgecolor=blue, lw=1.15,
    )
    # Crisp badge on top-right of Stage 1 band above/corner of Box 4
    badge_x, badge_y, badge_w, badge_h = 5.76, 2.75, 1.26, 0.18
    _draw_box(
        ax, badge_x, badge_y, badge_w, badge_h,
        [(r"$r = 0.9996$, Thm. 2", dict(fontsize=8.0, fontweight="bold", color="#FFFFFF"))],
        facecolor=blue, edgecolor=blue, lw=0.6, rounding=0.05, zorder=5,
    )

    cy1 = by1 + 0.5 * bh1
    _draw_arrow(ax, (b1_x + b1_w, cy1), (b2_x, cy1), color=blue, lw=1.0)
    _draw_arrow(ax, (b2_x + b2_w, cy1), (b3_x, cy1), color=blue, lw=1.0)
    _draw_arrow(ax, (b3_x + b3_w, cy1), (b4_x, cy1), color=blue, lw=1.0)

    # -----------------------------------------------------------------------
    # BOTTOM BAND — Stage 2: Online Guarded Censored Safe BO (M2, Budget B_wall)
    # -----------------------------------------------------------------------
    s2_x, s2_y, s2_w, s2_h = 0.04, 0.04, W - 0.08, 1.90
    s2_bg = FancyBboxPatch(
        (s2_x, s2_y),
        s2_w,
        s2_h,
        boxstyle="round,pad=0.0,rounding_size=0.06",
        facecolor="#FAFAFA",
        edgecolor=slate,
        linewidth=0.95,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(s2_bg)
    ax.text(
        s2_x + 0.10,
        s2_y + s2_h - 0.11,
        r"Stage 2: Online Guarded Censored Safe BO (M2, Budget $B_{\mathrm{wall}}$)",
        ha="left",
        va="center",
        color=dark,
        zorder=2,
        **f_band,
    )

    # Column 1: Select Config x_t
    c1_x, c1_y, c1_w, c1_h = 0.12, 0.96, 0.78, 0.52
    _draw_box(
        ax, c1_x, c1_y, c1_w, c1_h,
        [("Select", f_title), (r"Config $x_t$", f_title)],
        facecolor="#FFFFFF", edgecolor=slate, lw=0.9,
    )

    # Column 2: Closed-Loop Rollout
    c2_x, c2_y, c2_w, c2_h = 1.04, 0.94, 0.98, 0.56
    _draw_box(
        ax, c2_x, c2_y, c2_w, c2_h,
        [("Closed-Loop", f_title), ("Rollout", f_title), ("VLA + MuJoCo", f_sub)],
        facecolor="#FFFFFF", edgecolor=slate, lw=0.9,
    )
    _draw_arrow(ax, (c1_x + c1_w, c1_y + 0.5 * c1_h), (c2_x, c2_y + 0.5 * c2_h), color=dark)

    # Column 3: Decision Diamond (Guardrail r_t > 1?)
    d_cx, d_cy = 2.58, 1.22
    d_hw, d_hh = 0.43, 0.32
    diamond = Polygon(
        [(d_cx - d_hw, d_cy), (d_cx, d_cy + d_hh), (d_cx + d_hw, d_cy), (d_cx, d_cy - d_hh)],
        closed=True,
        facecolor="#FFF8E7",
        edgecolor="#B27600",
        linewidth=1.0,
        zorder=3,
    )
    ax.add_patch(diamond)
    ax.text(d_cx, d_cy + 0.06, "Guardrail", ha="center", va="center", zorder=4, **f_title)
    ax.text(d_cx, d_cy - 0.08, r"$r_t > 1$?", ha="center", va="center", zorder=4, **f_title)
    ax.text(
        d_cx, d_cy - d_hh - 0.10,
        "50 N / Jerk / Underrun",
        ha="center", va="center", zorder=4, fontsize=8.0, color="#5A4500",
    )
    _draw_arrow(ax, (c2_x + c2_w, d_cy), (d_cx - d_hw, d_cy), color=dark)

    # Column 4: Two branches (Safe vs Abort)
    br_x, br_w = 3.24, 1.30
    # Top branch: No (Safe, c_i = 0)
    safe_y, safe_h = 1.28, 0.44
    _draw_box(
        ax, br_x, safe_y, br_w, safe_h,
        [("Full Rollout", dict(fontsize=8.0, fontweight="bold", color=green)),
         (r"Exact $z_i \leq 0,\; y_i$", f_sub)],
        facecolor="#EEF9F5", edgecolor=green, lw=0.95,
    )
    # Orthogonal routed arrow from diamond top to Safe box left
    ax.plot([d_cx, d_cx], [d_cy + d_hh, safe_y + 0.5 * safe_h], color=green, lw=1.0, zorder=3)
    _draw_arrow(ax, (d_cx, safe_y + 0.5 * safe_h), (br_x, safe_y + 0.5 * safe_h), color=green, lw=1.0)
    ax.text(
        d_cx + 0.04, safe_y + 0.5 * safe_h + 0.08,
        r"No ($c_i=0$)",
        ha="left", va="bottom", fontsize=8.0, fontweight="bold", color=green, zorder=5,
    )

    # Bottom branch: Yes (Abort tau_i < T_max, c_i = 1)
    ab_y, ab_h = 0.54, 0.58
    _draw_box(
        ax, br_x, ab_y, br_w, ab_h,
        [("Immediate Halt", dict(fontsize=8.0, fontweight="bold", color=vermilion)),
         (r"Save $T_{\max} - \tau_i$ steps", f_sub),
         (r"$Z_i \geq b_i = 0,\; y_i = 0$", f_sub)],
        facecolor="#FDF3EC", edgecolor=vermilion, lw=0.95,
    )
    # Orthogonal routed arrow from diamond bottom-right? Wait: at d_cy - d_hh - 0.10 we have the 50 N label!
    # So route from the right-lower edge or slightly right of the label, or place label slightly left!
    # Actually let's route from diamond right vertex? Wait: right vertex is (d_cx + d_hw, d_cy) = (3.01, 1.22).
    # From (3.01, 1.22) down to y=0.83 and right to br_x=3.24 avoids the bottom label completely!
    # Better yet: put "50 N / Jerk / Underrun" cleanly to the LEFT of bottom vertex or move diamond up by 0.04 and route from right vertex!
    ax.plot([d_cx + d_hw, d_cx + d_hw + 0.09, d_cx + d_hw + 0.09], [d_cy, d_cy, ab_y + 0.5 * ab_h],
            color=vermilion, lw=1.0, zorder=3)
    _draw_arrow(ax, (d_cx + d_hw + 0.09, ab_y + 0.5 * ab_h), (br_x, ab_y + 0.5 * ab_h), color=vermilion, lw=1.0)
    ax.text(
        d_cx + d_hw + 0.06, ab_y + 0.5 * ab_h - 0.12,
        r"Yes (Abort $c_i=1$)",
        ha="center", va="top", fontsize=8.0, fontweight="bold", color=vermilion, zorder=5,
    )

    # Column 5: M2.2 Fixed-Threshold Tobit-GP (top-right of Stage 2)
    m22_x, m22_y, m22_w, m22_h = 4.72, 1.06, 1.44, 0.66
    _draw_box(
        ax, m22_x, m22_y, m22_w, m22_h,
        [("M2.2: Fixed-Threshold", dict(fontsize=8.0, fontweight="bold", color=blue)),
         ("Tobit-GP ($b_i = 0$)", dict(fontsize=8.0, fontweight="bold", color=blue)),
         ("Strict Log-Concave Laplace", f_sub),
         ("Prop. 1, Thm. 1, Prop. 3", f_note)],
        facecolor="#EBF4FB", edgecolor=blue, lw=1.25,
    )
    # Merge arrows from Safe & Abort into M2.2
    _draw_arrow(ax, (br_x + br_w, safe_y + 0.5 * safe_h), (m22_x, safe_y + 0.5 * safe_h), color=green, lw=0.95)
    ax.plot([br_x + br_w, br_x + br_w + 0.08, br_x + br_w + 0.08],
            [ab_y + 0.5 * ab_h, ab_y + 0.5 * ab_h, 1.18], color=vermilion, lw=0.95, zorder=3)
    _draw_arrow(ax, (br_x + br_w + 0.08, 1.18), (m22_x, 1.18), color=vermilion, lw=0.95)

    # M2.3 Cost-Free CEI (lower-right of Stage 2, wide enough for equation + tag)
    m23_x, m23_y, m23_w, m23_h = 4.24, 0.24, 2.02, 0.60
    _draw_box(
        ax, m23_x, m23_y, m23_w, m23_h,
        [("M2.3: Cost-Free CEI", dict(fontsize=8.0, fontweight="bold", color=dark)),
         (r"$\alpha_{\mathrm{CEI}}(x) = \mathrm{EI}_f(x)\cdot P_{\mathrm{time}}(x)\cdot P_{\mathrm{phys}}(x)$", f_sub),
         (r"No $1/\hat{w}(x)$ trap (Prop. 2)", f_note)],
        facecolor="#FFFFFF", edgecolor=blue, lw=1.1,
    )

    # Arrow from M2.2 down to M2.3 labeled P_phys^Tobit(x)
    pphys_x = 5.38
    _draw_arrow(ax, (pphys_x, m22_y), (pphys_x, m23_y + m23_h), color=blue, lw=1.05)
    ax.text(
        pphys_x - 0.05, 0.94,
        r"$P_{\mathrm{phys}}^{\mathrm{Tobit}}(x)$",
        ha="right", va="center", fontsize=8.0, fontweight="bold", color=blue, zorder=5,
    )

    # Downward arrow from Stage 1 M1 (Box 4) straight down to M2.3 labeled P_time(x)
    ptime_x = 6.21
    _draw_arrow(ax, (ptime_x, by1), (ptime_x, m23_y + m23_h), color=blue, lw=1.15)
    ax.text(
        ptime_x + 0.05, 1.48,
        r"$P_{\mathrm{time}}(x)$",
        ha="left", va="center", fontsize=8.0, fontweight="bold", color=blue, zorder=5,
    )

    # Exit box on right: Safe Recommended x*
    out_x, out_y, out_w, out_h = 6.40, 0.26, 0.64, 0.56
    _draw_box(
        ax, out_x, out_y, out_w, out_h,
        [("Safe", dict(fontsize=8.0, fontweight="bold", color=green)),
         ("Rec.", dict(fontsize=8.0, fontweight="bold", color=green)),
         (r"$x^\star$", dict(fontsize=8.5, fontweight="bold", color=green))],
        facecolor="#EEF9F5", edgecolor=green, lw=1.15,
    )
    _draw_arrow(ax, (m23_x + m23_w, m23_y + 0.5 * m23_h), (out_x, out_y + 0.5 * out_h), color=green, lw=1.0)

    # Feedback loop arrow from M2.3 left edge back to Select Config x_t
    loop_y = 0.14
    sx_center = c1_x + 0.5 * c1_w
    ax.plot([m23_x, m23_x - 0.12, m23_x - 0.12, sx_center],
            [0.44, 0.44, loop_y, loop_y], color=dark, lw=1.0, zorder=3)
    _draw_arrow(ax, (sx_center, loop_y), (sx_center, c1_y), color=dark, lw=1.0)
    ax.text(
        2.35, loop_y + 0.05,
        r"$t \leftarrow t + 1$ while wall $< B_{\mathrm{wall}}$",
        ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=dark,
        bbox=dict(boxstyle="round,pad=0.12", facecolor="#FAFAFA", edgecolor="none"),
        zorder=4,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "fig2_architecture.pdf"
    png_path = out_dir / "fig2_architecture.png"
    svg_path = out_dir / "fig2_architecture.svg"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(png_path, format="png", dpi=220, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(svg_path, format="svg", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return pdf_path, png_path, svg_path


if __name__ == "__main__":
    p_pdf, p_png, p_svg = build_fig2()
    print("Generated Figure 2:", p_pdf, p_png, p_svg)
