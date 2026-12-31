"""Build the unified, audited three-panel data figures (Figs. 3-7) for the EAAI manuscript.

Visual System (100% consistent across all five figures):
  - All structural chrome & text (x/y axis labels, tick labels, bar labels, titles,
    legends, left/bottom spines): crisp pure black (#000000).
  - Pure white panel backgrounds (no random tinted background washes).
  - All subpanel titles (a), (b), (c): centered above each axes.
  - All legends: uniformly placed BELOW the plots, dead-centered under their panel
    (or dead-centered across the figure when shared), on a single aligned baseline.
  - Strict 4-color semantic palette + structured neutral slate-grays (zero hue reuse):
      * Deep Cobalt (#1B5E9E): Ours-Tobit / Fixed b_i=0 (+ Ice/Sky tints for paired
        budgets 180s/240s, unseen states, and ordered sequential chunk length s).
      * Deep Teal (#1F8A70): Zero-oracle Emp. M1 & Ours-DualCensored ONLY.
      * Brick Terracotta (#C84B31): MeanDelay-CBO / Full-Horizon / Overshoot b_i=R / Unsafe.
      * Muted Plum (#7A5EA6): EA-Probit-01 ONLY.
      * Structured Neutral Grays (#374151..#D1D8E2): All secondary baselines.
      * Gold (#D49424): Optimum star marker ONLY.

Run: python paper_assets/plot_data_figs_v3.py [3 4 5 6 7]
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullLocator, PercentFormatter
from matplotlib.text import Text
from matplotlib.transforms import Bbox
import numpy as np
from scipy.interpolate import PchipInterpolator, RegularGridInterpolator
from scipy.special import ndtr

ASSETS = Path(__file__).resolve().parent
ROOT = ASSETS.parent
EXPERIMENTS = ROOT / "experiments"
STEP61 = EXPERIMENTS / "step6_1_prototype"
STEP62 = EXPERIMENTS / "step6_2_online_libero"
STEP63 = EXPERIMENTS / "step6_3_fastvla"
STEP64 = EXPERIMENTS / "step6_4_rebuttal_strengthening"
P1 = STEP64 / "gpu_p1"
OUT = ASSETS / "figures_v3"
DPI = 300
WIDTH = 7.22

# Pure black structural chrome + structured neutral gray hierarchy
BLACK = "#000000"
CHARCOAL = "#374151"
SLATE = "#525D6E"
MID = "#7A8596"
LIGHT = "#A3AEBE"
PALE = "#CBD5E1"
GRID = "#E5E7EB"

# Strict 4-color semantic palette
COBALT, SKY, BLUE_TINT = "#1B5E9E", "#6EA8DA", "#EBF3FA"
BLUE_FILL = "#DCEBFA"
TEAL, TEAL_TINT = "#1F8A70", "#E6F5F0"
TERRA, RED_TINT = "#C84B31", "#FCECE8"
PLUM, PLUM_TINT = "#7A5EA6", "#F2EEF9"
GOLD = "#D49424"  # Reserved strictly for Optimum star marker

# Unified sequential ice-to-cobalt colormap (matches Fig. 1a heatmap)
ICE = LinearSegmentedColormap.from_list(
    "ice_to_cobalt", ["#F4F7FA", "#D9EAF7", "#72B0DF", "#2872B3", "#154B82"],
)
# Ordered sequential blues for chunk length s in {2, 3, 4, 8}
SEQ_BLUES = ["#9CC6E8", "#5B9BD0", "#266DAE", "#0F3863"]

# Uniform callout box style
CALLOUT_FILL = "#F1F6FB"
CALLOUT_EDGE = "#C2D8EC"

FEAS = "feasible_safe_success_75"
EMP = "Emp. M1"
EMP_KEY = "C Empirical bootstrap m=10"
TNT = "Ours-Tobit"
DUAL = "Ours-DualCensored"
PROB = "EA-Probit-01"
DELAY = "MeanDelay-CBO"
CLIP = "EA-Clipped-Naive"
DROP = "EA-Drop-Aborted"
ESBO = "ESBO-TR"
UCB = "Safe-UCB-Bandit"
RR = "Guarded-RoundRobin"
DRO = "M1-Wasserstein-DRO eps=0.30"
DEFAULT = "Default-(4,10)"
SCALED_TOBIT = "Ours-Tobit (b_i=0)"
SCALED_RR = "Guarded-RoundRobin (No-GP, M1)"
SCALED_UCB = "Safe-UCB-Bandit (No-GP, No-M1)"
SMOL = "SmolVLA / Guard 3"
TRANS = "OpenVLA-OFT / Transferred Guard 3"
CAL = "OpenVLA-OFT / Calibrated L1-Jerk"


@dataclass(frozen=True)
class SeriesStyle:
    color: str
    tint: str
    linestyle: str
    marker: str
    width: float


STYLES = {
    TNT: SeriesStyle(COBALT, BLUE_TINT, "-", "o", 1.9),
    EMP: SeriesStyle(TEAL, TEAL_TINT, "-.", "D", 1.65),
    DELAY: SeriesStyle(TERRA, RED_TINT, "--", "s", 1.6),
    PROB: SeriesStyle(PLUM, PLUM_TINT, ":", "^", 1.6),
    # Secondary baselines strictly in structured neutral grays + distinct markers/lines
    CLIP: SeriesStyle(CHARCOAL, "#F1F5F9", "--", "v", 1.35),
    DROP: SeriesStyle(MID, "#F1F5F9", "-.", "X", 1.3),
    ESBO: SeriesStyle(LIGHT, "#F1F5F9", ":", "P", 1.3),
    "SafeOpt": SeriesStyle(CHARCOAL, "#F1F5F9", "--", "s", 1.3),
    UCB: SeriesStyle(SLATE, "#F1F5F9", "--", "P", 1.35),
    DRO: SeriesStyle(MID, "#F1F5F9", "-.", "v", 1.3),
    RR: SeriesStyle(LIGHT, "#F1F5F9", "-.", "h", 1.3),
    DEFAULT: SeriesStyle("#CFD7E2", "#F8FAFC", "-", "s", 1.3),
    "Random": SeriesStyle(LIGHT, "#F1F5F9", ":", "p", 1.3),
    "Unsafe-EI-BO": SeriesStyle(CHARCOAL, "#F1F5F9", ":", "X", 1.3),
    # Budget companion (180s curve in Fig. 6b)
    "B180": SeriesStyle(SKY, BLUE_TINT, "-.", "s", 1.55),
}
STYLES.update({
    DUAL: STYLES[EMP],
    SCALED_TOBIT: STYLES[TNT],
    SCALED_RR: STYLES[RR],
    SCALED_UCB: STYLES[UCB],
})


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def p0_summary():
    data = read_json(STEP64 / "cpu_p0/p0_rebuttal_results.json")
    if not data["frozen_sha256_match"]:
        raise ValueError("P0 recorded a change to its frozen inputs")
    return data["summary"]


def gap_summary():
    return read_json(ASSETS / "gap3_ablations_results.json")


def mean(row, metric):
    return row[metric]["mean"]


def style():
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 7.8,
        "text.color": BLACK,
        "axes.labelcolor": BLACK,
        "axes.titlecolor": BLACK,
        "axes.edgecolor": BLACK,
        "axes.labelsize": 8.4,
        "axes.titlesize": 8.9,
        "axes.titleweight": "bold",
        "axes.linewidth": .80,
        "hatch.linewidth": .55,
        "axes.labelpad": 3.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "xtick.color": BLACK,
        "ytick.color": BLACK,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.major.width": .72,
        "ytick.major.width": .72,
        "xtick.major.pad": 3.0,
        "ytick.major.pad": 3.0,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.fontsize": 7.6,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
        "savefig.bbox": None,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "hatch.linewidth": .42,
    })


def panel_row(height, spans, *, bottom=.28, top=.88):
    """Allocate inches explicitly so titles, axes, and bottom-centered legends never collide."""
    fig = plt.figure(figsize=(WIDTH, height))
    axes = [fig.add_axes((left / WIDTH, bottom, (right - left) / WIDTH, top - bottom))
            for left, right in spans]
    return fig, axes


def panel(ax, title, *, grid="y", box=False):
    ax.set_title(title, loc="center", pad=7, color=BLACK, fontweight="bold")
    ax.set_axisbelow(True)
    for name, spine in ax.spines.items():
        if name in ("left", "bottom"):
            spine.set_visible(True)
            spine.set_color(BLACK)
            spine.set_linewidth(.80)
        else:
            spine.set_visible(box)
            if box:
                spine.set_color(PALE)
                spine.set_linewidth(.65)
    if grid:
        ax.grid(axis=grid, color=GRID, linestyle=(0, (3, 2)), linewidth=.55)


def key(method, label, *, marker=True, linestyle=None):
    st = STYLES[method]
    return Line2D([], [], label=label, color=st.color, lw=st.width,
                  linestyle=linestyle if linestyle is not None else st.linestyle,
                  marker=st.marker if marker else None, markersize=4.5,
                  markeredgecolor="white", markeredgewidth=.75)


def legend_bottom(fig, handles, *, x=.5, y=.13, ncol=None, spacing=.85, anchor="upper"):
    """Unified bottom-centered legend anchored cleanly below panels."""
    leg = fig.legend(handles=handles, loc=f"{anchor} center",
                     bbox_to_anchor=(x, y), ncol=ncol or len(handles),
                     borderaxespad=0, borderpad=.15, handlelength=1.35,
                     handletextpad=.35, columnspacing=spacing, labelspacing=.26)
    for txt in leg.get_texts():
        txt.set_color(BLACK)
    return leg


def center_x(ax):
    return (ax.get_position().x0 + ax.get_position().x1) / 2


def note(ax, x, y, label, *, color=COBALT, fill=CALLOUT_FILL, edge=CALLOUT_EDGE,
         ha="left", va="top", coords=None, size=7.3, weight="bold"):
    return ax.text(x, y, label, transform=coords or ax.transAxes, ha=ha, va=va,
                   color=color, fontsize=size, fontweight=weight, linespacing=1.18,
                   bbox=dict(boxstyle="round,pad=.27", facecolor=fill,
                             edgecolor=edge, linewidth=.55),
                   zorder=10)


def whiskers(ax, x, values, method, *, jitter=0, zorder=3):
    st = STYLES[method]
    return ax.errorbar(np.asarray(x) + jitter, [r["mean"] for r in values],
                       yerr=[r["se"] for r in values], color=st.color,
                       linestyle=st.linestyle, lw=st.width, marker=st.marker, ms=4.7,
                       mec="white", mew=.75, elinewidth=.67, capsize=1.8,
                       capthick=.67, zorder=zorder)


def collision(a, b):
    return min(a.x1, b.x1) > max(a.x0, b.x0) and min(a.y1, b.y1) > max(a.y0, b.y0)


def audit_figure_geometry(fig, name):
    """Measure all rendered text, including inset labels, and enforce external legends."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas = fig.bbox
    texts, regions, legends = [], [], []
    seen = set()

    def add_text(artist, location):
        if id(artist) in seen or not artist.get_visible() or not artist.get_text().strip():
            return None
        seen.add(id(artist))
        bbox = Text.get_window_extent(artist, renderer)
        if artist.get_bbox_patch() is not None:
            bbox = Bbox.union([bbox, artist.get_bbox_patch().get_window_extent(renderer)])
        label = f"{location} {artist.get_text()!r}"
        texts.append((label, bbox))
        return bbox

    def visit(ax, location):
        if not ax.get_visible():
            return
        regions.append((f"{location} axes", ax.get_window_extent(renderer)))
        for artist in ax.texts:
            add_text(artist, location)
        for artist in (ax.title, ax._left_title, ax._right_title):
            bbox = add_text(artist, f"{location} title")
            if bbox is not None:
                regions.append((f"{location} title", bbox))
        for axis in (ax.xaxis, ax.yaxis):
            if not axis.get_visible():
                continue
            for artist in (axis.label, axis.get_offset_text(), *axis.get_ticklabels(which="both")):
                bbox = add_text(artist, f"{location} {axis.axis_name}-axis")
                if bbox is not None:
                    regions.append((f"{location} axis text", bbox))
            for tick in (*axis.get_major_ticks(), *axis.get_minor_ticks()):
                if tick.get_visible() and axis.get_view_interval().min() <= tick.get_loc() <= axis.get_view_interval().max():
                    for line in (tick.tick1line, tick.tick2line):
                        if line.get_visible():
                            regions.append((f"{location} tick", line.get_window_extent(renderer)))
        for spine in ax.spines.values():
            if spine.get_visible():
                regions.append((f"{location} spine", spine.get_window_extent(renderer)))
        for child in ax.child_axes:
            visit(child, f"{location} inset")
        if ax.get_legend() is not None:
            legends.append(ax.get_legend())

    for artist in fig.texts:
        add_text(artist, "figure")
    for index, ax in enumerate(fig.axes, start=1):
        visit(ax, f"axes {index}")
    legends.extend(fig.legends)
    legend_boxes = []
    for i, item in enumerate(legends, start=1):
        if item.get_visible():
            label = f"legend {i}"
            legend_boxes.append((label, item.get_window_extent(renderer)))
            for artist in (*item.get_texts(), item.get_title()):
                add_text(artist, label)

    text_hits = [(a, b) for (a, box_a), (b, box_b) in combinations(texts, 2)
                 if collision(box_a, box_b)]
    legend_hits = [(a, b) for a, box_a in legend_boxes for b, box_b in regions
                   if collision(box_a, box_b)]
    legend_hits += [(a, b) for (a, box_a), (b, box_b) in combinations(legend_boxes, 2)
                    if collision(box_a, box_b)]
    legend_hits += [(a, b) for a, box_a in legend_boxes for b, box_b in texts
                    if not b.startswith(a + " ") and collision(box_a, box_b)]
    clipped = [label for label, bbox in (*texts, *legend_boxes)
               if (bbox.x0 < canvas.x0 or bbox.y0 < canvas.y0
                   or bbox.x1 > canvas.x1 or bbox.y1 > canvas.y1)]
    print(f"{name} | {len(texts)} text boxes | {len(legend_boxes)} legends | "
          f"{len(text_hits)} text collisions | {len(legend_hits)} legend collisions | "
          f"{len(clipped)} clippings", flush=True)
    if text_hits or legend_hits or clipped:
        for a, b in dict.fromkeys(text_hits + legend_hits):
            print(f"  overlap: {a} / {b}")
        for label in clipped:
            print(f"  clipped: {label}")
        raise ValueError(f"Geometry audit failed for {name}")


def build_fig3():
    import verify_fisher_theorem as theory

    gap = gap_summary()["gap3a"]
    fig, (a, b, c) = panel_row(2.68, [(.46, 2.18), (2.82, 4.64), (5.26, 7.16)],
                               bottom=.27, top=.885)
    panel(a, r"(a) Censoring geometry ($b_i=0$ vs. $R$)")
    panel(b, "(b) Thm. 1: Fisher dominance")
    panel(c, "(c) Prop. 3: Overshoot bias")

    mu, sigma, overshoot = -.18, .55, .72
    z = np.sort(np.r_[np.linspace(-1.85, 1.95, 400), 0, overshoot])
    density = np.exp(-.5 * ((z - mu) / sigma)**2) / (sigma * np.sqrt(2 * np.pi))
    a.fill_between(z, density, where=z <= 0, color=BLUE_FILL)
    a.fill_between(z, density, where=(z >= 0) & (z <= overshoot),
                   facecolor=RED_TINT, edgecolor=TERRA, hatch="///", linewidth=0)
    a.plot(z, density, color=COBALT, lw=1.65)
    a.plot([0, 0], [0, .90], color=COBALT, lw=1.9, zorder=4)
    a.plot([overshoot, overshoot], [0, .46], color=TERRA, lw=1.6, ls="--", zorder=4)
    for x, y, method in [(0, .90, TNT), (overshoot, .46, DELAY)]:
        st = STYLES[method]
        a.plot(x, y, marker=st.marker, ms=5.4, color=st.color, mec="white", mew=.75, zorder=5)
    a.text(-1.69, .90, "Exact safe\nobservations", va="center", color=COBALT, fontsize=7.4)
    a.text(.21, .76, "Overshoot bias", fontsize=7.4, color=TERRA, fontweight="bold")
    a.annotate("", xy=(.35, .22), xytext=(.65, .71),
               arrowprops=dict(arrowstyle="->", color=TERRA, lw=.8,
                               connectionstyle="arc3,rad=.14"))
    a.set(xlim=(-1.85, 1.95), ylim=(0, 1.18), yticks=[0, .3, .6, .9],
          xticks=[-1.5, 0, overshoot, 1.5], xlabel=r"Latent log-risk $Z$",
          ylabel="Density / mass (schematic)")
    a.set_xticklabels(["−1.5", "$0$", "$R$", "1.5"])

    u = np.linspace(-5, 5, 401)
    sigma_f = .4
    probit = sigma_f**2 * theory.fisher_probit_closed(u*sigma_f, sigma_f)
    tobit = sigma_f**2 * theory.fisher_tobit_closed(u*sigma_f, sigma_f)
    dual = tobit + sigma_f**2 * theory.fisher_surv_closed(u*sigma_f, 1.2, .5)
    b.fill_between(u, probit, tobit, color=BLUE_FILL, alpha=.72, linewidth=0)
    for values, method in [(dual, DUAL), (tobit, TNT), (probit, PROB)]:
        st = STYLES[method]
        b.plot(u, values, color=st.color, ls=st.linestyle, lw=st.width)
    b.axvline(0, color=LIGHT, lw=.75, ls="--")
    b.text(-4.5, 1.57, "Dual", fontsize=7.4, color=TEAL, fontweight="bold")
    b.text(-4.5, 1.22, r"Tobit $\to 1$", fontsize=7.4, color=COBALT, fontweight="bold")
    b.text(-4.5, .29, r"Probit $\to 0$", fontsize=7.4, color=PLUM, fontweight="bold")
    b.text(-3.98, .55, r"$\Delta(u)>0$", fontsize=7.8, color=COBALT)
    b.set(xlim=(-5, 5), ylim=(0, 2.22), xticks=[-4, -2, 0, 2, 4],
          yticks=[0, .5, 1, 1.5, 2], xlabel=r"Risk margin $u=f/\sigma_z$",
          ylabel=r"Fisher information $\sigma_z^2 I(f)$")

    rng = np.random.default_rng(20261208)
    risks = np.linspace(-.5, .5, 13)
    mse = {TNT: [], DELAY: []}
    sigma = .45
    for risk in risks:
        estimates = {TNT: [], DELAY: []}
        for _ in range(70):
            z = risk + rng.normal(0, sigma, 1200)
            censored = z > 0
            overshoots = theory._simulate_jump_overshoots(rng, z)
            for method, bounds in [(TNT, np.zeros_like(z)), (DELAY, overshoots)]:
                fit = theory._solve_1d_tobit_mle(z, censored, bounds, sigma)
                estimates[method].append(ndtr(-fit / sigma))
        truth = ndtr(-risk / sigma)
        for method in mse:
            mse[method].append(np.mean((np.asarray(estimates[method]) - truth)**2))
    fine = np.linspace(risks.min(), risks.max(), 240)
    for method, values in mse.items():
        st = STYLES[method]
        c.plot(fine, PchipInterpolator(risks, values)(fine), color=st.color,
               lw=st.width, ls=st.linestyle)
    c.set(xlim=(-.53, .53), ylim=(0, .034), xticks=[-.4, 0, .4],
          yticks=[0, .01, .02, .03], xlabel=r"True latent risk $f^*$",
          ylabel=r"$P_{\mathrm{safe}}$ calibration MSE")
    c.set_yticklabels(["0", ".01", ".02", ".03"])

    calib = gap["static_128_trace_calib"]
    vals = [calib[f"combined_safety_mse_{boundary}"] for boundary in ("b0", "bR")]
    inset = c.inset_axes([.055, .51, .53, .405], zorder=8)
    for spine in inset.spines.values():
        spine.set_color(PALE)
        spine.set_linewidth(.55)
    inset.bar([0], [vals[0]], color=COBALT, edgecolor="#0F3D6B", linewidth=.75, width=.35, zorder=3)
    inset.bar([1], [vals[1]], color=RED_TINT, edgecolor=TERRA, linewidth=.75, hatch="xxxx", width=.35, zorder=3)
    for x, val in enumerate(vals):
        inset.text(x, val + .002, f"{val:.4f}", ha="center", va="bottom",
                   fontsize=7.3, color=BLACK)
    inset.set(xlim=(-.5, 1.5), ylim=(-.009, .047), xticks=[], yticks=[])
    inset.axhline(0, color=BLACK, lw=.60)
    for x, bound in enumerate(("0", "R")):
        inset.text(x, -.0046, rf"$b_i={bound}$", ha="center", va="center",
                   fontsize=7.3, color=BLACK)
    inset.set_title(f"LIBERO MSE · {vals[1] / vals[0]:.1f}× ↓", fontsize=7.3, pad=3, color=COBALT)
    p = gap["paired_b0_minus_bR"]["300"][FEAS]["p_value"]
    fixed, over = [mean(gap[f"{key}_summary"]["300"], FEAS) for key in ("b0", "bR")]
    note(c, .965, .264, f"BO Feas75\n{fixed:.3f} vs {over:.3f}\n" + rf"$p={p:.3f}$", ha="right")

    legend_bottom(fig, [
        key(TNT, r"Fixed $b_i=0$ / Tobit"),
        key(DELAY, r"Overshoot $b_i=R$"),
        key(DUAL, "Dual", marker=False),
        key(PROB, "Probit", marker=False),
    ], x=.5, y=.085, spacing=1.2)
    return fig


def build_fig4():
    synth = read_json(STEP61 / "synth_step6_1_results.json")
    scaled = read_json(STEP64 / "synth_4d/v2/synth_4d_v2_results.json")
    tables, scale = synth["tables"], scaled["tables"]
    fig, (a, b, c) = panel_row(3.00, [(.46, 2.04), (2.82, 4.78), (5.36, 7.16)],
                               bottom=.305, top=.905)
    panel(a, f"(a) 2D convergence ({len(synth['configs'])} cells)")
    panel(b, f"(b) 4D sparse budget ({scaled['world']['truth']['4']['cells']} cells)", grid="x")
    panel(c, "(c) Spatial safety scaling")

    budgets = synth["budgets"]
    series = [(DUAL, "Ours-Dual"), (TNT, TNT), (CLIP, "Clipped"),
              (DELAY, "MeanDelay"), (PROB, "Probit"), (DROP, "EA-Drop")]
    for (method, _), offset in zip(series, [-6, 6, -10, 10, 2, -2]):
        values = [tables[method]["rollout"][str(budget)]["safe_success"] for budget in budgets]
        whiskers(a, budgets, values, method, jitter=offset,
                 zorder=5 if method in (DUAL, TNT) else 3)
    a.set(xlim=(42, 257), ylim=(.405, .877), xticks=budgets, yticks=[.5, .6, .7, .8],
          xlabel="Wall-clock rollout budget (s)", ylabel="Safe success")
    endpoint = str(budgets[-1])
    dual = tables[DUAL]["rollout"][endpoint]
    reduction = mean(tables[DELAY]["rollout"][endpoint], "damage") / mean(dual, "damage")
    note(a, .96, .055, f"{reduction:,.0f}× less damage · {mean(dual, 'severe'):.0f} severe",
         ha="right", va="bottom")

    rows = [(SCALED_TOBIT, TNT), (PROB, PROB), (DROP, "EA-Drop"),
            ("SafeOpt", "SafeOpt"), (DELAY, "MeanDelay"),
            (SCALED_UCB, "Safe-UCB"), (SCALED_RR, "RoundRobin")]
    positions = np.arange(len(rows))[::-1]
    for y, (method, _) in zip(positions, rows):
        st = STYLES[method]
        for budget, offset, track in [("240", .175, .675), ("300", -.175, .855)]:
            r = scale["4"][budget][method]["metrics"]["feas75"]
            if budget == "240":
                b.barh(y + offset, r["mean"], height=.24, facecolor=st.tint,
                       edgecolor=st.color, lw=.65, hatch="....", zorder=3)
            else:
                edge = "#0F3D6B" if method == SCALED_TOBIT else st.color
                b.barh(y + offset, r["mean"], height=.24, facecolor=st.color,
                       edgecolor=edge, lw=.65, zorder=3)
            b.errorbar(r["mean"], y + offset, xerr=r["se"], color=BLACK,
                       fmt="none", elinewidth=.58, capsize=1.25, capthick=.58, zorder=4)
            b.text(track, y, f"{r['mean']:.3f}",
                   transform=b.get_yaxis_transform(), va="center", ha="right", fontsize=6.9,
                   color=COBALT if method == SCALED_TOBIT else BLACK,
                   fontweight="bold" if method == SCALED_TOBIT else "normal")
        feas_pct = 100.0 * scale["4"]["300"][method]["metrics"]["feasible"]["mean"]
        f_color = COBALT if method == SCALED_TOBIT else (TERRA if feas_pct < 75.0 else BLACK)
        b.text(.995, y, f"{feas_pct:.0f}%", transform=b.get_yaxis_transform(),
               va="center", ha="right", fontsize=6.9, color=f_color,
               fontweight="bold" if method == SCALED_TOBIT else "normal")
    b.set(xlim=(0, 1.16), ylim=(-2.45, 7.50), yticks=positions, xticks=[0, .2, .4], xlabel="Feas75")
    b.set_xticklabels(["0", ".2", ".4"])
    b.set_yticklabels([label for _, label in rows])
    b.tick_params(axis="y", length=0)
    for label_txt, track in [("240s", .675), ("300s", .855), ("Feas", .995)]:
        b.text(track, 6.86, label_txt, transform=b.get_yaxis_transform(), ha="right", va="center",
               fontsize=6.9, color=BLACK, fontweight="bold")
    baseline = scale["4"]["240"][PROB]["metrics"]["feas75"]
    b.text(.03, -.98, rf"240 s vs Probit  $p={baseline['p']:.3f}$", transform=b.get_yaxis_transform(),
           fontsize=7.1, ha="left", va="center", color=BLACK)
    damage = scale["4"]["300"]
    change = mean(damage[DELAY]["metrics"], "damage") / mean(damage[SCALED_TOBIT]["metrics"], "damage")
    note(b, .97, .025, f"300 s · {change:.0f}× ↓ damage", ha="right", va="bottom")

    dims = list(scale)
    x = np.arange(len(dims))
    methods = [SCALED_TOBIT, PROB, SCALED_RR, SCALED_UCB]
    offsets = {SCALED_TOBIT: -9, PROB: 8, SCALED_RR: 0, SCALED_UCB: 0}
    for method, jitter in zip(methods, [-.070, .075, -.025, .040]):
        values = [scale[dim]["300"][method]["metrics"]["auroc"] for dim in dims]
        whiskers(c, x, values, method, jitter=jitter, zorder=5 if method == SCALED_TOBIT else 3)
        last = values[-1]["mean"]
        c.annotate(f"{last:.3f}", (x[-1] + jitter, last), xytext=(8, offsets[method]),
                   textcoords="offset points", va="center",
                   color=STYLES[method].color if method in (SCALED_TOBIT, PROB) else BLACK,
                   fontsize=7.4, fontweight="bold" if method == SCALED_TOBIT else "normal",
                   arrowprops=dict(arrowstyle="-", color=LIGHT, lw=.52, shrinkA=1, shrinkB=2))
    p = scale["4"]["300"][SCALED_UCB]["metrics"]["auroc"]["p"]
    mantissa, exponent = f"{p:.1e}".split("e")
    note(c, .04, .048, "Tobit vs Safe-UCB (4D)\n" + rf"$p={mantissa}\times10^{{{int(exponent)}}}$",
         va="bottom")
    labels = [f"{dim}D ({scaled['world']['truth'][dim]['cells']})" for dim in dims]
    c.set(xlim=(-.25, 2.78), ylim=(.455, .952), yticks=[.5, .6, .7, .8, .9],
          xlabel="Search dimensions (cells)", ylabel="AUROC at 300 s")
    c.set_xticks(x, labels)

    # All three panel legends uniformly BELOW, dead-centered, sharing the exact same top baseline
    legend_bottom(fig, [key(m, lbl) for m, lbl in series],
                  x=center_x(a) + .01, y=.152, ncol=2, spacing=.55)
    legend_bottom(fig, [Patch(facecolor=BLUE_TINT, edgecolor=COBALT, linewidth=.65, hatch="....", label="240 s"),
                        Patch(facecolor=COBALT, edgecolor="#0F3D6B", linewidth=.65, label="300 s")],
                  x=center_x(b), y=.152, ncol=2, spacing=.9)
    legend_bottom(fig, [key(SCALED_TOBIT, "Ours-Tobit"), key(PROB, "Probit"),
                        key(SCALED_RR, "RoundRobin"), key(SCALED_UCB, "Safe-UCB")],
                  x=center_x(c) - .005, y=.152, ncol=2, spacing=.55)
    return fig


def build_fig5():
    v2 = read_json(STEP62 / "step6_2_bo_results_v2.json")
    frozen = v2["guards"]["3"]["profiles"]["10"]["noise"]["0.35"]["summary"]["end_to_end"]
    p0 = p0_summary()[SMOL]
    budgets = [int(budget) for budget in p0]
    fig, (a, b, c) = panel_row(2.86, [(.47, 2.15), (2.94, 4.68), (5.25, 7.17)],
                               bottom=.275, top=.89)
    panel(a, f"(a) E2E Feas75 ({len(v2['seeds'])} seeds)")
    panel(b, "(b) Damage & underrun at 300 s", grid="x")
    panel(c, "(c) 300 s safety–damage Pareto", box=True)

    curves = [(EMP, "Ours-Tobit (Emp. M1)"), (TNT, "Ours-Tobit (SLA M1)"), (PROB, PROB),
              (DELAY, DELAY), (CLIP, "Clipped-Naive"), (ESBO, ESBO)]
    jitter = [-1.8, 9, 5.4, -5.4, -9, 1.8]
    for (method, _), offset in zip(curves, jitter):
        if method == EMP:
            data = [p0[str(budget)][EMP_KEY][FEAS] for budget in budgets]
        else:
            data = [frozen[str(budget)][method][FEAS] for budget in budgets]
        whiskers(a, budgets, data, method, jitter=offset, zorder=6 if method in (EMP, TNT) else 3)
    a.set(xlim=(164, 353), ylim=(.10, .665), xticks=budgets, yticks=[.1, .2, .3, .4, .5, .6],
          xlabel="End-to-end budget (s)", ylabel="Feas75")
    for method, offset, y in [(EMP, jitter[0], .577), (TNT, jitter[1], .502)]:
        row = p0["300"][EMP_KEY] if method == EMP else frozen["300"][TNT]
        endpoint = mean(row, FEAS)
        a.annotate(f"{endpoint:.3f}", (budgets[-1] + offset, endpoint), xytext=(319, y),
                   textcoords="data", ha="left", va="center",
                   color=STYLES[method].color, fontsize=7.4, fontweight="bold",
                   arrowprops=dict(arrowstyle="-", color=STYLES[method].color,
                                   lw=.6, shrinkB=3))

    result = dict(frozen["300"])
    result[EMP] = p0["300"][EMP_KEY]
    DRO15 = "M1-Wasserstein-DRO eps=0.15"
    result.update({method: p0["300"][method] for method in [UCB, DRO15, DRO, RR, "SafeOpt"]})
    order = [(EMP, EMP), (TNT, TNT), (DRO15, r"W-DRO ($\epsilon=.15$)"), (UCB, "Safe-UCB"),
             (DRO, r"W-DRO ($\epsilon=.30$)"), (RR, "RoundRobin"), (DELAY, "MeanDelay"), (DEFAULT, "Default")]
    positions = [7.30, 6.30, 5.30, 4.30, 3.30, 2.30, .90, -.10]
    b.set_xscale("log")
    b.xaxis.set_minor_locator(NullLocator())
    # Pure white background + crisp dashed divider (no loud green/pink washes)
    b.axhline(1.65, color=MID, linestyle="--", linewidth=.75, zorder=2)
    b.text(.97, 7.95, "Early-Abort", transform=b.get_yaxis_transform(), va="center", ha="right",
           fontsize=7.1, color=COBALT, fontweight="bold")
    b.text(.97, 1.38, "Full-Horizon", transform=b.get_yaxis_transform(), va="center", ha="right",
           fontsize=7.1, color=TERRA, fontweight="bold")
    left = 260
    bar_textures = {
        EMP: (TEAL, "#146350", None),
        TNT: (COBALT, "#0F3D6B", None),
        DRO15: ("#E8EEF5", SLATE, "////"),
        UCB: ("#EEF2F6", SLATE, "...."),
        DRO: ("#F1F5F9", MID, "||||"),
        RR: ("#F1F5F9", SLATE, "\\\\\\\\"),
        DELAY: (RED_TINT, TERRA, "////"),
        DEFAULT: ("#F1F5F9", CHARCOAL, "xxxx"),
    }
    for y, (method, _) in zip(positions, order):
        row = result[method]
        dmg, underrun = mean(row, "damage"), mean(row, "underrun")
        fc, ec, ht = bar_textures[method]
        b.barh(y, dmg - left, left=left, height=.38, facecolor=fc,
               edgecolor=ec, linewidth=.72, hatch=ht, zorder=3)
        b.text(.97, y, f"{dmg:,.0f} ({underrun:.0f}u)", transform=b.get_yaxis_transform(),
               ha="right", va="center", fontsize=7.0,
               color=COBALT if method == TNT else (TEAL if method == EMP else BLACK),
               fontweight="bold" if method in (EMP, TNT) else "normal")
    b.set(xlim=(left, 560000), ylim=(-.70, 8.45), yticks=positions,
          xlabel="Damage (N·steps, log scale)")
    b.set_yticklabels([label for _, label in order], fontsize=7.0)
    b.set_xticks([500, 2000, 10000], ["500", "2k", "10k"])
    b.tick_params(axis="y", length=0)

    c.set_xscale("log")
    c.xaxis.set_minor_locator(NullLocator())
    c.set(xlim=(205, 23000), ylim=(-.028, .665), yticks=[0, .15, .30, .45, .60],
          xlabel="Damage (N·steps, log scale)", ylabel="Feas75")
    c.set_xticks([500, 2000, 10000], ["500", "2k", "10k"])
    # Highlight the W-DRO (.15 -> .30) radius cliff directly on the Pareto plane
    dro15_xy = (mean(result[DRO15], "damage"), mean(result[DRO15], FEAS))
    dro30_xy = (mean(result[DRO], "damage"), mean(result[DRO], FEAS))
    c.annotate("", xy=dro30_xy, xytext=dro15_xy,
               arrowprops=dict(arrowstyle="->,head_width=0.22,head_length=0.28",
                               color=MID, ls="--", lw=.78, shrinkA=4, shrinkB=4,
                               connectionstyle="arc3,rad=0.22"),
               zorder=4)
    c.text(222, .425, r"$\epsilon$ cliff", fontsize=6.6, color=MID,
           ha="left", va="center", style="italic")
    labels = [
        (DRO15, r"W-DRO ($\epsilon=.15$)", .33, .618, "left"),
        (EMP, "Emp. M1", .48, .545, "left"),
        (TNT, "Ours-Tobit", .50, .475, "left"),
        (DUAL, "Dual", .45, .392, "left"),
        (PROB, "Probit", .45, .340, "left"),
        (UCB, "Safe-UCB", .45, .288, "left"),
        (DRO, r"W-DRO ($\epsilon=.30$)", .05, .165, "left"),
        (RR, "RoundRobin", .45, .212, "left"),
        (DELAY, "MeanDelay", .95, .420, "right"),
        ("Unsafe-EI-BO", "Unsafe-EI", .95, .318, "right"),
        ("Random", "Random", .95, .142, "right"),
        (DEFAULT, "Default", .97, .054, "right"),
    ]
    for method, label, tx, ty, ha in labels:
        row = result[method]
        coords = (mean(row, "damage"), mean(row, FEAS))
        st = STYLES[DRO] if method == DRO15 else STYLES[method]
        starred = method in (EMP, TNT)
        mk = "^" if method == DRO15 else ("*" if starred else st.marker)
        c.plot(*coords, marker=mk, color=st.color, mew=.75,
               mec="white", ms=9.1 if starred else 5.3, linestyle="none", zorder=6)
        c.annotate(label, coords, xytext=(tx, ty), textcoords=c.get_yaxis_transform(),
                   ha=ha, va="center", color=st.color if starred else BLACK, fontsize=7.0,
                   fontweight="bold" if starred else "normal",
                   bbox=dict(boxstyle="round,pad=.08", facecolor="white", edgecolor="none"),
                   arrowprops=dict(arrowstyle="-", color=LIGHT, lw=.58, shrinkA=2.0, shrinkB=3))
    safe_opt = result["SafeOpt"]
    note(c, .045, .065,
         f"SafeOpt anchor stall\n{mean(safe_opt, 'damage'):.0f} damage · {mean(safe_opt, FEAS):.3f} Feas75",
         va="bottom", color=BLACK, fill=CALLOUT_FILL, edge=CALLOUT_EDGE, weight="normal")

    # Unified bottom-centered shared legend
    legend_bottom(fig, [key(method, name) for method, name in curves],
                  x=.5, y=.085, ncol=6, spacing=.72)
    return fig


def fit_safety_field(gap):
    from censored_gp import CensoredLaplaceGP
    import eval_step6_2_bo as replay

    traces = STEP62 / "full_traces.jsonl"
    profile = ROOT / "data/libero_pilot/latency_profiles.json"
    for path, field in [(traces, "trace_sha256"), (profile, "profile_sha256")]:
        if sha256(path.read_bytes()).hexdigest() != gap[field]:
            raise ValueError(f"Unexpected digest for {path.name}")

    ledger, _ = replay.load_ledger(traces)
    sampled, _ = replay.load_profile(profile, 10)
    cfg = np.asarray(replay.CONFIGS)
    s_ticks, k_ticks = np.unique(cfg[:, 0]), np.unique(cfg[:, 1])
    lower, span = cfg.min(axis=0), np.ptp(cfg, axis=0)
    normalized = (cfg - lower) / span
    timing = replay.timing_profile(replay.CONFIGS, sampled, np.random.default_rng(0),
                                  replay.estimate_timing_feasibility)[:, 1]
    locations, values, censored, observed_safety = [], [], [], []
    for cfg_index, (s, k) in enumerate(replay.CONFIGS):
        safe = []
        for scenario in replay.SCENARIOS:
            obs = replay.replay_full_trace(ledger[(*scenario, s, k)], gap["guard"], True)
            safe.append(obs.safe)
            if obs.phys is not None:
                locations.append(normalized[cfg_index])
                values.append(0.0 if obs.censored else obs.phys)
                censored.append(obs.censored)
        observed_safety.append(np.mean(safe))
    gp = CensoredLaplaceGP(noise=gap["noise"]).fit(
        np.asarray(locations), np.asarray(values), np.asarray(censored),
    )
    grid_s, grid_k = np.meshgrid(np.linspace(2.7, 23.4, 72), np.linspace(1.35, 10.65, 72))
    grid = np.column_stack([grid_s.ravel(), grid_k.ravel()])
    gp_inputs = np.clip((grid - lower) / span, 0, 1)
    interpolator = RegularGridInterpolator((s_ticks, k_ticks), timing.reshape(len(s_ticks), len(k_ticks)))
    p_safe = gp.predict_prob_below(gp_inputs) * interpolator(gp_inputs * span + lower)
    return cfg, observed_safety, grid_s, grid_k, p_safe.reshape(grid_s.shape)


def build_fig6():
    gap = gap_summary()
    live = read_json(P1 / "live_bo_420s_10seed_summary.json")
    methods = [TNT, PROB, DELAY]
    n_seeds = len(live["protocol"]["seeds"])
    if not live["complete"] or live["pairs_completed"] != n_seeds * len(methods):
        raise ValueError("Incomplete paired live BO summary")
    fig, (a, b, c) = panel_row(3.04, [(.43, 1.86), (2.69, 4.15), (4.73, 7.14)],
                               bottom=.315, top=.905)
    panel(a, "(a) Tobit-GP safety field", grid=None, box=True)
    panel(b, "(b) M1 budget & Prop. 3")
    panel(c, f"(c) Live RTX 4080S ({n_seeds} seeds, {live['episodes_logged']} eps.)")

    cfg, obs_safety, s, k, probabilities = fit_safety_field(gap)
    field = a.contourf(s, k, probabilities, levels=np.linspace(0, 1, 17), cmap=ICE)
    marker_clearance = np.zeros_like(probabilities, dtype=bool)
    for s_val, k_val in cfg:
        marker_clearance |= ((s - s_val) / .89)**2 + ((k - k_val) / .36)**2 < 1
    isoline = a.contour(s, k, np.ma.masked_where(marker_clearance, probabilities),
                        levels=[.70], colors=[BLACK], linestyles="--", linewidths=.85)
    a.clabel(isoline, fmt="0.70", fontsize=7.4, inline=True, inline_spacing=5,
             manual=[(14.25, 4.77)], rightside_up=True, colors=[BLACK])
    marker_style = {
        "Optimum": ("*", GOLD, "white", 8.5),
        "Feasible": ("o", "white", COBALT, 5.3),
        "Unsafe": ("X", TERRA, "white", 5.2),
        "Default": ("s", CHARCOAL, "white", 5.4),
    }
    for (s_val, k_val), safety in zip(cfg, obs_safety):
        label = "Feasible" if safety >= .75 else "Unsafe"
        if (s_val, k_val) == (14, 2):
            label = "Optimum"
        elif (s_val, k_val) == (4, 10):
            label = "Default"
        marker, face, edge, size = marker_style[label]
        a.plot(s_val, k_val, marker="o" if label == "Feasible" else marker,
               ms=size + 1.15, mec="white", mew=.75, mfc="white", ls="none", zorder=4)
        a.plot(s_val, k_val, marker=marker, ms=size, mec=edge, mew=.75,
               mfc=face, ls="none", zorder=5)
    a.set(xlim=(s.min(), s.max()), ylim=(k.min(), k.max()), xticks=np.unique(cfg[:, 0]),
          yticks=np.unique(cfg[:, 1]), xlabel=r"Chunk length $s$", ylabel=r"Denoising steps $K$")
    color_axes = a.inset_axes([1.036, .05, .053, .90])
    bar = fig.colorbar(field, cax=color_axes, ticks=[0, .5, 1.0], format="%.1f")
    bar.outline.set_edgecolor(BLACK)
    bar.outline.set_linewidth(.65)
    color_axes.tick_params(colors=BLACK)
    color_axes.set_title(r"$\widehat{P}_{\mathrm{safe}}$", fontsize=7.4, pad=4, color=BLACK)

    sizes, ablation = list(gap["gap3b"]), gap["gap3b"]
    positions = np.arange(len(sizes))
    # 300s = Deep Cobalt, 180s = Sky Blue (NO collision with Teal Emp. M1!)
    for budget, method, jitter in [("300", TNT, -.08), ("180", "B180", .08)]:
        rows = [ablation[size]["summary"][budget][FEAS] for size in sizes]
        whiskers(b, positions, rows, method, jitter=jitter, zorder=4 if budget == "300" else 3)
    m10 = sizes.index("10")
    m10_cost = ablation["10"]["charged_profiling_seconds"]
    emp_row = p0_summary()[SMOL]["300"][EMP_KEY][FEAS]
    b.errorbar(m10 + .24, emp_row["mean"], yerr=emp_row["se"], color=TEAL, marker="D",
               ms=5.9, mec="white", mew=.75, elinewidth=.7, capsize=1.65, ls="none", zorder=6)
    over = mean(gap["gap3a"]["bR_summary"]["300"], FEAS)
    p = gap["gap3a"]["paired_b0_minus_bR"]["300"][FEAS]["p_value"]
    b.axhline(over, color=TERRA, ls="--", lw=1.15, zorder=2)
    b.text(.96, over - .012, rf"{over:.3f}, $p={p:.3f}$", transform=b.get_yaxis_transform(),
           ha="right", va="top", fontsize=7.3, color=TERRA)
    b.annotate(f"{emp_row['mean']:.3f}", (m10+.24, emp_row["mean"]+emp_row["se"]),
               xytext=(1.72, .557), textcoords="data", ha="left", va="center",
               fontsize=7.3, fontweight="bold", color=TEAL,
               arrowprops=dict(arrowstyle="-", color=TEAL, lw=.65, shrinkB=2))
    b.text(.04, .96, rf"Optimal $m=10$ ({m10_cost:.1f} s)", transform=b.transAxes,
           fontsize=7.3, color=COBALT, va="top", fontweight="bold")
    b.set(xlim=(-.36, 3.36), ylim=(.10, .651), yticks=[.15, .25, .35, .45, .55],
          xlabel=r"Open-loop passes $m$", ylabel="Feas75")
    b.set_xticks(positions, sizes)

    metrics = [("cumulative_excess_force", "Damage (N·steps)"),
               ("steady_underrun_steps", "Underrun (steps)")]
    groups = np.array([0, 1.11, 2.46, 3.57])
    bar_width = .30
    c.set_yscale("log")
    c.yaxis.set_minor_locator(NullLocator())
    # Pure white background + crisp vertical dashed separator (no gray wash)
    c.axvline(1.77, color=MID, linestyle="--", linewidth=.70)
    aggregates = live["checkpoint_aggregates"]
    live_bar_style = {
        DELAY: (RED_TINT, TERRA, "////"),
        PROB: (PLUM_TINT, PLUM, "...."),
        TNT: (COBALT, "#0F3D6B", None),
    }
    for i, method in enumerate(methods):
        fc, ec, ht = live_bar_style[method]
        for index, (metric, cutoff) in enumerate(
                (metric, cutoff) for metric, _ in metrics for cutoff in ("300", "420")):
            val = aggregates[cutoff][method][metric]
            x = groups[index] + (i - 1)*bar_width
            baseline = 8
            c.bar(x, val["mean"] - baseline, bottom=baseline, width=.205,
                  yerr=val["se"], facecolor=fc, edgecolor=ec, linewidth=.72, hatch=ht,
                  error_kw=dict(ecolor=BLACK, elinewidth=.60, capsize=1.28, capthick=.60), zorder=3)
            label_rise = (1.46 if i == 0 else 1.09) if index < 2 else (1.52 if i == 0 else 1.11)
            number = int(np.floor(val["mean"] + .5))
            c.text(x, (val["mean"] + val["se"])*label_rise, str(number), ha="center", va="bottom",
                   fontsize=7.3, color=BLACK)
    for index, (metric, axis_label) in enumerate(metrics):
        at = groups[index*2]
        reference = aggregates["300"]
        ratio = mean(reference[DELAY], metric) / mean(reference[TNT], metric)
        test = live["paired_wilcoxon"]["300"][DELAY][metric]["p_two_sided"]
        y = [5450, 327][index]
        c.plot([at-bar_width, at-bar_width, at+bar_width, at+bar_width],
               [y/1.10, y, y, y/1.10], color=BLACK, lw=.65)
        label = f"{ratio:.1f}× ↓" + (rf" ($p={test:.3f}$)" if index == 1 else "")
        c.text(at + (.05 if index == 0 else .22), y*1.13, label, ha="center", va="bottom", fontsize=7.3,
               color=COBALT, fontweight="bold")
        c.text(np.mean(groups[index*2:index*2+2]), -.195, axis_label,
               transform=c.get_xaxis_transform(), ha="center", va="top",
               fontsize=8.2, color=BLACK)
    c.set(xlim=(-.58, 4.14), ylim=(8, 14750), ylabel="Mean (log scale)")
    c.set_xticks(groups, ["300 s", "420 s"]*2)
    c.set_yticks([10, 100, 1000, 10000], ["10", "100", "1k", "10k"])

    # All three panel legends uniformly BELOW, dead-centered, sharing the exact same top baseline
    legend_bottom(fig, [
        Line2D([], [], marker=marker, mfc=face, mec=edge, mew=.75, ms=min(size, 6.5),
               linestyle="none", label=label)
        for label, (marker, face, edge, size) in marker_style.items()
    ], x=center_x(a) + .012, y=.132, ncol=2, spacing=.8)
    legend_bottom(fig, [
        key(TNT, "300 s"), key("B180", "180 s"),
        key(EMP, "Emp. M1", linestyle="none"),
        key(DELAY, r"$b_i=R$", marker=False),
    ], x=center_x(b), y=.132, ncol=2, spacing=.7)
    legend_bottom(fig, [
        Patch(facecolor=live_bar_style[method][0], edgecolor=live_bar_style[method][1],
              linewidth=.68, hatch=live_bar_style[method][2], label=method)
        for method in methods
    ], x=center_x(c), y=.132, ncol=2, spacing=.75)
    return fig


def build_fig7():
    fast = read_json(STEP63 / "step6_3_jit10hz_bo_results.json")
    calibrated = read_json(STEP63 / "step6_3_jit10hz_sensitivity_j80.json")
    states = read_json(STEP62 / "generalization_summary.json")
    unseen = read_json(P1 / "unseen_tasks_12ep_summary.json")
    postbo = read_json(ROOT / "experiments" / "step6_5_r1_verification" / "postbo_and_heldout_summary.json")
    if not states["complete"] or not unseen["complete"] or not postbo["complete"]:
        raise ValueError("Incomplete held-out SmolVLA summary")
    p0 = p0_summary()
    fig, (a, b, c) = panel_row(2.96, [(.46, 2.13), (2.83, 4.84), (5.34, 7.16)],
                               bottom=.30, top=.905)
    panel(a, "(a) OpenVLA-OFT M1 fidelity", grid="both", box=True)
    panel(b, "(b) OpenVLA-OFT+FastVLA BO", grid="x")
    panel(c, "(c) SmolVLA transfer (36 ep./cfg)", grid="x")

    a.set(xlim=(-3.6, 50), ylim=(-3.6, 50), xticks=[0, 15, 30, 45], yticks=[0, 15, 30, 45],
          xlabel="M1 predicted underrun (%)", ylabel="Empirical underrun (%)")
    a.plot([0, 49], [0, 49], ls="--", color=MID, lw=.85)
    # Ordered sequential blues for chunk length s (zero confusion with method colors!)
    chunks = [
        (2, SEQ_BLUES[0], "s"),
        (3, SEQ_BLUES[1], "v"),
        (4, SEQ_BLUES[2], "D"),
        (8, SEQ_BLUES[3], "o"),
    ]
    points_per_pixel = 72 / fig.dpi
    angles = np.linspace(0, 2*np.pi, 12, endpoint=False)
    directions = np.column_stack([np.cos(angles), np.sin(angles)])
    offsets = np.vstack([np.zeros(2), *(directions * radius for radius in np.arange(.8, 9.7, .8))])
    placed = []
    for size, col, mk in chunks:
        rows = [row for row in fast["landscape"] if row["s"] == size]
        for row in rows:
            xy = (row["m1_underrun_pct"], row["mean_underrun_pct"])
            actual = a.transData.transform(xy) * points_per_pixel
            for offset in offsets:
                position = actual + offset
                if all(np.linalg.norm(position - p) >= 5.65 for p in placed):
                    break
            else:
                raise ValueError("Insufficient clearance for OpenVLA-OFT scatter markers")
            placed.append(position)
            marker_xy = a.transData.inverted().transform(position / points_per_pixel)
            if np.any(offset):
                a.plot(*zip(xy, marker_xy), color=SLATE, alpha=.72, lw=.54, zorder=3)
                a.plot(*xy, marker="o", ms=1.65, color=SLATE, linestyle="none", zorder=3)
            edge = COBALT if size == 2 else "white"
            a.scatter(*marker_xy, s=23, color=col, marker=mk,
                      edgecolors=edge, linewidths=.72, zorder=4)
    fidelity = fast["m1_validation"]
    corr, mae = fidelity["config_pearson_r"], fidelity["config_mae_pct_points"]
    correlations = [mean(p0[CAL]["300"][f"C Empirical bootstrap m={m}"], "pearson_r") for m in (10, 20)]
    note(a, .055, .94, rf"$r$={corr:.4f} · MAE {mae:.2f} pp" + "\n"
         + rf"Emp. M1 $r$={min(correlations):.3f}–{max(correlations):.3f}")
    a.text(.955, .055, "Leaders point to\nmeasured positions", transform=a.transAxes,
           ha="right", va="bottom", color=BLACK, fontsize=7.2)

    rows = [(TNT, TNT), (EMP, EMP), (PROB, "EA-Probit"), (UCB, "Safe-UCB"),
            (DRO, "W-DRO"), (DELAY, "MeanDelay"), (DEFAULT, "FastVLA Def."), ("Random", "Random")]
    ys = np.arange(len(rows))[::-1]
    p0_keys = {EMP: EMP_KEY, UCB: UCB, DRO: DRO}
    for y, (method, _) in zip(ys, rows):
        if method in p0_keys:
            cal_row = p0[CAL]["300"][p0_keys[method]]
            trans_row = p0[TRANS]["300"][p0_keys[method]]
        else:
            source = "FastVLA-Default (8, 0.80)" if method == DEFAULT else method
            cal_row = calibrated["summaries"]["300"][source]
            trans_row = fast["summary"]["300"][source]
        score, transferred = mean(cal_row, FEAS), mean(trans_row, "safe_success")
        underrun = mean(trans_row, "underrun")
        st = STYLES[method]
        edge_main = ("#0F3D6B" if method == TNT else "#146350" if method == EMP
                     else "#8D98A8" if method == DEFAULT else st.color)
        b.barh(y+.165, score, height=.24, facecolor=st.color, edgecolor=edge_main, linewidth=.62, zorder=3)
        b.barh(y-.165, transferred, height=.24, facecolor=st.tint, edgecolor=st.color,
               linewidth=.62, hatch="\\\\\\\\", zorder=3)
        b.text(.83, y, f"{score + 1e-10:.2f} | {transferred + 1e-10:.2f} ({underrun:.0f}u)",
               fontsize=7.3, ha="left", va="center",
               color=COBALT if method == TNT else (TEAL if method == EMP else BLACK),
               fontweight="bold" if method in (TNT, EMP) else "normal")
    b.set(xlim=(0, 1.48), ylim=(-.61, 8.03), xlabel="300 s safe performance")
    b.set_xticks([0, .25, .5, .75], ["0", ".25", ".50", ".75"])
    b.set_yticks(ys, [label for _, label in rows])
    b.tick_params(axis="y", length=0)

    configs = ("(14,2)", "(8,2)", "(22,2)", "(4,10)")
    ys = np.arange(len(configs))[::-1]
    s12 = postbo["split_a_postbo_12ep_per_cfg"]
    u24 = postbo["unseen_tasks_24ep_per_cfg"]
    p36 = postbo["pooled_heldout_36ep_per_cfg"]
    # Build unified maps strictly matching Table 5B (Default (4,10) scored on 12 unseen-task ep., S0-2; not in unseen-state live-BO picks)
    state_ss = {k: s12[k]["g3_safe_success"] for k in ("(14,2)", "(8,2)", "(22,2)")}
    state_ss["(4,10)"] = None
    task_ss = {k: u24[k]["g3_safe_success"] for k in ("(14,2)", "(8,2)", "(22,2)")}
    task_ss["(4,10)"] = unseen["splits"]["unseen_tasks"]["(4, 10)"]["guards"]["3"]["safe_success"]
    splits = [
        (state_ss, "Unseen states (12/cfg)", BLUE_FILL, COBALT, "...."),
        (task_ss, "Unseen tasks (24/cfg; 12 for default)", COBALT, "#0F3D6B", None),
    ]
    handles_c = []
    for (smap, name, fill, edge, ht), offset in zip(splits, [.195, -.195]):
        handles_c.append(Patch(facecolor=fill, edgecolor=edge, lw=.68, hatch=ht, label=name))
        for y, config in zip(ys, configs):
            success = smap[config]
            if success is None:
                c.text(.030, y + offset, "n/a", ha="left", va="center", fontsize=6.9, color=MID, style="italic")
                continue
            c.barh(y+offset, success, height=.26, facecolor=fill, edgecolor=edge, lw=.68, hatch=ht, zorder=3)
            label_txt = "0.0% (12 ep.)" if config == "(4,10)" else f"{success:.1%}"
            c.text(success+.030, y+offset, label_txt, ha="left", va="center",
                   fontsize=7.3,
                   fontweight="bold" if config == "(14,2)" else "normal",
                   color=COBALT if config == "(14,2)" else BLACK)
    opt36 = p36["(14,2)"]
    lo, hi = opt36["g3_safe_ci95"]
    note(c, .975, .047,
         f"(14,2): {opt36['g3_safe_count']}/{opt36['n']} ({opt36['g3_safe']:.0%}) safe · {opt36['raw_underrun']}u\n"
         f"95% CI [{lo:.1%}, {hi:.1%}]",
         ha="right", va="bottom")
    c.set(xlim=(0, .82), ylim=(-1.78, 3.68), xlabel="Guard-3 safe success")
    c.set_xticks([0, .25, .5, .75])
    c.xaxis.set_major_formatter(PercentFormatter(1))
    c.set_yticks(ys, list(configs))
    c.tick_params(axis="y", length=0)

    # ALL THREE panel legends uniformly BELOW, dead-centered, sharing the exact same top baseline
    legend_bottom(fig, [
        Line2D([], [], marker=mk, mfc=col, mec=(COBALT if size == 2 else "white"),
               mew=.72, ms=5.0, linestyle="none", label=rf"$s={size}$")
        for size, col, mk in chunks
    ], x=center_x(a), y=.128, ncol=2, spacing=.85)
    legend_bottom(fig, [
        Patch(facecolor=COBALT, edgecolor="#0F3D6B", lw=.62, label="Calibrated L1-jerk · Feas75"),
        Patch(facecolor=BLUE_TINT, edgecolor=COBALT, lw=.62, hatch="\\\\\\\\", label="Guard-3 · safe success"),
    ], x=center_x(b), y=.128, ncol=1, spacing=.6)
    legend_bottom(fig, handles_c, x=center_x(c), y=.128, ncol=1, spacing=.6)
    return fig


BUILDERS = {
    3: (build_fig3, "fig3_theory_mechanism"),
    4: (build_fig4, "fig4_synthetic_benchmark"),
    5: (build_fig5, "fig5_libero_main_results"),
    6: (build_fig6, "fig6_libero_diagnostics_and_live"),
    7: (build_fig7, "fig7_cross_arch_and_generalization"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figures", nargs="*", type=int, metavar="FIG", help="Figures 3–7 (default: all)")
    args = parser.parse_args()
    numbers = args.figures or list(BUILDERS)
    for number in numbers:
        if number not in BUILDERS:
            parser.error(f"unknown figure {number}; choose from 3, 4, 5, 6, 7")
    style()
    for path in (ROOT / "theory", STEP61, STEP62):
        sys.path.insert(0, str(path))
    for number in numbers:
        builder, stem = BUILDERS[number]
        fig = builder()
        try:
            audit_figure_geometry(fig, f"Fig. {number}")
            OUT.mkdir(exist_ok=True)
            for ext in ("pdf", "png"):
                fig.savefig(OUT / f"{stem}.{ext}", dpi=DPI)
        finally:
            plt.close(fig)


if __name__ == "__main__":
    main()
