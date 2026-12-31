"""Build the standalone 3-box (2-over-1) EAAI Graphical Abstract from frozen ledgers.

Layout:
  Top-Left  : 1. Problem (real LIBERO-Spatial MuJoCo rollouts)
  Top-Right : 2. Method  (Fig. 2-style two-stage CensoredSafeBO architecture)
  Bottom    : 3. Results (Pareto frontier, 3-regime log damage bars, cross-arch & transfer bars)

Run with: python paper_assets/build_graphical_abstract.py
"""

from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from statistics import mean
import json
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager, rcParams
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np


ASSETS = Path(__file__).resolve().parent
ROOT = ASSETS.parent
EXPERIMENTS = ROOT / "experiments"
STEP62 = EXPERIMENTS / "step6_2_online_libero"
STRENGTHENING = EXPERIMENTS / "step6_4_rebuttal_strengthening"
FRAMES = ASSETS / "ppt_figures" / "frames" / "sim_evidence"

WHITE = "#FFFFFF"
BLACK = "#000000"
SLATE = "#CBD5E1"
MUTED = "#64748B"
BORDER = "#94A3B8"
COBALT = "#1B5E9E"
TEAL = "#1F8A70"
TERRA = "#C84B31"
PLUM = "#7A5EA6"
GOLD = "#D49424"

WIDTH, HEIGHT = 520, 314
NATIVE_WIDTH = 12.6
TYPE_SCALE = NATIVE_WIDTH * 72 / WIDTH
BASELINE, TOBIT = "MeanDelay-CBO", "Ours-Tobit"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_records():
    smoke_path = STEP62 / "smoke_results.json"
    smoke = read_json(smoke_path)
    capture = read_json(FRAMES / "synchronized_rollouts.json")
    if sha256(smoke_path.read_bytes()).hexdigest() != capture["smoke_sha256"]:
        raise ValueError("MuJoCo capture ledger refers to a different smoke run")

    default, timing_halt, force_halt, optimum = [
        next(row for row in smoke["episodes"] if (row["s"], row["K"], row["early_abort"]) == key)
        for key in [(4, 10, False), (4, 10, True), (14, 7, True), (14, 2, True)]
    ]
    pictures = []
    for record, step in [
        (default, int(np.argmax(default["step_forces"])) + 1),
        (force_halt, force_halt["abort_step"]),
        (optimum, optimum["steps"]),
    ]:
        rollout = next(
            row for row in capture["rollouts"]
            if (row["s"], row["K"], row["early_abort"])
            == (record["s"], record["K"], record["early_abort"])
        )
        frame = next(frame for frame in rollout["frames"] if frame["step"] == step)
        path = FRAMES / frame["name"]
        if sha256(path.read_bytes()).hexdigest() != frame["sha256"]:
            raise ValueError(f"Frame hash mismatch at {path.name}")
        pictures.append((path, step, frame["force_N"]))

    replay = read_json(STEP62 / "step6_2_bo_results_v2.json")
    profiles = replay["guards"]["3"]["profiles"]["10"]["noise"]["0.35"]
    replay_300 = profiles["summary"]["end_to_end"]["300"]
    p0 = read_json(STRENGTHENING / "cpu_p0" / "p0_rebuttal_results.json")
    p0_300 = p0["summary"]["SmolVLA / Guard 3"]["300"]

    pareto = {
        "ours_emp": (p0_300["C Empirical bootstrap m=10"]["damage"]["mean"],
                     p0_300["C Empirical bootstrap m=10"]["feasible_safe_success_75"]["mean"]),
        "ours_sla": (replay_300[TOBIT]["damage"]["mean"],
                     replay_300[TOBIT]["feasible_safe_success_75"]["mean"]),
        "probit": (replay_300["EA-Probit-01"]["damage"]["mean"],
                   replay_300["EA-Probit-01"]["feasible_safe_success_75"]["mean"]),
        "bandit": (p0_300["Safe-UCB-Bandit"]["damage"]["mean"],
                   p0_300["Safe-UCB-Bandit"]["feasible_safe_success_75"]["mean"]),
        "wdro15": (p0_300["M1-Wasserstein-DRO eps=0.15"]["damage"]["mean"],
                   p0_300["M1-Wasserstein-DRO eps=0.15"]["feasible_safe_success_75"]["mean"]),
        "wdro": (p0_300["M1-Wasserstein-DRO eps=0.30"]["damage"]["mean"],
                 p0_300["M1-Wasserstein-DRO eps=0.30"]["feasible_safe_success_75"]["mean"]),
        "meandelay": (replay_300[BASELINE]["damage"]["mean"],
                      replay_300[BASELINE]["feasible_safe_success_75"]["mean"]),
        "default": (replay_300["Default-(4,10)"]["damage"]["mean"],
                    replay_300["Default-(4,10)"]["feasible_safe_success_75"]["mean"]),
    }

    live = read_json(STRENGTHENING / "gpu_p1" / "live_bo_420s_10seed_summary.json")
    live_300 = live["checkpoint_aggregates"]["300"]
    live_p = live["paired_wilcoxon"]["300"][BASELINE]["cumulative_excess_force"]["p_two_sided"]

    d4 = read_json(STRENGTHENING / "synth_4d" / "v2" / "synth_4d_v2_results.json")
    d4_300 = d4["tables"]["4"]["300"]
    dmg_3regime = [
        ("SmolVLA\nPaired (30s)", replay_300[BASELINE]["damage"]["mean"],
         replay_300[TOBIT]["damage"]["mean"], None),
        ("Live RTX\n4080S (10s)", live_300[BASELINE]["cumulative_excess_force"]["mean"],
         live_300[TOBIT]["cumulative_excess_force"]["mean"], live_p),
        ("4D Grid\n256-cell", d4_300[BASELINE]["metrics"]["damage"]["mean"],
         d4_300["Ours-Tobit (b_i=0)"]["metrics"]["damage"]["mean"], None),
    ]

    fast = read_json(EXPERIMENTS / "step6_3_fastvla" / "step6_3_jit10hz_sensitivity_j80.json")
    postbo = read_json(EXPERIMENTS / "step6_5_r1_verification" / "postbo_and_heldout_summary.json")
    u24 = postbo["unseen_tasks_24ep_per_cfg"]
    s12 = postbo["split_a_postbo_12ep_per_cfg"]
    transfer = [
        ("7B OpenVLA\n(Cal. Feas75)",
         100.0 * fast["summaries"]["300"][TOBIT]["feasible_safe_success_75"]["mean"],
         100.0 * fast["summaries"]["300"]["Random"]["feasible_safe_success_75"]["mean"],
         "Def.=75%"),
        ("Unseen Tasks\n(n=24 / cfg)",
         100.0 * u24["(14,2)"]["g3_safe_success"],
         100.0 * u24["(22,2)"]["g3_safe_success"],
         "75% safe"),
        ("Unseen States\n(n=12 / cfg)",
         100.0 * s12["(14,2)"]["g3_safe_success"],
         100.0 * s12["(22,2)"]["g3_safe_success"],
         "0 underrun"),
    ]

    sys.path.insert(0, str(STEP62))
    import eval_step6_2_bo as reference

    profile_path = ROOT / "data" / "libero_pilot" / "latency_profiles.json"
    profile, _ = reference.load_profile(profile_path, 10)
    timing = reference.timing_profile(
        reference.CONFIGS, profile, np.random.default_rng(0), reference.estimate_timing_feasibility
    )
    ledger, _ = reference.load_ledger(STEP62 / "full_traces.jsonl")
    observed = [
        mean(ledger[(*scenario, *config)]["steady_underrun_ratio"] for scenario in reference.SCENARIOS)
        for config in reference.CONFIGS
    ]
    correlation = np.corrcoef(timing[:, 0], observed)[0, 1]
    replay_runs = profiles["per_seed"]["end_to_end"]["300"][TOBIT]
    joint = np.mean([row["predicted_safety"] for row in replay_runs], axis=0)
    grids = [values.reshape(4, 4).T[::-1] for values in (timing[:, 1], joint)]

    return pictures, pareto, dmg_3regime, transfer, (*grids, correlation)


def style():
    font_manager.findfont("Times New Roman", fallback_to_default=False)
    rcParams.update({
        "font.family": "Times New Roman",
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "text.color": BLACK,
        "axes.labelcolor": BLACK,
        "xtick.color": BLACK,
        "ytick.color": BLACK,
        "figure.facecolor": WHITE,
        "savefig.facecolor": WHITE,
    })


def tint(color, amount):
    return tuple(1 - amount * (1 - channel) for channel in to_rgb(color))


def label(ax, x, y, value, size=8.2, weight="normal", align="left", color=BLACK):
    ax.text(x, y, value, fontsize=size * TYPE_SCALE, fontweight=weight,
            ha=align, va="center", color=color, zorder=8)


def rule(ax, x0, x1, y, color, width=0.8):
    ax.plot([x0, x1], [y, y], color=color, linewidth=width * TYPE_SCALE,
            solid_capstyle="butt", zorder=5)


def box(ax, x, y, w, h, color=SLATE, fill=WHITE, radius=2.6, lw=0.62, zorder=3):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
        linewidth=lw * TYPE_SCALE, edgecolor=color, facecolor=fill, zorder=zorder,
    ))


def connector(ax, *points, color=BLACK, head=True, lw=0.68, ms=5.2):
    if len(points) > 2:
        xs, ys = zip(*points[:-1])
        ax.plot(xs, ys, color=color, lw=lw * TYPE_SCALE, zorder=5)
    ax.add_patch(FancyArrowPatch(
        points[-2], points[-1], arrowstyle="-|>" if head else "-",
        mutation_scale=ms * TYPE_SCALE, lw=lw * TYPE_SCALE,
        color=color, shrinkA=0, shrinkB=0, zorder=5,
    ))


def panel_frame(ax, x, y, w, h, tag, title, accent):
    box(ax, x, y, w, h, color=BORDER, fill=WHITE, radius=3.8, lw=0.75, zorder=0)
    ax.add_patch(FancyBboxPatch(
        (x + 0.6, y + 0.6), w - 1.2, 16.2,
        boxstyle="round,pad=0,rounding_size=3.2",
        linewidth=0, facecolor=tint(accent, 0.09), zorder=1,
    ))
    rule(ax, x + 0.6, x + w - 0.6, y + 17.2, accent, 1.05)
    box(ax, x + 5.5, y + 3.8, 12.5, 10.2, color=accent, fill=accent, radius=2.2, lw=0, zorder=4)
    label(ax, x + 11.75, y + 8.9, tag, 8.8, "bold", "center", color=WHITE)
    label(ax, x + 21.5, y + 8.9, title, 10.0, "bold", "left", color=BLACK)


def grid_icon(ax, x, y, values, color, cell, highlight=False):
    for row, cells in enumerate(values):
        for col, value in enumerate(cells):
            ax.add_patch(Rectangle(
                (x + col * cell, y + row * cell), cell - 0.42, cell - 0.42,
                facecolor=tint(color, 0.10 + 0.90 * value), edgecolor="none", zorder=6,
            ))
    if highlight:
        ax.add_patch(Rectangle((x + 2 * cell, y + 3 * cell), cell - 0.42, cell - 0.42,
                               fill=False, edgecolor=GOLD, linewidth=0.75 * TYPE_SCALE, zorder=7))


def snowflake(ax, x, y):
    ax.add_patch(Circle((x, y), 4.2, facecolor=COBALT, edgecolor="none", zorder=6))
    for angle in (0, np.pi / 3, 2 * np.pi / 3):
        dx, dy = 2.55 * np.cos(angle), 2.55 * np.sin(angle)
        ax.plot([x - dx, x + dx], [y - dy, y + dy], color=WHITE,
                linewidth=0.62 * TYPE_SCALE, solid_capstyle="round", zorder=7)


def draw_problem_box(ax, pictures):
    """Box 1 (Top-Left): Problem — real MuJoCo failure vs. safe deployment."""
    x, y, w, h = 6, 6, 204, 166
    panel_frame(ax, x, y, w, h, "1", "Problem · Latency Breaks Edge VLAs", TERRA)

    label(ax, x + 7, y + 25.0,
          "Real-clock buffer underflow triggers severe impacts;", 7.8, "bold")
    label(ax, x + 7, y + 33.4,
          "full-horizon BO burns hardware and wall-clock budget.", 7.7)

    cards = [
        ("Default (4,10)", TERRA, "55.8% underflow · Tabletop impact", "0/8 safe"),
        ("Guard-3 (14,7)", PLUM, "Force crossing · Mid-episode halt", "−46% time"),
        ("Optimum (14,2)", COBALT, "0% underflow · Safe completion", "6/8 safe"),
    ]
    for cy, (path, step, force), (title, color, desc, badge) in zip((41, 84, 127), pictures, cards):
        box(ax, x + 6, y + cy, w - 12, 38, color=SLATE, fill=WHITE, radius=2.4, lw=0.58, zorder=2)
        rule(ax, x + 8, x + w - 8, y + cy + 1.0, color, 1.15)
        ax.imshow(plt.imread(path), extent=(x + 9, x + 46, y + cy + 36, y + cy + 3),
                  interpolation="none", aspect="auto", zorder=3)
        label(ax, x + 51, y + cy + 10.5, title, 8.9, "bold")
        box(ax, x + w - 45, y + cy + 5.8, 36, 9.4, color=color, fill=tint(color, 0.10),
            radius=2.0, lw=0.5, zorder=4)
        label(ax, x + w - 27, y + cy + 10.5, badge, 7.1, "bold", "center")
        label(ax, x + 51, y + cy + 21.0, desc, 7.5)
        label(ax, x + 51, y + cy + 30.8, f"Peak force: {force:.1f} N  ·  step {step}", 7.5, "bold")


def draw_method_box(ax, timing, joint, correlation):
    """Box 2 (Top-Right): Method — Fig. 2-style two-stage CensoredSafeBO."""
    x, y, w, h = 224, 6, 290, 166
    panel_frame(ax, x, y, w, h, "2", "Method · Open-Loop Prior + Guarded Tobit-GP", COBALT)

    # Stage I (M1)
    box(ax, x + 7, y + 22, w - 14, 43, color=SLATE, fill=tint(COBALT, 0.028), radius=2.6, zorder=1)
    label(ax, x + 13, y + 28.2, "Stage I · Open-Loop Timing Prior (M1)", 8.8, "bold")

    box(ax, x + 13, y + 34, 82, 27, COBALT, tint(COBALT, 0.08))
    snowflake(ax, x + 20.5, y + 41.2)
    label(ax, x + 27.0, y + 41.2, r"Frozen VLA $\pi_\theta$", 7.9, "bold")
    label(ax, x + 54.0, y + 49.4, r"$m=10$ GPU passes", 7.4, align="center")
    label(ax, x + 54.0, y + 56.6, "Zero physical risk", 7.4, align="center")

    box(ax, x + 104, y + 34, 88, 27, COBALT, tint(COBALT, 0.04))
    for cy, sym, txt in [(y + 42.3, "÷", "Queueing-renewal"), (y + 53.1, "B", "Bootstrap (R=2,000)")]:
        ax.add_patch(Circle((x + 111.5, cy), 4.0, facecolor=tint(COBALT, 0.12),
                            edgecolor=COBALT, linewidth=0.55 * TYPE_SCALE, zorder=6))
        label(ax, x + 111.5, cy, sym, 7.4, "bold", "center")
        label(ax, x + 118.0, cy, txt, 7.3)

    box(ax, x + 201, y + 34, 76, 27, COBALT, tint(COBALT, 0.04))
    grid_icon(ax, x + 206, y + 39.2, timing, COBALT, 4.05)
    label(ax, x + 249.5, y + 40.5, r"$P_{\mathrm{time}}$ (4×4)", 8.0, "bold", "center")
    label(ax, x + 249.5, y + 49.0, "Open-loop", 7.3, align="center")
    label(ax, x + 249.5, y + 56.5, f"$r={correlation:.3f}$", 7.5, "bold", "center")

    connector(ax, (x + 95, y + 47.5), (x + 104, y + 47.5), color=COBALT)
    connector(ax, (x + 192, y + 47.5), (x + 201, y + 47.5), color=COBALT)

    # Stage II (M2)
    box(ax, x + 7, y + 69, w - 14, 92, color=SLATE, fill=tint(TEAL, 0.022), radius=2.6, zorder=1)
    label(ax, x + 13, y + 75.5, "Stage II · Online Guarded Tobit-GP BO (M2)", 8.8, "bold")

    box(ax, x + 28, y + 82, 244, 13.5, TERRA, tint(TERRA, 0.09))
    label(ax, x + 150, y + 88.8, "Closed-Loop Rollout · Online Guard-3 (50 N, 55 m/s³, 10%)", 8.1, "bold", "center")

    connector(ax, (x + 150, y + 95.5), (x + 150, y + 103.5), color=TERRA)
    connector(ax, (x + 62, y + 99.2), (x + 234, y + 99.2), color=TERRA, head=False)
    connector(ax, (x + 62, y + 99.2), (x + 62, y + 103.5), color=TERRA)
    connector(ax, (x + 234, y + 99.2), (x + 234, y + 103.5), color=TERRA)

    box(ax, x + 28, y + 103.5, 68, 17.5, BORDER, WHITE)
    label(ax, x + 62, y + 108.8, "Timing abort", 7.6, "bold", "center")
    label(ax, x + 62, y + 116.4, r"Skip $D_{\mathrm{phys}}$", 7.5, align="center")

    box(ax, x + 104, y + 103.5, 84, 17.5, TEAL, tint(TEAL, 0.09))
    label(ax, x + 146, y + 108.8, r"Safe ($z_i \leq 0$)", 7.9, "bold", "center")
    label(ax, x + 146, y + 116.4, "Exact safe margin", 7.4, align="center")

    box(ax, x + 196, y + 103.5, 76, 17.5, TERRA, tint(TERRA, 0.09))
    label(ax, x + 234, y + 108.8, "Censored", 7.9, "bold", "center")
    label(ax, x + 234, y + 116.4, r"Drop $R_i \rightarrow b_i=0$", 7.4, align="center")

    box(ax, x + 28, y + 127, 94, 12.5, PLUM, tint(PLUM, 0.10))
    label(ax, x + 75, y + 133.2, "Task Reward GP", 8.0, "bold", "center")
    box(ax, x + 134, y + 127, 138, 12.5, COBALT, tint(COBALT, 0.09))
    label(ax, x + 203, y + 133.2, r"Fixed-Threshold Tobit GP ($b_i=0$)", 8.0, "bold", "center")

    connector(ax, (x + 122, y + 121), (x + 122, y + 124), (x + 75, y + 124), (x + 75, y + 127), color=PLUM)
    connector(ax, (x + 166, y + 121), (x + 166, y + 127), color=TEAL)
    connector(ax, (x + 234, y + 121), (x + 234, y + 127), color=TERRA)

    box(ax, x + 28, y + 145, 62, 12.5, COBALT, tint(COBALT, 0.12))
    label(ax, x + 59, y + 151.2, "Cost-Free CEI", 7.8, "bold", "center")

    box(ax, x + 98, y + 145, 92, 12.5, TEAL, tint(TEAL, 0.09))
    grid_icon(ax, x + 101.5, y + 146.1, joint, TEAL, 2.55, highlight=True)
    label(ax, x + 115.5, y + 151.2, r"Joint $P_{\mathrm{safe}}$ (4×4)", 7.5, "bold")

    box(ax, x + 198, y + 145, 74, 12.5, GOLD, tint(GOLD, 0.14))
    ax.plot(x + 205.5, y + 151.2, marker="*", color=GOLD, markersize=9.2 * TYPE_SCALE, zorder=7)
    label(ax, x + 212.5, y + 151.2, r"$x^*=(14,2)$", 8.0, "bold")

    connector(ax, (x + 59, y + 139.5), (x + 59, y + 145), color=PLUM)
    connector(ax, (x + 158, y + 139.5), (x + 158, y + 145), color=COBALT)
    connector(ax, (x + 98, y + 151.2), (x + 90, y + 151.2), color=TEAL)
    connector(ax, (x + 190, y + 151.2), (x + 198, y + 151.2), color=GOLD)

    connector(ax, (x + 277, y + 47.5), (x + 280.5, y + 47.5), (x + 280.5, y + 142.2),
              (x + 178, y + 142.2), (x + 178, y + 145), color=COBALT)

    connector(ax, (x + 28, y + 151.2), (x + 15, y + 151.2), (x + 15, y + 88.8), (x + 28, y + 88.8), color=TEAL)
    ax.text(x + 11.2, y + 120, "Next query", fontsize=7.0 * TYPE_SCALE, fontweight="bold",
            color=BLACK, rotation=90, ha="center", va="center", zorder=8)


def clean_subax(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(BLACK)
        ax.spines[sp].set_linewidth(0.65 * TYPE_SCALE)
    ax.tick_params(labelsize=7.3 * TYPE_SCALE, length=2.0 * TYPE_SCALE,
                   width=0.60 * TYPE_SCALE, pad=1.5 * TYPE_SCALE, colors=BLACK)
    ax.set_axisbelow(True)


def draw_results_box(fig, canvas, pareto, dmg_3regime, transfer):
    """Box 3 (Bottom Full-Width): 3 genuinely distinct publication charts."""
    x, y, w, h = 6, 181, 508, 127
    panel_frame(canvas, x, y, w, h, "3",
                "Results · Safer Exploration, Hyperparameter-Free Pareto & Cross-VLA Transfer", TEAL)

    canvas.plot([183, 183], [y + 22, y + h - 5], color=SLATE, lw=0.65 * TYPE_SCALE, zorder=2)
    canvas.plot([347, 347], [y + 22, y + h - 5], color=SLATE, lw=0.65 * TYPE_SCALE, zorder=2)

    # =========================================================================
    # Chart 3(a): Safety-Damage Pareto Frontier (SmolVLA 300 s, 30 seeds)
    # =========================================================================
    label(canvas, 14, y + 25.0, "(a) SmolVLA Trade-Off (300 s, 30 seeds)", 8.0, "bold")
    ax1 = fig.add_axes((36 / WIDTH, 1 - (y + 97) / HEIGHT, 140 / WIDTH, 64 / HEIGHT))
    clean_subax(ax1)
    ax1.set_xscale("log")
    ax1.set_xlim(280, 25000)
    ax1.set_ylim(-0.04, 0.66)
    ax1.set_xticks([500, 2000, 10000])
    ax1.set_xticklabels(["500", "2k", "10k"])
    ax1.set_yticks([0.0, 0.2, 0.4, 0.6])
    ax1.grid(True, which="major", color=SLATE, ls="--", lw=0.45 * TYPE_SCALE, alpha=0.85)

    # Show the W-DRO (.15 -> .30) radius cliff directly on the trade-off plot
    ax1.annotate("", xy=pareto["wdro"], xytext=pareto["wdro15"],
                 arrowprops={"arrowstyle": "->,head_width=0.18,head_length=0.24",
                             "color": MUTED, "ls": "--", "lw": 0.65 * TYPE_SCALE,
                             "shrinkA": 3.5, "shrinkB": 3.5,
                             "connectionstyle": "arc3,rad=0.25"},
                 zorder=4)
    ax1.text(310, 0.39, r"$\epsilon$ cliff", fontsize=6.1 * TYPE_SCALE,
             color=MUTED, style="italic", ha="left", va="center", zorder=5)

    pts = [
        ("default",    "x", TERRA, 5.2, "Default",        (13500, 0.085), "center"),
        ("meandelay",  "s", TERRA, 4.8, "MeanDelay",      (5600,  0.265), "center"),
        ("wdro",       "^", MUTED, 4.6, "W-DRO (.30)",    (1350,  0.175), "left"),
        ("bandit",     "v", MUTED, 4.6, "Safe-UCB",       (1350,  0.275), "left"),
        ("probit",     "D", PLUM,  4.6, "EA-Probit",      (1350,  0.365), "left"),
        ("ours_sla",   "o", COBALT, 5.0, "Ours (SLA)",    (1350,  0.450), "left"),
        ("ours_emp",   "*", GOLD,  8.6, "Ours (Emp. M1)", (1350,  0.532), "left"),
        ("wdro15",     "^", SLATE, 4.8, "W-DRO (.15*)",   (1350,  0.618), "left"),
    ]
    for key, mk, col, ms, txt, (tx, ty), ha in pts:
        px, py = pareto[key]
        plot_y = 0.008 if key == "default" else py
        mec = BLACK if key == "ours_emp" else WHITE
        mew = 0.55 if key == "ours_emp" else 0.65
        ax1.plot(px, plot_y, marker=mk, color=col, ms=ms * TYPE_SCALE,
                 markeredgecolor=mec, markeredgewidth=mew * TYPE_SCALE, zorder=6)
        fw = "bold" if key.startswith("ours") else "normal"
        ax1.annotate(txt, (px, plot_y), (tx, ty), fontsize=6.5 * TYPE_SCALE, fontweight=fw,
                     ha=ha, va="center", color=BLACK,
                     arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.45 * TYPE_SCALE}
                     if key in ("wdro15", "ours_emp", "ours_sla", "probit", "bandit", "wdro") else None,
                     zorder=7)

    label(canvas, 106, y + 114.5, "Exploration damage (N·steps, log)", 7.3, "bold", "center")
    canvas.text(14.5, y + 65, "Feas75 (↑)", fontsize=7.3 * TYPE_SCALE, fontweight="bold",
                rotation=90, ha="center", va="center")

    # =========================================================================
    # Chart 3(b): Beautified Slim Hatched Log-Scale Damage Bars Across 3 Regimes
    # =========================================================================
    label(canvas, 191, y + 25.0, "(b) 300 s Damage Across Regimes", 8.0, "bold")
    ax2 = fig.add_axes((212 / WIDTH, 1 - (y + 92) / HEIGHT, 128 / WIDTH, 59 / HEIGHT))
    clean_subax(ax2)
    ax2.set_yscale("log")
    ax2.set_xlim(-0.55, 2.55)
    ax2.set_ylim(100, 480000)
    ax2.set_yticks([1e2, 1e3, 1e4, 1e5])
    ax2.set_yticklabels([r"$10^2$", r"$10^3$", r"$10^4$", r"$10^5$"])
    ax2.grid(True, axis="y", which="major", color=SLATE, ls="--", lw=0.45 * TYPE_SCALE, alpha=0.85)

    xs = np.arange(len(dmg_3regime))
    bw = 0.25
    dx = 0.165
    base_vals = [d[1] for d in dmg_3regime]
    ours_vals = [d[2] for d in dmg_3regime]
    rcParams["hatch.linewidth"] = 0.65 * TYPE_SCALE
    ax2.bar(xs - dx, base_vals, width=bw, facecolor=tint(TERRA, 0.32),
            edgecolor=TERRA, linewidth=0.85 * TYPE_SCALE, hatch="////", zorder=4)
    ax2.bar(xs + dx, ours_vals, width=bw, facecolor=COBALT,
            edgecolor="#0F3D6B", linewidth=0.85 * TYPE_SCALE, zorder=4)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(["SmolVLA\nPaired", "Live RTX\n4080S", "4D Grid\n256-cell"],
                        fontsize=6.9 * TYPE_SCALE, fontweight="bold")

    for i, (_, bv, ov, pv) in enumerate(dmg_3regime):
        ratio = bv / ov
        tag = f"{ratio:.0f}× ↓" if ratio >= 20 else f"{ratio:.1f}× ↓"
        if pv is not None:
            tag = f"{tag}\np={pv:.3f}"
        ax2.text(i, bv * 1.62, tag, ha="center", va="bottom",
                 fontsize=6.7 * TYPE_SCALE, fontweight="bold", color=BLACK,
                 bbox=dict(boxstyle="round,pad=0.16", fc=tint(TEAL, 0.13), ec=TEAL, lw=0.55 * TYPE_SCALE),
                 zorder=7)
        ax2.text(i + dx, ov * 1.24, f"{ov:.0f}", ha="center", va="bottom",
                 fontsize=6.4 * TYPE_SCALE, fontweight="bold", color=BLACK, zorder=6)

    canvas.text(191.5, y + 63, "Damage (N·steps)", fontsize=7.3 * TYPE_SCALE, fontweight="bold",
                rotation=90, ha="center", va="center")
    # Matching hatched legend swatch for MeanDelay-CBO + solid dark-edged swatch for Ours
    canvas.add_patch(Rectangle((204, y + 114.8), 9.0, 4.8, facecolor=tint(TERRA, 0.32),
                               edgecolor=TERRA, linewidth=0.7 * TYPE_SCALE, hatch="////", zorder=5))
    label(canvas, 215.5, y + 117.2, "MeanDelay-CBO", 7.1)
    canvas.add_patch(Rectangle((276, y + 114.8), 9.0, 4.8, facecolor=COBALT,
                               edgecolor="#0F3D6B", linewidth=0.7 * TYPE_SCALE, zorder=5))
    label(canvas, 287.5, y + 117.2, "CensoredSafeBO", 7.1, "bold")

    # =========================================================================
    # Chart 3(c): Beautified Slim Hatched Horizontal Bars (7B OpenVLA & Transfer)
    # =========================================================================
    label(canvas, 355, y + 25.0, "(c) Cross-Arch & 36-Ep. Transfer", 8.0, "bold")
    ax3 = fig.add_axes((407 / WIDTH, 1 - (y + 92) / HEIGHT, 99 / WIDTH, 59 / HEIGHT))
    clean_subax(ax3)
    ax3.set_xlim(0, 128)
    ax3.set_ylim(-0.55, 2.55)
    ax3.set_xticks([0, 25, 50, 75, 100])
    ax3.grid(True, axis="x", color=SLATE, ls="--", lw=0.45 * TYPE_SCALE, alpha=0.85)

    ys = np.arange(len(transfer))[::-1]
    bh = 0.25
    dy = 0.165
    ours_t = [t[1] for t in transfer]
    base_t = [t[2] for t in transfer]
    ax3.barh(ys + dy, ours_t, height=bh, facecolor=COBALT,
             edgecolor="#0F3D6B", linewidth=0.85 * TYPE_SCALE, zorder=4)
    ax3.barh(ys - dy, base_t, height=bh, facecolor=tint(MUTED, 0.22),
             edgecolor=MUTED, linewidth=0.80 * TYPE_SCALE, hatch="////", zorder=4)
    ax3.set_yticks(ys)
    ax3.set_yticklabels([t[0] for t in transfer], fontsize=6.9 * TYPE_SCALE, fontweight="bold")

    for yi, (_, ov, bv, note) in zip(ys, transfer):
        ax3.text(ov + 2.5, yi + dy, f"{ov:.1f}%", va="center", ha="left",
                 fontsize=7.0 * TYPE_SCALE, fontweight="bold", color=BLACK, zorder=6)
        ax3.text(max(bv, 2.0) + 2.5, yi - dy, f"{bv:.1f}% · {note}", va="center", ha="left",
                 fontsize=6.0 * TYPE_SCALE, color=BLACK, zorder=6)

    label(canvas, 456, y + 106.5, "Feas75 (top) / Safe succ. (%)", 7.0, "bold", "center")
    canvas.add_patch(Rectangle((363, y + 114.8), 9.0, 4.8, facecolor=COBALT,
                               edgecolor="#0F3D6B", linewidth=0.7 * TYPE_SCALE, zorder=5))
    label(canvas, 374.5, y + 117.2, "CensoredSafeBO", 7.1, "bold")
    canvas.add_patch(Rectangle((436, y + 114.8), 9.0, 4.8, facecolor=tint(MUTED, 0.22),
                               edgecolor=MUTED, linewidth=0.7 * TYPE_SCALE, hatch="////", zorder=5))
    label(canvas, 447.5, y + 117.2, "Random / (22,2)", 7.1)


def main():
    pictures, pareto, dmg_3regime, transfer, prior = load_records()
    style()
    fig = plt.figure(figsize=(NATIVE_WIDTH, NATIVE_WIDTH * HEIGHT / WIDTH))
    canvas = fig.add_axes((0, 0, 1, 1), frameon=False)
    canvas.set_axis_off()
    canvas.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0), aspect="auto")

    draw_problem_box(canvas, pictures)
    draw_method_box(canvas, *prior)
    draw_results_box(fig, canvas, pareto, dmg_3regime, transfer)

    connector(canvas, (211, 89), (223, 89), color=BLACK, lw=1.1, ms=7.2)
    connector(canvas, (260, 173), (260, 180.5), color=BLACK, lw=1.1, ms=7.2)

    target = ASSETS / "figures" / "graphical_abstract"
    pdf = target.with_suffix(".pdf")
    fig.savefig(pdf, metadata={"Title": "CensoredSafeBO graphical abstract", "CreationDate": None})
    fig.savefig(target.with_suffix(".png"), dpi=450)
    plt.close(fig)
    copyfile(pdf, ROOT / "manuscript_eaai" / "figures" / pdf.name)
    copyfile(pdf, ROOT / "manuscript_eaai" / "grabs.pdf")
    print(f"Built upgraded 3-box Graphical Abstract: {pdf}")


if __name__ == "__main__":
    main()
