"""Build the publication-grade Figure 6 (Synchronized LIBERO simulation frames +
paired telemetry + 128-episode population validation) using the exact visual
system of plot_data_figs_v3.py (Figs. 3-8).

Outputs:
  - paper_assets/figures/fig8_sim_evidence.{pdf,png}
  - manuscript_eaai/figures/fig8_sim_evidence.pdf
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.ticker import FixedFormatter, FixedLocator
import numpy as np
from PIL import Image

ASSETS = Path(__file__).resolve().parent
ROOT = ASSETS.parent
STEP62 = ROOT / "experiments" / "step6_2_online_libero"
FRAMES_DIR = ASSETS / "ppt_figures" / "frames" / "sim_evidence"
SYNC_JSON = FRAMES_DIR / "synchronized_rollouts.json"
LEDGER_JSONL = STEP62 / "full_traces.jsonl"
OUT_FIG_DIR = ASSETS / "figures"
MANUSCRIPT_FIG = ROOT / "manuscript_eaai" / "figures" / "fig8_sim_evidence.pdf"

sys.path.insert(0, str(STEP62))
from eval_step6_2_bo import SCENARIOS, load_ledger, replay_full_trace  # noqa: E402

# ---------------------------------------------------------------------------
# Exact visual system from paper_assets/plot_data_figs_v3.py
# ---------------------------------------------------------------------------
DPI = 300
WIDTH = 7.22
HEIGHT = 6.68

BLACK = "#000000"
CHARCOAL = "#374151"
SLATE = "#525D6E"
MID = "#7A8596"
LIGHT = "#A3AEBE"
PALE = "#CBD5E1"
GRID = "#E5E7EB"

COBALT, SKY, BLUE_TINT = "#1B5E9E", "#6EA8DA", "#EBF3FA"
BLUE_FILL = "#DCEBFA"
TEAL, TEAL_TINT = "#1F8A70", "#E6F5F0"
TERRA, RED_TINT = "#C84B31", "#FCECE8"
TERRA_SOFT = "#E7A597"
PLUM, PLUM_TINT = "#7A5EA6", "#F2EEF9"
GOLD = "#D49424"

CALLOUT_FILL = "#F1F6FB"
CALLOUT_EDGE = "#C2D8EC"


def apply_style() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 7.4,
        "text.color": BLACK,
        "axes.labelcolor": BLACK,
        "axes.titlecolor": BLACK,
        "axes.edgecolor": BLACK,
        "axes.labelsize": 7.9,
        "axes.titlesize": 8.4,
        "axes.titleweight": "bold",
        "axes.linewidth": 0.78,
        "axes.labelpad": 2.8,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "xtick.color": BLACK,
        "ytick.color": BLACK,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.width": 0.70,
        "ytick.major.width": 0.70,
        "xtick.major.pad": 2.4,
        "ytick.major.pad": 2.4,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.fontsize": 7.1,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "hatch.linewidth": 0.45,
    })


def style_axes(ax, *, grid="y", box=False) -> None:
    ax.set_axisbelow(True)
    for name, spine in ax.spines.items():
        if name in ("left", "bottom"):
            spine.set_visible(True)
            spine.set_color(BLACK)
            spine.set_linewidth(0.78)
        else:
            spine.set_visible(box)
            if box:
                spine.set_color(PALE)
                spine.set_linewidth(0.65)
    if grid:
        ax.grid(axis=grid, color=GRID, linestyle=(0, (3, 2)), linewidth=0.55)


def load_all_data():
    sync = json.loads(SYNC_JSON.read_text(encoding="utf-8"))
    rollouts = sync["rollouts"]
    assert len(rollouts) == 3

    # Verify every frame PNG against its recorded SHA-256
    for r in rollouts:
        assert len(r["frames"]) == 6
        for fr in r["frames"]:
            p = FRAMES_DIR / fr["name"]
            assert p.exists(), f"Missing frame: {p}"
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            assert digest == fr["sha256"], f"SHA mismatch for {p}"
            step_idx = fr["step"] - 1
            assert abs(r["step_forces"][step_idx] - fr["force_N"]) < 1e-6

    ledger, _ = load_ledger(LEDGER_JSONL)
    assert len(ledger) == 128

    # 1. Per-scenario (8 each) for the 3 featured configs
    quad_data = {}
    dmg_summary = {}
    for cfg in [(4, 10), (14, 7), (14, 2)]:
        pts = []
        raw_d, g3_d = [], []
        for tid, sid in SCENARIOS:
            tr = ledger[(tid, sid, *cfg)]
            r0 = replay_full_trace(tr, 3, False)
            r3 = replay_full_trace(tr, 3, True)
            pts.append({
                "tid": tid,
                "sid": sid,
                "u_pct": 100.0 * tr["steady_underrun_ratio"],
                "peak_f": float(max(tr["step_forces"])),
                "safe": bool(r3.safe),
                "safe_succ": bool(r3.safe and r3.reward > 0),
                "raw_dmg": float(r0.damage),
                "g3_dmg": float(r3.damage),
            })
            raw_d.append(r0.damage)
            g3_d.append(r3.damage)
        quad_data[cfg] = pts
        dmg_summary[cfg] = (float(np.mean(raw_d)), float(np.mean(g3_d)))

    # 2. All 128 counterfactual Guard-3 replay + 28 force-triggered halts
    raw_all, g3_all = [], []
    force_halts = []
    for (tid, sid, s, K), tr in ledger.items():
        r0 = replay_full_trace(tr, 3, False)
        r3 = replay_full_trace(tr, 3, True)
        raw_all.append(r0.damage)
        g3_all.append(r3.damage)
        if r3.abort and r3.censored:
            f_trig = float(tr["step_forces"][r3.steps - 1])
            f_full = float(max(tr["step_forces"]))
            if f_trig > 50.0:
                force_halts.append({
                    "tid": tid,
                    "sid": sid,
                    "s": s,
                    "K": K,
                    "step": r3.steps,
                    "f_trig": f_trig,
                    "f_full": f_full,
                    "higher": f_full > f_trig + 1e-6,
                })
    dmg_summary["all"] = (float(np.mean(raw_all)), float(np.mean(g3_all)))
    assert len(force_halts) == 28
    assert sum(h["higher"] for h in force_halts) == 9
    return rollouts, quad_data, force_halts, dmg_summary


def fmt_force(val: float) -> str:
    if val >= 100:
        return f"{val:.1f} N"
    if val >= 10:
        return f"{val:.1f} N"
    if val >= 1:
        return f"{val:.1f} N"
    return f"{val:.2f} N"


def draw_figure():
    apply_style()
    rollouts, quad_data, force_halts, dmg_summary = load_all_data()

    fig = plt.figure(figsize=(WIDTH, HEIGHT), facecolor="white")

    # 3 equal column x-spans (in inches) matching plot_data_figs_v3 visual rhythm
    col_spans = [
        (0.56, 2.58),   # col (a): 2.02 in
        (2.86, 4.88),   # col (b): 2.02 in
        (5.16, 7.18),   # col (c): 2.02 in
    ]

    # =======================================================================
    # TOP SECTION: 3 columns x (2x3) synchronized LIBERO frames
    # =======================================================================
    col_meta = [
        {
            "title": "(a) Unguarded default (4, 10)",
            "color": TERRA,
            "highlight_steps": {121, 141, 160},
            "primary_step": 121,
            "xlim": (0, 166),
            "xticks": [0, 40, 80, 120, 160],
        },
        {
            "title": "(b) Guarded abort (14, 7)",
            "color": PLUM,
            "highlight_steps": {41},
            "primary_step": 41,
            "xlim": (0, 82),
            "xticks": [0, 20, 41, 60, 80],
        },
        {
            "title": "(c) Recommended (14, 2)",
            "color": COBALT,
            "highlight_steps": {80},
            "primary_step": 80,
            "xlim": (0, 84),
            "xticks": [0, 20, 40, 60, 80],
        },
    ]

    thumb_gap_x = 0.045
    thumb_w = (2.02 - 2 * thumb_gap_x) / 3.0  # 0.643 in
    thumb_h = thumb_w  # exact 1:1 square
    row0_top_in = 6.36
    row1_top_in = row0_top_in - thumb_h - 0.185

    for ci, (r, meta, (xl, xr)) in enumerate(zip(rollouts, col_meta, col_spans)):
        cx = 0.5 * (xl + xr) / WIDTH
        fig.text(
            cx, (row0_top_in + 0.10) / HEIGHT,
            meta["title"],
            ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=BLACK,
        )

        for fi, fr in enumerate(r["frames"]):
            row = fi // 3
            col = fi % 3
            tx = xl + col * (thumb_w + thumb_gap_x)
            ty = (row0_top_in if row == 0 else row1_top_in) - thumb_h
            ax_im = fig.add_axes((tx / WIDTH, ty / HEIGHT, thumb_w / WIDTH, thumb_h / HEIGHT))
            img = np.asarray(Image.open(FRAMES_DIR / fr["name"]).convert("RGB"))
            ax_im.imshow(img, interpolation="bilinear")
            ax_im.set_xticks([])
            ax_im.set_yticks([])

            step = fr["step"]
            is_hi = step in meta["highlight_steps"]
            is_prim = step == meta["primary_step"]
            edge_col = meta["color"] if is_hi else PALE
            if ci == 1 and step == 41:
                edge_col = TERRA
            for sp in ax_im.spines.values():
                sp.set_edgecolor(edge_col)
                sp.set_linewidth(1.30 if is_prim else (0.95 if is_hi else 0.55))

            lbl_color = (TERRA if (ci in (0, 1) and is_hi) else (COBALT if (ci == 2 and is_hi) else BLACK))
            weight = "bold" if is_prim else "normal"
            fig.text(
                (tx + 0.5 * thumb_w) / WIDTH,
                (ty - 0.030) / HEIGHT,
                f"t={step} · {fmt_force(fr['force_N'])}",
                ha="center", va="top", fontsize=6.4, color=lbl_color, fontweight=weight,
            )

    # =======================================================================
    # MIDDLE SECTION: Synchronized Contact Force (log) + Action-Buffer Strip
    # =======================================================================
    strip_h_in = 0.095
    strip_y_in = 3.12
    trace_y_in = strip_y_in + strip_h_in + 0.030
    trace_h_in = 1.44

    for ci, (r, meta, (xl, xr)) in enumerate(zip(rollouts, col_meta, col_spans)):
        w_in = xr - xl
        ax = fig.add_axes((xl / WIDTH, trace_y_in / HEIGHT, w_in / WIDTH, trace_h_in / HEIGHT))
        ax_s = fig.add_axes((xl / WIDTH, strip_y_in / HEIGHT, w_in / WIDTH, strip_h_in / HEIGHT))

        style_axes(ax, grid="y", box=False)
        ax.set_yscale("log")
        ax.set_ylim(0.013, 1200.0)
        ax.set_xlim(*meta["xlim"])

        # Soft danger shading above 50 N Guard-3 threshold
        ax.axhspan(50.0, 1200.0, facecolor=RED_TINT, alpha=0.68, zorder=0)
        ax.axhline(50.0, color=TERRA, linestyle="--", linewidth=0.95, zorder=2)

        steps = np.arange(1, len(r["step_forces"]) + 1)
        forces = np.maximum(np.asarray(r["step_forces"], dtype=float), 0.018)

        if ci == 0:
            ax.plot(steps, forces, color=TERRA, lw=1.35, zorder=4)
            ax.fill_between(
                steps, 50.0, forces, where=(forces > 50.0),
                facecolor=TERRA, alpha=0.22, interpolate=True, zorder=3,
            )
            ax.text(
                4.5, 225.0,
                "52.7% underflow\n1,673 N·steps excess",
                fontsize=6.5, color=TERRA, fontweight="bold", va="center",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=TERRA_SOFT, lw=0.6, alpha=0.92),
                zorder=6,
            )
        elif ci == 1:
            ax.plot(steps, forces, color=PLUM, lw=1.45, zorder=4)
            ax.axvspan(
                41.0, meta["xlim"][1],
                facecolor="#F3F4F6", edgecolor=PALE, hatch="///", alpha=0.82, zorder=1,
            )
            ax.axvline(41.0, color=PLUM, linestyle=":", linewidth=1.05, zorder=3)
            ax.text(
                61.5, 4.5,
                "Halted at $\\tau_i=41$\nUnobserved\n(censored $b_i=0$)",
                ha="center", va="center", fontsize=6.5, color=CHARCOAL, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=PALE, lw=0.65, alpha=0.95),
                zorder=6,
            )
            ax.text(
                3.0, 185.0,
                "0% underflow\n246 N spike",
                fontsize=6.5, color=PLUM, fontweight="bold", va="center",
                bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#C9BBE0", lw=0.6, alpha=0.92),
                zorder=6,
            )
        else:
            ax.plot(steps, forces, color=COBALT, lw=1.45, zorder=4)
            ax.fill_between(steps, 0.013, forces, facecolor=BLUE_FILL, alpha=0.60, zorder=2)
            ax.text(
                4.0, 225.0,
                "0% underflow · 6.1 N peak\nSafe task success",
                fontsize=6.5, color=COBALT, fontweight="bold", va="center",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=CALLOUT_EDGE, lw=0.6, alpha=0.92),
                zorder=6,
            )

        # Crisp non-overlapping step labels cleanly inside axes bounds
        label_offsets = {
            0: {1: (4, 7), 48: (0, 7), 89: (-7, 7), 121: (-13, -2), 141: (1, 7), 160: (-5, 7)},
            1: {1: (4, 7), 12: (0, 7), 22: (0, 7), 31: (-2, 7), 40: (-4, 17), 41: (-11, -2)},
            2: {1: (4, 7), 22: (0, 7), 43: (-7, 7), 53: (0, 8), 68: (0, 8), 80: (-5, 9)},
        }[ci]

        for fr in r["frames"]:
            st = fr["step"]
            val = max(fr["force_N"], 0.018)
            is_prim = st == meta["primary_step"]
            if ci == 2 and is_prim:
                ax.scatter(
                    [st], [val], marker="*", s=74, color=GOLD,
                    edgecolor=BLACK, linewidth=0.55, zorder=7,
                )
            else:
                mk_col = TERRA if (ci in (0, 1) and st in meta["highlight_steps"]) else meta["color"]
                ax.scatter(
                    [st], [val], marker="o", s=26 if is_prim else 16,
                    color=mk_col, edgecolor="white", linewidth=0.70, zorder=6,
                )
            dx, dy = label_offsets[st]
            arrow = dict(arrowstyle="-", color=MID, lw=0.55) if (ci == 1 and st == 40) else None
            ax.annotate(
                f"{st}",
                xy=(st, val), xytext=(dx, dy),
                textcoords="offset points", ha="center", va="bottom",
                fontsize=6.4, fontweight="bold" if is_prim else "normal",
                color=TERRA if (ci in (0, 1) and is_prim) else (COBALT if (ci == 2 and is_prim) else BLACK),
                arrowprops=arrow,
                zorder=7,
            )

        yticks = [0.1, 1.0, 10.0, 50.0, 500.0]
        ax.yaxis.set_major_locator(FixedLocator(yticks))
        ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
        if ci == 0:
            ax.yaxis.set_major_formatter(FixedFormatter(["0.1", "1", "10", "50", "500"]))
            ax.set_ylabel("Contact force (N, log)")
            for lbl in ax.get_yticklabels():
                if lbl.get_text() == "50":
                    lbl.set_color(TERRA)
                    lbl.set_fontweight("bold")
        else:
            ax.yaxis.set_major_formatter(FixedFormatter(["", "", "", "", ""]))

        ax.set_xticks(meta["xticks"])
        ax.set_xticklabels([])
        ax.tick_params(axis="x", length=0)
        ax.spines["bottom"].set_visible(False)

        # ---- Integrated Action-Buffer Timing Strip directly underneath ----
        ax_s.set_xlim(*meta["xlim"])
        ax_s.set_ylim(0, 1)
        ax_s.set_yticks([])
        for sp_name, sp in ax_s.spines.items():
            if sp_name == "bottom":
                sp.set_visible(True)
                sp.set_color(BLACK)
                sp.set_linewidth(0.78)
            else:
                sp.set_visible(False)

        cold = int(r["cold_delay"])
        und = np.asarray(r["step_is_underrun"], dtype=bool)
        for t in range(len(und)):
            x0 = t + 0.5
            c = SLATE if t < cold else (TERRA if und[t] else "#DCE3EC")
            ax_s.add_patch(plt.Rectangle((x0, 0.14), 1.02, 0.72, facecolor=c, edgecolor="none"))
        if ci == 1:
            ax_s.add_patch(
                plt.Rectangle(
                    (41.5, 0.14), meta["xlim"][1] - 41.5, 0.72,
                    facecolor="#F3F4F6", edgecolor=PALE, hatch="///", linewidth=0.4,
                )
            )
        ax_s.set_xticks(meta["xticks"])
        ax_s.set_xlabel("Control step", labelpad=2.4)

    # Shared compact legend under Middle Section
    mid_handles = [
        Line2D([], [], color=TERRA, ls="--", lw=1.0, label="Guard-3 limit (50 N)"),
        Patch(facecolor=SLATE, edgecolor="none", label="Initial delay"),
        Patch(facecolor=TERRA, edgecolor="none", label="Steady underflow"),
        Patch(facecolor="#DCE3EC", edgecolor="none", label="Action available"),
        Patch(facecolor="#F3F4F6", edgecolor=PALE, hatch="///", label="Post-halt censored"),
        Line2D([], [], marker="*", color="none", mfc=GOLD, mec=BLACK, mew=0.5, ms=7.0, label="Safe task success"),
    ]
    fig.legend(
        handles=mid_handles, loc="center", bbox_to_anchor=(0.525, 2.70 / HEIGHT),
        ncol=6, columnspacing=0.95, handletextpad=0.40, handlelength=1.45,
        fontsize=6.9, frameon=False,
    )

    # Subtle editorial divider between single-rollout evidence and 128-episode validation
    fig.add_artist(
        Line2D(
            [0.54 / WIDTH, 7.18 / WIDTH], [2.52 / HEIGHT, 2.52 / HEIGHT],
            transform=fig.transFigure, color=GRID, lw=0.90,
        )
    )
    fig.text(
        0.525, 2.43 / HEIGHT,
        "Population verification across the 128-episode frozen LIBERO ledger (4 tasks × 2 states × 16 configs)",
        ha="center", va="top", fontsize=7.4, color=BLACK, fontweight="bold",
    )

    # =======================================================================
    # BOTTOM SECTION: 3 Mutually Reinforcing Population Validation Panels
    # =======================================================================
    bot_y_in = 0.72
    bot_h_in = 1.32
    bot_spans = [
        (0.56, 2.48),   # (d): 1.92 in
        (2.94, 4.78),   # (e): 1.84 in
        (5.26, 7.18),   # (f): 1.92 in
    ]

    # ---------- (d) Orthogonal Failure Regimes (24 paired rollouts) ----------
    ax_d = fig.add_axes((bot_spans[0][0] / WIDTH, bot_y_in / HEIGHT,
                         (bot_spans[0][1] - bot_spans[0][0]) / WIDTH, bot_h_in / HEIGHT))
    style_axes(ax_d, grid="both", box=True)
    ax_d.set_title("(d) Distinct failure regimes", pad=5.5)
    ax_d.set_yscale("log")
    ax_d.set_xlim(-6.5, 62.5)
    ax_d.set_ylim(2.8, 760.0)

    ax_d.fill_between([-6.5, 10.0], 2.8, 50.0, facecolor=BLUE_TINT, alpha=0.75, zorder=0)
    ax_d.fill_between([-6.5, 10.0], 50.0, 760.0, facecolor=PLUM_TINT, alpha=0.75, zorder=0)
    ax_d.fill_between([10.0, 62.5], 2.8, 760.0, facecolor=RED_TINT, alpha=0.58, zorder=0)
    ax_d.axvline(10.0, color=SLATE, ls="--", lw=0.85, zorder=2)
    ax_d.axhline(50.0, color=TERRA, ls="--", lw=0.85, zorder=2)

    ax_d.text(12.2, 5.2, "Timing fail\n(8/8 default)", fontsize=6.2, color=TERRA, fontweight="bold", va="bottom")
    ax_d.text(12.2, 480.0, "Phys. + Timing", fontsize=6.0, color=TERRA, alpha=0.85, va="top")

    for cfg, mk, col, jx in (
        ((4, 10), "s", TERRA, 0.0),
        ((14, 7), "D", PLUM, -2.0),
        ((14, 2), "o", COBALT, 2.2),
    ):
        pts = quad_data[cfg]
        xs = np.array([p["u_pct"] for p in pts], dtype=float)
        ys = np.array([p["peak_f"] for p in pts], dtype=float)
        if cfg != (4, 10):
            zero_mask = xs < 0.5
            n_z = int(zero_mask.sum())
            offsets = np.linspace(-1.4, 1.4, n_z) if n_z > 1 else np.array([0.0])
            xs[zero_mask] = np.clip(xs[zero_mask] + jx + offsets, -4.4, 7.6)
        if cfg == (14, 2):
            succ_m = np.array([p["safe_succ"] for p in pts], dtype=bool)
            ax_d.scatter(
                xs[succ_m], ys[succ_m], marker="o", s=28,
                color=COBALT, edgecolor="white", linewidth=0.65, zorder=5,
            )
            ax_d.scatter(
                xs[~succ_m], ys[~succ_m], marker="o", s=26,
                facecolor="white", edgecolor=COBALT, linewidth=1.15, zorder=4,
            )
        else:
            ax_d.scatter(
                xs, ys, marker=mk, s=24, color=col,
                edgecolor="white", linewidth=0.55, zorder=4,
            )

    ax_d.set_xticks([0, 10, 30, 50])
    ax_d.set_xticklabels(["0%", "10%", "30%", "50%"])
    ax_d.yaxis.set_major_locator(FixedLocator([5, 15, 50, 150, 500]))
    ax_d.yaxis.set_major_formatter(FixedFormatter(["5", "15", "50", "150", "500"]))
    ax_d.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax_d.set_xlabel("Steady underflow (%)", labelpad=2.5)
    ax_d.set_ylabel("Peak force (N, log)")
    for lbl in ax_d.get_yticklabels():
        if lbl.get_text() == "50":
            lbl.set_color(TERRA)
            lbl.set_fontweight("bold")

    # ---------- (e) Right-Censoring Parity (28 force-triggered halts) ----------
    ax_e = fig.add_axes((bot_spans[1][0] / WIDTH, bot_y_in / HEIGHT,
                         (bot_spans[1][1] - bot_spans[1][0]) / WIDTH, bot_h_in / HEIGHT))
    style_axes(ax_e, grid="both", box=True)
    ax_e.set_title("(e) Right-censoring parity (28 halts)", pad=5.5)
    ax_e.set_xscale("log")
    ax_e.set_yscale("log")
    lim_lo, lim_hi = 44.0, 680.0
    ax_e.set_xlim(lim_lo, lim_hi)
    ax_e.set_ylim(lim_lo, lim_hi)

    diag = np.array([lim_lo, lim_hi])
    ax_e.fill_between(diag, lim_lo, diag, facecolor="#F3F4F6", alpha=0.90, zorder=0)
    ax_e.plot(diag, diag, color=SLATE, ls="--", lw=0.90, zorder=2)

    eq_pts = [h for h in force_halts if not h["higher"]]
    hi_pts = [h for h in force_halts if h["higher"]]

    ax_e.scatter(
        [h["f_trig"] for h in eq_pts],
        [h["f_full"] for h in eq_pts],
        s=22, color=SLATE, alpha=0.80, edgecolor="white", linewidth=0.55, zorder=4,
    )
    for h in hi_pts:
        ax_e.plot(
            [h["f_trig"], h["f_trig"]], [h["f_trig"], h["f_full"]],
            color=TERRA, lw=0.95, alpha=0.80, zorder=3,
        )
    ax_e.scatter(
        [h["f_trig"] for h in hi_pts],
        [h["f_full"] for h in hi_pts],
        s=28, color=TERRA, edgecolor="white", linewidth=0.60, zorder=5,
    )

    top_h = max(hi_pts, key=lambda h: h["f_full"] - h["f_trig"])
    ax_e.annotate(
        f"+{top_h['f_full'] - top_h['f_trig']:.0f} N",
        xy=(top_h["f_trig"], top_h["f_full"]),
        xytext=(-24, 3), textcoords="offset points",
        fontsize=6.4, fontweight="bold", color=TERRA,
        arrowprops=dict(arrowstyle="-", color=TERRA, lw=0.65),
        zorder=6,
    )

    ax_e.text(
        0.95, 0.08,
        "9/28 exceed $F_{\\tau}$\n$F_{\\tau}\\in[53, 428]$ N $\\Rightarrow b_i=0$",
        transform=ax_e.transAxes, ha="right", va="bottom",
        fontsize=6.2, color=COBALT,
        bbox=dict(boxstyle="round,pad=0.26", fc=CALLOUT_FILL, ec=CALLOUT_EDGE, lw=0.65),
        zorder=6,
    )

    pticks = [50, 100, 200, 400]
    for axis in (ax_e.xaxis, ax_e.yaxis):
        axis.set_major_locator(FixedLocator(pticks))
        axis.set_major_formatter(FixedFormatter(["50", "100", "200", "400"]))
        axis.set_minor_locator(mpl.ticker.NullLocator())
    ax_e.set_xlabel(r"Force at Guard-3 halt $F_{\tau}$ (N)", labelpad=2.5)
    ax_e.set_ylabel(r"Full-horizon $F_{\max}$ (N)")

    # ---------- (f) Counterfactual Guard-3 Excess Damage Reduction ----------
    ax_f = fig.add_axes((bot_spans[2][0] / WIDTH, bot_y_in / HEIGHT,
                         (bot_spans[2][1] - bot_spans[2][0]) / WIDTH, bot_h_in / HEIGHT))
    style_axes(ax_f, grid="y", box=False)
    ax_f.set_title("(f) Counterfactual Guard-3 savings", pad=5.5)

    groups = ["(4,10)", "(14,7)", "(14,2)", "All 128"]
    raw_vals = [
        dmg_summary[(4, 10)][0],
        dmg_summary[(14, 7)][0],
        dmg_summary[(14, 2)][0],
        dmg_summary["all"][0],
    ]
    g3_vals = [
        dmg_summary[(4, 10)][1],
        dmg_summary[(14, 7)][1],
        dmg_summary[(14, 2)][1],
        dmg_summary["all"][1],
    ]

    x_pos = np.arange(len(groups))
    bw = 0.25
    dx = 0.16
    plt.rcParams["hatch.linewidth"] = 0.55
    bars_raw = ax_f.bar(
        x_pos - dx, raw_vals, width=bw,
        facecolor="#F8D8D0", edgecolor=TERRA, linewidth=0.80, hatch="xxxx", zorder=3,
    )
    bars_g3 = ax_f.bar(
        x_pos + dx, g3_vals, width=bw,
        facecolor=COBALT, edgecolor="#0F3D6B", linewidth=0.80, zorder=3,
    )

    ax_f.set_ylim(0, 1250)
    ax_f.set_yticks([0, 300, 600, 900])
    ax_f.set_xticks(x_pos)
    ax_f.set_xticklabels(groups)
    ax_f.set_xlabel("Configuration / replay set", labelpad=2.5)
    ax_f.set_ylabel("Excess force (N·steps)")

    for bar, v in zip(bars_raw, raw_vals):
        ax_f.text(
            bar.get_x() + bar.get_width() / 2, v + 22,
            f"{v:.0f}", ha="center", va="bottom", fontsize=6.4, color=BLACK,
        )
    for bar, v in zip(bars_g3, g3_vals):
        ax_f.text(
            bar.get_x() + bar.get_width() / 2, v + 22,
            f"{v:.0f}", ha="center", va="bottom", fontsize=6.4, color=COBALT, fontweight="bold",
        )

    def bracket(idx, y_top, label, col=COBALT):
        x0, x1 = x_pos[idx] - dx, x_pos[idx] + dx
        ax_f.plot([x0, x0, x1, x1], [y_top - 32, y_top, y_top, y_top - 32], color=CHARCOAL, lw=0.72)
        ax_f.text(x_pos[idx], y_top + 20, label, ha="center", va="bottom",
                  fontsize=6.4, color=col, fontweight="bold")

    bracket(0, 1085, r"$-$100%", TERRA)
    bracket(1, 455, r"$-$79%", PLUM)
    bracket(3, 520, r"$-$91.9%$\downarrow$", COBALT)
    ax_f.text(
        x_pos[2], 170, "70× lower\nraw dmg",
        ha="center", va="bottom", fontsize=6.1, color=COBALT, fontweight="bold",
    )

    # ---- Unified Bottom-Centered Legends with generous breathing room ----
    leg_y = 0.21 / HEIGHT
    leg_d = [
        Line2D([], [], marker="s", color="none", mfc=TERRA, mec="white", ms=5.0, label="(4,10)"),
        Line2D([], [], marker="D", color="none", mfc=PLUM, mec="white", ms=4.8, label="(14,7)"),
        Line2D([], [], marker="o", color="none", mfc=COBALT, mec="white", ms=5.2, label="(14,2) succ."),
        Line2D([], [], marker="o", color="none", mfc="white", mec=COBALT, mew=1.0, ms=4.8, label="(14,2) other"),
    ]
    fig.legend(
        handles=leg_d, loc="center", bbox_to_anchor=(1.52 / WIDTH, leg_y),
        ncol=2, columnspacing=0.70, handletextpad=0.25, labelspacing=0.24,
        fontsize=6.6, frameon=False,
    )

    leg_e = [
        Line2D([], [], marker="o", color="none", mfc=TERRA, mec="white", ms=5.2, label=r"$F_{\max}>F_{\tau}$ (9)"),
        Line2D([], [], marker="o", color="none", mfc=SLATE, mec="white", ms=5.0, label=r"$F_{\max}=F_{\tau}$ (19)"),
    ]
    fig.legend(
        handles=leg_e, loc="center", bbox_to_anchor=(3.86 / WIDTH, leg_y),
        ncol=2, columnspacing=0.75, handletextpad=0.25,
        fontsize=6.6, frameon=False,
    )

    leg_f = [
        Patch(facecolor="#F8D8D0", edgecolor=TERRA, lw=0.75, hatch="xxxx", label="Unguarded full-horizon"),
        Patch(facecolor=COBALT, edgecolor="#0F3D6B", lw=0.75, label="Guard-3 early abort"),
    ]
    fig.legend(
        handles=leg_f, loc="center", bbox_to_anchor=(6.22 / WIDTH, leg_y),
        ncol=1, handletextpad=0.40, labelspacing=0.24,
        fontsize=6.6, frameon=False,
    )

    # Save PDF and PNG
    OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_out = OUT_FIG_DIR / "fig8_sim_evidence.pdf"
    png_out = OUT_FIG_DIR / "fig8_sim_evidence.png"
    fig.savefig(pdf_out, format="pdf", dpi=DPI)
    fig.savefig(png_out, format="png", dpi=DPI)
    plt.close(fig)
    print(f"Saved {pdf_out} and {png_out} ({WIDTH} x {HEIGHT} in @ {DPI} DPI)")


if __name__ == "__main__":
    draw_figure()
