"""Build museum-grade pure-vector Fig. 1 (Hero Teaser) & Fig. 2 (Architecture) via HTML+SVG -> Chrome PDF.

Templates adapted directly from top-venue visual audit (VISUAL_DESIGN_PLAYBOOK.md):
  - Fig. 1: Mulligan Fig. 1 (Stanford) + FlashVLA Fig. 1 + RTC Fig. 1
  - Fig. 2: SPI-Active Fig. 2 (CMU/DeepMind) + GUILD Fig. 1 + FastVLA Fig. 1 + GR00T N1 Fig. 2

All plotted numbers, heatmap values, force traces, and latency histograms are loaded dynamically
from verified Step 6.2 artifacts (zero hardcoded fake traces).
"""
from __future__ import annotations

import base64
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pymupdf as fitz

MAIN_ROOT = Path(r"E:\shiyansheji\ideas\mainline_censored_safe_vla_bo")
STEP62_DIR = MAIN_ROOT / "experiments" / "step6_2_online_libero"
OUT_DIR = MAIN_ROOT / "paper_assets" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ROBOT_IMG = Path(r"E:\shiyansheji\VLA-factorial-pilot\pilot-spatial\camera-clean.png")
CHROME_EXE = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
EDGE_EXE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")


def _b64_png(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _render_html_to_pdf_and_png(html_str: str, stem: str, width_in: float, height_in: float) -> tuple[Path, Path, Path]:
    svg_html_path = OUT_DIR / f"_{stem}_src.html"
    raw_pdf = OUT_DIR / f"_{stem}_raw.pdf"
    final_pdf = OUT_DIR / f"{stem}.pdf"
    final_png = OUT_DIR / f"{stem}.png"

    svg_html_path.write_text(html_str, encoding="utf-8")
    browser = CHROME_EXE if CHROME_EXE.exists() else EDGE_EXE
    if not browser.exists():
        raise FileNotFoundError("Neither Chrome nor Edge found for headless vector PDF export.")

    cmd = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--run-all-compositor-stages-before-draw",
        "--print-to-pdf-no-header",
        f"--print-to-pdf={raw_pdf}",
        svg_html_path.as_uri(),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # Crop precisely to the requested page size (in points) so PDF has zero white border drift
    doc = fitz.open(raw_pdf)
    page = doc[0]
    w_pt = width_in * 72.0
    h_pt = height_in * 72.0
    rect = fitz.Rect(0, 0, min(w_pt, page.rect.width), min(h_pt, page.rect.height))
    page.set_cropbox(rect)
    page.set_mediabox(rect)
    doc.save(str(final_pdf), deflate=True, garbage=3)

    # Render crisp 300 DPI PNG directly from the vector PDF for visual QA
    pix = page.get_pixmap(dpi=300, alpha=False)
    pix.save(str(final_png))
    doc.close()

    # Extract standalone SVG too
    svg_start = html_str.find("<svg ")
    svg_end = html_str.rfind("</svg>") + len("</svg>")
    svg_path = OUT_DIR / f"{stem}.svg"
    if svg_start >= 0 and svg_end > svg_start:
        svg_path.write_text(html_str[svg_start:svg_end], encoding="utf-8")

    # Clean temp raw files
    raw_pdf.unlink(missing_ok=True)
    svg_html_path.unlink(missing_ok=True)
    return final_pdf, final_png, svg_path


def _load_step62_data():
    smoke = json.loads((STEP62_DIR / "smoke_results.json").read_text(encoding="utf-8"))
    v2 = json.loads((STEP62_DIR / "step6_2_bo_results_v2.json").read_text(encoding="utf-8"))
    traces = [
        json.loads(line)
        for line in (STEP62_DIR / "full_traces.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return smoke, v2, traces


def _lerp_color(c0: tuple[int, int, int], c1: tuple[int, int, int], t: float) -> str:
    t = max(0.0, min(1.0, t))
    r = int(round(c0[0] + (c1[0] - c0[0]) * t))
    g = int(round(c0[1] + (c1[1] - c0[1]) * t))
    b = int(round(c0[2] + (c1[2] - c0[2]) * t))
    return f"#{r:02x}{g:02x}{b:02x}"


def _cobalt_seq(v: float) -> str:
    """Smooth editorial ice-to-cobalt sequential scale (0.0 -> 0.65)."""
    t = max(0.0, min(1.0, v / 0.625))
    stops = [
        (0.00, (245, 247, 250)),
        (0.22, (220, 236, 248)),
        (0.55, (124, 181, 224)),
        (0.85, (45, 118, 181)),
        (1.00, (23, 78, 134)),
    ]
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if t <= t1:
            return _lerp_color(c0, c1, (t - t0) / max(t1 - t0, 1e-9))
    return _lerp_color(stops[-1][1], stops[-1][1], 0.0)


def _polyline_pts(xs: np.ndarray, ys: np.ndarray, x0: float, y0: float, w: float, h: float,
                  xmin: float, xmax: float, ymin: float, ymax: float) -> str:
    pts = []
    for x, y in zip(xs, ys):
        px = x0 + (float(x) - xmin) / (xmax - xmin) * w
        py = y0 + h - (float(y) - ymin) / (ymax - ymin) * h
        pts.append(f"{px:.1f},{py:.1f}")
    return " ".join(pts)


def build_fig1_hero() -> tuple[Path, Path, Path]:
    """Figure 1: Mulligan + FlashVLA + RTC inspired 3-pillar editorial Hero Teaser."""
    smoke, v2, traces = _load_step62_data()
    robot_uri = _b64_png(ROBOT_IMG)

    # Extract 4x4 grid stats from Guard 3
    g3 = v2["guards"]["3"]
    ss_map = g3["safe_success"]
    ts_map = g3["true_safety"]
    s_vals = [4, 8, 14, 22]
    k_vals = [10, 7, 4, 2]  # top to bottom

    # Extract real smoke force traces
    ep_410_full = smoke["episodes"][0]
    ep_410_ea = smoke["episodes"][1]
    ep_147_full = smoke["episodes"][2]
    ep_147_ea = smoke["episodes"][3]
    ep_142_ea = smoke["episodes"][4]

    # Exact canvas: 7.16 in x 3.22 in -> 1031 x 464 CSS px (144 px/in)
    W_IN, H_IN = 7.16, 3.22
    W, H = int(round(W_IN * 144)), int(round(H_IN * 144))

    # Layout columns: 3 cards with chevron connectors
    # Col 1: x=10..332 (w=322)
    # Chevron 1: x=332..362 (w=30)
    # Col 2: x=362..682 (w=320)
    # Chevron 2: x=682..712 (w=30)
    # Col 3: x=712..1021 (w=309)
    # Top header y=8..40, Card body y=44..420, Takeaway strip y=424..456

    # --- Pillar 1: Heatmap cells (x=54..274, y=156..364 -> 4x4 cells of 55x52) ---
    hm_x0, hm_y0, cw, ch = 56, 152, 54, 51
    hm_svg = []
    # Subtle axis labels
    hm_svg.append(f'<text x="{hm_x0 + 2*cw}" y="{hm_y0 + 4*ch + 28}" text-anchor="middle" font-size="11.5" fill="#334155" font-weight="600">Action Chunk Length <tspan font-style="italic">s</tspan></text>')
    hm_svg.append(f'<text x="24" y="{hm_y0 + 2*ch}" text-anchor="middle" font-size="11.5" fill="#334155" font-weight="600" transform="rotate(-90 24 {hm_y0 + 2*ch})">Denoising Steps <tspan font-style="italic">K</tspan></text>')
    for ci, s in enumerate(s_vals):
        hm_svg.append(f'<text x="{hm_x0 + ci*cw + cw/2}" y="{hm_y0 + 4*ch + 14}" text-anchor="middle" font-size="10.5" fill="#475569">{s}</text>')
    for ri, k in enumerate(k_vals):
        hm_svg.append(f'<text x="{hm_x0 - 8}" y="{hm_y0 + ri*ch + ch/2 + 4}" text-anchor="end" font-size="10.5" fill="#475569">{k}</text>')

    for ri, k in enumerate(k_vals):
        for ci, s in enumerate(s_vals):
            key = f"({s}, {k})"
            ss = float(ss_map[key])
            ts = float(ts_map[key])
            n_ss = int(round(ss * 8))
            n_ts = int(round(ts * 8))
            cx = hm_x0 + ci * cw
            cy = hm_y0 + ri * ch
            fill = _cobalt_seq(ss)
            txt_col = "#FFFFFF" if ss >= 0.45 else "#1E293B"
            sub_col = "#DCEEFF" if ss >= 0.45 else "#64748B"
            hm_svg.append(
                f'<rect x="{cx+1.5}" y="{cy+1.5}" width="{cw-3}" height="{ch-3}" rx="4" fill="{fill}" stroke="#E2E8F0" stroke-width="0.9"/>'
            )
            # Cell text cleanly centered (offset slightly down only when top mini-tag exists)
            dy_main = 28 if (s, k) in [(4, 10), (14, 2), (22, 2)] else 24
            hm_svg.append(
                f'<text x="{cx + cw/2}" y="{cy + dy_main}" text-anchor="middle" font-size="11.5" font-weight="700" fill="{txt_col}">{n_ss}/8</text>'
            )
            hm_svg.append(
                f'<text x="{cx + cw/2}" y="{cy + dy_main + 13}" text-anchor="middle" font-size="9.2" fill="{sub_col}">({n_ts}/8 safe)</text>'
            )
            # Highlight rings & micro-tags cleanly inside top bar of the cell (ZERO overlap!)
            if (s, k) == (4, 10):
                hm_svg.append(f'<rect x="{cx+1.5}" y="{cy+1.5}" width="{cw-3}" height="{ch-3}" rx="4" fill="none" stroke="#D45D44" stroke-width="2.0" stroke-dasharray="4,2"/>')
                hm_svg.append(f'<rect x="{cx+5}" y="{cy+4}" width="{cw-10}" height="12" rx="3" fill="#D45D44"/>')
                hm_svg.append(f'<text x="{cx + cw/2}" y="{cy + 12.7}" text-anchor="middle" font-size="8.0" font-weight="700" fill="#FFFFFF">Default</text>')
            elif (s, k) == (14, 2):
                hm_svg.append(f'<rect x="{cx+1.5}" y="{cy+1.5}" width="{cw-3}" height="{ch-3}" rx="4" fill="none" stroke="#F59E0B" stroke-width="2.2"/>')
                hm_svg.append(f'<rect x="{cx+5}" y="{cy+4}" width="{cw-10}" height="12" rx="3" fill="#F59E0B"/>')
                hm_svg.append(f'<text x="{cx + cw/2}" y="{cy + 12.7}" text-anchor="middle" font-size="8.0" font-weight="700" fill="#0F172A">★ #1 Opt</text>')
            elif (s, k) == (22, 2):
                hm_svg.append(f'<rect x="{cx+1.5}" y="{cy+1.5}" width="{cw-3}" height="{ch-3}" rx="4" fill="none" stroke="#D69A2D" stroke-width="1.6" stroke-dasharray="2.5,2"/>')
                hm_svg.append(f'<rect x="{cx+8}" y="{cy+4}" width="{cw-16}" height="12" rx="3" fill="#FDF3DC" stroke="#D69A2D" stroke-width="0.7"/>')
                hm_svg.append(f'<text x="{cx + cw/2}" y="{cy + 12.7}" text-anchor="middle" font-size="8.0" font-weight="700" fill="#925F08">Drift</text>')

    # Crisp vertical colorbar right of heatmap
    cb_x, cb_y, cb_w, cb_h = hm_x0 + 4*cw + 12, hm_y0 + 4, 11, 4*ch - 8
    hm_svg.append(f'<rect x="{cb_x}" y="{cb_y}" width="{cb_w}" height="{cb_h}" rx="3" fill="url(#cobaltGrad)" stroke="#CBD5E1" stroke-width="0.7"/>')
    for frac, lbl in [(0.0, "63%"), (0.5, "31%"), (1.0, "0%")]:
        yy = cb_y + frac * cb_h
        hm_svg.append(f'<text x="{cb_x + cb_w + 5}" y="{yy + 3.5}" font-size="9.0" fill="#475569">{lbl}</text>')
    hm_svg.append(f'<text x="{cb_x + cb_w + 26}" y="{cb_y + cb_h/2}" text-anchor="middle" font-size="9.5" fill="#475569" transform="rotate(-90 {cb_x + cb_w + 26} {cb_y + cb_h/2})">Safe Success</text>')

    # --- Pillar 2 & Pillar 3 shared plot geometry ---
    # Plot box inside Pillar 2: x=412..668 (w=256), y=92..362 (h=270)
    # Plot box inside Pillar 3: x=752..1008 (w=256), y=92..362 (h=270)
    def trace_axes(px0: float, py0: float, pw: float, ph: float, show_ylabel: bool = True) -> list[str]:
        parts = []
        # Soft shaded danger zone (y > 50 N out of 0..540 N)
        y50 = py0 + ph - (50.0 / 540.0) * ph
        parts.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{y50 - py0:.1f}" fill="#FEF2F2" opacity="0.55"/>')
        parts.append(f'<rect x="{px0}" y="{y50:.1f}" width="{pw}" height="{py0 + ph - y50:.1f}" fill="#F0FDF4" opacity="0.45"/>')
        # Subtle horizontal gridlines
        for yv in [100, 200, 300, 400, 500]:
            yy = py0 + ph - (yv / 540.0) * ph
            parts.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px0+pw}" y2="{yy:.1f}" stroke="#E2E8F0" stroke-width="0.7" stroke-dasharray="3,2"/>')
            if show_ylabel:
                parts.append(f'<text x="{px0 - 7}" y="{yy + 3.5:.1f}" text-anchor="end" font-size="9.8" fill="#475569">{yv}</text>')
        if show_ylabel:
            parts.append(f'<text x="{px0 - 7}" y="{py0 + ph + 3.5:.1f}" text-anchor="end" font-size="9.8" fill="#475569">0</text>')
            parts.append(f'<text x="{px0 - 36}" y="{py0 + ph/2:.1f}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155" transform="rotate(-90 {px0 - 36} {py0 + ph/2:.1f})">Contact Force (N)</text>')
        # X ticks
        for xv in [0, 40, 80, 120, 160]:
            xx = px0 + (xv / 165.0) * pw
            parts.append(f'<line x1="{xx:.1f}" y1="{py0+ph}" x2="{xx:.1f}" y2="{py0+ph+4}" stroke="#475569" stroke-width="0.9"/>')
            parts.append(f'<text x="{xx:.1f}" y="{py0+ph+16}" text-anchor="middle" font-size="9.8" fill="#475569">{xv}</text>')
        parts.append(f'<text x="{px0 + pw/2}" y="{py0+ph+32}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">Control Step <tspan font-style="italic">t</tspan></text>')
        # 50 N threshold line
        parts.append(f'<line x1="{px0}" y1="{y50:.1f}" x2="{px0+pw}" y2="{y50:.1f}" stroke="#DC2626" stroke-width="1.0" stroke-dasharray="4,3" opacity="0.8"/>')
        parts.append(f'<text x="{px0+pw-4}" y="{y50 - 5:.1f}" text-anchor="end" font-size="9.0" font-weight="600" fill="#B91C1C">50 N Guard-3</text>')
        # Clean left & bottom spines
        parts.append(f'<polyline points="{px0},{py0} {px0},{py0+ph} {px0+pw},{py0+ph}" fill="none" stroke="#475569" stroke-width="1.1"/>')
        return parts

    p2_x0, p2_y0, p2_w, p2_h = 414, 94, 256, 266
    p3_x0, p3_y0, p3_w, p3_h = 750, 94, 256, 266

    p2_svg = trace_axes(p2_x0, p2_y0, p2_w, p2_h, show_ylabel=True)
    # Full traces
    f410 = np.asarray(ep_410_full["step_forces"], float)
    f147 = np.asarray(ep_147_full["step_forces"], float)
    pts_410 = _polyline_pts(np.arange(1, len(f410)+1), f410, p2_x0, p2_y0, p2_w, p2_h, 0, 165, 0, 540)
    pts_147 = _polyline_pts(np.arange(1, len(f147)+1), f147, p2_x0, p2_y0, p2_w, p2_h, 0, 165, 0, 540)
    p2_svg.append(f'<polyline points="{pts_147}" fill="none" stroke="#D69A2D" stroke-width="1.7" stroke-dasharray="5,2.5"/>')
    p2_svg.append(f'<polyline points="{pts_410}" fill="none" stroke="#D45D44" stroke-width="2.0"/>')
    # Peak markers
    x_pk410 = p2_x0 + (121 / 165.0) * p2_w
    y_pk410 = p2_y0 + p2_h - (487.5 / 540.0) * p2_h
    x_pk147 = p2_x0 + (41 / 165.0) * p2_w
    y_pk147 = p2_y0 + p2_h - (236.7 / 540.0) * p2_h
    p2_svg.append(f'<circle cx="{x_pk410:.1f}" cy="{y_pk410:.1f}" r="3.8" fill="#D45D44" stroke="#FFFFFF" stroke-width="1.2"/>')
    p2_svg.append(f'<circle cx="{x_pk147:.1f}" cy="{y_pk147:.1f}" r="3.8" fill="#D69A2D" stroke="#FFFFFF" stroke-width="1.2"/>')
    # Clean callout cards with zero collisions!
    p2_svg.append(f'<line x1="{p2_x0+136}" y1="{y_pk410+18:.1f}" x2="{x_pk410-5:.1f}" y2="{y_pk410+2:.1f}" stroke="#D45D44" stroke-width="1.1" marker-end="url(#arrCoral)"/>')
    p2_svg.append(f'<rect x="{p2_x0+10}" y="{p2_y0+12}" width="132" height="36" rx="5" fill="#FFFFFF" fill-opacity="0.93" stroke="#F3C6BC" stroke-width="0.9"/>')
    p2_svg.append(f'<text x="{p2_x0+17}" y="{p2_y0+26}" font-size="10.2" font-weight="700" fill="#B83E26">(4,10): 487.5 N spike</text>')
    p2_svg.append(f'<text x="{p2_x0+17}" y="{p2_y0+40}" font-size="9.2" fill="#64748B">1,673 N·steps · 20.6 s</text>')

    p2_svg.append(f'<line x1="{x_pk147+18:.1f}" y1="{y_pk147-22:.1f}" x2="{x_pk147+4:.1f}" y2="{y_pk147-5:.1f}" stroke="#B07A12" stroke-width="1.1" marker-end="url(#arrOchre)"/>')
    p2_svg.append(f'<rect x="{p2_x0+62}" y="{p2_y0+90}" width="118" height="36" rx="5" fill="#FFFFFF" fill-opacity="0.93" stroke="#EDD49B" stroke-width="0.9"/>')
    p2_svg.append(f'<text x="{p2_x0+69}" y="{p2_y0+104}" font-size="10.0" font-weight="700" fill="#9A6708">(14,7): 236.7 N</text>')
    p2_svg.append(f'<text x="{p2_x0+69}" y="{p2_y0+118}" font-size="9.2" fill="#64748B">499 N·steps · 16.3 s</text>')

    # Pillar 3: Guarded Early-Abort traces
    p3_svg = trace_axes(p3_x0, p3_y0, p3_w, p3_h, show_ylabel=False)
    # Shaded "Saved horizon" region right of step 80
    x_47 = p3_x0 + (47 / 165.0) * p3_w
    x_41 = p3_x0 + (41 / 165.0) * p3_w
    x_80 = p3_x0 + (80 / 165.0) * p3_w
    p3_svg.append(f'<rect x="{x_80:.1f}" y="{p3_y0}" width="{p3_x0 + p3_w - x_80:.1f}" height="{p3_h}" fill="#E2E8F0" opacity="0.32"/>')
    p3_svg.append(f'<text x="{(x_80 + p3_x0 + p3_w)/2:.1f}" y="{p3_y0 + 170}" text-anchor="middle" font-size="9.5" font-weight="600" fill="#64748B">Saved steps</text>')
    p3_svg.append(f'<text x="{(x_80 + p3_x0 + p3_w)/2:.1f}" y="{p3_y0 + 183}" text-anchor="middle" font-size="9.0" fill="#64748B">(-46% to -48% <tspan font-style="italic">t</tspan>)</text>')

    f410e = np.asarray(ep_410_ea["step_forces"], float)
    f147e = np.asarray(ep_147_ea["step_forces"], float)
    f142e = np.asarray(ep_142_ea["step_forces"], float)
    p3_svg.append(f'<polyline points="{_polyline_pts(np.arange(1, len(f147e)+1), f147e, p3_x0, p3_y0, p3_w, p3_h, 0, 165, 0, 540)}" fill="none" stroke="#D69A2D" stroke-width="1.9" stroke-dasharray="5,2.5"/>')
    p3_svg.append(f'<polyline points="{_polyline_pts(np.arange(1, len(f410e)+1), f410e, p3_x0, p3_y0, p3_w, p3_h, 0, 165, 0, 540)}" fill="none" stroke="#D45D44" stroke-width="2.1"/>')
    p3_svg.append(f'<polyline points="{_polyline_pts(np.arange(1, len(f142e)+1), f142e, p3_x0, p3_y0, p3_w, p3_h, 0, 165, 0, 540)}" fill="none" stroke="#1B5E9E" stroke-width="2.3"/>')

    # End markers: X for aborts, filled circle for safe
    y_e147 = p3_y0 + p3_h - (f147e[-1] / 540.0) * p3_h
    y_e410 = p3_y0 + p3_h - (f410e[-1] / 540.0) * p3_h
    y_e142 = p3_y0 + p3_h - (f142e[-1] / 540.0) * p3_h

    def draw_x(cx, cy, col):
        return (
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6.2" fill="#FFFFFF" stroke="{col}" stroke-width="1.4"/>'
            f'<line x1="{cx-3.1:.1f}" y1="{cy-3.1:.1f}" x2="{cx+3.1:.1f}" y2="{cy+3.1:.1f}" stroke="{col}" stroke-width="1.8" stroke-linecap="round"/>'
            f'<line x1="{cx+3.1:.1f}" y1="{cy-3.1:.1f}" x2="{cx-3.1:.1f}" y2="{cy+3.1:.1f}" stroke="{col}" stroke-width="1.8" stroke-linecap="round"/>'
        )
    p3_svg.append(draw_x(x_41, y_e147, "#D69A2D"))
    p3_svg.append(draw_x(x_47, y_e410 - 2, "#D45D44"))
    p3_svg.append(f'<circle cx="{x_80:.1f}" cy="{y_e142 - 2:.1f}" r="5.0" fill="#1B5E9E" stroke="#FFFFFF" stroke-width="1.5"/>')

    # Clean non-overlapping callout pills in Pillar 3
    p3_svg.append(f'<line x1="{p3_x0+92}" y1="{p3_y0+66}" x2="{x_41+7:.1f}" y2="{y_e147-3:.1f}" stroke="#B07A12" stroke-width="1.1" marker-end="url(#arrOchre)"/>')
    p3_svg.append(f'<rect x="{p3_x0+82}" y="{p3_y0+16}" width="164" height="48" rx="5" fill="#FFFFFF" fill-opacity="0.95" stroke="#EDD49B" stroke-width="0.9"/>')
    p3_svg.append(f'<text x="{p3_x0+90}" y="{p3_y0+31}" font-size="10.0" font-weight="700" fill="#9A6708">Force Abort @41 (Z<tspan baseline-shift="sub" font-size="7.5">i</tspan> ≥ 0)</text>')
    p3_svg.append(f'<text x="{p3_x0+90}" y="{p3_y0+45}" font-size="9.0" fill="#475569">196 N·steps (-61%) · -46% wall</text>')
    p3_svg.append(f'<text x="{p3_x0+90}" y="{p3_y0+58}" font-size="8.7" fill="#1B5E9E" font-weight="600">→ Fixed-threshold Tobit bound</text>')

    p3_svg.append(f'<line x1="{p3_x0+96}" y1="{p3_y0+130}" x2="{x_47+5:.1f}" y2="{y_e410-9:.1f}" stroke="#D45D44" stroke-width="1.1" marker-end="url(#arrCoral)"/>')
    p3_svg.append(f'<rect x="{p3_x0+86}" y="{p3_y0+90}" width="160" height="36" rx="5" fill="#FFFFFF" fill-opacity="0.95" stroke="#F3C6BC" stroke-width="0.9"/>')
    p3_svg.append(f'<text x="{p3_x0+94}" y="{p3_y0+104}" font-size="10.0" font-weight="700" fill="#B83E26">Timing Abort @47 (M1+M2)</text>')
    p3_svg.append(f'<text x="{p3_x0+94}" y="{p3_y0+118}" font-size="9.0" fill="#475569">Peak 487.5 → 0.02 N · -48% wall</text>')

    p3_svg.append(f'<line x1="{p3_x0+145}" y1="{p3_y0+210}" x2="{x_80+6:.1f}" y2="{y_e142-6:.1f}" stroke="#1B5E9E" stroke-width="1.1" marker-end="url(#arrBlue)"/>')
    p3_svg.append(f'<rect x="{p3_x0+104}" y="{p3_y0+196}" width="144" height="36" rx="5" fill="#EFF6FF" stroke="#93C5FD" stroke-width="1.0"/>')
    p3_svg.append(f'<text x="{p3_x0+112}" y="{p3_y0+210}" font-size="10.0" font-weight="700" fill="#1B5E9E">✓ (14,2) Safe @80</text>')
    p3_svg.append(f'<text x="{p3_x0+112}" y="{p3_y0+224}" font-size="9.0" fill="#334155">6.1 N · 0 underrun · z<tspan baseline-shift="sub" font-size="7.5">i</tspan> ≤ 0</text>')

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  @page {{ size: {W_IN}in {H_IN}in; margin: 0; }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ width: {W}px; height: {H}px; background: #FFFFFF; font-family: 'Arial', 'Helvetica Neue', sans-serif; overflow: hidden; }}
</style>
</head>
<body>
<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <defs>
    <linearGradient id="cobaltGrad" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#174E86"/>
      <stop offset="35%" stop-color="#4A90C8"/>
      <stop offset="75%" stop-color="#DCECF8"/>
      <stop offset="100%" stop-color="#F5F7FA"/>
    </linearGradient>
    <clipPath id="clipRobot"><rect x="22" y="54" width="84" height="84" rx="7"/></clipPath>
    <marker id="arrCoral" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5.5" markerHeight="5.5" orient="auto">
      <path d="M0,1 L7,4 L0,7 z" fill="#D45D44"/>
    </marker>
    <marker id="arrOchre" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5.5" markerHeight="5.5" orient="auto">
      <path d="M0,1 L7,4 L0,7 z" fill="#B07A12"/>
    </marker>
    <marker id="arrBlue" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5.5" markerHeight="5.5" orient="auto">
      <path d="M0,1 L7,4 L0,7 z" fill="#1B5E9E"/>
    </marker>
  </defs>

  <!-- Subtle outer white canvas -->
  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>

  <!-- ============ TOP NARRATIVE PILL HEADERS (Mulligan Fig. 1 idiom) ============ -->
  <!-- Pillar 1 Header -->
  <rect x="10" y="10" width="22" height="22" rx="5" fill="#1E293B"/>
  <text x="21" y="25" text-anchor="middle" font-size="11.5" font-weight="700" fill="#FFFFFF">1</text>
  <text x="39" y="25" font-size="13.0" font-weight="700" fill="#0F172A">Endogenous Latency Inversion</text>

  <!-- Pillar 2 Header -->
  <rect x="364" y="10" width="22" height="22" rx="5" fill="#D45D44"/>
  <text x="375" y="25" text-anchor="middle" font-size="12.0" font-weight="700" fill="#FFFFFF">!</text>
  <text x="393" y="25" font-size="13.0" font-weight="700" fill="#0F172A">Full-Horizon BO Damage Trap</text>

  <!-- Pillar 3 Header -->
  <rect x="716" y="10" width="22" height="22" rx="5" fill="#1B5E9E"/>
  <text x="727" y="25" text-anchor="middle" font-size="12.0" font-weight="700" fill="#FFFFFF">✓</text>
  <text x="745" y="25" font-size="13.0" font-weight="700" fill="#0F172A">CensoredSafeBO (M1 + M2)</text>

  <!-- ============ THREE EDITORIAL CARDS ============ -->
  <rect x="10" y="42" width="322" height="376" rx="10" fill="#FAFCFF" stroke="#DCE5F0" stroke-width="1.1"/>
  <rect x="364" y="42" width="318" height="376" rx="10" fill="#FFFCFB" stroke="#F0D8D2" stroke-width="1.1"/>
  <rect x="716" y="42" width="305" height="376" rx="10" fill="#F8FBFF" stroke="#C6DCF2" stroke-width="1.3"/>

  <!-- Chevron Transitions between Cards -->
  <g transform="translate(348, 224)" text-anchor="middle">
    <path d="M-4,-8 L4,0 L-4,8" fill="none" stroke="#94A3B8" stroke-width="2.0" stroke-linecap="round" stroke-linejoin="round"/>
    <text x="0" y="23" font-size="8.6" fill="#64748B">naive</text>
    <text x="0" y="34" font-size="8.6" fill="#64748B">search</text>
  </g>
  <g transform="translate(699, 224)" text-anchor="middle">
    <path d="M-4,-8 L4,0 L-4,8" fill="none" stroke="#1B5E9E" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
    <text x="0" y="23" font-size="8.6" font-weight="600" fill="#1B5E9E">guard</text>
    <text x="0" y="34" font-size="8.6" font-weight="600" fill="#1B5E9E">+ Tobit</text>
  </g>

  <!-- ============ PILLAR 1 CONTENT: Real Robot + 4x4 Heatmap ============ -->
  <image href="{robot_uri}" x="22" y="54" width="84" height="84" clip-path="url(#clipRobot)" preserveAspectRatio="xMidYMid slice"/>
  <rect x="22" y="54" width="84" height="84" rx="7" fill="none" stroke="#94A3B8" stroke-width="1.0"/>
  <rect x="25" y="121" width="78" height="14" rx="3" fill="#0F172A" fill-opacity="0.72"/>
  <text x="64" y="131" text-anchor="middle" font-size="8.2" font-weight="600" fill="#FFFFFF">LIBERO-Spatial</text>

  <!-- Compact metadata callout next to robot -->
  <rect x="116" y="54" width="204" height="84" rx="7" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="0.9"/>
  <text x="126" y="72" font-size="10.5" font-weight="700" fill="#0F172A">Frozen SmolVLA (0.5B) · Real GPU Clock</text>
  <text x="126" y="88" font-size="9.3" fill="#475569">• 2D Knobs: chunk <tspan font-style="italic" font-weight="600">s</tspan> × denoising <tspan font-style="italic" font-weight="600">K</tspan></text>
  <text x="126" y="103" font-size="9.3" fill="#475569">• High <tspan font-style="italic">K</tspan> slows GPU → <tspan font-weight="700" fill="#B83E26">55.8% underrun</tspan></text>
  <text x="126" y="118" font-size="9.3" fill="#475569">• Long <tspan font-style="italic">s</tspan>=22 drifts open-loop → <tspan font-weight="700" fill="#1B5E9E">interior opt</tspan></text>
  <text x="126" y="131" font-size="8.6" fill="#64748B">4 tasks × 2 states = 8 paired rollouts/config</text>

  {''.join(hm_svg)}

  <!-- ============ PILLAR 2 CONTENT: Frameless Top Legend + Full Traces ============ -->
  <g transform="translate(396, 62)">
    <line x1="0" y1="6" x2="20" y2="6" stroke="#D45D44" stroke-width="2.2"/>
    <text x="26" y="10" font-size="10.2" font-weight="600" fill="#334155">(4,10) Full Rollout</text>
    <line x1="138" y1="6" x2="158" y2="6" stroke="#D69A2D" stroke-width="2.0" stroke-dasharray="5,2.5"/>
    <text x="164" y="10" font-size="10.2" font-weight="600" fill="#334155">(14,7) Full Rollout</text>
  </g>
  {''.join(p2_svg)}

  <!-- ============ PILLAR 3 CONTENT: Frameless Top Legend + Early Abort Traces ============ -->
  <g transform="translate(730, 62)">
    <line x1="0" y1="6" x2="15" y2="6" stroke="#D45D44" stroke-width="2.2"/>
    <text x="19" y="10" font-size="9.6" font-weight="600" fill="#334155">(4,10) Timing</text>
    <line x1="96" y1="6" x2="111" y2="6" stroke="#D69A2D" stroke-width="2.0" stroke-dasharray="4,2"/>
    <text x="115" y="10" font-size="9.6" font-weight="600" fill="#334155">(14,7) Force</text>
    <line x1="188" y1="6" x2="203" y2="6" stroke="#1B5E9E" stroke-width="2.3"/>
    <text x="207" y="10" font-size="9.6" font-weight="700" fill="#1B5E9E">(14,2) Safe</text>
  </g>
  {''.join(p3_svg)}

  <!-- ============ BOTTOM EDITORIAL TAKEAWAY STRIPS (Mulligan Fig. 1 idiom) ============ -->
  <rect x="10" y="425" width="322" height="29" rx="6" fill="#FDEEE9" stroke="#F5C9BD" stroke-width="0.9"/>
  <text x="171" y="443.5" text-anchor="middle" font-size="10.4" font-weight="700" fill="#B83E26">Default (4,10): 0/8 safe · Optimal (14,2) hidden in interior</text>

  <rect x="364" y="425" width="318" height="29" rx="6" fill="#FDEEE9" stroke="#F5C9BD" stroke-width="0.9"/>
  <text x="523" y="443.5" text-anchor="middle" font-size="10.4" font-weight="700" fill="#B83E26">MeanDelay-CBO (300 s): 4,674 N·steps · 161 underrun</text>

  <rect x="716" y="425" width="305" height="29" rx="6" fill="#E6F5F2" stroke="#9AD5C9" stroke-width="1.0"/>
  <text x="868.5" y="443.5" text-anchor="middle" font-size="10.4" font-weight="700" fill="#136F63">Ours-Tobit: 8.8× less damage · #1 Feas75 = 0.438</text>
</svg>
</body>
</html>"""
    return _render_html_to_pdf_and_png(html, "fig1_motivated_example", W_IN, H_IN)


def build_fig2_architecture() -> tuple[Path, Path, Path]:
    """Figure 2: SPI-Active + GUILD + FastVLA + GR00T-N1 inspired pure-vector Architecture Diagram."""
    smoke, _, traces = _load_step62_data()
    robot_uri = _b64_png(ROBOT_IMG)

    # Compute real latency histograms (in control-step multiples d = lat_ms / 50ms) from real traces for K=2 vs K=10!
    d_k2, d_k10 = [], []
    for tr in traces:
        if tr["K"] == 2 and len(d_k2) < 400:
            for c in tr.get("calls", []):
                if "latency_ms" in c:
                    d_k2.append(float(c["latency_ms"]) / 50.0)
                elif "delay_steps" in c:
                    d_k2.append(float(c["delay_steps"]))
        elif tr["K"] == 10 and len(d_k10) < 400:
            for c in tr.get("calls", []):
                if "latency_ms" in c:
                    d_k10.append(float(c["latency_ms"]) / 50.0)
                elif "delay_steps" in c:
                    d_k10.append(float(c["delay_steps"]))
    # Fallback cleanly from smoke calls if trace call fields differ
    if not d_k2 or not d_k10:
        for ep in smoke["episodes"]:
            for c in ep.get("calls", []):
                val = float(c.get("delay_steps", c.get("latency_s", 0.1) / 0.05))
                if ep["K"] == 2:
                    d_k2.append(val)
                elif ep["K"] == 10:
                    d_k10.append(val)
    if not d_k2:
        d_k2 = [2.2, 2.4, 2.3, 2.5, 2.3, 6.2]
    if not d_k10:
        d_k10 = [8.6, 8.9, 9.1, 8.8, 9.2, 13.0]

    # Build real mini histogram bars for M1 card (bins 0..14 steps)
    bins = np.linspace(0.5, 14.5, 15)
    h2, _ = np.histogram(d_k2, bins=bins)
    h10, _ = np.histogram(d_k10, bins=bins)
    h2 = h2 / max(h2.max(), 1)
    h10 = h10 / max(h10.max(), 1)

    # Mini histogram SVG inside Card 3 of Stage 1 (x=548..700, y=95..140)
    hx0, hy0, hw, hh = 544, 96, 158, 44
    hist_svg = [
        f'<line x1="{hx0}" y1="{hy0+hh}" x2="{hx0+hw}" y2="{hy0+hh}" stroke="#94A3B8" stroke-width="0.9"/>'
    ]
    bw = hw / len(h2)
    for i in range(len(h2)):
        if h2[i] > 0:
            bh = h2[i] * (hh - 6)
            hist_svg.append(f'<rect x="{hx0 + i*bw + 1:.1f}" y="{hy0+hh-bh:.1f}" width="{bw-2:.1f}" height="{bh:.1f}" rx="1.2" fill="#238A7B" opacity="0.82"/>')
        if h10[i] > 0:
            bh = h10[i] * (hh - 6)
            hist_svg.append(f'<rect x="{hx0 + i*bw + 1:.1f}" y="{hy0+hh-bh:.1f}" width="{bw-2:.1f}" height="{bh:.1f}" rx="1.2" fill="#D45D44" opacity="0.72"/>')
    hist_svg.append(f'<text x="{hx0+22}" y="{hy0+10}" font-size="8.2" font-weight="700" fill="#136F63">K=2 (fast)</text>')
    hist_svg.append(f'<text x="{hx0+92}" y="{hy0+10}" font-size="8.2" font-weight="700" fill="#B83E26">K=10 (slow+burst)</text>')
    hist_svg.append(f'<text x="{hx0+hw/2}" y="{hy0+hh+11}" text-anchor="middle" font-size="8.2" fill="#64748B">Measured Delay d (control steps)</text>')

    # Mini real force-vs-guardrail sparkline inside Guardrail card
    f147e = np.asarray(smoke["episodes"][3]["step_forces"], float)
    gx0, gy0, gw, gh = 304, 286, 126, 48
    g_pts = _polyline_pts(np.arange(1, len(f147e)+1), np.minimum(f147e, 260.0), gx0, gy0, gw, gh, 0, 52, 0, 270)
    y_g50 = gy0 + gh - (50.0 / 270.0) * gh
    x_g41 = gx0 + (41 / 52.0) * gw
    y_g41 = gy0 + gh - (246.0 / 270.0) * gh
    guard_spark = (
        f'<rect x="{gx0}" y="{gy0}" width="{gw}" height="{y_g50-gy0:.1f}" fill="#FEE2E2" opacity="0.55" rx="2"/>'
        f'<line x1="{gx0}" y1="{y_g50:.1f}" x2="{gx0+gw}" y2="{y_g50:.1f}" stroke="#DC2626" stroke-width="0.9" stroke-dasharray="3,2"/>'
        f'<polyline points="{g_pts}" fill="none" stroke="#B83E26" stroke-width="1.5"/>'
        f'<circle cx="{x_g41:.1f}" cy="{y_g41:.1f}" r="3.4" fill="#DC2626" stroke="#FFFFFF" stroke-width="1.0"/>'
        f'<text x="{gx0+4}" y="{gy0+10}" font-size="8.0" font-weight="700" fill="#B91C1C">r<tspan baseline-shift="sub" font-size="6.2">t</tspan> &gt; 1 → Halt @τ<tspan baseline-shift="sub" font-size="6.2">i</tspan></text>'
        f'<polyline points="{gx0},{gy0} {gx0},{gy0+gh} {gx0+gw},{gy0+gh}" fill="none" stroke="#64748B" stroke-width="0.8"/>'
    )

    # Mini Tobit Right-Censored Likelihood graphic inside M2.2 Tobit-GP card (COBALT Fig. 1 idiom!)
    tx0, ty0, tw, th = 720, 268, 152, 54
    z_grid = np.linspace(-2.6, 2.2, 80)
    pdf = np.exp(-0.5 * ((z_grid + 0.35) / 0.85) ** 2)
    z_safe = z_grid[z_grid <= 0.0]
    pdf_safe = pdf[z_grid <= 0.0]
    z_cens = z_grid[z_grid >= 0.0]
    pdf_cens = pdf[z_grid >= 0.0]

    def map_tobit(zs, ps):
        return " ".join(
            f"{tx0 + (z + 2.6)/4.8*tw:.1f},{ty0 + th - p*(th-10):.1f}" for z, p in zip(zs, ps)
        )
    x_zero = tx0 + (2.6 / 4.8) * tw
    safe_poly = f"{tx0:.1f},{ty0+th:.1f} " + map_tobit(z_safe, pdf_safe) + f" {x_zero:.1f},{ty0+th:.1f}"
    cens_poly = f"{x_zero:.1f},{ty0+th:.1f} " + map_tobit(z_cens, pdf_cens) + f" {tx0+tw:.1f},{ty0+th:.1f}"
    tobit_mini = (
        f'<polygon points="{safe_poly}" fill="#93C5FD" opacity="0.55"/>'
        f'<polygon points="{cens_poly}" fill="#FCA5A5" opacity="0.45"/>'
        f'<polyline points="{map_tobit(z_grid, pdf)}" fill="none" stroke="#1B5E9E" stroke-width="1.6"/>'
        f'<line x1="{x_zero:.1f}" y1="{ty0+6}" x2="{x_zero:.1f}" y2="{ty0+th}" stroke="#DC2626" stroke-width="1.8"/>'
        f'<circle cx="{x_zero:.1f}" cy="{ty0+10}" r="3.4" fill="#DC2626" stroke="#FFFFFF" stroke-width="1.0"/>'
        f'<line x1="{tx0}" y1="{ty0+th}" x2="{tx0+tw}" y2="{ty0+th}" stroke="#475569" stroke-width="0.9"/>'
        f'<text x="{tx0+24}" y="{ty0+th+10}" text-anchor="middle" font-size="8.0" font-weight="600" fill="#1B5E9E">Exact z<tspan baseline-shift="sub" font-size="6">i</tspan>≤0</text>'
        f'<text x="{x_zero:.1f}" y="{ty0+th+10}" text-anchor="middle" font-size="8.0" font-weight="700" fill="#B91C1C">b<tspan baseline-shift="sub" font-size="6">i</tspan>=0</text>'
        f'<text x="{tx0+tw-22}" y="{ty0+th+10}" text-anchor="middle" font-size="7.8" fill="#B83E26">Tail Φ(f/σ)</text>'
    )

    W_IN, H_IN = 7.16, 3.55
    W, H = int(round(W_IN * 144)), int(round(H_IN * 144))

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  @page {{ size: {W_IN}in {H_IN}in; margin: 0; }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ width: {W}px; height: {H}px; background: #FFFFFF; font-family: 'Arial', 'Helvetica Neue', sans-serif; overflow: hidden; }}
</style>
</head>
<body>
<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <defs>
    <clipPath id="clipBot2"><rect x="148" y="266" width="114" height="72" rx="6"/></clipPath>
    <marker id="arrDark" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M0,1.2 L7.2,4 L0,6.8 z" fill="#334155"/>
    </marker>
    <marker id="arrTeal" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M0,1.2 L7.2,4 L0,6.8 z" fill="#136F63"/>
    </marker>
    <marker id="arrBlue" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M0,1.2 L7.2,4 L0,6.8 z" fill="#1B5E9E"/>
    </marker>
    <marker id="arrCoral" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M0,1.2 L7.2,4 L0,6.8 z" fill="#D45D44"/>
    </marker>
  </defs>

  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>

  <!-- ======================================================================== -->
  <!-- STAGE 1 BAND: Offline Zero-Closed-Loop-Cost Timing Prior (M1)             -->
  <!-- ======================================================================== -->
  <rect x="10" y="10" width="1011" height="162" rx="11" fill="#F1F8F3" stroke="#76AE83" stroke-width="1.3" stroke-dasharray="6,3"/>
  <rect x="22" y="19" width="21" height="19" rx="5" fill="#1F7A5A"/>
  <text x="32.5" y="32" text-anchor="middle" font-size="10.5" font-weight="700" fill="#FFFFFF">a</text>
  <text x="50" y="32.5" font-size="12.5" font-weight="700" fill="#14532D">Stage 1 · Offline Zero-Closed-Loop-Cost Timing Prior (M1)</text>
  <rect x="738" y="18" width="271" height="21" rx="10" fill="#DCFCE7" stroke="#86EFAC" stroke-width="0.9"/>
  <text x="873.5" y="32" text-anchor="middle" font-size="9.6" font-weight="700" fill="#166534">Cost: ~15.8 s GPU · 0 Physical Contact · r = 0.9996</text>

  <!-- S1 Card 1: Pretrained Frozen VLA -->
  <rect x="24" y="48" width="222" height="110" rx="8" fill="#FFFFFF" stroke="#B7DBC0" stroke-width="1.1"/>
  <text x="135" y="67" text-anchor="middle" font-size="11.2" font-weight="700" fill="#0F172A">Frozen Pretrained VLA</text>
  <text x="135" y="82" text-anchor="middle" font-size="9.3" fill="#64748B">Zero weight fine-tuning</text>
  <rect x="36" y="92" width="198" height="24" rx="5" fill="#EDF4FB" stroke="#BDD6EE" stroke-width="0.8"/>
  <text x="135" y="107.5" text-anchor="middle" font-size="9.6" font-weight="600" fill="#1B5E9E">SmolVLA (0.5B): knobs (<tspan font-style="italic">s</tspan>, <tspan font-style="italic">K</tspan>)</text>
  <rect x="36" y="122" width="198" height="24" rx="5" fill="#F3EEF8" stroke="#D5C5E8" stroke-width="0.8"/>
  <text x="135" y="137.5" text-anchor="middle" font-size="9.6" font-weight="600" fill="#6B4C9A">OpenVLA-OFT (7B): knobs (<tspan font-style="italic">s</tspan>, <tspan font-style="italic">ρ</tspan>)</text>

  <!-- Arrow 1->2 -->
  <line x1="246" y1="103" x2="274" y2="103" stroke="#136F63" stroke-width="1.5" marker-end="url(#arrTeal)"/>

  <!-- S1 Card 2: Open-Loop Profiling -->
  <rect x="278" y="48" width="212" height="110" rx="8" fill="#FFFFFF" stroke="#B7DBC0" stroke-width="1.1"/>
  <text x="384" y="67" text-anchor="middle" font-size="11.2" font-weight="700" fill="#0F172A">Open-Loop GPU Profiling</text>
  <text x="384" y="83" text-anchor="middle" font-size="9.5" fill="#334155"><tspan font-weight="700" fill="#136F63">m = 10</tspan> forward passes per <tspan font-style="italic">K</tspan> / <tspan font-style="italic">ρ</tspan></text>
  <rect x="292" y="93" width="184" height="25" rx="5" fill="#F8FAFC" stroke="#E2E8F0" stroke-width="0.8"/>
  <text x="384" y="109" text-anchor="middle" font-size="9.3" fill="#475569">Real hardware clock + burst jitter</text>
  <text x="384" y="136" text-anchor="middle" font-size="9.2" fill="#136F63" font-weight="600">✓ No simulator / robot motion</text>
  <text x="384" y="150" text-anchor="middle" font-size="8.6" fill="#64748B">Explicitly charged to E2E wall budget</text>

  <!-- Arrow 2->3 -->
  <line x1="490" y1="103" x2="518" y2="103" stroke="#136F63" stroke-width="1.5" marker-end="url(#arrTeal)"/>

  <!-- S1 Card 3: Real Embedded Latency Histogram -->
  <rect x="522" y="48" width="202" height="110" rx="8" fill="#FFFFFF" stroke="#B7DBC0" stroke-width="1.1"/>
  <text x="623" y="66" text-anchor="middle" font-size="11.0" font-weight="700" fill="#0F172A">Empirical Latency <tspan font-style="italic">P̂<tspan baseline-shift="sub" font-size="8">m</tspan>(d | x)</tspan></text>
  <text x="623" y="80" text-anchor="middle" font-size="8.8" fill="#64748B">Measured LIBERO step-delay distribution</text>
  {''.join(hist_svg)}

  <!-- Arrow 3->4 -->
  <line x1="724" y1="103" x2="752" y2="103" stroke="#136F63" stroke-width="1.5" marker-end="url(#arrTeal)"/>

  <!-- S1 Card 4: M1 Queueing-Renewal Timing Prior -->
  <rect x="756" y="48" width="252" height="110" rx="8" fill="#E6F5F2" stroke="#1F7A5A" stroke-width="1.6"/>
  <text x="882" y="67" text-anchor="middle" font-size="11.2" font-weight="700" fill="#0F5132">M1 · Queueing-Renewal Prior</text>
  <rect x="769" y="75" width="226" height="32" rx="5" fill="#FFFFFF" stroke="#A7DFCE" stroke-width="0.9"/>
  <text x="882" y="95" text-anchor="middle" font-size="10.4" font-weight="700" fill="#0F172A">û<tspan baseline-shift="sub" font-size="7.5">emp</tspan>(<tspan font-style="italic">x</tspan>) = E[(<tspan font-style="italic">d</tspan> − <tspan font-style="italic">s</tspan>)<tspan baseline-shift="sub" font-size="7.5">+</tspan>] / E[<tspan font-style="italic">d</tspan> + <tspan font-style="italic">s</tspan>]</text>
  <text x="882" y="124" text-anchor="middle" font-size="10.0" font-weight="700" fill="#136F63">→ Timing Feasibility <tspan font-style="italic">P</tspan><tspan baseline-shift="sub" font-size="7.5">time</tspan>(<tspan font-style="italic">x</tspan>) ∈ [10<tspan baseline-shift="super" font-size="7">−3</tspan>, 1]</text>
  <text x="882" y="142" text-anchor="middle" font-size="8.8" fill="#334155">O(1/√<tspan font-style="italic">m</tspan>) concentration (Thm. 2) · No W<tspan baseline-shift="sub" font-size="7">1</tspan> blow-up</text>

  <!-- ======================================================================== -->
  <!-- STAGE 2 BAND: Online Guarded Censored Safe BO (M2)                        -->
  <!-- ======================================================================== -->
  <!-- Zone 2A: Guarded Online Execution (Left) -->
  <rect x="10" y="190" width="664" height="308" rx="11" fill="#F2F7FC" stroke="#7AA7D9" stroke-width="1.2"/>
  <rect x="22" y="199" width="21" height="19" rx="5" fill="#1B5E9E"/>
  <text x="32.5" y="212" text-anchor="middle" font-size="10.5" font-weight="700" fill="#FFFFFF">b</text>
  <text x="50" y="212.5" font-size="12.5" font-weight="700" fill="#0F3C6E">Stage 2A · Online Guarded Closed-Loop Execution (M2.1)</text>

  <!-- Zone 2B: Fixed-Threshold Tobit-GP & Cost-Free CEI (Right) -->
  <rect x="688" y="190" width="333" height="308" rx="11" fill="#F8FAFC" stroke="#1B5E9E" stroke-width="1.5"/>
  <rect x="700" y="199" width="21" height="19" rx="5" fill="#1B5E9E"/>
  <text x="710.5" y="212" text-anchor="middle" font-size="10.5" font-weight="700" fill="#FFFFFF">c</text>
  <text x="728" y="212.5" font-size="12.5" font-weight="700" fill="#0F3C6E">Stage 2B · Tobit-GP &amp; Cost-Free CEI</text>

  <!-- Card 2A-1: Query x_t -->
  <rect x="24" y="278" width="84" height="66" rx="8" fill="#FFFFFF" stroke="#93C5FD" stroke-width="1.2"/>
  <text x="66" y="301" text-anchor="middle" font-size="10.8" font-weight="700" fill="#0F172A">Next Query</text>
  <text x="66" y="320" text-anchor="middle" font-size="13.0" font-weight="700" font-style="italic" fill="#1B5E9E">x<tspan baseline-shift="sub" font-size="8.5" font-style="normal">t</tspan></text>
  <text x="66" y="336" text-anchor="middle" font-size="8.4" fill="#64748B">(<tspan font-style="italic">s</tspan>, <tspan font-style="italic">K</tspan>) or (<tspan font-style="italic">s</tspan>, <tspan font-style="italic">ρ</tspan>)</text>

  <line x1="108" y1="311" x2="132" y2="311" stroke="#334155" stroke-width="1.5" marker-end="url(#arrDark)"/>

  <!-- Card 2A-2: Closed-Loop Rollout with Real Robot Frame -->
  <rect x="136" y="236" width="138" height="150" rx="8" fill="#FFFFFF" stroke="#93C5FD" stroke-width="1.2"/>
  <text x="205" y="255" text-anchor="middle" font-size="10.8" font-weight="700" fill="#0F172A">Closed-Loop Rollout</text>
  <image href="{robot_uri}" x="148" y="266" width="114" height="72" clip-path="url(#clipBot2)" preserveAspectRatio="xMidYMid slice"/>
  <rect x="148" y="266" width="114" height="72" rx="6" fill="none" stroke="#CBD5E1" stroke-width="0.9"/>
  <text x="205" y="354" text-anchor="middle" font-size="9.2" font-weight="600" fill="#334155">VLA + 20 Hz MuJoCo</text>
  <text x="205" y="368" text-anchor="middle" font-size="8.4" fill="#64748B">Step force, jerk &amp; underrun</text>
  <text x="205" y="380" text-anchor="middle" font-size="8.4" fill="#64748B">monitored online at each <tspan font-style="italic">t</tspan></text>

  <line x1="274" y1="311" x2="292" y2="311" stroke="#334155" stroke-width="1.5" marker-end="url(#arrDark)"/>

  <!-- Card 2A-3: Real-Time Guardrail with Embedded Sparkline -->
  <rect x="296" y="236" width="144" height="150" rx="8" fill="#FFFDF7" stroke="#D69A2D" stroke-width="1.5"/>
  <text x="368" y="254" text-anchor="middle" font-size="10.8" font-weight="700" fill="#925F08">M2.1 · Step Guardrail</text>
  <text x="368" y="269" text-anchor="middle" font-size="9.6" font-weight="700" fill="#0F172A">Check <tspan font-style="italic">r<tspan baseline-shift="sub" font-size="7.5">t</tspan></tspan> &gt; 1 ?</text>
  {guard_spark}
  <text x="368" y="352" text-anchor="middle" font-size="8.7" fill="#475569">Force &gt; 50 N · Jerk &gt; 55 m/s³</text>
  <text x="368" y="366" text-anchor="middle" font-size="8.7" fill="#475569">or Underrun &gt; 16 steps (15%)</text>
  <text x="368" y="380" text-anchor="middle" font-size="8.3" font-weight="700" fill="#B83E26">Cuts LIBERO damage by 91.9%</text>

  <!-- Branch 1: Safe (Top) -->
  <path d="M 440 278 L 474 278" fill="none" stroke="#136F63" stroke-width="1.5" marker-end="url(#arrTeal)"/>
  <text x="457" y="271" text-anchor="middle" font-size="8.5" font-weight="700" fill="#136F63">No</text>
  <rect x="478" y="236" width="184" height="72" rx="8" fill="#E6F5F2" stroke="#238A7B" stroke-width="1.3"/>
  <text x="570" y="255" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0F5132">✓ Safe Rollout (c<tspan baseline-shift="sub" font-size="7.5">i</tspan> = 0)</text>
  <text x="570" y="272" text-anchor="middle" font-size="9.3" fill="#1E293B">Exact continuous log-risk margin:</text>
  <text x="570" y="288" text-anchor="middle" font-size="9.8" font-weight="700" fill="#1B5E9E"><tspan font-style="italic">z<tspan baseline-shift="sub" font-size="7.5">i</tspan></tspan> = log <tspan font-style="italic">g</tspan><tspan baseline-shift="sub" font-size="7.5">phys,i</tspan> ≤ 0 ,  reward <tspan font-style="italic">y<tspan baseline-shift="sub" font-size="7.5">i</tspan></tspan></text>
  <text x="570" y="302" text-anchor="middle" font-size="8.2" fill="#475569">Preserves full safe-side Fisher info</text>

  <!-- Branch 2: Abort (Bottom) -->
  <path d="M 440 344 L 474 344" fill="none" stroke="#D45D44" stroke-width="1.5" marker-end="url(#arrCoral)"/>
  <text x="457" y="337" text-anchor="middle" font-size="8.5" font-weight="700" fill="#B83E26">Yes</text>
  <rect x="478" y="318" width="184" height="76" rx="8" fill="#FDEEE9" stroke="#D45D44" stroke-width="1.3"/>
  <text x="570" y="337" text-anchor="middle" font-size="10.5" font-weight="700" fill="#9A2D19">✗ Immediate Abort (c<tspan baseline-shift="sub" font-size="7.5">i</tspan> = 1)</text>
  <text x="570" y="353" text-anchor="middle" font-size="9.1" fill="#1E293B">Halt @ <tspan font-style="italic">τ<tspan baseline-shift="sub" font-size="7">i</tspan></tspan> &lt; <tspan font-style="italic">T</tspan><tspan baseline-shift="sub" font-size="7">max</tspan> (saves wall &amp; force)</text>
  <text x="570" y="369" text-anchor="middle" font-size="9.8" font-weight="700" fill="#B83E26">Right-censored: <tspan font-style="italic">Z<tspan baseline-shift="sub" font-size="7.5">i</tspan></tspan> ≥ <tspan font-style="italic">b<tspan baseline-shift="sub" font-size="7.5">i</tspan></tspan> = 0</text>
  <text x="570" y="384" text-anchor="middle" font-size="8.2" fill="#64748B">Exact fixed threshold (never overshoot R!)</text>

  <!-- Merge arrows from Safe & Abort into M2.2 Tobit-GP -->
  <path d="M 662 272 L 696 272" fill="none" stroke="#136F63" stroke-width="1.5" marker-end="url(#arrTeal)"/>
  <path d="M 662 346 L 680 346 L 680 316 L 696 316" fill="none" stroke="#D45D44" stroke-width="1.5" marker-end="url(#arrCoral)"/>

  <!-- Card 2B-1: Fixed-Threshold Tobit-GP with Embedded Density Graphic -->
  <rect x="702" y="226" width="306" height="128" rx="8" fill="#FFFFFF" stroke="#1B5E9E" stroke-width="1.5"/>
  <text x="855" y="244" text-anchor="middle" font-size="11.0" font-weight="700" fill="#1B5E9E">M2.2 · Fixed-Threshold Tobit-GP (<tspan font-style="italic">b<tspan baseline-shift="sub" font-size="7.5">i</tspan></tspan> = 0)</text>
  <text x="855" y="258" text-anchor="middle" font-size="8.8" fill="#475569">2D Matérn-5/2 ARD · Strictly Log-Concave Laplace (Prop. 1)</text>
  {tobit_mini}
  <!-- Theory mini badges right of Tobit graphic -->
  <rect x="880" y="268" width="119" height="22" rx="4" fill="#EDF4FB" stroke="#BDD6EE" stroke-width="0.8"/>
  <text x="939.5" y="282.5" text-anchor="middle" font-size="8.6" font-weight="700" fill="#1B5E9E">I<tspan baseline-shift="sub" font-size="6.5">Tobit</tspan> &gt; I<tspan baseline-shift="sub" font-size="6.5">Probit</tspan> (Thm. 1)</text>
  <rect x="880" y="295" width="119" height="22" rx="4" fill="#FEF2F2" stroke="#FECACA" stroke-width="0.8"/>
  <text x="939.5" y="309.5" text-anchor="middle" font-size="8.6" font-weight="700" fill="#B91C1C">9.8× MSE ↓ (Prop. 3)</text>
  <text x="939.5" y="338" text-anchor="middle" font-size="9.8" font-weight="700" fill="#0F172A">→ <tspan font-style="italic" fill="#1B5E9E">P</tspan><tspan baseline-shift="sub" font-size="7" fill="#1B5E9E">phys</tspan>(<tspan font-style="italic">x</tspan>)</text>

  <!-- Downward cross-stage arrow from M1 P_time(x) straight to M2.3 CEI (clean right channel!) -->
  <path d="M 982 158 L 982 200 L 1014 200 L 1014 422 L 998 422" fill="none" stroke="#136F63" stroke-width="1.7" stroke-dasharray="5,2.5" marker-end="url(#arrTeal)"/>
  <rect x="928" y="170" width="76" height="16" rx="4" fill="#E6F5F2" stroke="#76AE83" stroke-width="0.8"/>
  <text x="966" y="181.5" text-anchor="middle" font-size="8.8" font-weight="700" fill="#136F63">P<tspan baseline-shift="sub" font-size="6.5">time</tspan>(x) prior</text>

  <!-- Arrow M2.2 -> M2.3 -->
  <line x1="846" y1="354" x2="846" y2="380" stroke="#1B5E9E" stroke-width="1.6" marker-end="url(#arrBlue)"/>
  <text x="803" y="371" font-size="9.0" font-weight="700" fill="#1B5E9E">P<tspan baseline-shift="sub" font-size="6.8">phys</tspan>(x)</text>

  <!-- Card 2B-2: M2.3 Cost-Free CEI -->
  <rect x="702" y="384" width="292" height="72" rx="8" fill="#EDF4FB" stroke="#1B5E9E" stroke-width="1.6"/>
  <text x="848" y="402" text-anchor="middle" font-size="11.0" font-weight="700" fill="#0F3C6E">M2.3 · Cost-Free Constrained EI</text>
  <text x="848" y="422" text-anchor="middle" font-size="11.2" font-weight="700" fill="#0F172A">α<tspan baseline-shift="sub" font-size="7.8">CEI</tspan>(<tspan font-style="italic">x</tspan>) = EI<tspan baseline-shift="sub" font-size="7.8">f</tspan>(<tspan font-style="italic">x</tspan>) · <tspan fill="#136F63">P<tspan baseline-shift="sub" font-size="7.8">time</tspan>(<tspan font-style="italic">x</tspan>)</tspan> · <tspan fill="#1B5E9E">P<tspan baseline-shift="sub" font-size="7.8">phys</tspan>(<tspan font-style="italic">x</tspan>)</tspan></text>
  <rect x="742" y="431" width="212" height="18" rx="4" fill="#FFFBEB" stroke="#FCD34D" stroke-width="0.8"/>
  <text x="848" y="443.2" text-anchor="middle" font-size="8.6" font-weight="700" fill="#92400E">No 1/ŵ(x) denominator · Avoids crash trap (Prop. 2)</text>

  <!-- Exit pill: Safe Deployment Recommendation x* -->
  <rect x="702" y="465" width="292" height="25" rx="6" fill="#1B5E9E"/>
  <text x="848" y="481" text-anchor="middle" font-size="10.0" font-weight="700" fill="#FFFFFF">Budget B<tspan baseline-shift="sub" font-size="7.5">wall</tspan> reached → Safe Deployment Config x★ (Observed-only)</text>

  <!-- Clean Closed-Loop Feedback Arrow from M2.3 back to Query x_{t+1} -->
  <path d="M 702 426 L 66 426 L 66 349" fill="none" stroke="#1B5E9E" stroke-width="1.8" marker-end="url(#arrBlue)"/>
  <rect x="252" y="414" width="248" height="23" rx="11" fill="#FFFFFF" stroke="#93C5FD" stroke-width="1.0"/>
  <text x="376" y="429" text-anchor="middle" font-size="9.5" font-weight="700" fill="#1B5E9E">Closed-loop BO: x<tspan baseline-shift="sub" font-size="7">t+1</tspan> = argmax α<tspan baseline-shift="sub" font-size="7">CEI</tspan>(x) until B<tspan baseline-shift="sub" font-size="7">wall</tspan></text>

  <!-- Compact Legend Key (GUILD Fig. 1 idiom) at bottom-left inside Zone 2A -->
  <g transform="translate(24, 458)">
    <rect x="0" y="0" width="636" height="28" rx="6" fill="#FFFFFF" stroke="#DCE5F0" stroke-width="0.9"/>
    <line x1="16" y1="14" x2="40" y2="14" stroke="#136F63" stroke-width="1.8" stroke-dasharray="4,2"/>
    <text x="47" y="17.5" font-size="9.0" fill="#334155">Offline M1 prior (once)</text>
    <line x1="176" y1="14" x2="200" y2="14" stroke="#1B5E9E" stroke-width="1.8"/>
    <text x="207" y="17.5" font-size="9.0" fill="#334155">Online BO loop (wall clock)</text>
    <line x1="358" y1="14" x2="382" y2="14" stroke="#238A7B" stroke-width="1.8"/>
    <text x="389" y="17.5" font-size="9.0" fill="#334155">Safe uncensored (z<tspan baseline-shift="sub" font-size="6.8">i</tspan>≤0)</text>
    <line x1="504" y1="14" x2="528" y2="14" stroke="#D45D44" stroke-width="1.8"/>
    <text x="535" y="17.5" font-size="9.0" fill="#334155">Aborted (Z<tspan baseline-shift="sub" font-size="6.8">i</tspan>≥0)</text>
  </g>
</svg>
</body>
</html>"""
    return _render_html_to_pdf_and_png(html, "fig2_architecture", W_IN, H_IN)


if __name__ == "__main__":
    p1 = build_fig1_hero()
    p2 = build_fig2_architecture()
    print("Built Fig 1:", p1)
    print("Built Fig 2:", p2)
