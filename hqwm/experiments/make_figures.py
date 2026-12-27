"""Publication-ready APS REVTeX double-column figures (Figs. 1-6).

Visual design aligned with APS physics-ML conventions and WCAG 2.2 print/colorblind accessibility:
- Matched STIX serif + math typography blending seamlessly with APS REVTeX text.
- Crisp boxed physics axes with inward ticks on all four sides and subtle dashed grids.
- Semantic colorblind-safe palette paired with distinct markers, linestyles, and bar hatches.
- Minimalist white-canvas Fig. 1 physics schematic.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Polygon, Arc
from matplotlib.path import Path as MplPath

PALETTE = {
    "blue_main": "#144B8A",
    "blue_secondary": "#4B86C4",
    "blue_light": "#EAF1FA",
    "green_1": "#E4F4E7",
    "green_2": "#97CFA0",
    "green_3": "#56A36C",
    "red_1": "#F8D7D4",
    "red_2": "#E49A93",
    "red_strong": "#B83B3A",
    "neutral": "#C6CCD2",
    "gray_light": "#F7F8FA",
    "gray_mid": "#8A94A0",
    "gray_dark": "#3F4750",
    "teal": "#287E84",
    "teal_light": "#E8F4F5",
    "violet": "#7F4F91",
    "violet_light": "#F4EEF7",
    "gold": "#C28B18",
}

MODEL_STYLE = {
    "HQWM": (PALETTE["blue_main"], "o", "-", "HQWM"),
    "MarkovianQWM": (PALETTE["teal"], "s", "--", "Markovian QWM"),
    "SeparableQWM": (PALETTE["violet"], "^", "-.", "Separable QWM"),
    "LocalClassicalConvGRU": (PALETTE["red_strong"], "D", ":", "Local Conv-GRU"),
    "LocalClassicalGRU": (PALETTE["red_strong"], "D", ":", "Local Conv-GRU"),
    "LPDO_MPO_chi4": (PALETTE["gold"], "v", "--", r"LPDO/MPO ($\chi=4$)"),
    "LPDO_MPO_chi8": (PALETTE["green_3"], "P", "-.", r"LPDO/MPO ($\chi=8$)"),
    "ExplicitCPTPClassical": (PALETTE["gray_dark"], "X", "-", "Explicit CPTP"),
}


def apply_aps_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.6,
        "axes.titlesize": 9.0,
        "axes.labelsize": 8.8,
        "xtick.labelsize": 7.9,
        "ytick.labelsize": 7.9,
        "legend.fontsize": 7.2,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.linewidth": 0.85,
        "axes.edgecolor": "#222222",
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "legend.frameon": False,
        "hatch.linewidth": 0.55,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def style_bar_ax(ax: plt.Axes):
    """Apply clean APS boxed physics frame with subtle horizontal gridlines behind bars."""
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.5, color="#CFD6DE", alpha=0.75)
    ax.tick_params(axis="x", top=False, direction="out", length=2.6)
    ax.tick_params(axis="y", left=True, right=True, direction="in", length=3.0)


def style_line_ax(ax: plt.Axes):
    """Apply clean APS boxed physics frame with inward ticks on all 4 sides and faint grid."""
    ax.set_axisbelow(True)
    ax.grid(True, linestyle="--", linewidth=0.45, color="#D5DCE3", alpha=0.65)
    ax.tick_params(axis="both", which="both", direction="in", top=True, right=True, length=3.0)


def save_pub(fig: plt.Figure, out_stem: Path):
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.04)
    fig.savefig(out_stem.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {out_stem}.pdf and .png", flush=True)


def make_fig1_pipeline(fig_dir: Path):
    """Fig. 1: Minimalist APS physics schematic of the HQWM architecture.

    Drawn directly on a pure white canvas with sharp-cornered textbook quantum gates,
    crisp ink lines, and a restrained 3-tone physics palette (zero nested cards or banners).
    """
    fig, ax = plt.subplots(figsize=(7.35, 2.95))
    ax.set_xlim(0, 114)
    ax.set_ylim(2.2, 46.5)
    ax.axis("off")

    INK = "#1B222A"
    BLUE = "#1B4F8A"
    BLUE_FILL = "#E8F0F8"
    BLUE_MID = "#4B80B8"
    TEAL = "#246E73"
    SAGE_FILL = "#E7F4EC"
    SAGE = "#2E744D"
    RED = "#B23A36"
    RED_LIGHT = "#E09794"
    GRAY = "#6C7680"
    GRAY_LIGHT = "#D4DCE4"

    def sq_gate(x, y, w, h, fc="white", ec=INK, lw=0.85, zorder=4):
        p = Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder)
        ax.add_patch(p)
        return p

    def arr(x1, y1, x2, y2, col=INK, lw=0.95, rad=0.0, ls="-", hl=3.6, hw=2.1, shrinkA=0.0, shrinkB=0.0, zorder=6):
        a = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle=f"-|>,head_length={hl},head_width={hw}",
            shrinkA=shrinkA, shrinkB=shrinkB,
            color=col, linewidth=lw, linestyle=ls, joinstyle="miter", zorder=zorder,
        )
        ax.add_patch(a)
        return a

    def poly_arr(pts, col=INK, lw=0.95, hl=3.6, hw=2.1, shrinkA=0.0, shrinkB=0.0, zorder=6):
        """Draw a single unbroken orthogonal polyline ending in an arrowhead (zero corner gaps)."""
        a = FancyArrowPatch(
            path=MplPath(pts),
            arrowstyle=f"-|>,head_length={hl},head_width={hw}",
            shrinkA=shrinkA, shrinkB=shrinkB,
            color=col, linewidth=lw, joinstyle="miter", capstyle="projecting", zorder=zorder,
        )
        ax.add_patch(a)
        return a

    # =========================================================================
    # (a) QUANTUM TRANSITION CORE & THREE-BASIS READOUT (PURE WHITE CANVAS)
    # =========================================================================
    ax.text(0.8, 44.8, "(a)", fontsize=9.2, color=INK, va="center", ha="left")
    ax.text(4.8, 44.8, "Constant-depth quantum core & 3-basis readout", fontsize=8.0, color=INK, va="center", ha="left")

    # Bare heavy-hex coupling graph (zero enclosing box)
    hex_centers = [(4.4, 34.8), (8.4, 34.8), (6.4, 29.9)]
    R_hex = 2.28
    all_pts, all_edges = {}, []
    for cx, cy in hex_centers:
        verts = []
        for k in range(6):
            ang = np.deg2rad(60 * k + 30)
            px, py = round(cx + R_hex * np.cos(ang), 2), round(cy + R_hex * np.sin(ang), 2)
            verts.append((px, py))
            all_pts[(px, py)] = True
        for k in range(6):
            all_edges.append((verts[k], verts[(k + 1) % 6]))
    for p1, p2 in all_edges:
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=GRAY_LIGHT, lw=0.75, zorder=2)
    for px, py in all_pts:
        ax.add_patch(Circle((px, py), 0.34, facecolor="white", edgecolor="#9AA8B6", lw=0.6, zorder=3))
    chain_pts = [
        (2.43, 35.94), (4.4, 37.08), (6.37, 35.94),
        (6.37, 33.66), (8.4, 32.52), (8.4, 29.90), (6.4, 27.62),
    ]
    ax.plot([p[0] for p in chain_pts], [p[1] for p in chain_pts], color=BLUE, lw=1.6, zorder=4)
    for px, py in chain_pts:
        ax.add_patch(Circle((px, py), 0.46, facecolor=BLUE, edgecolor="white", lw=0.55, zorder=5))
    ax.text(6.4, 25.3, "Heavy-hex", fontsize=6.2, color=GRAY, ha="center", va="center")
    ax.text(6.4, 23.2, "0-SWAP chain", fontsize=6.2, color=BLUE, ha="center", va="center")

    # Bare control pulse waveforms entering H_ctrl(a_t)
    tw = np.linspace(0, 1, 80)
    ax.plot(1.6 + 9.4 * tw, 16.4 + 1.45 * np.sin(2.4 * np.pi * tw) * np.exp(-0.35 * tw), color=RED, lw=1.15, zorder=4)
    ax.plot(1.6 + 9.4 * tw, 14.9 + 1.10 * np.cos(3.3 * np.pi * tw + 0.5), color=RED_LIGHT, lw=0.95, ls="--", zorder=4)
    ax.plot([1.4, 11.2], [13.2, 13.2], color=GRAY, lw=0.5, zorder=3)
    ax.text(6.3, 19.0, r"$a_t = (a_{0,t}, a_{1,t})$", fontsize=6.4, color=RED, ha="center", va="center")
    ax.text(6.3, 11.5, r"$H_{\mathrm{ctrl}}(a_t)$", fontsize=6.3, color=INK, ha="center", va="center")

    # Textbook quantum circuit wires
    rail_ys = [37.8, 32.1, 26.4, 20.7]
    rail_lbls = [r"$q_0$", r"$q_1$", r"$q_2$", r"$q_{N-1}$"]
    for ry, rl in zip(rail_ys, rail_lbls):
        ax.plot([16.8, 48.2], [ry, ry], color=INK, lw=0.85, zorder=2)
        ax.text(16.1, ry, rl, fontsize=7.0, ha="right", va="center", color=INK)
    ax.text(14.9, 23.55, r"$\vdots$", fontsize=8.0, ha="center", va="center", color=GRAY)
    ax.text(13.8, 40.6, r"$\rho_t$", fontsize=7.6, ha="center", va="center", color=INK)

    # V_1 left
    for ry in rail_ys:
        sq_gate(17.7, ry - 1.35, 2.7, 2.7, fc="white", ec=INK, lw=0.85)
        ax.text(19.05, ry, r"$V_1$", fontsize=6.4, ha="center", va="center", color=INK, zorder=5)

    # Symmetric 2nd-order brickwall: Even(1/2) - Odd(1) - Even(1/2)
    for y_lo, y_hi in [(rail_ys[1], rail_ys[0]), (rail_ys[3], rail_ys[2])]:
        sq_gate(21.4, y_lo - 1.1, 3.1, (y_hi - y_lo) + 2.2, fc=BLUE_FILL, ec=BLUE, lw=0.85)
        ax.text(22.95, 0.5 * (y_lo + y_hi), r"$U_{\mathrm{ev}}^{\frac{1}{2}}$", fontsize=6.4, ha="center", va="center", color=BLUE, zorder=5)

    sq_gate(25.5, rail_ys[2] - 1.1, 3.1, (rail_ys[1] - rail_ys[2]) + 2.2, fc=BLUE, ec=INK, lw=0.85)
    ax.text(27.05, 0.5 * (rail_ys[1] + rail_ys[2]), r"$U_{\mathrm{od}}$", fontsize=6.5, ha="center", va="center", color="white", zorder=5)

    for y_lo, y_hi in [(rail_ys[1], rail_ys[0]), (rail_ys[3], rail_ys[2])]:
        sq_gate(29.6, y_lo - 1.1, 3.1, (y_hi - y_lo) + 2.2, fc=BLUE_FILL, ec=BLUE, lw=0.85)
        ax.text(31.15, 0.5 * (y_lo + y_hi), r"$U_{\mathrm{ev}}^{\frac{1}{2}}$", fontsize=6.4, ha="center", va="center", color=BLUE, zorder=5)

    # V_1 right
    for ry in rail_ys:
        sq_gate(33.7, ry - 1.35, 2.7, 2.7, fc="white", ec=INK, lw=0.85)
        ax.text(35.05, ry, r"$V_1$", fontsize=6.4, ha="center", va="center", color=INK, zorder=5)

    # Parallel single-qubit Stinespring damping channel D_{t,i}
    for ry in rail_ys:
        sq_gate(37.7, ry - 1.45, 3.7, 2.9, fc=SAGE_FILL, ec=SAGE, lw=0.85)
        ax.text(39.55, ry, r"$\mathcal{D}_{t,i}$", fontsize=6.7, ha="center", va="center", color=SAGE, zorder=5)

    # Projective measurement meter boxes well separated from D_{t,i}
    for ry in rail_ys:
        sq_gate(44.2, ry - 1.45, 3.4, 2.9, fc="#FAF6EE", ec=INK, lw=0.85)
        ax.add_patch(Arc((45.9, ry - 0.85), 2.3, 2.3, angle=0, theta1=10, theta2=170, color=INK, lw=0.8, zorder=5))
        ax.plot([45.9, 46.85], [ry - 0.85, ry + 0.75], color=INK, lw=0.85, zorder=5)

    # Clean non-overlapping column labels above circuit
    ax.plot([17.7, 36.4], [40.9, 40.9], color=BLUE, lw=0.7)
    ax.plot([17.7, 17.7], [40.4, 40.9], color=BLUE, lw=0.7)
    ax.plot([36.4, 36.4], [40.4, 40.9], color=BLUE, lw=0.7)
    ax.text(27.05, 42.1, r"$U_t$ ($9\;\mathtt{CZ}/\mathrm{step}$, $0$ SWAP)", fontsize=6.3, color=BLUE, ha="center", va="center")
    ax.text(39.55, 41.9, r"$\mathtt{reset}$", fontsize=6.1, color=SAGE, ha="center", va="center")
    ax.text(45.90, 41.9, r"$X,Y,Z^{\otimes N}$", fontsize=6.1, color=INK, ha="center", va="center")

    # Control pulse arrow into V_1
    arr(11.3, 16.0, 19.05, 19.1, col=RED, lw=1.05, rad=0.24, shrinkA=1.5, shrinkB=1.5)

    # Seamless orthogonal readout bridge from circuit bracket to world model
    ax.plot([48.8, 49.7, 49.7, 48.8], [38.5, 38.5, 20.0, 20.0], color=INK, lw=0.75)
    poly_arr([(49.7, 29.25), (54.0, 29.25), (54.0, 32.4), (62.6, 32.4)], col=INK, lw=0.95)
    ax.text(55.4, 36.2, r"$O_t \in \mathbb{R}^{5N-2}$", fontsize=6.7, color=INK, ha="center", va="center")
    ax.text(55.4, 34.0, r"$3^N \!\to\! 3$ bases", fontsize=5.9, color=GRAY, ha="center", va="center")

    # =========================================================================
    # (b) SITE-EQUIVARIANT O(1) CLASSICAL WORLD MODEL (TOP RIGHT, BARE GRAPH)
    # =========================================================================
    ax.text(62.8, 44.8, "(b)", fontsize=9.2, color=INK, va="center", ha="left")
    ax.text(67.2, 44.8, r"Site-equivariant $O(1)$ world model ($122.7\mathrm{k}$)", fontsize=8.0, color=INK, va="center", ha="left")

    sxs = [67.8, 76.8, 85.8, 94.8, 103.8]
    y_in, y_mid, y_gru = 32.4, 36.6, 40.6
    # Shaded 3-tap receptive-field cone for site i=2
    ax.add_patch(Polygon([(76.8, y_in), (94.8, y_in), (85.8, y_mid)], closed=True, facecolor=BLUE_FILL, edgecolor="none", alpha=0.92, zorder=1))
    for k_i in range(len(sxs)):
        ax.plot([sxs[k_i], sxs[k_i]], [y_in, y_mid], color="#B5C4D4", lw=0.75, zorder=2)
        if k_i > 0:
            ax.plot([sxs[k_i - 1], sxs[k_i]], [y_in, y_mid], color="#B5C4D4", lw=0.65, zorder=2)
        if k_i < len(sxs) - 1:
            ax.plot([sxs[k_i + 1], sxs[k_i]], [y_in, y_mid], color="#B5C4D4", lw=0.65, zorder=2)
        ax.plot([sxs[k_i], sxs[k_i]], [y_mid, y_gru - 1.3], color=INK if k_i == 2 else GRAY, lw=0.85 if k_i == 2 else 0.65, zorder=3)
    for src in (76.8, 85.8, 94.8):
        ax.plot([src, 85.8], [y_in, y_mid], color=BLUE_MID, lw=0.95, zorder=3)

    in_lbls = [r"$x_0$", r"$x_1$", r"$x_2$", r"$\dots$", r"$x_{N-1}$"]
    e_lbls = [r"$E_0$", r"$E_1$", r"$E_2$", r"$\dots$", r"$E_{N-1}$"]
    for idx_s, sx in enumerate(sxs):
        ax.add_patch(Circle((sx, y_in), 0.76, facecolor="white", edgecolor=BLUE if idx_s in (1, 2, 3) else INK, lw=0.85, zorder=5))
        ax.text(sx, y_in - 1.85, in_lbls[idx_s], fontsize=6.3, ha="center", va="center", color=INK)
        ax.add_patch(Circle((sx, y_mid), 0.52, facecolor=BLUE_FILL if idx_s == 2 else "#F4F6F8", edgecolor=BLUE if idx_s == 2 else GRAY, lw=0.75, zorder=5))
        sq_gate(sx - 2.55, y_gru - 1.3, 5.1, 2.6, fc=BLUE if idx_s == 2 else BLUE_FILL, ec=BLUE if idx_s == 2 else INK, lw=0.8, zorder=5)
        ax.text(sx, y_gru, e_lbls[idx_s], fontsize=6.4, ha="center", va="center", color="white" if idx_s == 2 else INK, zorder=6)

    arr(83.7, y_gru + 1.45, 87.9, y_gru + 1.45, col=BLUE, lw=0.9, rad=-0.52, hl=3.0, hw=1.8)
    ax.text(63.4, y_mid, "1D\nConv", fontsize=5.7, color=GRAY, ha="center", va="center")
    ax.text(63.4, y_gru, "GRU", fontsize=5.9, color=BLUE, ha="center", va="center")
    ax.text(85.8, 28.2, r"$\theta_t = f_{\mathrm{mk}}(h_{\mathrm{sys}}, b) + \lambda\eta\, f_{\mathrm{mem}}(E_t, h_{\mathrm{sys}})$",
            fontsize=6.8, color=INK, ha="center", va="center")

    # =========================================================================
    # (c) ENERGY-CONSERVING STINESPRING BATH RESERVOIR (BOTTOM RIGHT)
    # =========================================================================
    ax.plot([62.8, 108.5], [25.6, 25.6], color="#E5EAEF", lw=0.7, zorder=1)
    ax.text(62.8, 23.6, "(c)", fontsize=9.2, color=INK, va="center", ha="left")
    ax.text(67.2, 23.6, "Energy-conserving bath reservoir", fontsize=8.0, color=INK, va="center", ha="left")

    # Two-level qubit diagram
    ax.plot([66.4, 72.0], [13.2, 13.2], color=INK, lw=1.4, zorder=4)
    ax.plot([66.4, 72.0], [19.4, 19.4], color=INK, lw=1.4, zorder=4)
    ax.text(65.6, 13.2, r"$|0\rangle$", fontsize=6.7, ha="right", va="center", color=INK)
    ax.text(65.6, 19.4, r"$|1\rangle$", fontsize=6.7, ha="right", va="center", color=INK)
    ax.add_patch(Circle((69.2, 19.4), 0.62, facecolor=BLUE, edgecolor="white", lw=0.5, zorder=5))
    arr(68.0, 13.7, 68.0, 18.8, col=RED, lw=0.95, hl=3.0, hw=1.8)
    arr(70.4, 18.8, 70.4, 13.7, col=BLUE, lw=0.95, hl=3.0, hw=1.8)
    ax.text(66.9, 16.3, r"$g_\uparrow$", fontsize=6.1, color=RED, ha="right", va="center")
    ax.text(71.5, 16.3, r"$g_\downarrow$", fontsize=6.1, color=BLUE, ha="left", va="center")
    ax.text(69.2, 11.2, r"Site $p_{\mathrm{sys},i}$", fontsize=6.2, ha="center", va="center", color=INK)

    # Bidirectional flux arrows
    arr(73.8, 17.8, 80.2, 17.8, col=BLUE, lw=1.05, hl=3.2, hw=1.9)
    arr(80.2, 15.0, 73.8, 15.0, col=RED, lw=1.05, hl=3.2, hw=1.9)
    ax.text(77.0, 19.6, r"$J_{S\to B,i}$", fontsize=6.5, color=INK, ha="center", va="center")

    # Minimalist open-top bath reservoir vessel
    tx0, ty0, tw_t, th_t = 81.0, 12.6, 7.6, 8.2
    ax.add_patch(Rectangle((tx0, ty0), tw_t, 5.2, facecolor=SAGE_FILL, edgecolor="none", zorder=3))
    ax.plot([tx0, tx0, tx0 + tw_t, tx0 + tw_t], [ty0 + th_t, ty0, ty0, ty0 + th_t], color=INK, lw=0.95, zorder=4)
    ax.plot([tx0, tx0 + tw_t], [ty0 + 5.2, ty0 + 5.2], color=SAGE, lw=1.1, zorder=5)
    ax.plot([tx0 + 0.2, tx0 + tw_t - 0.2], [ty0 + 2.0, ty0 + 2.0], color=RED, lw=0.9, ls="--", zorder=5)
    ax.text(tx0 + tw_t / 2, ty0 + 3.65, r"$n_{b,i}(t)$", fontsize=6.6, color=SAGE, ha="center", va="center", zorder=6)
    ax.text(tx0 + tw_t / 2, ty0 + 1.0, r"$p_{\mathrm{th}}$", fontsize=6.0, color=RED, ha="center", va="center", zorder=6)
    ax.text(tx0 + tw_t / 2, 11.0, "Bath reservoir", fontsize=6.1, ha="center", va="center", color=INK)

    # Bare inline relaxation curve
    arr(89.2, 16.5, 92.5, 16.5, col=SAGE, lw=0.95, hl=3.0, hw=1.8)
    gx0, gy0, gw, gh = 93.6, 12.8, 16.2, 7.6
    ax.plot([gx0, gx0, gx0 + gw], [gy0 + gh, gy0, gy0], color=INK, lw=0.75, zorder=4)
    tt = np.linspace(0, 1, 70)
    yc_mem = gy0 + 1.4 + 5.2 * np.exp(-1.55 * tt) * (0.65 + 0.35 * np.cos(4.2 * np.pi * tt))
    ax.plot(gx0 + 0.4 + (gw - 0.8) * tt, yc_mem, color=TEAL, lw=1.25, zorder=5)
    ax.plot([gx0 + 0.4, gx0 + gw - 0.4], [gy0 + 1.4, gy0 + 1.4], color=RED, lw=0.75, ls=":", zorder=4)
    ax.text(gx0 + gw / 2, gy0 + gh - 0.4, r"$\eta = e^{-\gamma\Delta t}$", fontsize=6.4, color=TEAL, ha="center", va="center")
    ax.text(gx0 + gw / 2, 11.0, "Second-Law passivity", fontsize=6.0, color=INK, ha="center", va="center")

    # Seamless right-angle coupling returning reservoir occupancy n_b(t) into world model inputs
    poly_arr([(109.9, 16.5), (111.5, 16.5), (111.5, 32.4), (105.2, 32.4)], col=SAGE, lw=0.95, hl=3.0, hw=1.8)
    ax.text(112.3, 24.4, r"$n_b$", fontsize=6.1, color=SAGE, ha="left", va="center")

    # =========================================================================
    # CLEAN ORTHOGONAL CLOSED-LOOP FEEDBACK BUS (BOTTOM, ZERO CLUTTER)
    # =========================================================================
    y_bus = 5.6
    poly_arr([(101.7, 9.5), (101.7, y_bus), (27.05, y_bus), (27.05, 19.1)], col=BLUE, lw=1.15, hl=3.6, hw=2.1, zorder=5)
    arr(39.55, y_bus, 39.55, 19.1, col=SAGE, lw=1.1, hl=3.4, hw=2.0, zorder=5)
    ax.add_patch(Circle((39.55, y_bus), 0.34, facecolor=BLUE, edgecolor="none", zorder=6))
    ax.text(
        68.0, y_bus,
        r"  $\mathrm{WM} \to \mathrm{QC}$ feedback:   $\theta_t,\;\; \gamma_{\mathrm{cmd}} = (\gamma_{\mathrm{nom}} - \Delta\gamma_{\mathrm{hw}})_+$  ",
        fontsize=6.9, color=BLUE, ha="center", va="center", zorder=7,
        bbox=dict(boxstyle="square,pad=0.20", facecolor="white", edgecolor="none"),
    )

    save_pub(fig, fig_dir / "fig1_architecture_pipeline")


def make_fig2_scaling(res_dir: Path, fig_dir: Path):
    """Fig. 2: Many-body scaling wall (N=2..8), O(1) vs O(4^N) parameters, zero-shot N=4,6->8, & bosonic RC."""
    p = res_dir / "exp1_scaling_and_bosonic.json"
    if not p.exists():
        print("Skipping Fig. 2 (exp1 JSON missing)")
        return
    d = json.loads(p.read_text())
    sc = d["exp1a_scaling_wall"]
    ns = [2, 4, 6, 8]

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.35))
    fig.subplots_adjust(wspace=0.32, hspace=0.38)

    # Panel (a): OOD Bath MAE vs N across the model ladder
    ax = axes[0, 0]
    style_line_ax(ax)
    for mkey in ["HQWM", "MarkovianQWM", "SeparableQWM", "LocalClassicalConvGRU", "LPDO_MPO_chi4", "LPDO_MPO_chi8", "ExplicitCPTPClassical"]:
        xs, ys, es = [], [], []
        for n in ns:
            m = sc.get(f"N={n}", {}).get("models", {}).get(mkey)
            if m and "ood_bath_mae_mean" in m:
                xs.append(n); ys.append(m["ood_bath_mae_mean"]); es.append(m.get("ood_bath_mae_std", 0.0))
        if xs:
            col, mk, ls, lbl = MODEL_STYLE[mkey]
            lw = 1.9 if mkey == "HQWM" else 1.25
            ax.errorbar(xs, ys, yerr=es, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=4.4, capsize=2.0, elinewidth=0.8, label=lbl)
    ax.set_xticks(ns)
    ax.set_xlim(1.65, 8.35)
    ax.set_ylim(0.070, 0.258)
    ax.set_xlabel(r"System qubits $N$")
    ax.set_ylabel("OOD bath observable MAE")
    ax.set_title(r"(a) Scaling accuracy ($N = 2$ to $8$)", loc="left", pad=4)
    ax.legend(ncol=2, loc="upper right", fontsize=6.4, handlelength=1.7, columnspacing=0.6, labelspacing=0.28)

    # Panel (b): Parameter scaling (log scale) + entanglement entropy twin axis
    ax = axes[0, 1]
    style_line_ax(ax)
    hq_p = [sc[f"N={n}"]["models"]["HQWM"]["n_params"] for n in ns]
    ex_p = [sc[f"N={n}"]["models"]["ExplicitCPTPClassical"]["n_params"] for n in ns]
    s_ent = [sc[f"N={n}"]["diagnostics"]["mean_half_chain_entropy_bits"] for n in ns]
    ax.semilogy(ns, ex_p, color=PALETTE["red_strong"], marker="X", lw=1.7, markersize=5.2, label=r"Explicit CPTP ($O(4^N)$)")
    ax.semilogy(ns, hq_p, color=PALETTE["blue_main"], marker="o", lw=1.9, markersize=4.8, label=r"HQWM ($O(1)$, $122.7\mathrm{k}$)")
    ax.annotate("35.9M\n(292$\\times$)", xy=(8, ex_p[-1]), xytext=(6.65, 1.05e6), fontsize=6.7, color=PALETTE["red_strong"], ha="center",
                arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=0.85, connectionstyle="arc3,rad=0.18"))
    ax.set_xticks(ns)
    ax.set_xlim(1.65, 8.35)
    ax.set_ylim(1.4e4, 1.3e8)
    ax.set_xlabel(r"System qubits $N$")
    ax.set_ylabel("Trainable parameters (log)")
    ax.set_title(r"(b) Exponential wall vs. $O(1)$ HQWM", loc="left", pad=4)
    ax.tick_params(axis="y", right=False)
    ax2 = ax.twinx()
    ax2.spines["right"].set_color(PALETTE["teal"])
    ax2.plot(ns, s_ent, color=PALETTE["teal"], marker="s", ls="--", lw=1.45, markersize=4.2, label=r"Half-chain $S(\rho_A)$")
    ax2.set_ylim(0.7, 3.35)
    ax2.set_ylabel(r"Half-chain entropy $S(\rho_A)$ (bits)", color=PALETTE["teal"])
    ax2.tick_params(axis="y", colors=PALETTE["teal"], direction="in", length=3.0)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.5, handlelength=1.7)

    # Panel (c): Zero-shot size extrapolation (Train N=4,6 -> Test Exact N=8)
    ax = axes[1, 0]
    style_bar_ax(ax)
    zs = d.get("exp1c_zero_shot_n46_to_n8", {}).get("models", {})
    m_order = [m for m in ["HQWM", "LPDO_MPO_chi8", "LPDO_MPO_chi4", "MarkovianQWM", "SeparableQWM", "LocalClassicalConvGRU"] if m in zs]
    x = np.arange(len(m_order))
    w = 0.36
    up_v = [zs[m]["zs_n8_unseen_pulse_mae_mean"] for m in m_order]
    up_e = [zs[m]["zs_n8_unseen_pulse_mae_std"] for m in m_order]
    od_v = [zs[m]["zs_n8_ood_bath_mae_mean"] for m in m_order]
    od_e = [zs[m]["zs_n8_ood_bath_mae_std"] for m in m_order]
    ax.bar(x - w / 2, up_v, w, yerr=up_e, color=PALETTE["blue_secondary"], edgecolor="#222222", lw=0.6, hatch="///", capsize=1.8, error_kw={"lw": 0.7}, label="Unseen pulses")
    ax.bar(x + w / 2, od_v, w, yerr=od_e, color=PALETTE["blue_main"], edgecolor="#222222", lw=0.6, capsize=1.8, error_kw={"lw": 0.7}, label="OOD baths")
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_STYLE[m][3] for m in m_order], rotation=28, ha="right", rotation_mode="anchor", fontsize=7.0)
    ax.set_ylim(0.0, 0.148)
    ax.set_ylabel(r"Zero-shot $N=8$ MAE")
    ax.set_title(r"(c) Zero-shot transfer ($N = 4, 6 \to 8$)", loc="left", pad=4)
    ax.legend(loc="upper left", fontsize=6.8)

    # Panel (d): Exact bosonic Fock-space RC bath universality (N=4, d_b=4)
    ax = axes[1, 1]
    style_bar_ax(ax)
    bos = d.get("exp1b_bosonic_rc_universality", {}).get("models", {})
    b_order = [m for m in ["HQWM", "LPDO_MPO_chi8", "MarkovianQWM", "SeparableQWM", "LocalClassicalConvGRU"] if m in bos]
    xb = np.arange(len(b_order))
    b_up = [bos[m]["unseen_pulse_mae_mean"] for m in b_order]
    b_upe = [bos[m]["unseen_pulse_mae_std"] for m in b_order]
    b_od = [bos[m]["ood_bath_mae_mean"] for m in b_order]
    b_ode = [bos[m]["ood_bath_mae_std"] for m in b_order]
    ax.bar(xb - w / 2, b_up, w, yerr=b_upe, color=PALETTE["green_2"], edgecolor="#222222", lw=0.6, hatch="///", capsize=1.8, error_kw={"lw": 0.7}, label="Unseen pulses")
    ax.bar(xb + w / 2, b_od, w, yerr=b_ode, color=PALETTE["teal"], edgecolor="#222222", lw=0.6, capsize=1.8, error_kw={"lw": 0.7}, label="OOD baths")
    ax.set_xticks(xb)
    ax.set_xticklabels([MODEL_STYLE[m][3] for m in b_order], rotation=28, ha="right", rotation_mode="anchor", fontsize=7.0)
    ax.set_ylim(0.0, 0.205)
    ax.set_ylabel("Observable MAE")
    ax.set_title(r"(d) Bosonic RC bath ($N = 4, d_b = 4$)", loc="left", pad=4)
    ax.legend(loc="upper left", fontsize=6.8)

    save_pub(fig, fig_dir / "fig2_scaling_and_universality")


def make_fig3_assimilation(res_dir: Path, fig_dir: Path):
    """Fig. 3: Narrow 3-basis interface compression & finite-shot 4D-Var environment assimilation."""
    p = res_dir / "exp2_interface_and_4dvar.json"
    if not p.exists():
        print("Skipping Fig. 3 (exp2 JSON missing)")
        return
    d = json.loads(p.read_text())
    fig, axes = plt.subplots(1, 3, figsize=(7.45, 2.25))
    fig.subplots_adjust(wspace=0.38, top=0.78)

    # Panel (a): Narrow 3-basis vs Full 3^N tomography (N=2, 4)
    ax = axes[0]
    style_bar_ax(ax)
    ic = d["exp2a_interface_compression"]
    cats = [r"$N=2$" + "\n(3 vs. 9)", r"$N=4$" + "\n(3 vs. 81)"]
    x = np.arange(2); w = 0.34
    narrow = [ic[f"N={n}"]["HQWM_Narrow3Basis"]["ood_bath_mae_mean"] for n in (2, 4)]
    narrow_e = [ic[f"N={n}"]["HQWM_Narrow3Basis"]["ood_bath_mae_std"] for n in (2, 4)]
    full = [ic[f"N={n}"]["HQWM_FullTomo"]["ood_bath_mae_mean"] for n in (2, 4)]
    full_e = [ic[f"N={n}"]["HQWM_FullTomo"]["ood_bath_mae_std"] for n in (2, 4)]
    ax.bar(x - w / 2, narrow, w, yerr=narrow_e, color=PALETTE["blue_main"], edgecolor="#222222", lw=0.6, capsize=1.8, error_kw={"lw": 0.7}, label="3-basis HQWM")
    ax.bar(x + w / 2, full, w, yerr=full_e, color=PALETTE["neutral"], edgecolor="#222222", lw=0.6, hatch="///", capsize=1.8, error_kw={"lw": 0.7}, label=r"Full $3^N$ tomo.")
    ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=7.5)
    ax.set_ylim(0.0, 0.21)
    ax.set_ylabel("OOD bath MAE")
    ax.set_title("(a) 3-basis interface", loc="left", pad=4)
    ax.legend(loc="upper right", fontsize=6.4, handlelength=1.4, labelspacing=0.18)

    # Panel (b): Finite-shot 4D-Var forecast curves (N=6, 4096 shots/basis)
    ax = axes[1]
    style_line_ax(ax)
    da6 = d["exp2b_finite_shot_4dvar"]["N=6"]["by_shots"]["4096"]["models"]
    ks = [0, 2, 4, 6, 8]
    handles_bc, labels_bc = [], []
    for mkey in ["HQWM", "MarkovianQWM", "SeparableQWM", "LocalClassicalGRU"]:
        if mkey in da6:
            col, mk, ls, lbl = MODEL_STYLE[mkey]
            ys = [da6[mkey][f"k={k}"]["future_mae_mean"] for k in ks]
            es = [da6[mkey][f"k={k}"]["future_mae_std"] for k in ks]
            eb = ax.errorbar(ks, ys, yerr=es, color=col, marker=mk, ls=ls, markersize=4.4, lw=(1.9 if mkey == "HQWM" else 1.25), capsize=1.8, elinewidth=0.75, label=lbl)
            handles_bc.append(eb); labels_bc.append(lbl)
    ax.set_xticks(ks)
    ax.set_xlim(-0.4, 8.4)
    ax.set_ylim(0.065, 0.105)
    ax.set_xlabel(r"Assimilated steps $k$")
    ax.set_ylabel(r"Future MAE ($t \in [8, 16]$)")
    ax.set_title(r"(b) 4D-Var ($N = 6$, $4{,}096$ shots)", loc="left", pad=4)

    # Panel (c): Hidden bath memory eta inversion MAE across shot budgets (N=6, k=8)
    ax = axes[2]
    style_bar_ax(ax)
    shots_lbl = ["1024", "4096", "inf"]
    hatches_c = ["", "//", "..", "\\\\"]
    x = np.arange(len(shots_lbl)); w = 0.19
    for idx, mkey in enumerate(["HQWM", "MarkovianQWM", "SeparableQWM", "LocalClassicalGRU"]):
        vals = [d["exp2b_finite_shot_4dvar"]["N=6"]["by_shots"][s]["models"][mkey]["k=8"]["eta_mae_mean"] for s in shots_lbl]
        col, _, _, _ = MODEL_STYLE[mkey]
        ax.bar(x + (idx - 1.5) * w, vals, w, color=col, edgecolor="#222222", lw=0.55, hatch=hatches_c[idx])
    ax.set_xticks(x); ax.set_xticklabels([r"$1{,}024$", r"$4{,}096$", r"$\infty$"], fontsize=7.6)
    ax.set_ylim(0.0, 0.255)
    ax.set_xlabel("Shots per Pauli basis")
    ax.set_ylabel(r"Memory $\eta$ inversion MAE")
    ax.set_title(r"(c) Bath $\eta$ recovery ($N = 6, k = 8$)", loc="left", pad=4)

    fig.legend(handles_bc, labels_bc, loc="upper center", bbox_to_anchor=(0.66, 0.995), ncol=4, fontsize=6.8, columnspacing=1.0, handlelength=1.7)
    save_pub(fig, fig_dir / "fig3_interface_and_4dvar")


def make_fig4_control(res_dir: Path, fig_dir: Path):
    """Fig. 4: Thermodynamically constrained quantum control & unknown-bath MPC."""
    p = res_dir / "exp3_control_and_mpc.json"
    if not p.exists():
        print("Skipping Fig. 4 (exp3 JSON missing)")
        return
    d = json.loads(p.read_text())
    r4 = d["results"]["N=4"]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.30))
    fig.subplots_adjust(wspace=0.35)

    # Panel (a): OOD transport & revival harvesting true yield (N=4, 32 cases x 5 seeds)
    ax = axes[0]
    style_bar_ax(ax)
    ood4 = r4["control_regimes"]["ood_transport"]
    rev4 = r4["control_regimes"]["revival_harvesting"]
    pkeys = ["HQWM_LCB", "HQWM_CEM", "HQWM_StaticKMS_LCB", "SeparableQWM_LCB", "MarkovianQWM_LCB", "LocalClassicalGRU_LCB"]
    plbls = ["HQWM-LCB", "HQWM-CEM", "Static KMS", "Separable", "Markovian", "Conv-GRU"]
    x = np.arange(len(pkeys)); w = 0.36
    ty_ood = [ood4["planners"][k]["true_yield"] for k in pkeys]
    ty_rev = [rev4["planners"][k]["true_yield"] for k in pkeys]
    ax.bar(x - w / 2, ty_ood, w, color=PALETTE["blue_main"], edgecolor="#222222", lw=0.55, label="OOD transport")
    ax.bar(x + w / 2, ty_rev, w, color=PALETTE["teal"], edgecolor="#222222", lw=0.55, hatch="///", label="Revival ($T{=}10$)")
    ax.axhline(ood4["zero_control_mean"], color=PALETTE["gray_dark"], ls=":", lw=0.95, label="Zero (transp.)")
    ax.axhline(ood4["exact_grape_oracle_mean"], color="#111111", ls="--", lw=0.95, label="Exact GRAPE")
    ax.set_xticks(x); ax.set_xticklabels(plbls, rotation=36, ha="right", rotation_mode="anchor", fontsize=6.9)
    ax.set_ylim(0.32, 0.88)
    ax.set_ylabel("Exact-simulator yield")
    ax.set_title(r"(a) Open-loop yield ($N = 4$)", loc="left", pad=4)
    ax.legend(loc="upper right", ncol=2, fontsize=5.4, columnspacing=0.55, handlelength=1.25, labelspacing=0.16)

    # Panel (b): Planning imagination gap |Pred - True| across N=4 OOD & Revival
    ax = axes[1]
    style_bar_ax(ax)
    gkeys = ["HQWM_LCB", "HQWM_CEM", "HQWM_Unreg_Single", "HQWM_UnconstrainedDamp_LCB", "SeparableQWM_LCB", "LocalClassicalGRU_LCB"]
    glbls = ["HQWM-LCB", "HQWM-CEM", "Unreg. single", "Unconstr. damp", "Separable", "Conv-GRU"]
    xg = np.arange(len(gkeys)); w = 0.36
    g_ood = [ood4["planners"][k]["imagination_gap"] for k in gkeys]
    g_rev = [rev4["planners"][k]["imagination_gap"] for k in gkeys]
    ax.bar(xg - w / 2, g_ood, w, color=PALETTE["blue_main"], edgecolor="#222222", lw=0.55, label="OOD transport")
    ax.bar(xg + w / 2, g_rev, w, color=PALETTE["red_2"], edgecolor="#222222", lw=0.55, hatch="///", label="Revival ($T{=}10$)")
    ax.set_xticks(xg); ax.set_xticklabels(glbls, rotation=36, ha="right", rotation_mode="anchor", fontsize=6.9)
    ax.set_ylim(0.0, 0.160)
    ax.set_ylabel(r"Imagination gap $|\hat{Y} - Y|$")
    ax.set_title(r"(b) Planning calibration ($N = 4$)", loc="left", pad=4)
    ax.legend(loc="upper left", fontsize=6.0, handlelength=1.35, labelspacing=0.18)

    # Panel (c): End-to-end unknown-bath MPC (N=4, 4096 shots/basis, T=20)
    ax = axes[2]
    style_bar_ax(ax)
    mpc = r4["unknown_bath_mpc_4096shots"]
    m_lbls = ["Zero", "Markov MPC", "GRU MPC", "Prior OL", "HQWM MPC", "Known bath"]
    m_vals = [
        mpc["zero_control_mean"],
        mpc["MarkovianQWM_MPC"]["true_yield_mean"],
        mpc["LocalClassicalGRU_MPC"]["true_yield_mean"],
        mpc["open_loop_prior_hqwm"],
        mpc["HQWM_MPC"]["true_yield_mean"],
        mpc["known_bath_hqwm_ceiling"],
    ]
    m_cols = [PALETTE["neutral"], PALETTE["teal"], PALETTE["red_strong"], PALETTE["gray_dark"], PALETTE["blue_main"], PALETTE["green_3"]]
    xm = np.arange(len(m_lbls))
    ax.bar(xm, m_vals, width=0.64, color=m_cols, edgecolor="#222222", lw=0.6)
    for i_m, v_m in enumerate(m_vals):
        ax.text(i_m, v_m + 0.0045, f"{v_m:.3f}", ha="center", va="bottom", fontsize=6.2, fontweight=("bold" if i_m == 4 else "normal"))
    ax.set_xticks(xm); ax.set_xticklabels(m_lbls, rotation=36, ha="right", rotation_mode="anchor", fontsize=6.9)
    ax.set_ylim(0.35, 0.560)
    ax.set_ylabel("Exact-simulator yield")
    ax.set_title(r"(c) Unknown-bath MPC ($4{,}096$ shots)", loc="left", pad=4)

    save_pub(fig, fig_dir / "fig4_control_and_mpc")


def make_fig5_hardware(res_dir: Path, fig_dir: Path):
    """Fig. 5: Bidirectional WM <-> QC validation on IBM 156-qubit Heron r2 (N=4, 8, 16)."""
    p_sim = res_dir / "exp4a_noise_sim.json"
    p_live = res_dir / "exp4b_live_heron_results.json"
    if not (p_sim.exists() and p_live.exists()):
        print("Skipping Fig. 5 (exp4a or exp4b JSON missing)")
        return
    ds = json.loads(p_sim.read_text())["exp4a_noise_sweep"]
    dl = json.loads(p_live.read_text())

    fig, axes = plt.subplots(1, 3, figsize=(7.45, 2.22))
    fig.subplots_adjust(wspace=0.36)

    # Panel (a): Excess hardware-induced MAE above clean HQWM
    ax = axes[0]
    style_bar_ax(ax)
    p2qs = [0.002, 0.005, 0.010]
    x = np.arange(len(p2qs)); w = 0.19
    for idx, (key, col, htc, lbl) in enumerate([
        ("raw_noisy_mae_mean", PALETTE["red_strong"], "", "Raw noisy"),
        ("rem_mae_mean", PALETTE["neutral"], "///", "REM (M3)"),
        ("zne_3x_mae_mean", PALETTE["teal"], "...", r"ZNE ($3\times$)"),
        ("wm_to_qc_adapt_mae_mean", PALETTE["blue_main"], "", r"WM$\to$QC ($0\times$)"),
    ]):
        vals = [1e3 * (ds[f"p2q={p:.3f}"][key] - ds[f"p2q={p:.3f}"]["clean_hqwm_mae"]) for p in p2qs]
        ax.bar(x + (idx - 1.5) * w, vals, w, color=col, edgecolor="#222222", lw=0.55, hatch=htc, label=lbl)
    ax.set_xticks(x); ax.set_xticklabels(["0.2%", "0.5%", "1.0%"])
    ax.set_ylim(0, 4.55)
    ax.set_xlabel(r"2Q $\mathtt{CZ}$ error $p_{2q}$")
    ax.set_ylabel(r"Excess hardware MAE ($\times 10^{-3}$)")
    ax.set_title("(a) Calibrated Heron r2 noise", loc="left", pad=4)
    ax.legend(loc="upper left", ncol=2, fontsize=6.0, columnspacing=0.55, handlelength=1.3, labelspacing=0.18)

    # Panel (b): Live Heron r2 scaling across N=4, 8, 16 with 95% bootstrap CIs & drop annotations
    ax = axes[1]
    style_bar_ax(ax)
    q1 = dl["Q1_N4_rollout"]; q2 = dl["Q2_N4_adapt_and_control"]
    q3 = dl["Q3_N8_zeroshot_scaling"]["metrics"]; q4 = dl["Q4_N16_zeroshot_scaling"]["metrics"]
    cats = [r"$N=4$" + "\n(3 vs. 81)", r"$N=8$" + "\n(3 vs. 6.6k)", r"$N=16$" + "\n(3 vs. 43M)"]
    x = np.arange(3); w = 0.19

    def _ci_err(rec):
        m = rec["mae"]
        lo, hi = rec["mae_ci95"]
        return [max(0.0, m - lo), max(0.0, hi - m)]

    raw_recs = [q1["hqwm_raw"], q3["hqwm_raw"], q4["hqwm_raw"]]
    rem_recs = [q1["hqwm_rem"], q3["hqwm_rem"], q4["hqwm_rem"]]
    ad_recs = [q2["wm_to_qc_adapted_rem"], q3["adapt_rem"], q4["adapt_rem"]]
    sep_recs = [q1["separable_0cz_rem"], q3["sep_rem"], q4["sep_rem"]]

    for idx, (recs, col, htc, lbl) in enumerate([
        (raw_recs, PALETTE["red_strong"], "", "Live raw"),
        (rem_recs, PALETTE["neutral"], "///", "Live REM"),
        (ad_recs, PALETTE["blue_main"], "", r"Live WM$\to$QC"),
        (sep_recs, PALETTE["violet"], "...", "Live 0-CZ sep."),
    ]):
        vals = [r["mae"] for r in recs]
        errs = np.array([_ci_err(r) for r in recs]).T
        ax.bar(x + (idx - 1.5) * w, vals, w, yerr=errs, capsize=1.6, error_kw={"lw": 0.65}, color=col, edgecolor="#222222", lw=0.55, hatch=htc, label=lbl)

    drops = [q2["error_drop_vs_q1_raw_pct"], dl["Q3_N8_zeroshot_scaling"]["error_drop_adapt_vs_raw_pct"], dl["Q4_N16_zeroshot_scaling"]["error_drop_adapt_vs_raw_pct"]]
    for i_x, (rec, dr) in enumerate(zip(ad_recs, drops)):
        ax.text(i_x + 0.5 * w, 0.50 * rec["mae"], f"$-${dr:.0f}%", ha="center", va="center", rotation=90, fontsize=5.8, color="white")

    ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=6.9)
    ax.set_ylim(0, 0.315)
    ax.set_ylabel("Live hardware MAE")
    ax.set_title("(b) Live Heron r2 processor", loc="left", pad=4)
    ax.legend(loc="upper right", ncol=2, fontsize=5.8, columnspacing=0.55, handlelength=1.25, labelspacing=0.18)

    # Panel (c): Live hardware control yields (N=4, T=10 revival)
    ax = axes[2]
    style_bar_ax(ax)
    cl = q2["live_control_yields"]
    ckeys = ["zero", "cw", "markovian", "hqwm"]
    clbls = ["Zero", "CW", "Markov.", "HQWM"]
    xc = np.arange(4); w = 0.35
    live_y = [cl[k]["live_yield_mean"] for k in ckeys]
    exact_y = [cl[k]["exact_sim_yield_mean"] for k in ckeys]
    ax.bar(xc - w / 2, exact_y, w, color=PALETTE["neutral"], edgecolor="#222222", lw=0.6, hatch="///", label="Exact sim.")
    ax.bar(xc + w / 2, live_y, w, color=PALETTE["blue_main"], edgecolor="#222222", lw=0.6, label="Live QPU")
    ax.set_xticks(xc); ax.set_xticklabels(clbls, fontsize=7.3)
    ax.set_ylim(0, 0.71)
    ax.set_ylabel("Target-site yield")
    ax.set_title(r"(c) Live hardware control ($N = 4$)", loc="left", pad=4)
    ax.legend(loc="upper left", fontsize=6.4, labelspacing=0.18)

    save_pub(fig, fig_dir / "fig5_heron_hardware")


def make_fig6_diagnostics(res_dir: Path, fig_dir: Path):
    """Fig. 6: Representative OOD non-Markovian trace, finite-shot 4D-Var calibration, and live 16-qubit Heron r2 parity."""
    p = res_dir / "fig_diagnostics_cache.json"
    if not p.exists():
        print("Skipping Fig. 6 (fig_diagnostics_cache.json missing)")
        return
    d = json.loads(p.read_text())

    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1, 3, figsize=(7.55, 2.20), gridspec_kw=dict(width_ratios=[1.12, 1.0, 1.04], wspace=0.36)
    )

    # Panel (a): Representative OOD non-Markovian trace + Stinespring reservoir charging
    style_line_ax(ax_a)
    pa = d["panel_a_trajectory"]
    ts = np.array(pa["times"])
    ax_a.plot(ts, pa["exact_nm_pop"], color="#111111", lw=1.7, ls="-", label="Exact non-Markovian", zorder=5)
    ax_a.plot(ts, pa["exact_eta0_pop"], color=PALETTE["gray_mid"], lw=1.15, ls=":", label=r"Exact Markov. ($\eta{=}0$)", zorder=3)
    ax_a.plot(ts, pa["hqwm_pop"], color=PALETTE["blue_main"], lw=1.6, ls="-", marker="o", markevery=2, markersize=3.1, label="HQWM", zorder=6)
    ax_a.plot(ts, pa["markovian_pop"], color=PALETTE["teal"], lw=1.25, ls="--", label="Markovian QWM", zorder=4)
    nb = np.array(pa["hqwm_nb"])
    ax_a.fill_between(ts, pa["p_th"], nb, color=PALETTE["green_2"], alpha=0.35, zorder=2)
    ax_a.plot(ts, nb, color=PALETTE["green_3"], lw=1.25, ls="-.", label=r"Reservoir $\bar{n}_b(t)$", zorder=4)
    ax_a.axhline(pa["p_th"], color=PALETTE["red_strong"], lw=0.75, ls=":", alpha=0.85)
    ax_a.text(ts[-1] * 0.97, pa["p_th"] + 0.012, r"$p_{\mathrm{th}}$", fontsize=6.4, color=PALETTE["red_strong"], ha="right")
    ax_a.set_xlim(0, ts[-1])
    ax_a.set_ylim(0.0, 0.76)
    ax_a.set_xlabel(r"Evolution time $t$")
    ax_a.set_ylabel(r"Mean $\bar{p}_{\mathrm{sys}}(t)$ & $\bar{n}_b(t)$")
    ax_a.set_title(r"(a) OOD non-Markovian trace ($N=4$)", loc="left", pad=4)
    ax_a.legend(loc="upper left", fontsize=5.3, handlelength=1.45, labelspacing=0.16, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")

    # Panel (b): Finite-shot 4D-Var coupling calibration (48 unknown baths, 4096 shots, k=8)
    style_line_ax(ax_b)
    pb = d["panel_b_4dvar_calibration"]
    lt = np.array(pb["lam_true"])
    lh = np.array(pb["lam_hqwm"])
    lm = np.array(pb["lam_markovian"])
    grid = np.linspace(0.45, 1.55, 50)
    ax_b.fill_between(grid, grid - 0.10, grid + 0.10, color=PALETTE["blue_main"], alpha=0.09, zorder=1, label=r"$\pm 0.10$ band")
    ax_b.plot(grid, grid, color="#222222", lw=0.95, ls="--", zorder=2, label=r"Ideal $\hat{\lambda}=\lambda$")
    ax_b.scatter(lt, lm, s=13, marker="^", facecolor="none", edgecolor=PALETTE["teal"], lw=0.75, alpha=0.65, zorder=3,
                 label=f"Markovian ($r={pb['markovian_lam_r']:.2f}$)")
    ax_b.scatter(lt, lh, s=18, marker="o", facecolor=PALETTE["blue_secondary"], edgecolors="none", linewidths=0, alpha=0.80, zorder=4,
                 label=f"HQWM ($r={pb['hqwm_lam_r']:.2f}$)")
    ax_b.text(
        0.96, 0.05,
        f"Coupling MAE:\nHQWM {pb['hqwm_lam_mae']:.3f} vs.\nMarkov. {pb['markovian_lam_mae']:.3f}",
        transform=ax_b.transAxes, ha="right", va="bottom", fontsize=5.2, color="#222222",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD3DC", lw=0.6),
    )
    ax_b.set_xlim(0.48, 1.52)
    ax_b.set_ylim(0.45, 1.58)
    ax_b.set_xlabel(r"True bath coupling $\lambda$")
    ax_b.set_ylabel(r"4D-Var inferred $\hat{\lambda}$ ($k=8$)")
    ax_b.set_title(r"(b) Finite-shot 4D-Var inference", loc="left", pad=4)
    ax_b.legend(loc="upper left", fontsize=5.2, handlelength=1.3, labelspacing=0.16, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")

    # Panel (c): Live 16-qubit IBM Heron r2 parity scatter across all 156 measured local observables (t=2,4)
    style_line_ax(ax_c)
    pc = d["panel_c_live_n16_parity"]
    ref = np.array(pc["ref"])
    raw = np.array(pc["raw"])
    adp = np.array(pc["adapt"])
    g2 = np.linspace(-0.85, 0.92, 50)
    ax_c.plot(g2, g2, color="#222222", lw=0.95, ls="--", zorder=2, label="Ideal (slope 1.00)")
    ax_c.scatter(ref, raw, s=11, marker="s", facecolor="none", edgecolor=PALETTE["red_strong"], lw=0.65, alpha=0.58, zorder=3,
                 label=f"Live raw (slope {pc['raw_slope']:.2f})")
    ax_c.scatter(ref, adp, s=13, marker="o", facecolor=PALETTE["blue_secondary"], edgecolors="none", linewidths=0, alpha=0.70, zorder=4,
                 label=f"WM$\\to$QC (slope {pc['adapt_slope']:.2f})")
    ax_c.plot(g2, pc["raw_slope"] * g2 + pc["raw_intercept"], color=PALETTE["red_strong"], lw=1.15, ls=":", zorder=5)
    ax_c.plot(g2, pc["adapt_slope"] * g2 + pc["adapt_intercept"], color=PALETTE["blue_main"], lw=1.35, ls="-", zorder=6)
    ax_c.text(
        0.96, 0.05,
        f"156 live obs ($t{{=}}2,4$):\nRaw: $r={pc['raw_r']:.2f}$, MAE {pc['raw_mae']:.3f}\nWM$\\to$QC: $r={pc['adapt_r']:.2f}$, MAE {pc['adapt_mae']:.3f}",
        transform=ax_c.transAxes, ha="right", va="bottom", fontsize=5.1, color="#222222",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD3DC", lw=0.6),
    )
    ax_c.set_xlim(-0.82, 0.90)
    ax_c.set_ylim(-0.82, 0.92)
    ax_c.set_xlabel(r"Noiseless $2^{16}$ reference $\langle O_k \rangle$")
    ax_c.set_ylabel(r"Live Heron r2 $\langle O_k \rangle$")
    ax_c.set_title(r"(c) Live 16-qubit Heron r2 parity", loc="left", pad=4)
    ax_c.legend(loc="upper left", fontsize=5.2, handlelength=1.3, labelspacing=0.16, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")

    save_pub(fig, fig_dir / "fig6_physics_diagnostics")


def main():
    apply_aps_style()
    res_dir = Path("results")
    fig_dir = Path("figures")
    make_fig1_pipeline(fig_dir)
    make_fig2_scaling(res_dir, fig_dir)
    make_fig3_assimilation(res_dir, fig_dir)
    make_fig4_control(res_dir, fig_dir)
    make_fig5_hardware(res_dir, fig_dir)
    make_fig6_diagnostics(res_dir, fig_dir)


if __name__ == "__main__":
    main()
