#!/usr/bin/env python3
"""Make every figure of 'Colour limits of Bragg onions' (main text and Supporting Information).

One script, one style sheet (styles/bragg_onion_paper.mplstyle, scripts/paper/paper_style.py),
vector PDFs only. Inputs are the versioned files in data/ (see FIGURE_MANIFEST.csv for the
figure -> script function -> input mapping). Nothing is recomputed: the figures plot stored Mie
and FDTD results; the only processing is the documented passivity screening of the idealized
hollowing sweeps (scripts/paper/screen_hollowing_spectra.py) and unit conversions.

Usage
  python scripts/paper/make_paper_figures.py                 # all figures -> outputs/paper_figures/
  python scripts/paper/make_paper_figures.py --only Fig3 FigS3
  python scripts/paper/make_paper_figures.py --out <overleaf>/figures
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from matplotlib.colors import LogNorm
from matplotlib.patches import Arc, Circle, FancyArrowPatch, Rectangle, Wedge

import paper_style as ps

REPO = ps.REPO
D = REPO / "data"
WS = D / "workstation_exports"
P = D / "paper"
SCRIPT = "scripts/paper/make_paper_figures.py"
LC = ps.LAMBDA_COLOURS


def rel(*paths) -> list[str]:
    return [str(Path(p).relative_to(REPO)) if str(p).startswith(str(REPO)) else str(p) for p in paths]


# ----------------------------------------------------------------------------------------------
# Figure 1: schematic (no data)
# ----------------------------------------------------------------------------------------------
CA, CB = "#2F5F8A", "#CFE0EE"


def _onion(ax, n_dom=14, n_hollow=0, fill=None, R=1.0, xy=(0, 0)):
    dr = R / n_dom
    for i in range(n_dom):
        idx_from_core = n_dom - i
        col = fill if idx_from_core <= n_hollow else (CA if i % 2 == 0 else CB)
        ax.add_patch(Circle(xy, R - i * dr, fc=col, ec="none"))
    ax.add_patch(Circle(xy, R, fc="none", ec="k", lw=0.6))


def fig1(out: Path):
    fig, axs = plt.subplots(1, 3, figsize=(ps.WIDTH_DOUBLE, 58 * ps.MM), gridspec_kw=dict(width_ratios=[1, 1, 1.35]))
    for ax in axs:
        ax.set_aspect("equal"); ax.axis("off")
    ax = axs[0]; _onion(ax); ax.set_xlim(-1.35, 1.35); ax.set_ylim(-1.4, 1.35)
    ax.annotate("", xy=(-1, -1.2), xytext=(1, -1.2), arrowprops=dict(arrowstyle="<->", lw=0.6))
    ax.text(0, -1.27, "$D$", ha="center", va="top")
    ax.annotate("$n_A$", xy=(0.0, 0.965), xytext=(0.55, 1.2), arrowprops=dict(arrowstyle="-", lw=0.5), ha="left")
    ax.annotate("$n_B$", xy=(0.0, -0.895), xytext=(0.6, -1.02), arrowprops=dict(arrowstyle="-", lw=0.5), ha="left", va="center")
    ax.set_title("Intact: $N$ domains, $n_jd_j=\\lambda_0/4$")
    ps.panel_label(ax, "a", x=0.02, y=0.98)
    ax = axs[1]; _onion(ax, n_hollow=8, fill="#9A9A9A"); ax.set_xlim(-1.35, 1.35); ax.set_ylim(-1.4, 1.35)
    ax.text(0, 0, "$n_\\mathrm{fill}+\\mathrm{i}\\kappa_\\mathrm{fill}$\n(air or absorber)", ha="center", va="center", fontsize=6)
    ax.annotate("", xy=(1.0, -1.2), xytext=(0.43, -1.2), arrowprops=dict(arrowstyle="<->", lw=0.6))
    ax.text(0.71, -1.27, "$N_\\mathrm{rem}$ domains", ha="center", va="top")
    ax.set_title("Hollow: outer reflector retained")
    ps.panel_label(ax, "b", x=0.02, y=0.98)
    ax = axs[2]; R = 0.55
    ax.add_patch(Wedge((0, 0), 1.25, 90, 270, fc="#6AA6D8", alpha=0.25, ec="none"))
    ax.add_patch(Wedge((0, 0), 1.25, -90, 90, fc="#E3A35B", alpha=0.25, ec="none"))
    _onion(ax, n_dom=8, R=R)
    for y in (-0.45, -0.15, 0.15, 0.45):
        ax.add_patch(FancyArrowPatch((-2.05, y), (-1.35, y), arrowstyle="-|>", mutation_scale=7, lw=0.8, color="k"))
    ax.text(-1.7, 0.6, "plane wave\n$\\mathbf{k}_\\mathrm{i}$", ha="center", va="bottom", fontsize=6.5)
    ax.plot([0, 0], [-1.25, 1.25], color="0.4", lw=0.5, ls="--")
    th = np.deg2rad(140)
    ax.add_patch(FancyArrowPatch((0, 0), (-1.1 * np.cos(np.pi - th), 1.1 * np.sin(th)), arrowstyle="-|>", mutation_scale=7, lw=0.7, color="#1F5F9A"))
    ax.plot([0, 1.05], [0, 0], color="0.3", lw=0.5)
    ax.add_patch(Arc((0, 0), 0.7, 0.7, theta1=0, theta2=140, lw=0.6, color="0.2"))
    ax.text(0.28, 0.42, "$\\theta$")
    ax.text(-0.95, -1.08, "$Q_\\mathrm{back}$\n$\\theta>90^\\circ$", ha="center", color="#1F5F9A")
    ax.text(0.95, -1.08, "$Q_\\mathrm{fwd}$\n$\\theta<90^\\circ$", ha="center", color="#A8601A")
    ax.set_xlim(-2.15, 1.35); ax.set_ylim(-1.4, 1.35)
    ax.set_title("Reciprocal observable")
    ps.panel_label(ax, "c", x=0.02, y=0.98)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.03, wspace=0.05)
    ps.save(fig, out, f"{SCRIPT}:fig1", ["schematic, no data"])


# ----------------------------------------------------------------------------------------------
# Figure 2: colour limits of idealized Bragg onions
# ----------------------------------------------------------------------------------------------
RM_CSV = REPO / "src/bragg_onion/rosch_macadam_max_chroma_per_hue_1deg.csv"
OPT_CSV = P / "ideal_optima/ideal_optima_parameters.csv"
OPT_SPEC = P / "ideal_optima/ideal_optima_spectra_721theta.csv.gz"
SWEEP_CSV = P / "ideal_optima/optimisation_sweep_colours.csv.gz"
LAM_MARKER = {380: "o", 470: "s", 540: "D", 580: "^", 620: "v", 680: "p", 760: "h", 850: "<"}
# 850 nm optimum re-evaluated without the m*x = j*pi singularity of python-scattnlay (numerical audit,
# scripts/audit/run850b.py): same particle, 380-780 nm, stored and corrected Q_back
OPT850_CORR = P / "ideal_optima/best_case_0850nm_corrected_721theta.csv"


def _load_optima() -> pd.DataFrame:
    """Optima of Figure 2 / Table S1. The colour of the 850 nm design is replaced by the colour of its
    re-evaluated 721-angle spectrum with the singular wavelengths corrected (OPT850_CORR); its stored
    optimisation colour was set by a numerical spike (Q_back = 8.5 at 626 nm). All other rows unchanged."""
    import sys, warnings
    sys.path.insert(0, str(REPO / "src"))
    from bragg_onion.spectrum_colour_props import compute_color_properties
    opt = pd.read_csv(OPT_CSV)
    opt["colour_source"] = "optimisation (181 angles)"
    c = pd.read_csv(OPT850_CORR)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = compute_color_properties(c.wl.to_numpy(float), c.q_corr.to_numpy(float), normalize_input=False)
    lab = {**r["CIELAB"], **r["Performance in Rosch-MacAdam Solid"], **r["Hex"]}
    L, C, h = float(lab["L"]), float(lab["C"]), float(lab["hue_deg"])
    i = opt.index[np.isclose(opt.design_peak_wavelength_nm, 850)][0]
    upd = dict(L=L, C=C, hue_deg=h, a=float(lab["a"]), b=float(lab["b"]),
               eta_C=float(lab["eta_C"]), eta_L=float(lab["eta_L"]), hex=lab["hex"],
               q_collected_geom_max=float(c.q_corr.max()), q_collected_geom_peak_wavelength_nm=float(c.wl[c.q_corr.idxmax()]),
               spectrum_integral=float(np.trapezoid(c.q_corr, c.wl)),
               colour_source="721 angles, singular wavelengths corrected")
    upd["d_opt"] = float(np.hypot(1 - min(upd["eta_C"], 1), 1 - min(upd["eta_L"], 1)))
    for k, v in upd.items():
        opt.loc[i, k] = v
    return opt


def _locus_at(rm, hue):
    i = int(np.argmin(np.abs(((rm.hue_deg - hue + 180) % 360) - 180)))
    return rm.iloc[i]


def fig2(out: Path):
    rm = pd.read_csv(RM_CSV).sort_values("hue_deg")
    opt = _load_optima()
    spec = pd.read_csv(OPT_SPEC)
    W, H = ps.WIDTH_DOUBLE, 100 * ps.MM
    fig = plt.figure(figsize=(W, H))
    A = fig.add_axes([0.075, 0.27, 0.43, 0.71])
    B = fig.add_axes([0.6, 0.745, 0.39, 0.225])
    C = fig.add_axes([0.6, 0.085, 0.39, 0.29])
    # a) a*b* plane (layout of the v2 author figure): polar hue grid, locus with markers every 10 deg,
    #    near-optimal trails, optima (lambda_0 symbol with a star) linked to their hue-matched locus point
    from matplotlib.lines import Line2D
    for r in (25, 50, 75, 100, 125, 150):
        A.add_patch(Circle((0, 0), r, fc="none", ec="0.85", lw=0.4, ls=(0, (2, 2)), zorder=0))
    for hdeg in range(0, 360, 30):
        t = np.deg2rad(hdeg)
        A.plot([0, 160 * np.cos(t)], [0, 160 * np.sin(t)], color="0.9", lw=0.35, zorder=0)
        rr = 152 if hdeg not in (0, 180) else 145
        A.text(rr * np.cos(t), rr * np.sin(t) + (6 if hdeg in (0, 180) else 0), f"{hdeg}°", color="0.55",
               fontsize=5.4, ha="center", va="center", zorder=0, clip_on=True)
    A.axhline(0, color="0.75", lw=0.4, zorder=0); A.axvline(0, color="0.75", lw=0.4, zorder=0)
    a_l = np.r_[rm.a_smooth, rm.a_smooth.iloc[0]]; b_l = np.r_[rm.b_smooth, rm.b_smooth.iloc[0]]
    A.plot(a_l, b_l, color="0.4", lw=0.8, zorder=1)
    lk = rm[(rm.hue_deg.round() % 10) == 0]
    A.scatter(lk.a_smooth, lk.b_smooth, c=list(lk.hex_smooth), s=16, lw=0.3, edgecolors="0.35", zorder=2)
    sweep = pd.read_csv(SWEEP_CSV)
    # isolated-spike tasks (Q_back > 1 anywhere) are numerical artefacts and are not shown
    sweep = sweep[sweep.q_collected_geom_max <= 1.0]
    def alpha(eta_l):
        return float(np.clip(eta_l, 0.08, 1.0))
    # trail: for every index ratio n_A/n_B of the grid, the best candidate (over N, kappa, absorber)
    for _, r in opt.iterrows():
        lam = int(r.design_peak_wavelength_nm)
        g = sweep[np.isclose(sweep.design_peak_wavelength_nm, lam)]
        trail = g.loc[g.groupby("n_A").d_opt.idxmin()].sort_values("n_A")
        A.plot(trail.a, trail.b, color="0.35", lw=0.35, alpha=0.5, zorder=3)
        for _, c in trail.iterrows():
            A.scatter([c.a], [c.b], s=20, marker=LAM_MARKER[lam], c=[c.hex], alpha=alpha(c.eta_L), lw=0.2,
                      edgecolors="0.2", zorder=3)
    for _, r in opt.iterrows():
        lam = int(r.design_peak_wavelength_nm); loc = _locus_at(rm, r.hue_deg)
        flagged = False
        A.plot([r.a, loc.a_smooth], [r.b, loc.b_smooth], color="0.3", lw=0.6, ls=(0, (2, 1.5)), zorder=4)
        # hue-matched point on the locus: same symbol as the design, filled with the optimal colour
        A.scatter([loc.a_smooth], [loc.b_smooth], s=46, marker=LAM_MARKER[lam], c=[loc.hex_smooth],
                  edgecolors="k", linewidths=0.7, zorder=5)
        # optimum: design symbol filled with the rendered colour, white star inside
        A.scatter([r.a], [r.b], s=70, marker=LAM_MARKER[lam], c=[r.hex], edgecolors=("#C00000" if flagged else "k"),
                  linewidths=0.9 if flagged else 0.6, zorder=6)
        A.scatter([r.a], [r.b], s=16, marker="*", c="white", edgecolors="none", zorder=7)
        # label just outside the locus point, radially outwards
        rad = np.hypot(loc.a_smooth, loc.b_smooth)
        lx, ly = loc.a_smooth * (1 + 13 / rad), loc.b_smooth * (1 + 13 / rad)
        A.text(lx, ly, f"{lam}" + ("$^\\dagger$" if flagged else ""), ha="center", va="center", fontsize=5.8,
               zorder=8, bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))
    A.set(xlim=(-185, 160), ylim=(-160, 165), xlabel="$a^*$", ylabel="$b^*$", aspect="equal")
    h = [Line2D([], [], ls="-", color="0.4", marker="o", ms=3.6, mfc="#4C9BE8", mec="0.35", mew=0.3, lw=0.8),
         Line2D([], [], ls="none", marker="s", ms=5, mfc="#2F7FD0", mec="k", mew=0.7),
         Line2D([], [], ls="none", marker="s", ms=6, mfc="#2A4C80", mec="k", mew=0.6),
         Line2D([], [], ls=(0, (2, 1.5)), color="0.3", lw=0.6),
         Line2D([], [], ls="-", color="0.35", lw=0.35, marker="s", ms=3.4, mfc="#2A4C80", mec="0.2", mew=0.2, alpha=0.6)]
    star = Line2D([], [], ls="none", marker="*", ms=3.2, mfc="white", mec="none")
    # keys below panel a (outside the data area, so nothing covers the locus)
    fig.legend([h[0], h[1], (h[2], star), h[3], h[4]],
               ["Rösch–MacAdam locus (markers every 10° of hue)", "hue-matched optimal colour",
                "optimum (best $d_\\mathrm{opt}$)", "link optimum → optimal colour",
                "best design for each $n_A/n_B$ (opacity = $\\eta_L$)"],
               loc="upper left", bbox_to_anchor=(0.005, 0.205), ncol=2, fontsize=5.6, handlelength=1.8,
               columnspacing=1.0, labelspacing=0.35, frameon=False)
    mh = [Line2D([], [], ls="none", marker=LAM_MARKER[l], ms=3.8, mfc="0.6", mec="0.2", mew=0.3) for l in sorted(LAM_MARKER)]
    fig.legend(mh, [f"{l}" for l in sorted(LAM_MARKER)], loc="upper left", bbox_to_anchor=(0.005, 0.105), ncol=8,
               fontsize=5.6, title="design wavelength $\\lambda_0$ (nm), symbol", title_fontsize=5.6,
               handletextpad=0.15, columnspacing=0.55, borderaxespad=0.2, frameon=False, alignment="left")
    K = fig.add_axes([0.41, 0.035, 0.08, 0.014])
    K.imshow(np.linspace(0.08, 1, 64)[None, :] * np.ones((4, 1)), cmap="Greys", vmin=0, vmax=1, aspect="auto",
             extent=(0, 1, 0, 1))
    K.set_yticks([]); K.set_xticks([0, 1], ["0", "≥1"]); K.tick_params(labelsize=5.2, length=1.5, pad=1)
    K.set_title("opacity: $\\eta_L$", fontsize=5.6, pad=2)
    ps.panel_label(A, "a", x=-0.08, y=0.98)
    # b) eta_C and eta_L + swatches + parameters
    x = np.arange(len(opt))
    B.axhline(1, color="0.6", lw=0.5, ls="--")
    for i, (_, r) in enumerate(opt.iterrows()):
        lam = int(r.design_peak_wavelength_nm)
        B.plot(i - 0.13, r.eta_C, "o", ms=4, color=LC[lam], mec="k", mew=0.4)
        B.plot(i + 0.13, r.eta_L, "s", ms=4, mfc="white", mec=LC[lam], mew=0.9)
    B.plot([], [], "o", color="0.4", mec="k", mew=0.4, label="$\\eta_C$ (chroma)")
    B.plot([], [], "s", mfc="white", mec="0.4", mew=0.9, label="$\\eta_L$ (lightness)")
    B.set(xlim=(-0.6, len(opt) - 0.4), ylim=(0, 1.08), ylabel="$\\eta_C$, $\\eta_L$")
    B.set_yticks([0.25, 0.5, 0.75, 1.0], ["", "0.5", "", "1.0"])
    B.set_xticks(x, [f"{int(v)}" for v in opt.design_peak_wavelength_nm])
    B.tick_params(axis="x", length=0, pad=1.5)
    B.legend(loc="lower left", ncol=2, fontsize=6, borderaxespad=0.1)
    tr = B.transData
    for i, (_, r) in enumerate(opt.iterrows()):
        loc = _locus_at(rm, r.hue_deg)
        for j, hexc in enumerate((loc.hex_smooth, r.hex)):
            B.add_patch(Rectangle((i - 0.4, -0.27 - 0.15 * j), 0.8, 0.13, transform=tr, clip_on=False, fc=hexc, ec="0.3", lw=0.3))
        loc_lab = {"none": "–", "low_index": "$B$", "all_layers": "all"}[r.absorber_location]
        kap = "–" if r.k == 0 else f"{1e3 * r.k:.2g}"
        txt = f"{int(r.n_layers)}\n{r.diameter_nm / 1e3:.1f}\n{r.n_A:.3g}\n{kap}\n{loc_lab}"
        B.text(i, -0.47, txt, ha="center", va="top", fontsize=5.8, linespacing=1.2, transform=tr, clip_on=False)
    lab_x = -0.74
    B.text(lab_x, -0.075, "$\\lambda_0$ (nm)", ha="right", va="center", fontsize=5.8, transform=tr)
    B.text(lab_x, -0.205, "locus", ha="right", va="center", fontsize=5.8, transform=tr)
    B.text(lab_x, -0.355, "onion", ha="right", va="center", fontsize=5.8, transform=tr)
    B.text(lab_x, -0.47, "$N$\n$D$ (µm)\n$n_A/n_B$\n$10^3\\kappa$\nabsorber in", ha="right", va="top", fontsize=5.8, linespacing=1.2, transform=tr)
    ps.panel_label(B, "b", x=-0.13, y=0.88)
    # c) spectra; symbols mark the maximum within the colorimetric range
    corr850 = pd.read_csv(OPT850_CORR)
    for lam in sorted(LC):
        s = spec[(spec.design_nm == lam) & (spec.direction == "backward")].sort_values("wavelength_nm")
        C.axvline(lam, color=LC[lam], lw=0.5, ls=":")
        if s.empty:
            continue
        k = float(opt[np.isclose(opt.design_peak_wavelength_nm, lam)].k.iloc[0])
        s = _screen_spec(s.rename(columns={"q_collected": "q_collected_geom"}), lossless=(k == 0))
        wl, q = s.wavelength_nm.to_numpy(), s.q_collected_geom.to_numpy().copy()
        if lam == 850:
            # same particle; inside 380-780 nm the singular wavelengths are re-evaluated (audit)
            m = dict(zip(corr850.wl.round(), corr850.q_corr))
            q = np.array([m.get(round(w), qq) for w, qq in zip(wl, q)])
        C.plot(wl, q, color=LC[lam], lw=0.8)
        vis = (wl >= 380) & (wl <= 780)
        i = int(np.nanargmax(np.where(vis, q, np.nan)))
        C.scatter([wl[i]], [q[i]], s=16, marker=LAM_MARKER[lam], c=[LC[lam]], edgecolors="k", linewidths=0.4, zorder=5)
    for lam in sorted(LC):
        C.text(lam, 1.02, f"{lam}", color=LC[lam], ha="center", va="bottom", fontsize=5.4,
               transform=C.get_xaxis_transform(), rotation=0)
    C.axvspan(300, 380, color="0.93", lw=0); C.axvspan(780, 860, color="0.93", lw=0)
    C.set(xlim=(300, 865), ylim=(0, 0.52), xlabel="wavelength (nm)", ylabel="$Q_\\mathrm{back}$")
    ps.panel_label(C, "c", x=-0.15, y=1.06)
    ps.save(fig, out, f"{SCRIPT}:fig2", rel(RM_CSV, OPT_CSV, OPT_SPEC, SWEEP_CSV, OPT850_CORR))


# ----------------------------------------------------------------------------------------------
# Poynting maps (Figure 3 a,b and Figure S3)
# ----------------------------------------------------------------------------------------------
PDIR = P / "tidy3d/poynting"
POY = {
    "high470": ("D8um_high_contrast_n2p50_n1p00", 470, "high contrast 2.50/1.00", 8),
    "high550": ("D8um_high_contrast_n2p50_n1p00", 550, "high contrast 2.50/1.00", 8),
    "high650": ("D8um_high_contrast_n2p50_n1p00", 650, "high contrast 2.50/1.00", 8),
    "mid470": ("D8um_medium_contrast_n1p62_n1p50", 470, "moderate contrast 1.62/1.50", 8),
    "low470": ("D8um_low_contrast_n1p62_n1p60", 470, "low contrast 1.62/1.60", 8),
    "mid470_4um": ("D4um_medium_contrast_n1p62_n1p50", 470, "moderate contrast 1.62/1.50", 4),
}


def _load_poy(key):
    case, wl, label, diam = POY[key]
    z = np.load(PDIR / f"{case}_{wl}nm_xy.npz")
    return dict(x=z["x_um"], y=z["y_um"], Sx=z["Sx"], Sy=z["Sy"], S=z["Sabs"], radii=z["radii_um"], wl=wl, label=label,
                diam=diam, file=PDIR / f"{case}_{wl}nm_xy.npz", direction=str(z["source_direction"]))


def _poy_norm(maps):
    v = np.concatenate([m["S"][np.isfinite(m["S"]) & (m["S"] > 0)] for m in maps])
    return LogNorm(np.percentile(v, 0.5), np.percentile(v, 99.7), clip=True)


def _draw_poy(ax, m, norm, show_layers=True, arrow_scale=16, arrow_width=0.006):
    im = ax.pcolormesh(m["x"], m["y"], m["S"], cmap="magma", norm=norm, shading="auto", rasterized=True)
    u, v = m["Sx"], m["Sy"]; mag = np.hypot(u, v)
    st = max(1, min(mag.shape) // 10)
    U, V, M = u[::st, ::st], v[::st, ::st], mag[::st, ::st]
    good = M >= np.nanpercentile(mag, 70)
    ax.quiver(m["x"][::st], m["y"][::st], np.where(good, U / np.maximum(M, 1e-30), np.nan),
              np.where(good, V / np.maximum(M, 1e-30), np.nan), color="white", edgecolor="k", linewidth=0.2,
              angles="xy", scale_units="width", scale=arrow_scale, width=arrow_width, headwidth=3.5, headlength=4, headaxislength=3.6,
              pivot="mid", zorder=5)
    if show_layers:
        ax.add_patch(Circle((0, 0), m["radii"][-1], fill=False, ec="white", lw=0.5, alpha=0.8, zorder=6))
        ax.add_patch(Circle((0, 0), m["radii"][len(m["radii"]) // 2], fill=False, ec="white", lw=0.3, ls=":", alpha=0.6, zorder=6))
    h = max(abs(m["x"]).max(), abs(m["y"]).max())
    ax.set(xlim=(-h, h), ylim=(-h, h), aspect="equal")
    # incident direction (Tidy3D TFSF source propagates along -y: from the top)
    ax.annotate("", xy=(0.9, 0.78), xytext=(0.9, 0.96), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color="white", lw=0.8, mutation_scale=6))
    ax.text(0.84, 0.95, "$\\mathbf{k}_\\mathrm{i}$", color="white", transform=ax.transAxes, ha="right", va="top", fontsize=6)
    return im


# ----------------------------------------------------------------------------------------------
# Figure 3: why Bragg onions can be hollowed
# ----------------------------------------------------------------------------------------------
HOL = P / "hollowing/hollowing_retention_screened.csv"
HOL_SPEC = P / "hollowing/hollowing_spectra_screened.csv.gz"
HOL_THR = P / "hollowing/hollowing_thresholds_screened.csv"


def fig3(out: Path):
    maps = [_load_poy("high470"), _load_poy("mid470")]
    norm = _poy_norm([_load_poy(k) for k in POY])  # same scale as Figure S3
    r = pd.read_csv(HOL); thr = pd.read_csv(HOL_THR)
    fig = plt.figure(figsize=(ps.WIDTH_DOUBLE, 128 * ps.MM))
    # square maps: 56 mm wide on a 170 x 128 mm canvas; colour bar directly right of map b
    mw, mh = 56 / 170, 56 / 128
    for j, (m, lab) in enumerate(zip(maps, "ab")):
        ax = fig.add_axes([0.08 + j * (mw + 0.07), 0.50, mw, mh]); im = _draw_poy(ax, m, norm)
        ax.set_title(f"{m['label']}\n$\\lambda$ = {m['wl']} nm, $D$ = {m['diam']} µm", fontsize=6.5)
        ax.set(xlabel="$x$ (µm)", ylabel="$y$ (µm)" if j == 0 else None)
        ps.panel_label(ax, lab, x=-0.17, y=1.08)
    cax = fig.add_axes([0.08 + 2 * mw + 0.07 + 0.012, 0.50, 0.012, mh]); cb = fig.colorbar(im, cax=cax)
    cb.set_label("$|\\langle\\mathbf{S}\\rangle|$ (arb. u.)")
    gb = fig.add_gridspec(1, 2, left=0.08, right=0.99, top=0.38, bottom=0.08, wspace=0.28)
    C = fig.add_subplot(gb[0, 0]); Dd = fig.add_subplot(gb[0, 1])
    for d, mk, lab in ((470, "o", "470 nm, $n_A/n_B$ = 1.55"), (580, "s", "580 nm, $n_A/n_B$ = 1.129")):
        g = r[r.design_nm == d].sort_values("remaining_A")
        C.plot(g.remaining_A, g.back_int_ret, mk + "-", ms=2.2, color=LC[d], label=lab)
        t90 = int(thr[(thr.design_nm == d) & np.isclose(thr.target, 0.9)].remaining_A_screened.iloc[0])
        y90 = float(g[g.remaining_A == t90].back_int_ret.iloc[0])
        C.annotate(f"{t90}", (t90, y90), xytext=(6, -10), textcoords="offset points", color=LC[d], fontsize=6.5,
                   arrowprops=dict(arrowstyle="-", lw=0.5, color=LC[d]))
        Dd.plot(g.remaining_A, g.fwd_int_ret, mk + "-", ms=2.2, color=LC[d], label=f"{d} nm forward")
        Dd.plot(g.remaining_A, g.back_int_ret, mk, ms=2.2, mfc="white", mec=LC[d], ls=(0, (2, 1.2)), color=LC[d], lw=0.7, label=f"{d} nm backward")
    for y in (0.5, 0.8, 0.9):
        C.axhline(y, color="0.7", lw=0.5, ls=":")
    C.set(xlim=(-1, 61), ylim=(0, 1.05), xlabel="remaining high-index ($A$) domains", ylabel="retained backward integral $R_{B,\\mathrm{int}}$")
    C.legend(loc="lower right")
    ps.panel_label(C, "c")
    Dd.axhline(1, color="0.6", lw=0.5, ls="--")
    Dd.set(xlim=(-1, 61), ylim=(0, 1.55), xlabel="remaining high-index ($A$) domains", ylabel="integral relative to intact particle")
    Dd.legend(loc="lower right", ncol=2, columnspacing=0.8)
    ps.panel_label(Dd, "d")
    ps.save(fig, out, f"{SCRIPT}:fig3", rel(*[m["file"] for m in maps], HOL, HOL_THR))


def _screen_spec(s: pd.DataFrame, lossless: bool = False, max_gap: int = 2) -> pd.DataFrame:
    """Passivity screening for plotted spectra (same policy as screen_hollowing_spectra.py):
    flag Qabs < -1e-6 (or |Qabs| > 1e-6 for lossless particles), interpolate bounded gaps of
    <= max_gap points, leave longer gaps as NaN. Never filters by amplitude."""
    s = s.sort_values("wavelength_nm").copy()
    bad = (s.qabs.abs() > 1e-6) if lossless else (s.qabs < -1e-6)
    q = s.q_collected_geom.where(~bad.values)
    s["q_collected_geom"] = q.interpolate(limit=max_gap, limit_area="inside")
    return s


# ----------------------------------------------------------------------------------------------
# Figure 4: absorbing core
# ----------------------------------------------------------------------------------------------
FILL = WS / "h110_fill_nk_sweep"


def fig4(out: Path):
    m = pd.read_csv(FILL / "publication_analysis/all_case_same_wavelength_metrics.csv")
    summ = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(FILL / "h110_fill_n*/hollow_absorption_summary.csv")))])
    spec = pd.read_csv(FILL / "spectra_long.csv.gz")
    spec["task_hash"] = spec.file.str.extract(r"_([0-9a-f]{20})\.pkl")[0]
    ns = sorted(m.absorber_n.unique()); cmap = plt.get_cmap("Blues")
    col = lambda n: cmap(0.3 + 0.7 * (n - ns[0]) / (ns[-1] - ns[0]))
    sel = [(1.2, 0.0005, "i"), (1.2, 0.001, "ii"), (1.33, 0.001, "iii")]
    lab_off = {"i": (-9, 3), "ii": (6, -7), "iii": (6, -3)}
    fig = plt.figure(figsize=(ps.WIDTH_DOUBLE, 105 * ps.MM))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.15, 1, 1], left=0.07, right=0.99, top=0.96, bottom=0.09, wspace=0.42, hspace=0.32)
    A = fig.add_subplot(gs[:, 0]); B = fig.add_subplot(gs[0, 1]); C = fig.add_subplot(gs[1, 1], sharex=B)
    Dd = fig.add_subplot(gs[0, 2]); E = fig.add_subplot(gs[1, 2], sharex=Dd)
    for n in ns:
        g = m[m.absorber_n == n].sort_values("absorber_k")
        A.plot(g.backward_retention_reference_peak, g.forward_attenuation_reference_peak_db, "-o", ms=2.3, lw=0.8, color=col(n), label=f"{n:g}")
        B.plot(g.absorber_k, g.forward_attenuation_reference_peak_db, "-o", ms=1.8, lw=0.8, color=col(n))
        C.plot(g.absorber_k, g.delta_E76_backward, "-o", ms=1.8, lw=0.8, color=col(n))
    A.plot([1], [0], "k*", ms=6, label="air")
    for n, k, lab in sel:
        rr = m[(m.absorber_n == n) & np.isclose(m.absorber_k, k)].iloc[0]
        A.plot(rr.backward_retention_reference_peak, rr.forward_attenuation_reference_peak_db, "o", ms=6, mfc="none", mec="k", mew=0.7)
        A.annotate(lab, (rr.backward_retention_reference_peak, rr.forward_attenuation_reference_peak_db), xytext=lab_off[lab], textcoords="offset points")
    A.set(xlabel="backward retention at 434 nm, $R_B$", ylabel="forward attenuation at 434 nm, $A_F$ (dB)")
    A.legend(title="$n_\\mathrm{fill}$", loc="upper right")
    ps.panel_label(A, "a")
    for ax in (B, C):
        ax.set_xscale("log")
    B.set(ylabel="$A_F$ (dB)"); plt.setp(B.get_xticklabels(), visible=False)
    C.set(xlabel="fill extinction coefficient $\\kappa_\\mathrm{fill}$", ylabel="$\\Delta E_{76}$ to air hollow")
    C.axhline(5, color="0.6", lw=0.5, ls=":")
    ps.panel_label(B, "b"); ps.panel_label(C, "c")
    air = summ[summ.stage == "hollowing"].task_hash.iloc[0]
    cases = [("air hollow", air, "k", "-")]
    for (n, k, lab), c in zip(sel, ["#0072B2", "#56B4E9", "#D55E00"]):
        h = m[(m.absorber_n == n) & np.isclose(m.absorber_k, k)].task_hash.iloc[0]
        cases.append((f"{lab}: {n:g} + {k:g}i", h, c, "-"))
    hk = m[(m.absorber_n == 1.2) & np.isclose(m.absorber_k, 0.02)].task_hash.iloc[0]
    cases.append(("1.2 + 0.02i", hk, "0.5", (0, (3, 1.5))))
    for lab, h, c, ls in cases:
        for ax, dname in ((Dd, "backward"), (E, "forward")):
            s = _screen_spec(spec[(spec.task_hash == h) & (spec.direction == dname)], lossless=(h == air))
            ax.plot(s.wavelength_nm, s.q_collected_geom, color=c, ls=ls, lw=0.7, label=lab)
    for ax in (Dd, E):
        ax.axvline(434, color="0.7", lw=0.5, ls=":")
    Dd.set(ylabel="$Q_\\mathrm{back}$", xlim=(380, 780)); plt.setp(Dd.get_xticklabels(), visible=False)
    E.set(ylabel="$Q_\\mathrm{fwd}$", xlabel="wavelength (nm)")
    Dd.legend(loc="upper right", fontsize=5.6)
    ps.panel_label(Dd, "d"); ps.panel_label(E, "e")
    ps.save(fig, out, f"{SCRIPT}:fig4", rel(FILL / "publication_analysis/all_case_same_wavelength_metrics.csv",
                                             FILL / "h110_fill_n*/hollow_absorption_summary.csv", FILL / "spectra_long.csv.gz"))


# ----------------------------------------------------------------------------------------------
# Figure 5: PS/PMMA
# ----------------------------------------------------------------------------------------------
RMAT = WS / "real_material"


def _rm_tables():
    intact = pd.read_csv(RMAT / "ps_pmma_optima/selected_intact_optima.csv").sort_values("design_nm")
    hollow = pd.read_csv(RMAT / "ps_pmma_hollowing/selected_hollow_geometries.csv").sort_values("design_nm")
    mel = pd.read_csv(RMAT / "ps_pmma_melanin_fill/melanin_fill_summary.csv")
    rows = []
    for _, r in mel.iterrows():
        ref = hollow[np.isclose(hollow.design_nm, r.design_nm)].iloc[0]
        rows.append({**r.to_dict(), "A_F_dB": float(-10 * np.log10(r.forward_integral / ref.forward_integral)),
                     "R_B": float(r.backward_integral / ref.backward_integral),
                     "dE": float(np.sqrt(sum((r[c] - ref[c]) ** 2 for c in ("L", "a", "b"))))})
    return intact, hollow, pd.DataFrame(rows)


def fig5(out: Path):
    intact, hollow, trade = _rm_tables()
    spec = pd.read_csv(RMAT / "spectra_long.csv.gz")
    spec["task_hash"] = spec.file.str.extract(r"_([0-9a-f]{20})\.pkl")[0]
    fig, axs = plt.subplots(2, 2, figsize=(ps.WIDTH_DOUBLE, 112 * ps.MM), gridspec_kw=dict(wspace=0.28, hspace=0.42))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.96, bottom=0.09)
    A, B, C, Dd = axs.ravel()
    for d in (470, 580):
        for tab, ls, lab in ((intact, ps.INTACT_LS, "intact"), (hollow, ps.HOLLOW_LS, "hollow")):
            h = tab[np.isclose(tab.design_nm, d)].task_hash.iloc[0]
            s = _screen_spec(spec[(spec.task_hash == h) & (spec.direction == "backward")])
            A.plot(s.wavelength_nm, s.q_collected_geom, color=LC[d], ls=ls, lw=0.8, label=f"{d} nm {lab}")
    A.set(xlim=(400, 900), ylim=(0, None), xlabel="wavelength (nm)", ylabel="$Q_\\mathrm{back}$")
    A.legend(ncol=2, loc="upper right", columnspacing=0.8)
    ps.panel_label(A, "a")
    x = np.arange(len(intact)); w = 0.36
    B.bar(x - w / 2, intact.n_layers, w, color="0.8", label="intact")
    B.bar(x + w / 2, hollow.remaining_layers, w, color=[LC[int(v)] for v in hollow.design_nm], label="remaining (hollow)")
    for i, (_, r) in enumerate(hollow.iterrows()):
        B.text(i + w / 2, r.remaining_layers + 2, f"{100 * r.backward_integral_retention:.0f}%", ha="center", fontsize=5.6)
    B.set_xticks(x, [f"{int(v)}" for v in intact.design_nm])
    B.set(xlabel="design wavelength $\\lambda_0$ (nm)", ylabel="radial domains", ylim=(0, 135))
    B.legend(loc="upper right")
    ps.panel_label(B, "b")
    # reference: best idealized Bragg onion (Figure 2 / Table S1) at the same design wavelength
    best = _load_optima()
    for _, ri in intact.iterrows():
        rh = hollow[np.isclose(hollow.design_nm, ri.design_nm)].iloc[0]
        ro = best[np.isclose(best.design_peak_wavelength_nm, ri.design_nm)].iloc[0]
        lam = int(ri.design_nm); flagged = False
        C.plot([ri.a, ro.a], [ri.b, ro.b], color="0.5", lw=0.5, ls=(0, (2, 1.5)), zorder=2)
        C.scatter([ro.a], [ro.b], marker="*", s=70, c=[ro.hex], edgecolors=("#C00000" if flagged else "k"),
                  lw=0.8 if flagged else 0.5, zorder=4)
        C.annotate("", xy=(rh.a, rh.b), xytext=(ri.a, ri.b), arrowprops=dict(arrowstyle="->", color="0.3", lw=0.6))
        C.scatter([ri.a], [ri.b], c=[ri.hex], edgecolors="k", s=22, lw=0.5, zorder=3)
        C.scatter([rh.a], [rh.b], facecolors="white", edgecolors=[ri.hex], s=22, lw=0.9, zorder=3)
        C.annotate(f"{lam}" + ("$^\\dagger$" if flagged else ""), (ro.a, ro.b), xytext=(5, 3), textcoords="offset points",
                   fontsize=5.8, zorder=5)
    C.scatter([], [], c="0.5", edgecolors="k", s=18, lw=0.5, label="PS/PMMA intact")
    C.scatter([], [], facecolors="white", edgecolors="0.5", s=18, lw=0.9, label="PS/PMMA hollow")
    C.scatter([], [], marker="*", s=45, c="0.75", edgecolors="k", lw=0.5, label="best idealized\nonion (Fig. 2)")
    C.axhline(0, color="0.85", lw=0.4, zorder=0); C.axvline(0, color="0.85", lw=0.4, zorder=0)
    pts_a = np.r_[intact.a, hollow.a, best.a]; pts_b = np.r_[intact.b, hollow.b, best.b]
    pad = 12
    C.set(xlabel="$a^*$", ylabel="$b^*$", xlim=(pts_a.min() - pad, pts_a.max() + pad + 8),
          ylim=(pts_b.min() - pad, pts_b.max() + pad), aspect="equal", adjustable="box")
    C.legend(loc="upper left", bbox_to_anchor=(1.03, 1.0), fontsize=5.6, frameon=False, handlelength=1.4)
    ps.panel_label(C, "c", x=-0.12, y=1.0)
    for d, g in trade.groupby("design_nm"):
        g = g.sort_values("fill_k")
        Dd.plot(g.R_B, g.A_F_dB, "o-", ms=2.5, color=LC[int(d)], label=f"{int(d)} nm")
        for _, r in g.iterrows():
            if r.fill_k in (0.003, 0.01, 0.03):
                Dd.annotate(f"{r.fill_k:g}", (r.R_B, r.A_F_dB), xytext=(3, 2), textcoords="offset points", fontsize=5.4)
    Dd.axvline(0.9, color="0.6", ls=":", lw=0.5)
    Dd.set(xlabel="backward integral relative to air hollow, $R_B$", ylabel="forward attenuation vs. air hollow, $A_F$ (dB)")
    Dd.legend(title="melanin-like fill, $n$ = 1.75", loc="upper right")
    ps.panel_label(Dd, "d", x=-0.16, y=1.02)
    ps.save(fig, out, f"{SCRIPT}:fig5", rel(OPT_CSV, OPT850_CORR, RMAT / "ps_pmma_optima/selected_intact_optima.csv", RMAT / "ps_pmma_hollowing/selected_hollow_geometries.csv",
                                             RMAT / "ps_pmma_melanin_fill/melanin_fill_summary.csv", RMAT / "spectra_long.csv.gz"))


# ----------------------------------------------------------------------------------------------
# SI figures
# ----------------------------------------------------------------------------------------------
SENS = P / "sensitivity"


def figS1(out: Path):
    pars = [("shells", "relative number of domains $N/N_0$", lambda d: d.parameter_value / d.parameter_reference_value, 1.0),
            ("index_quarterwave", "relative index ratio", lambda d: d.parameter_value / d.parameter_reference_value, 1.0),
            ("medium", "surrounding medium $n_m$", lambda d: d.parameter_value, 1.0),
            ("absorption", "$10^3\\kappa$", lambda d: 1e3 * d.parameter_value, None),
            ("illumination", "illumination half-angle (°)", lambda d: d.parameter_value, 90.0)]
    qs = [("delta_C", "$\\Delta C^*_{ab}$"), ("delta_L", "$\\Delta L^*$"), ("delta_hue_deg", "$\\Delta h_{ab}$ (°)")]
    fig, axs = plt.subplots(3, 5, figsize=(ps.WIDTH_DOUBLE, 105 * ps.MM), sharex="col")
    fig.subplots_adjust(left=0.07, right=0.99, top=0.9, bottom=0.1, wspace=0.42, hspace=0.12)
    files = []
    for j, (p, xl, fx, ref) in enumerate(pars):
        f = SENS / f"sensitivity_{p}.csv"; files.append(f); d = pd.read_csv(f)
        for lam, g in d.groupby("design_peak_wavelength_nm"):
            g = g.sort_values("parameter_value")
            for i, (q, ql) in enumerate(qs):
                ax = axs[i, j]
                ax.plot(fx(g), g[q], "o-", ms=1.8, lw=0.8, color=LC[int(lam)], label=f"{int(lam)} nm")
                ax.axhline(0, color="0.75", lw=0.4)
                if ref is not None:
                    ax.axvline(ref, color="0.6", lw=0.4, ls=":")
                if j == 0:
                    ax.set_ylabel(ql)
        axs[-1, j].set_xlabel(xl)
        axs[0, j].set_title(["domain number", "index contrast", "embedding", "absorption", "illumination cone"][j])
    axs[0, 0].legend(loc="lower right", fontsize=5.6, handlelength=1.0)
    for j, lab in enumerate("abcde"):
        ps.panel_label(axs[0, j], lab, y=1.08)
    ps.save(fig, out, f"{SCRIPT}:figS1", rel(*files))


def figS3(out: Path):
    order = ["low470", "mid470", "high470", "high550", "high650", "mid470_4um"]
    maps = [_load_poy(k) for k in order]; norm = _poy_norm(maps)
    W, H = 170, 118; mw = 42  # mm; square maps, colour bar directly right of the last column
    fig = plt.figure(figsize=(W * ps.MM, H * ps.MM))
    for k, (m, lab) in enumerate(zip(maps, "abcdef")):
        x0, y0 = 10 + (k % 3) * 51, (66 if k < 3 else 10)
        ax = fig.add_axes([x0 / W, y0 / H, mw / W, mw / H])
        im = _draw_poy(ax, m, norm, arrow_scale=11, arrow_width=0.009)
        ax.set_title(f"{m['label']}\n$\\lambda$ = {m['wl']} nm, $D$ = {m['diam']} µm", fontsize=6.3)
        ax.set(xlabel="$x$ (µm)" if k >= 3 else None, ylabel="$y$ (µm)" if k % 3 == 0 else None)
        ps.panel_label(ax, lab, x=-0.2, y=1.1)
    cax = fig.add_axes([157 / W, 10 / H, 3 / W, 98 / H]); cb = fig.colorbar(im, cax=cax)
    cb.set_label("$|\\langle\\mathbf{S}\\rangle|$ (arb. u.)")
    ps.save(fig, out, f"{SCRIPT}:figS3", rel(*[m["file"] for m in maps]))


def figS4(out: Path):
    s = pd.read_csv(HOL_SPEC); thr = pd.read_csv(HOL_THR)
    fig, axs = plt.subplots(1, 2, figsize=(ps.WIDTH_DOUBLE, 55 * ps.MM), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.18, wspace=0.08)
    for ax, d, lab in ((axs[0], 470, "a"), (axs[1], 580, "b")):
        t90 = int(thr[(thr.design_nm == d) & np.isclose(thr.target, 0.9)].remaining_A_screened.iloc[0])
        sel = [60, t90, 13 if d == 470 else 5, 2]
        shades = [1.0, 0.75, 0.5, 0.3]
        for A_, sh in zip(sel, shades):
            g = s[(s.design_nm == d) & (s.remaining_A == A_)].sort_values("wavelength_nm")
            c = mcolors.to_rgb(LC[d]); c = tuple(1 - sh * (1 - np.array(c)))
            ax.plot(g.wavelength_nm, g.qback, color=c, lw=0.8, label=f"{A_} $A$ domains" + (" (intact)" if A_ == 60 else " (90 %)" if A_ == t90 else ""))
        ax.set(xlim=(380, 780), xlabel="wavelength (nm)")
        ax.set_title(f"{d} nm design, $n_A/n_B$ = {1.55 if d == 470 else 1.129}")
        ax.legend(loc="upper right")
        ps.panel_label(ax, lab)
    axs[0].set_ylabel("$Q_\\mathrm{back}$ (screened)")
    ps.save(fig, out, f"{SCRIPT}:figS4", rel(HOL_SPEC, HOL_THR))


HOMO = WS / "homogeneous_reference_470nm_v3"


def figS6(out: Path):
    sp = pd.read_csv(HOMO / "homogeneous_reference_spectra_v3.csv")
    po = pd.read_csv(HOMO / "homogeneous_reference_polar_470nm_v3.csv")
    sm = pd.read_csv(HOMO / "homogeneous_reference_summary_v3.csv")
    mix = "volume_eps"
    ks = [0.0, 0.01, 0.1, 1.0, 3.0]
    kc = dict(zip(ks, ["#9A9A9A", "#009E73", "#E69F00", "#D55E00", "#4A0000"]))
    fig, axs = plt.subplots(2, 2, figsize=(ps.WIDTH_DOUBLE, 105 * ps.MM))
    fig.subplots_adjust(left=0.07, right=0.92, top=0.9, bottom=0.09, wspace=0.3, hspace=0.38)
    A, B, C, Dd = axs.ravel()
    on = sp[sp.model == "hollow_bragg_onion"].sort_values("wavelength_nm")
    # mask the lossless-residual points of the onion (passivity screening, as in the main figures)
    bad = on.lossless_residual.abs() > 1e-6
    onm = on.copy(); onm.loc[bad, ["qsca", "qforward", "qbackward"]] = np.nan
    A.plot(onm.wavelength_nm, onm.qsca, color=LC[470], lw=0.9, label="hollow Bragg onion")
    B.plot(onm.wavelength_nm, onm.qforward, color=LC[470], lw=0.9, label="onion, forward")
    B.plot(onm.wavelength_nm, onm.qbackward, color=LC[470], lw=0.9, ls=(0, (2, 1)), label="onion, backward")
    for k in ks:
        g = sp[(sp.model == "homogeneous") & (sp.mixing == mix) & np.isclose(sp.k, k)].sort_values("wavelength_nm")
        A.plot(g.wavelength_nm, g.qsca, color=kc[k], lw=0.8, label=f"homogeneous, $\\kappa$ = {k:g}")
        B.plot(g.wavelength_nm, g.qforward, color=kc[k], lw=0.8)
        B.plot(g.wavelength_nm, g.qbackward, color=kc[k], lw=0.8, ls=(0, (2, 1)))
        pg = po[(po.model == "homogeneous") & (po.mixing == mix) & np.isclose(po.k, k)].sort_values("theta_deg")
        C.semilogy(pg.theta_deg, pg.dQdOmega, color=kc[k], lw=0.7)
    pon = po[po.model == "hollow_bragg_onion"].sort_values("theta_deg")
    C.semilogy(pon.theta_deg, pon.dQdOmega, color=LC[470], lw=0.7)
    A.set(xlim=(380, 780), xlabel="wavelength (nm)", ylabel="$Q_\\mathrm{sca}$")
    fig.legend(*A.get_legend_handles_labels(), loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.0), columnspacing=1.0)
    B.set(xlim=(380, 780), xlabel="wavelength (nm)", ylabel="hemisphere efficiency")
    from matplotlib.lines import Line2D
    B.legend([Line2D([], [], color="0.3", lw=0.8), Line2D([], [], color="0.3", lw=0.8, ls=(0, (2, 1)))],
             ["forward", "backward"], loc="upper center", bbox_to_anchor=(0.5, 0.74), ncol=2)
    C.set(xlim=(0, 180), xlabel="scattering angle $\\theta$ (°)", ylabel="$\\mathrm{d}Q_\\mathrm{sca}/\\mathrm{d}\\Omega$ at 470 nm (sr$^{-1}$)")
    C.axvspan(90, 180, color="#6AA6D8", alpha=0.12, lw=0)
    g = sm[(sm.model == "homogeneous") & (sm.mixing == mix)].sort_values("k")
    g = g[g.k > 0]
    Dd.semilogx(g.k, g.qforward_max, "o-", ms=2.5, color="0.2", label="forward (max)")
    Dd.semilogx(g.k, g.qback_max, "s-", ms=2.5, color="#D55E00", label="backward (max)")
    Dd.semilogx(g.k, g.qsca_max, "^-", ms=2.5, color="#009E73", label="total (max)")
    Dd.set(xlabel="extinction coefficient $\\kappa$ of the homogeneous sphere", ylabel="efficiency")
    Dt = Dd.twinx(); Dt.semilogx(g.k, g.g_mean, "d-", ms=2.5, color="#6A3D9A"); Dt.set_ylabel("asymmetry parameter $g$", color="#6A3D9A")
    Dt.spines["right"].set_visible(True); Dt.tick_params(axis="y", colors="#6A3D9A")
    Dd.legend(loc="center", bbox_to_anchor=(0.42, 0.3))
    for ax, lab in zip((A, B, C, Dd), "abcd"):
        ps.panel_label(ax, lab)
    ps.save(fig, out, f"{SCRIPT}:figS6", rel(HOMO / "homogeneous_reference_spectra_v3.csv", HOMO / "homogeneous_reference_polar_470nm_v3.csv", HOMO / "homogeneous_reference_summary_v3.csv"))


def _load_ri(p):
    rows = [l.split() for l in open(p, encoding="latin-1") if re.match(r"^\s+\d\.\d+\s+\d", l)]
    a = np.array([[float(x) for x in r[:3]] for r in rows]); return a[:, 0] * 1000, a[:, 1], a[:, 2]


def figS7(out: Path):
    f_ps, f_pm = REPO / "RefractiveIndices/Polystyrene.txt", REPO / "RefractiveIndices/PolymethylMethacrylate.txt"
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(ps.WIDTH_DOUBLE, 50 * ps.MM))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.95, bottom=0.2, wspace=0.28)
    for p, lab, c in ((f_ps, "PS", "#0072B2"), (f_pm, "PMMA", "#D55E00")):
        wl, n, k = _load_ri(p); m = (wl >= 400) & (wl <= 900)
        a1.plot(wl[m], n[m], color=c, label=lab); a2.semilogy(wl[m], k[m], color=c, label=lab)
    a1.set(xlim=(400, 900), xlabel="wavelength (nm)", ylabel="refractive index $n$"); a1.legend()
    a2.set(xlim=(400, 900), xlabel="wavelength (nm)", ylabel="extinction coefficient $\\kappa$")
    ps.panel_label(a1, "a"); ps.panel_label(a2, "b")
    ps.save(fig, out, f"{SCRIPT}:figS7", rel(f_ps, f_pm))


PP = P / "tidy3d/pump_purcell"
PCASES = [(27, "low", "L027_low_nA1p62_nB1p60"), (27, "middle", "L027_medium_nA1p62_nB1p50"), (27, "high", "L027_balanced_nA1p90_nB1p50"),
          (53, "low", "L053_low_nA1p62_nB1p60"), (53, "middle", "L053_medium_nA1p62_nB1p50"), (53, "high", "L053_balanced_nA1p90_nB1p50")]
PLAB = {"low": "low (1.62/1.60)", "middle": "moderate (1.62/1.50)", "high": "high (1.90/1.50)"}


def figS8(out: Path):
    fig, (A, B) = plt.subplots(1, 2, figsize=(ps.WIDTH_DOUBLE, 62 * ps.MM), gridspec_kw=dict(width_ratios=[1.5, 1]))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.85, bottom=0.17, wspace=0.28)
    files, vals = [], []
    for L, lev, case in PCASES:
        f = PP / f"pump_{case}.csv"; files.append(f); d = pd.read_csv(f)
        A.plot(d.wavelength_nm, d.center_E2_enhancement, color=ps.CONTRAST_COLOURS[lev], lw=0.9 if L == 27 else 0.7,
               ls="-" if L == 27 else (0, (3, 1.2)), alpha=1 if L == 27 else 0.75, label=f"{PLAB[lev]}, {L} layers")
        if lev == "high":
            j = json.loads((PP / f"qveff_{case}.json").read_text()); files.append(PP / f"qveff_{case}.json")
            vals.append((L, lev, j["Purcell_center_oriented_on_resonance"], j["resonance_wavelength_nm"], f"Q = {j['Q']:.3g}"))
        else:
            fb = PP / f"purcell_broadband_{case}.csv"; files.append(fb); b = pd.read_csv(fb)
            b = b[np.isfinite(b.purcell_factor) & (b.purcell_factor >= 0)]
            i = int(b.purcell_factor.idxmax()); vals.append((L, lev, b.purcell_factor[i], b.wavelength_nm[i], "broadband"))
    A.axhline(1, color="0.6", lw=0.5, ls=":")
    A.set(xlim=(300, 460), ylim=(0, None), xlabel="pump wavelength (nm)", ylabel="$|E_\\mathrm{centre}|^2/|E_\\mathrm{ref}|^2$")
    fig.legend(*A.get_legend_handles_labels(), loc="upper center", ncol=3, fontsize=5.8, bbox_to_anchor=(0.5, 1.0))
    ps.panel_label(A, "a")
    x = np.arange(len(vals))
    B.bar(x, [v[2] for v in vals], color=[ps.CONTRAST_COLOURS[v[1]] for v in vals], edgecolor="k", lw=0.4,
          hatch=[None if v[0] == 27 else "////" for v in vals])
    for i, v in enumerate(vals):
        B.text(i, v[2] * 1.3, f"{v[3]:.0f} nm", ha="center", fontsize=5.2, rotation=90, va="bottom")
    B.set_yscale("log"); B.set_ylim(1, 3e6)
    B.set_xticks(x, [f"{v[0]}\n{v[1]}" for v in vals]); B.tick_params(axis="x", length=0)
    B.set_ylabel("resonant Purcell factor $F_P$")
    ps.panel_label(B, "b")
    ps.save(fig, out, f"{SCRIPT}:figS8", rel(*files))


SING_CSV = P / "ideal_optima/optimisation_sweep_singularity_check.csv.gz"


def _matrix(ax, g, rows, cols, colkey, title, groups=None, optima=None, gap=0.08):
    """Colour matrix (rendered sRGB of each design). g: one row per (row, col) cell with columns
    design_peak_wavelength_nm, colkey, hex, flag. groups: list of (label, col values) for grouped columns."""
    for i, lam in enumerate(rows):
        for j, cv in enumerate(cols):
            c = g[(g.design_peak_wavelength_nm == lam) & np.isclose(g[colkey], cv)]
            if c.empty:
                continue
            c = c.iloc[0]
            ax.add_patch(Rectangle((j + gap / 2, i + gap / 2), 1 - gap, 1 - gap, fc=c.hex, ec="none"))
            if c.flag:
                ax.plot(j + 0.5, i + 0.5, marker="x", ms=2.2, mew=0.5, color="white", alpha=0.9)
            if optima is not None and c.is_opt:
                ax.add_patch(Rectangle((j + 0.02, i + 0.02), 0.96, 0.96, fc="none", ec="k", lw=0.9))
    ax.set_xlim(0, len(cols)); ax.set_ylim(len(rows), 0)
    ax.set_yticks(np.arange(len(rows)) + 0.5, [f"{int(r)}" for r in rows])
    ax.tick_params(length=0, pad=1.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, fontsize=6.4, pad=12 if groups else 4)


def figS9(out: Path):
    """Colour matrix of the stored optimisation sweep (no new calculation)."""
    sw = pd.read_csv(SWEEP_CSV)
    sg = pd.read_csv(SING_CSV)
    key = ["design_peak_wavelength_nm", "n_layers", "n_A", "k", "absorber_location"]
    sw = sw.merge(sg, on=key, how="left")
    # numerically affected (python-scattnlay m*x = j*pi singularity): isolated spike or eta_C off by > 0.02
    sw["flag"] = (sw.q_collected_geom_max > 1) | ((sw.eta_C - sw.eta_C_corrected).abs() > 0.02)
    opt = _load_optima()
    sw["is_opt"] = False
    for _, r in opt.iterrows():
        m = ((sw.design_peak_wavelength_nm == r.design_peak_wavelength_nm) & (sw.n_layers == r.n_layers)
             & np.isclose(sw.n_A, r.n_A) & np.isclose(sw.k, r.k) & (sw.absorber_location == r.absorber_location))
        sw.loc[m, "is_opt"] = True
    rows = sorted(sw.design_peak_wavelength_nm.unique())
    nA = sorted(sw.n_A.unique()); ks = sorted(sw.k.unique()); Ns = sorted(sw.n_layers.unique())
    fig = plt.figure(figsize=(ps.WIDTH_DOUBLE, 118 * ps.MM))
    A = fig.add_axes([0.07, 0.585, 0.56, 0.34])
    Dd = fig.add_axes([0.715, 0.585, 0.23, 0.34])
    B = fig.add_axes([0.07, 0.08, 0.43, 0.34])
    C = fig.add_axes([0.555, 0.08, 0.43, 0.34])
    # a) index ratio, lossless, N = 120
    g = sw[(sw.n_layers == 120) & (sw.k == 0)]
    _matrix(A, g, rows, nA, "n_A", "lossless, $N=120$: index ratio", optima=True)
    ps.panel_label(A, "a", x=-0.09, y=1.02)
    A.set_xticks(np.arange(len(nA)) + 0.5, [f"{v:.2f}" for v in nA], rotation=90, fontsize=5.6)
    A.set_xlabel("$n_A/n_B$ ($n_B=1$)"); A.set_ylabel("design wavelength $\\lambda_0$ (nm)")
    # d) number of domains at the best lossless index ratio of each row (N = 120)
    best_nA = g.loc[g.groupby("design_peak_wavelength_nm").d_opt.idxmin()].set_index("design_peak_wavelength_nm").n_A
    gd = sw[(sw.k == 0)].copy()
    gd = gd[np.isclose(gd.n_A, gd.design_peak_wavelength_nm.map(best_nA))]
    _matrix(Dd, gd, rows, Ns, "n_layers", "lossless, row-best $n_A/n_B$", optima=True)
    ps.panel_label(Dd, "b", x=-0.12, y=1.02)
    Dd.set_xticks(np.arange(len(Ns)) + 0.5, [f"{v}" for v in Ns], fontsize=5.6)
    Dd.set_xlabel("number of domains $N$")
    for i, r in enumerate(rows):
        Dd.text(len(Ns) + 0.1, i + 0.5, f"{best_nA[r]:.2f}", ha="left", va="center", fontsize=5.6)
    Dd.text(len(Ns) + 0.1, -0.15, "$n_A/n_B$", ha="left", va="bottom", fontsize=5.6)
    Dd.set_ylabel("$\\lambda_0$ (nm)", labelpad=1)
    # c, d) absorption: groups of kappa, within each group five index ratios (like Ref. PNAS 2021, Fig. 7g)
    kk = [ks[i] for i in (0, 4, 7, 10, 13)]
    nn = [nA[i] for i in (1, 4, 7, 10, 13)]
    for ax, locn, lab, pl in ((B, "all_layers", "absorption in all domains, $N=120$", "c"),
                              (C, "low_index", "absorption in low-index ($B$) domains, $N=120$", "d")):
        g = sw[(sw.n_layers == 120) & (((sw.absorber_location == locn) & sw.k.isin(kk[1:])) | (sw.k == 0))].copy()
        g = g[g.n_A.round(4).isin([round(v, 4) for v in nn])]
        g["col"] = [kk.index(k) * len(nn) + [round(v, 4) for v in nn].index(round(a, 4)) for k, a in zip(g.k, g.n_A)]
        cols = list(range(len(kk) * len(nn)))
        _matrix(ax, g, rows, cols, "col", lab, groups=True, optima=True)
        ps.panel_label(ax, pl, x=-0.1, y=1.1)
        ax.set_xticks(np.arange(len(cols)) + 0.5, [f"{nn[c % len(nn)]:.2f}" for c in cols], rotation=90, fontsize=5)
        for gi, k in enumerate(kk):
            x0 = gi * len(nn)
            ax.text(x0 + len(nn) / 2, -0.25, "$\\kappa=0$" if k == 0 else f"$10^3\\kappa={1e3 * k:.2g}$",
                    ha="center", va="bottom", fontsize=5.6)
            if gi:
                ax.axvline(x0, color="k", lw=0.6)
        ax.set_xlabel("$n_A/n_B$ within each $\\kappa$ group")
        ax.set_ylabel("$\\lambda_0$ (nm)")
    from matplotlib.lines import Line2D
    fig.legend([Rectangle((0, 0), 1, 1, fc="0.8", ec="k", lw=0.9),
                Line2D([], [], ls="none", marker="x", ms=3, mew=0.6, color="0.3")],
               ["optimum of Figure 2 / Table S1", "numerically affected (Q$_\\mathrm{back}>1$ spike or $|\\Delta\\eta_C|>0.02$)"],
               loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=2, fontsize=5.8, frameon=False)
    ps.save(fig, out, f"{SCRIPT}:figS9", rel(SWEEP_CSV, SING_CSV, OPT_CSV))


def toc(out: Path):
    fig, ax = plt.subplots(figsize=(55 * ps.MM, 50 * ps.MM)); ax.set_aspect("equal"); ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    specs = [(-1.15, 0.55, LC[470]), (0.15, -0.8, LC[580]), (1.15, 0.55, LC[760])]  # green placed so its arrows clear the blue sphere
    for x, y, ca in specs:
        n = 10
        for i in range(n):
            r = 0.55 * (1 - i / n)
            cb = tuple(1 - 0.25 * (1 - np.array(mcolors.to_rgb(ca))))
            ax.add_patch(Circle((x, y), r, fc=(ca if i % 2 == 0 else cb) if i < 5 else "#2B2B2B", ec="none"))
        ax.add_patch(Circle((x, y), 0.55, fc="none", ec="k", lw=0.5))
        ax.add_patch(FancyArrowPatch((x - 0.95, y + 0.65), (x - 0.5, y + 0.3), arrowstyle="-|>", mutation_scale=6, lw=0.8, color="0.3"))
        ax.add_patch(FancyArrowPatch((x - 0.45, y + 0.35), (x - 0.85, y + 0.85), arrowstyle="-|>", mutation_scale=6, lw=1.2, color=ca))
    ax.set_xlim(-2.1, 1.9); ax.set_ylim(-1.5, 1.45)
    ps.save(fig, out, f"{SCRIPT}:toc", ["schematic, no data"])


FIGURES = {
    "Fig1": ("main/Fig1_geometry_observable.pdf", fig1),
    "Fig2": ("main/Fig2_colour_limits.pdf", fig2),
    "Fig3": ("main/Fig3_fields_hollowing.pdf", fig3),
    "Fig4": ("main/Fig4_absorbing_core.pdf", fig4),
    "Fig5": ("main/Fig5_PS_PMMA.pdf", fig5),
    "TOC": ("main/TOC_graphic.pdf", toc),
    "FigS1": ("si/FigS1_sensitivity.pdf", figS1),
    "FigS3": ("si/FigS3_poynting_maps.pdf", figS3),
    "FigS4": ("si/FigS4_hollowing_spectra.pdf", figS4),
    "FigS6": ("si/FigS6_homogeneous_controls.pdf", figS6),
    "FigS7": ("si/FigS7_PS_PMMA_dispersion.pdf", figS7),
    "FigS8": ("si/FigS8_pump_purcell.pdf", figS8),
    "FigS9": ("si/FigS9_colour_matrix.pdf", figS9),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO / "outputs/paper_figures")
    ap.add_argument("--only", nargs="*", default=list(FIGURES))
    a = ap.parse_args()
    ps.use_style()
    for key in a.only:
        rel_path, fn = FIGURES[key]
        fn(a.out / rel_path)
        print("wrote", a.out / rel_path)


if __name__ == "__main__":
    main()
