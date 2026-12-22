#!/usr/bin/env python3
"""Recompute the colours of all stored PS/PMMA spectra without peak normalization.

The PS/PMMA workflow (scripts/real_material/real_material_common.py) computed colours with
colour_normalize_input=True, colour_normalization='max', i.e. every backward spectrum was scaled to a
maximum of 1 before the colour calculation. The idealized results (Figure 2) and the Experimental
Section use the unnormalized Q_back. This script recomputes, from the stored spectra only (no new Mie
calculation), the CIELAB coordinates, eta_C, eta_L and hex colour of every intact, hollow and
melanin-filled PS/PMMA particle with the unnormalized convention, and then repeats the hollowing
eligibility test and selection (same criteria as run_real_material_hollowing_sweep.py) and the
melanin-fill comparison.

Outputs (data/paper/ps_pmma_unnormalized/):
  colours_all_tasks.csv         one row per stored spectrum (task_hash) with both colour conventions
  intact_selection_check.csv    selection score per intact candidate, with the stored selection marked
  hollowing_metrics.csv         eligibility of every hollow candidate (unnormalized colours)
  selected_intact.csv / selected_hollow.csv / melanin_fill.csv   tables used by Figure 5 and Tables 1, S6, S7
"""
from __future__ import annotations
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from bragg_onion.spectrum_colour_props import compute_color_properties  # noqa: E402

RM = REPO / "data/workstation_exports/real_material"
OUT = REPO / "data/paper/ps_pmma_unnormalized"


def colour(wl, q):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = compute_color_properties(np.asarray(wl, float), np.asarray(q, float), normalize_input=False)
    lab, perf = r["CIELAB"], r["Performance in Rosch-MacAdam Solid"]
    return dict(L=lab["L"], a=lab["a"], b=lab["b"], C=lab["C"], hue_deg=lab["hue_deg"],
                eta_C=perf["eta_C"], eta_L=perf["eta_L"], hex=r["Hex"]["hex"])


def de(r, s):
    return float(np.sqrt((r.L - s.L) ** 2 + (r.a - s.a) ** 2 + (r.b - s.b) ** 2))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    spec = pd.read_csv(RM / "spectra_long.csv.gz")
    spec["task_hash"] = spec.file.str.extract(r"_([0-9a-f]{20})\.pkl")[0]
    bw = spec[(spec.direction == "backward") & (spec.wavelength_nm <= 780)]
    rows = []
    for h, g in bw.groupby("task_hash"):
        g = g.sort_values("wavelength_nm")
        rows.append({"task_hash": h, **colour(g.wavelength_nm, g.q_collected_geom)})
    col = pd.DataFrame(rows).set_index("task_hash")

    def recolour(df):
        df = df.copy()
        keep = ["L", "a", "b", "C", "hue_deg", "eta_C", "eta_L", "hex"]
        for k in keep:
            df[k + "_peaknorm"] = df[k]
            df[k] = df.task_hash.map(col[k])
        return df

    intact = recolour(pd.read_csv(RM / "ps_pmma_intact/intact_summary.csv"))
    sel_i = pd.read_csv(RM / "ps_pmma_optima/selected_intact_optima.csv")
    hol = recolour(pd.read_csv(RM / "ps_pmma_hollowing/hollowing_summary.csv"))
    hol_met_old = pd.read_csv(RM / "ps_pmma_hollowing/hollowing_metrics.csv")
    mel = recolour(pd.read_csv(RM / "ps_pmma_melanin_fill/melanin_fill_summary.csv"))
    sel_h_old = pd.read_csv(RM / "ps_pmma_hollowing/selected_hollow_geometries.csv")
    pd.concat([intact.assign(stage="intact"), hol.assign(stage="hollowing"), mel.assign(stage="melanin_fill")])[
        ["stage", "design_nm", "n_layers", "task_hash", "L", "a", "b", "C", "hue_deg", "eta_C", "eta_L", "hex",
         "L_peaknorm", "a_peaknorm", "b_peaknorm", "eta_C_peaknorm", "eta_L_peaknorm"]
    ].to_csv(OUT / "colours_all_tasks.csv", index=False, float_format="%.6g")

    # intact selection, same score as select_real_material_intact_optima.py, unnormalized colours
    q = intact[intact.n_layers > 10].copy()
    q["colour_score"] = q.eta_C * q.eta_L
    out = []
    for d, g in q.groupby("design_nm"):
        g = g.copy()
        g["selection_score"] = 0.75 * g.colour_score / g.colour_score.max() + 0.25 * g.backward_integral / g.backward_integral.max()
        g["rank_unnormalized"] = g.selection_score.rank(ascending=False, method="first").astype(int)
        g["stored_selection"] = g.task_hash.isin(sel_i.task_hash)
        out.append(g)
    chk = pd.concat(out)
    chk[["design_nm", "n_layers", "task_hash", "eta_C", "eta_L", "colour_score", "backward_integral", "selection_score",
         "rank_unnormalized", "stored_selection"]].to_csv(OUT / "intact_selection_check.csv", index=False, float_format="%.6g")

    # hollowing: same eligibility as run_real_material_hollowing_sweep.py; correlation and retention are
    # independent of the colour convention and are taken from the stored metrics
    m = hol.merge(hol_met_old[["task_hash", "backward_integral_retention", "backward_peak_retention", "spectral_correlation"]], on="task_hash")
    rows = []
    for d, g in m.groupby("design_nm"):
        ref = g[g.hollow_layers == 0].iloc[0]
        for _, r in g.iterrows():
            rows.append({**r.to_dict(), "delta_E76": de(r, ref),
                         "colour_performance_retention": (r.eta_C * r.eta_L) / (ref.eta_C * ref.eta_L)})
    met = pd.DataFrame(rows)
    met["eligible"] = ((met.backward_integral_retention >= .90) & (met.spectral_correlation >= .98)
                       & (met.delta_E76 <= 5) & (met.colour_performance_retention >= .90))
    met.to_csv(OUT / "hollowing_metrics.csv", index=False, float_format="%.6g")
    sel = []
    for d, g in met.groupby("design_nm"):
        e = g[g.eligible].sort_values(["remaining_layers", "hollow_layers"], ascending=[True, False])
        sel.append(e.iloc[0] if len(e) else g[g.hollow_layers == 0].iloc[0])
    sel_h = pd.DataFrame(sel)
    sel_h["stored_selection_hollow_layers"] = sel_h.design_nm.map(sel_h_old.set_index("design_nm").hollow_layers)
    sel_h.to_csv(OUT / "selected_hollow.csv", index=False, float_format="%.6g")
    # intact rows of the stored selection, recoloured
    si = intact[intact.task_hash.isin(sel_i.task_hash)].sort_values("design_nm")
    si.to_csv(OUT / "selected_intact.csv", index=False, float_format="%.6g")
    # melanin fill relative to the (stored) air-hollow geometry
    ref_h = met.set_index("task_hash")
    mrows = []
    for _, r in mel.iterrows():
        h0 = sel_h_old[np.isclose(sel_h_old.design_nm, r.design_nm)].iloc[0]
        ref = ref_h.loc[h0.task_hash]
        mrows.append({**r.to_dict(), "A_F_dB": float(-10 * np.log10(r.forward_integral / ref.forward_integral)),
                      "R_B": float(r.backward_integral / ref.backward_integral), "dE": de(r, ref)})
    pd.DataFrame(mrows).to_csv(OUT / "melanin_fill.csv", index=False, float_format="%.6g")
    print(sel_h[["design_nm", "hollow_layers", "stored_selection_hollow_layers", "remaining_layers", "backward_integral_retention", "delta_E76"]].to_string(index=False))
    print(chk[chk.stored_selection | (chk.rank_unnormalized == 1)][["design_nm", "n_layers", "rank_unnormalized", "stored_selection", "eta_C", "eta_L"]].to_string(index=False))


if __name__ == "__main__":
    main()
