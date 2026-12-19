#!/usr/bin/env python3
"""Export the compact inputs of the paper figures from the large local result folders.

The paper figures are drawn by scripts/paper/make_paper_figures.py from small, versioned
files in data/paper/. This script documents (and re-creates) how those files were derived
from results that are too large for the repository (pickled Mie checkpoints, Tidy3D HDF5).
No physical quantity is recomputed: values are copied or, for the FDTD maps, the time-averaged
Poynting vector S = 1/2 Re(E x H*) is evaluated from the stored monitor fields.

Usage (paths as on the author's laptop, Windows OneDrive mounted in WSL or staged copies):
  python scripts/paper/export_laptop_inputs.py --p1-root "<...>/P1_BraggSpericalPigments"

Inputs below --p1-root
  Simulation/MIE_Computation/Scattnlay_BraggOnion/outputs/run_secondary_sweep_02/df_best_cases.parquet
  Simulation/MIE_Computation/Scattnlay_BraggOnion/outputs/run_secondary_sweep_02/df_all.parquet
  Simulation/MIE_Computation/Scattnlay_BraggOnion/outputs/run_secondary_sweep_02/rerun_best_cases/best_case_XXXXnm.pkl
  Simulation/MIE_Computation/Scattnlay_BraggOnion/outputs/sensitivity_analysis/<parameter>/sensitivity_<parameter>.csv
  Simulation/Tidy3D/runs/8ps/<case>/hdf5/sample.hdf5 (+ run_configuration.json)
  Simulation/Tidy3D/runs/pump/<case>/processed/pump_center_enhancement.csv
  Simulation/Tidy3D/archive/purcell_broadband/<case>/processed/purcell_Ex.csv
  Simulation/Tidy3D/runs/resonance_purcell/<case>/processed/q_veff_purcell.json
Outputs: data/paper/{ideal_optima,sensitivity,tidy3d}/...
"""
from __future__ import annotations
import argparse, json, pickle, shutil
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "paper"
MIE = Path("Simulation/MIE_Computation/Scattnlay_BraggOnion/outputs")
T3D = Path("Simulation/Tidy3D")
OPTIMA_COLS = ["design_peak_wavelength_nm", "n_layers", "diameter_nm", "core_radius_nm", "t_a_nm", "t_b_nm",
               "n_A", "n_B", "k", "absorber_location", "L", "a", "b", "C", "hue_deg", "eta_C", "eta_L",
               "d_opt", "hex", "q_collected_geom_max", "q_collected_geom_peak_wavelength_nm", "spectrum_integral"]
POYNTING = [  # (case folder, wavelengths to export)
    ("D8um_high_contrast_n2p50_n1p00", (470, 550, 650)),
    ("D8um_medium_contrast_n1p62_n1p50", (470,)),
    ("D8um_low_contrast_n1p62_n1p60", (470,)),
    ("D4um_medium_contrast_n1p62_n1p50", (470,)),
]
PUMP = ["L027_low_nA1p62_nB1p60", "L027_medium_nA1p62_nB1p50", "L027_balanced_nA1p90_nB1p50",
        "L053_low_nA1p62_nB1p60", "L053_medium_nA1p62_nB1p50", "L053_balanced_nA1p90_nB1p50"]


def export_optima(p1: Path):
    o = OUT / "ideal_optima"; o.mkdir(parents=True, exist_ok=True)
    best = pd.read_parquet(p1 / MIE / "run_secondary_sweep_02/df_best_cases.parquet")
    best[OPTIMA_COLS].to_csv(o / "ideal_optima_parameters.csv", index=False)
    rows = []
    for pkl in sorted((p1 / MIE / "run_secondary_sweep_02/rerun_best_cases").glob("best_case_*nm.pkl")):
        with pkl.open("rb") as f:  # the authors' own checkpoint (needs the bragg_onion package importable)
            d = pickle.load(f)
        for direction in ("backward", "forward"):
            x = d[direction]["data"]
            for w, q, qs, qa in zip(x["wavelengths_nm"], x["q_collected_geom"], x["qsca"], x["qabs"]):
                rows.append(dict(design_nm=float(d["target_wavelength_nm"]), direction=direction,
                                 wavelength_nm=float(w), q_collected=float(q), qsca=float(qs), qabs=float(qa)))
    pd.DataFrame(rows).to_csv(o / "ideal_optima_spectra_721theta.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})


SWEEP_COLS = ["case_index", "design_peak_wavelength_nm", "n_layers", "diameter_nm", "n_A", "n_B", "k",
              "absorber_location", "L", "a", "b", "C", "hue_deg", "eta_C", "eta_L", "hex",
              "q_collected_geom_max", "q_collected_geom_peak_wavelength_nm", "spectrum_integral"]


def export_sweep(p1: Path):
    """Colour table of all 22,320 optimisation tasks (181 polar angles, 380-780 nm). Used for the
    near-optimal candidates in Figure 2a and to re-derive the d_opt ranking of Table S1."""
    o = OUT / "ideal_optima"; o.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(p1 / MIE / "run_secondary_sweep_02/df_all.parquet")[SWEEP_COLS].copy()
    d["d_opt"] = np.hypot(1 - d.eta_C.clip(upper=1), 1 - d.eta_L.clip(upper=1))
    d.to_csv(o / "optimisation_sweep_colours.csv.gz", index=False, float_format="%.6g",
             compression={"method": "gzip", "mtime": 0})


def export_sensitivity(p1: Path):
    o = OUT / "sensitivity"; o.mkdir(parents=True, exist_ok=True)
    base = p1 / MIE / "sensitivity_analysis"
    for par in ("shells", "index_quarterwave", "medium", "absorption", "illumination"):
        shutil.copy2(base / par / f"sensitivity_{par}.csv", o / f"sensitivity_{par}.csv")
    shutil.copy2(base / "shells" / "reference_cases.csv", o / "reference_cases.csv")
    for f in ("local_sensitivity_coefficients.csv", "representative_local_linearity.csv"):
        shutil.copy2(base / f, o / f)


def export_poynting(p1: Path):
    import tidy3d as td
    o = OUT / "tidy3d" / "poynting"; o.mkdir(parents=True, exist_ok=True)
    for case, wls in POYNTING:
        folder = p1 / T3D / "runs/8ps" / case
        spec = json.loads((folder / "run_configuration.json").read_text(encoding="utf-8"))
        spec = spec.get("spec", spec)
        radii = np.array([float(r["outer_radius_um"]) for r in spec["layers_core_to_outside"]])
        dat = td.SimulationData.from_file(str(folder / "hdf5" / "sample.hdf5"))
        fd = dat["field_xy"]; src = dat.simulation.sources[0]
        f_all = np.asarray(fd.Ex.coords["f"], float)
        for wl in wls:
            fi = int(np.argmin(abs(f_all - td.C_0 / (wl / 1000))))
            c = {}
            for k in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
                q = getattr(fd, k).isel(f=fi).squeeze(drop=True).transpose("y", "x")
                c[k] = np.asarray(q); x = np.asarray(q.coords["x"], float); y = np.asarray(q.coords["y"], float)
            E = np.stack([c["Ex"], c["Ey"], c["Ez"]], -1); H = np.stack([c["Hx"], c["Hy"], c["Hz"]], -1)
            S = 0.5 * np.real(np.cross(E, np.conj(H)))
            half = min(float(src.size[0]) / 2 - np.median(np.diff(x)), float(src.size[1]) / 2 - np.median(np.diff(y)))
            kx, ky = np.abs(x) <= half, np.abs(y) <= half
            np.savez_compressed(o / f"{case}_{wl}nm_xy.npz", x_um=x[kx], y_um=y[ky],
                                Sx=S[np.ix_(ky, kx)][..., 0].astype(np.float32), Sy=S[np.ix_(ky, kx)][..., 1].astype(np.float32),
                                Sabs=np.linalg.norm(S, axis=-1)[np.ix_(ky, kx)].astype(np.float32),
                                radii_um=radii, wavelength_nm=float(td.C_0 / f_all[fi] * 1000), tfsf_half_um=half,
                                source_direction=str(src.direction), injection_axis=int(src.injection_axis))


def export_pump_purcell(p1: Path):
    o = OUT / "tidy3d" / "pump_purcell"; o.mkdir(parents=True, exist_ok=True)
    for case in PUMP:
        shutil.copy2(p1 / T3D / "runs/pump" / case / "processed/pump_center_enhancement.csv", o / f"pump_{case}.csv")
        if "balanced" in case:
            shutil.copy2(p1 / T3D / "runs/resonance_purcell" / case / "processed/q_veff_purcell.json", o / f"qveff_{case}.json")
        else:
            shutil.copy2(p1 / T3D / "archive/purcell_broadband" / case / "processed/purcell_Ex.csv", o / f"purcell_broadband_{case}.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p1-root", type=Path, required=True)
    ap.add_argument("--only", nargs="*", default=["optima", "sweep", "sensitivity", "poynting", "pump"])
    a = ap.parse_args()
    if "optima" in a.only: export_optima(a.p1_root)
    if "sweep" in a.only: export_sweep(a.p1_root)
    if "sensitivity" in a.only: export_sensitivity(a.p1_root)
    if "poynting" in a.only: export_poynting(a.p1_root)
    if "pump" in a.only: export_pump_purcell(a.p1_root)


if __name__ == "__main__":
    main()
