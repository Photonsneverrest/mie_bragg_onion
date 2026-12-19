#!/usr/bin/env python3
"""Passivity screening of the idealized hollowing sweeps (470 nm and 580 nm designs).

Why: the nominally lossless 470 nm sweep (n_A=1.55, n_B=1, 120 domains, D=23.2 um) contains
9-24 wavelengths per particle at which python-scattnlay returns |Q_abs| > 1e-6 (up to |Q_abs|~40),
i.e. non-physical points. The summary integrals written by the sweep (spectrum_integral) include
these points, which produces the spurious R_B,int > 1 excursions in the retention curve.

What it does (repository audit policy, no new Mie calculation):
  * flag a wavelength if Q_abs is non-finite or |Q_abs| > tol for a nominally lossless particle
    (the same mask is applied to the backward and forward spectra of that particle),
  * fill flagged runs of at most --max-gap consecutive samples by linear interpolation,
  * leave longer runs masked (NaN) and report them,
  * recompute backward/forward integrals (trapezoid, 380-780 nm, 1 nm) and the retention ratios
    relative to the intact particle, and the contiguous 50/80/90 % thresholds.
Outputs (data/paper/hollowing/):
  hollowing_retention_screened.csv  one row per (design, remaining A domains): raw and screened metrics
  hollowing_spectra_screened.csv.gz screened backward/forward spectra
  hollowing_screening_audit.csv     every flagged wavelength with original values and action taken
  hollowing_thresholds_screened.csv 50/80/90 % thresholds, raw vs screened
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EXPORTS = ROOT / "data" / "workstation_exports"
DESIGNS = {470: "hollow_absorption_470nm_fine", 580: "hollowing_580nm_nA1p129"}


def runs(mask: np.ndarray):
    i = 0
    while i < len(mask):
        if mask[i]:
            j = i
            while j + 1 < len(mask) and mask[j + 1]:
                j += 1
            yield i, j
            i = j + 1
        else:
            i += 1


def screen(wl, y, bad, max_gap):
    z = y.astype(float).copy()
    actions = np.array(["kept"] * len(y), dtype=object)
    for i, j in runs(bad):
        n = j - i + 1
        inside = i > 0 and j < len(y) - 1 and not bad[i - 1] and not bad[j + 1]
        if n <= max_gap and inside:
            z[i:j + 1] = np.interp(wl[i:j + 1], [wl[i - 1], wl[j + 1]], [y[i - 1], y[j + 1]])
            actions[i:j + 1] = f"interpolated (gap {n})"
        else:
            z[i:j + 1] = np.nan
            actions[i:j + 1] = f"masked (gap {n})"
    return z, actions


def threshold(df, col, target):
    x = df.sort_values("remaining_A", ascending=False)
    ans = int(x.iloc[0].remaining_A)
    for _, r in x.iterrows():
        if r[col] >= target:
            ans = int(r.remaining_A)
        else:
            break
    return ans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--max-gap", type=int, default=2)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "paper" / "hollowing")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows, audit, spectra = [], [], []
    for design, folder in DESIGNS.items():
        summ = pd.read_csv(EXPORTS / folder / "hollow_absorption_summary.csv")
        hmap = summ.drop_duplicates("task_hash").set_index("task_hash").hollow_layers
        s = pd.read_csv(EXPORTS / folder / "spectra_long.csv.gz")
        s["task_hash"] = s.file.str.extract(r"_([0-9a-f]{20})\.pkl")[0]
        s["hollow_layers"] = s.task_hash.map(hmap)
        n_total = int(summ.n_layers.iloc[0])
        for h, g in s.groupby("hollow_layers"):
            if h % 2:  # pairwise hollowing only (an A/B pair is removed at a time)
                continue
            b = g[g.direction == "backward"].sort_values("wavelength_nm")
            f = g[g.direction == "forward"].sort_values("wavelength_nm")
            wl = b.wavelength_nm.to_numpy(float)
            qabs = b.qabs.to_numpy(float)
            bad = ~np.isfinite(qabs) | (np.abs(qabs) > a.tol) | ~np.isfinite(b.q_collected_geom.to_numpy()) | ~np.isfinite(f.q_collected_geom.to_numpy())
            qb_raw = b.q_collected_geom.to_numpy(float)
            qf_raw = f.q_collected_geom.to_numpy(float)
            qb, act = screen(wl, qb_raw, bad, a.max_gap)
            qf, _ = screen(wl, qf_raw, bad, a.max_gap)
            remA = (n_total - int(h)) // 2
            for k in np.where(bad)[0]:
                audit.append(dict(design_nm=design, hollow_layers=int(h), remaining_A=remA, wavelength_nm=wl[k],
                                  qabs=qabs[k], qback_raw=qb_raw[k], qfwd_raw=qf_raw[k], action=act[k],
                                  qback_screened=qb[k], qfwd_screened=qf[k]))
            ok = np.isfinite(qb) & np.isfinite(qf)
            rows.append(dict(design_nm=design, hollow_layers=int(h), remaining_A=remA, n_flagged=int(bad.sum()),
                             n_masked=int((~ok).sum()),
                             back_int_raw=np.trapz(qb_raw, wl), fwd_int_raw=np.trapz(qf_raw, wl),
                             back_int=np.trapz(qb[ok], wl[ok]), fwd_int=np.trapz(qf[ok], wl[ok])))
            spectra.append(pd.DataFrame(dict(design_nm=design, remaining_A=remA, wavelength_nm=wl,
                                             qback=qb, qfwd=qf, flagged=bad)))
    r = pd.DataFrame(rows)
    for d, g in r.groupby("design_nm"):
        ref = g[g.hollow_layers == 0].iloc[0]
        for c in ["back_int_raw", "fwd_int_raw", "back_int", "fwd_int"]:
            r.loc[g.index, c + "_ret"] = g[c] / ref[c]
    ref_total = (
        r.loc[r.hollow_layers == 0]
        .drop_duplicates("design_nm")
        .set_index("design_nm")
        .eval("back_int + fwd_int")
    )
    r["total_int_ret"] = (r.back_int + r.fwd_int) / r.design_nm.map(ref_total)
    r.sort_values(["design_nm", "remaining_A"]).to_csv(a.out / "hollowing_retention_screened.csv", index=False)
    pd.DataFrame(audit).to_csv(a.out / "hollowing_screening_audit.csv", index=False)
    pd.concat(spectra).to_csv(a.out / "hollowing_spectra_screened.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}, lineterminator="\n")
    thr = []
    for d, g in r.groupby("design_nm"):
        for t in (0.5, 0.8, 0.9):
            thr.append(dict(design_nm=d, target=t, remaining_A_raw=threshold(g, "back_int_raw_ret", t),
                            remaining_A_screened=threshold(g, "back_int_ret", t)))
    thr = pd.DataFrame(thr)
    thr.to_csv(a.out / "hollowing_thresholds_screened.csv", index=False)
    print(thr.to_string(index=False))
    print(r.groupby("design_nm")[["n_flagged", "n_masked"]].agg(["min", "max"]))
    print("max raw retention", r.groupby("design_nm").back_int_raw_ret.max().to_dict(),
          "max screened", r.groupby("design_nm").back_int_ret.max().to_dict())


if __name__ == "__main__":
    main()
