# Reproducing the figures and tables of "Colour limits of Bragg onions"

All paper figures are vector PDFs written by **one script with one style sheet**:

| what | file |
|---|---|
| figure script | `scripts/paper/make_paper_figures.py` |
| style sheet | `styles/bragg_onion_paper.mplstyle` + `scripts/paper/paper_style.py` (fonts, widths, colours, PDF metadata) |
| passivity screening of the hollowing sweeps | `scripts/paper/screen_hollowing_spectra.py` |
| export of laptop inputs (optima, sensitivity, Tidy3D maps) | `scripts/paper/export_laptop_inputs.py` |
| figure -> file -> script -> data -> origin | `docs/paper/FIGURE_MANIFEST.csv` (same file as in the Overleaf project) |

## Environment

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e . --no-deps
pip install numpy pandas scipy matplotlib colour-science pyarrow
# only for re-exporting the Tidy3D field maps from the raw HDF5 files:
pip install tidy3d==2.12.0 h5py
```

The figures use Liberation Sans (metric-compatible with Arial). On Linux: `sudo apt install fonts-liberation`; on Windows/macOS Arial is used automatically.

## Commands

```bash
# 1) (only needed if the raw laptop data changed) re-export compact inputs into data/paper/
python scripts/paper/export_laptop_inputs.py --p1-root "<path to>/P1_BraggSpericalPigments"

# 2) passivity screening of the idealized hollowing sweeps (writes data/paper/hollowing/)
python scripts/paper/screen_hollowing_spectra.py            # defaults: --tol 1e-6 --max-gap 2

# 3) all figures (writes outputs/paper_figures/main and outputs/paper_figures/si)
python scripts/paper/make_paper_figures.py --out outputs/paper_figures
python scripts/paper/make_paper_figures.py --out outputs/paper_figures --only Fig3 FigS4   # selected figures
```

Every PDF records the producing function and the repository commit in its metadata:
`pdfinfo outputs/paper_figures/main/Fig2_colour_limits.pdf` (fields *Subject* and *Keywords*).

## Screening policy (applies to every Mie spectrum used in the paper)

* flag a wavelength if any value is non-finite or if `|Qabs| > 1e-6` for a nominally lossless particle (`Qabs < -1e-6` for absorbing ones);
* linearly interpolate gaps of at most two consecutive flagged points that are bounded by valid points on both sides; leave longer gaps masked;
* never filter by amplitude or gradient;
* every flagged/masked/interpolated point is listed in `data/paper/hollowing/hollowing_screening_audit.csv`.

Effect: the 90 % backward-retention threshold of the 470 nm design changes from 13 (unscreened) to 4 remaining A domains, because the intact 470 nm reference has 24 non-passive wavelengths that inflate its backward integral by 7 %. The 580 nm sweep has no flagged points.

## Two figures are still the authors' earlier versions

* Figure S2 (sensitivity thresholds): the threshold table lives with the laptop sensitivity analysis.
* Figure S5 (size dependence): needs the fixed-outer-shell size-sweep spectra, see `docs/paper/DATA_NOT_IN_REPO.md`.
